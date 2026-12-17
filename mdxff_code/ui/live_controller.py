"""同进程实时导航控制器（UiLiveController）。

职责：
    1. 与 MainWindow / ManualControl 共用同一 HidBackend 与 RLock，零 Tkinter 依赖、零 Win32 轮询；
    2. 以 ~30Hz 步进接收画面/定位快照，原子消费 runtime/ui_cmd.json（status/stop/inspect_map/goto）；
    3. 强制执行硬安全门禁（未授权、手动接管、非 game 视图、冻帧/重复帧、can_act=False、越界 VR、意外换图）
       并在任何中止/完成/急停路径上通过 try...finally 调用 actions.release_all(bypass_override=True)；
    4. 原子写入 runtime/ui_state.json（~5Hz 节流 + 状态变化/指令完成时立即刷新）。
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

from combat.attack_skills import (
    DEFAULT_SKILLS_PROFILE,
    SkillsProfile,
    default_skills_profile,
    load_skills_profile,
)
from combat.combat_engine import CombatEngine, CombatStatus
from hid.actions import CharacterActions
from hid.hid_box import HidBackend, NullHid
from map_data.map_loader import MapData, world_in_vr
from map_data.minimap_tracker import LocalizationSnapshot
from navigation.navigator import (
    STATE_ARRIVED,
    STATE_EXEC_CLIMB,
    STATE_EXEC_JUMP,
    STATE_EXEC_PORTAL,
    STATE_EXEC_TELEPORT,
    STATE_FAILED,
    STATE_IDLE,
    NavStatus,
    PlatformNavigator,
)
from navigation.physics import PhysicsModel
from navigation.platform_graph import EDGE_JUMP_DROP, PlatformGraph
from navigation.platform_locator import (
    ACT_CLIMB,
    ACT_DOWN_JUMP,
    ACT_JUMP,
    ACT_NONE,
    PlatformLocator,
)
from navigation.rope_locator import RopeStabilizer, find_rope

log = logging.getLogger("bot.ui_live")


class UiLiveController:
    """无 GUI 依赖的同进程实时导航控制器。"""

    STATE_WRITE_INTERVAL_S = 0.20
    TRACE_INTERVAL_S = 0.20

    def __init__(
        self,
        hid: HidBackend | None,
        hid_lock: threading.RLock | None = None,
        keymap: dict[str, str] | None = None,
        physics: PhysicsModel | None = None,
        latency_cfg: dict[str, Any] | None = None,
        runtime_dir: Path | str | None = None,
        allow_bot_control: bool = False,
        skills_profile: SkillsProfile | None = None,
    ) -> None:
        self._hid: HidBackend | None = hid
        self._hid_lock: threading.RLock = (
            hid_lock
            if hid_lock is not None
            else (getattr(hid, "_lock", None) or threading.RLock())
        )
        self._keymap: dict[str, str] | None = dict(keymap) if keymap else None
        self._physics: PhysicsModel = physics if physics is not None else PhysicsModel()
        self._latency_cfg: dict[str, Any] = dict(latency_cfg or {})
        self._runtime_dir: Path = (
            Path(runtime_dir)
            if runtime_dir is not None
            else (Path(__file__).resolve().parents[1] / "runtime")
        )
        self._cmd_path: Path = self._runtime_dir / "ui_cmd.json"
        self._state_path: Path = self._runtime_dir / "ui_state.json"

        self._lock = threading.RLock()
        self._bot_control_enabled: bool = bool(allow_bot_control)
        self._human_paused: bool = False

        backend = hid if hid is not None else NullHid()
        self.actions = CharacterActions(
            backend,
            keymap=self._keymap,
            hid_lock=self._hid_lock,
        )
        self.rope_stabilizer = RopeStabilizer()

        self._map_id: str = ""
        self._map_data: MapData | None = None
        self._plat_locator: PlatformLocator | None = None
        self._plat_graph: PlatformGraph | None = None
        self._navigator: PlatformNavigator | None = None

        self._nav_busy: bool = False
        self._nav_goal: dict[str, Any] | None = None
        self._nav_trace: list[dict[str, Any]] = []
        self._last_trace_t: float = 0.0
        self._last_state_write_t: float = 0.0
        self._last_cmd_id: str = ""
        self._last_result: dict[str, Any] | None = None
        self._stop_reason: str = ""
        self._last_snapshot_info: dict[str, Any] = {}
        self._last_map_topology: dict[str, Any] | None = None
        self._last_facing_dir: int | None = None
        self._safe_zone: dict[str, Any] | None = None
        self._skills_profile: SkillsProfile | None = skills_profile
        self._combat_engine: Any = None
        self._combat_engine_owned: bool = False
        self._combat_busy: bool = False
        self._combat_goal: dict[str, Any] | None = None
        self._last_combat_status: dict[str, Any] | None = None

    @property
    def last_facing_dir(self) -> int | None:
        act_dir = getattr(self.actions, "last_facing_dir", None)
        if act_dir in (-1, 1):
            return int(act_dir)
        hid_dir = getattr(self._hid, "last_facing_dir", None)
        if hid_dir in (-1, 1):
            return int(hid_dir)
        return self._last_facing_dir

    def record_facing_dir(self, direction: int | None) -> None:
        if direction not in (-1, 1):
            return
        d = int(direction)
        with self._lock:
            self._last_facing_dir = d
            if self._hid is not None and hasattr(self._hid, "record_facing_dir"):
                self._hid.record_facing_dir(d)
            if hasattr(self.actions, "record_facing_dir"):
                self.actions.record_facing_dir(d)
            if self._combat_engine is not None and hasattr(self._combat_engine, "sync_facing_dir"):
                self._combat_engine.sync_facing_dir(d)

    @property
    def bot_control_enabled(self) -> bool:
        return self._bot_control_enabled

    @property
    def nav_busy(self) -> bool:
        return self._nav_busy

    @property
    def combat_busy(self) -> bool:
        return self._combat_busy

    @property
    def stop_reason(self) -> str:
        return self._stop_reason

    @property
    def last_result(self) -> dict[str, Any] | None:
        return dict(self._last_result) if self._last_result is not None else None

    @property
    def runtime_dir(self) -> Path:
        return self._runtime_dir

    @property
    def safe_zone(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._safe_zone) if self._safe_zone is not None else None

    def attach_combat_engine(self, engine: Any) -> None:
        """绑定 CombatEngine 并在已有安全区时立即同步。"""
        with self._lock:
            self._combat_engine = engine
            self._combat_engine_owned = False
            if engine is not None and self._safe_zone is not None and hasattr(engine, "set_safe_zone"):
                engine.set_safe_zone(
                    int(self._safe_zone["plat_id"]),
                    float(self._safe_zone["safe_x"]),
                    map_id=str(self._safe_zone.get("map_id") or "") or None,
                )

    def set_skills_profile(self, profile: SkillsProfile | None) -> None:
        """热更新技能档案并同步至已绑定的 CombatEngine。"""
        with self._lock:
            self._skills_profile = profile
            if (
                profile is not None
                and self._combat_engine is not None
                and hasattr(self._combat_engine, "set_skills_profile")
            ):
                self._combat_engine.set_skills_profile(profile)

    def set_safe_zone(self, map_id: str, plat_id: int, safe_x: float) -> dict[str, Any]:
        """更新当前地图安全区，并同步通知绑定的 CombatEngine 与 ui_state.json。"""
        with self._lock:
            self._safe_zone = {
                "map_id": str(map_id or ""),
                "plat_id": int(plat_id),
                "safe_x": round(float(safe_x), 2),
            }
            if self._combat_engine is not None and hasattr(self._combat_engine, "set_safe_zone"):
                self._combat_engine.set_safe_zone(
                    int(plat_id),
                    float(safe_x),
                    map_id=str(map_id or "") or None,
                )
            now = time.monotonic()
            self._write_state_atomic(self._build_state_dict(now))
            self._last_state_write_t = now
            return dict(self._safe_zone)

    def clear_safe_zone(self) -> None:
        """清除当前安全区并同步通知绑定的 CombatEngine。"""
        with self._lock:
            self._safe_zone = None
            if self._combat_engine is not None and hasattr(self._combat_engine, "clear_safe_zone"):
                self._combat_engine.clear_safe_zone()
            now = time.monotonic()
            self._write_state_atomic(self._build_state_dict(now))
            self._last_state_write_t = now

    def status_text(self) -> str:
        with self._lock:
            if self._combat_busy:
                return "操控: 自动打怪中..."
            if self._nav_busy:
                return "操控: 执行中..."
            if self._stop_reason in ("hotkey_f12", "f12"):
                return "操控: F12已急停"
            if not self._bot_control_enabled:
                return "操控: 待机(未授权)"
            return "操控: 就绪"

    def set_enabled(self, enabled: bool) -> bool:
        """开启或关闭指令操控；关闭时立即触发 emergency_stop('ui_disabled')。"""
        with self._lock:
            target = bool(enabled)
            self._bot_control_enabled = target
            if not target:
                self.emergency_stop("ui_disabled")
            else:
                if self._stop_reason in ("ui_disabled", "hotkey_f12", "f12"):
                    self._stop_reason = ""
                now = time.monotonic()
                self._write_state_atomic(self._build_state_dict(now))
                self._last_state_write_t = now
            return self._bot_control_enabled

    def start_combat(
        self,
        *,
        map_data: MapData | None = None,
        loc: LocalizationSnapshot | None = None,
        duration_s: float = 0.0,
        view_mode: str = "game",
        takeover_active: bool = False,
        cmd_id: str = "ui_combat_start",
        now: float | None = None,
    ) -> dict[str, Any]:
        """直接从同进程 UI 启动持续自动打怪（等效 ui_cmd combat_start）。"""
        with self._lock:
            t_now = float(time.monotonic() if now is None else now)
            in_vr = True
            if loc is not None:
                if hasattr(loc, "world_in_vr"):
                    in_vr = bool(getattr(loc, "world_in_vr"))
                elif map_data is not None:
                    in_vr = bool(
                        world_in_vr(map_data, (float(loc.world_x), float(loc.world_y)))
                    )
            cur_map_id = ""
            if loc is not None and getattr(loc, "map_id", ""):
                cur_map_id = str(loc.map_id)
            elif map_data is not None and getattr(map_data, "map_id", ""):
                cur_map_id = str(map_data.map_id)

            reject = ""
            if not self._bot_control_enabled:
                reject = "bot_control_disabled"
            elif self._hid is None:
                reject = "hid_unavailable"
            elif takeover_active or self._human_paused:
                reject = "takeover_active"
            elif str(view_mode or "game") != "game":
                reject = "view_mode_not_game"
            elif map_data is None:
                reject = "no_map_data"
            elif loc is None or not bool(getattr(loc, "can_act", False)):
                reject = "loc_cannot_act"
            elif not in_vr:
                reject = "world_out_of_vr"

            if cmd_id:
                self._last_cmd_id = str(cmd_id)

            if reject:
                self._last_result = {
                    "ok": False,
                    "cmd_id": str(cmd_id),
                    "reason": reject,
                }
            else:
                dur = max(0.0, float(duration_s))
                if self._nav_busy:
                    self._nav_busy = False
                    self._nav_goal = None
                    if self._navigator is not None:
                        self._navigator.reset_transient_on_resume(now=t_now)
                    self.actions.release_all(bypass_override=True)
                eng = self._ensure_combat_engine(map_data)
                if hasattr(eng, "reset_transient_on_resume"):
                    try:
                        eng.reset_transient_on_resume(now=t_now)
                    except TypeError:
                        eng.reset_transient_on_resume()
                self._combat_busy = True
                self._stop_reason = ""
                self._last_combat_status = None
                self._combat_goal = {
                    "cmd_id": str(cmd_id),
                    "duration_s": dur,
                    "start_map_id": cur_map_id,
                    "started_at": t_now,
                }
                self._last_result = {
                    "ok": True,
                    "cmd_id": str(cmd_id),
                    "reason": "combat_started",
                    "duration_s": dur,
                }
            self._write_state_atomic(self._build_state_dict(t_now))
            self._last_state_write_t = t_now
            return dict(self._last_result)

    def stop_combat(
        self,
        *,
        reason: str = "combat_stop",
        cmd_id: str = "ui_combat_stop",
        now: float | None = None,
    ) -> dict[str, Any]:
        """直接从同进程 UI 停止自动打怪并全松键（等效 ui_cmd combat_stop + release_all）。"""
        with self._lock:
            t_now = float(time.monotonic() if now is None else now)
            if cmd_id:
                self._last_cmd_id = str(cmd_id)
            elapsed = (
                t_now - float(self._combat_goal["started_at"])
                if isinstance(self._combat_goal, dict) and "started_at" in self._combat_goal
                else None
            )
            self._finish_combat(
                ok=True,
                reason=str(reason),
                now=t_now,
                elapsed_s=elapsed,
                cmd_id=str(cmd_id),
                stop_reason=str(reason),
            )
            self._write_state_atomic(self._build_state_dict(t_now))
            self._last_state_write_t = t_now
            return dict(self._last_result) if self._last_result is not None else {
                "ok": True,
                "cmd_id": str(cmd_id),
                "reason": str(reason),
            }

    def _stop_combat_engine(self, now: float | None = None) -> None:
        if self._combat_engine is None:
            return
        if hasattr(self._combat_engine, "reset_transient_on_resume"):
            try:
                self._combat_engine.reset_transient_on_resume(now=now)
            except TypeError:
                try:
                    self._combat_engine.reset_transient_on_resume()
                except Exception:  # noqa: BLE001
                    pass
            except Exception:  # noqa: BLE001
                pass
        if hasattr(self._combat_engine, "stop"):
            try:
                self._combat_engine.stop()
            except Exception:  # noqa: BLE001
                pass

    def emergency_stop(self, reason: str = "emergency_stop") -> None:
        """线程安全急停：取消当前导航与自动打怪、清空待执行指令、强制全松键并立即刷新 ui_state.json。"""
        with self._lock:
            try:
                was_nav_busy = self._nav_busy
                was_combat_busy = self._combat_busy
                was_busy = was_nav_busy or was_combat_busy
                if isinstance(self._nav_goal, dict):
                    goal_cmd_id = str(self._nav_goal.get("cmd_id", ""))
                elif isinstance(self._combat_goal, dict):
                    goal_cmd_id = str(self._combat_goal.get("cmd_id", ""))
                else:
                    goal_cmd_id = self._last_cmd_id
                self._nav_busy = False
                self._nav_goal = None
                self._combat_busy = False
                self._combat_goal = None
                self._stop_reason = str(reason)
                self._stop_combat_engine()
                if self._navigator is not None:
                    try:
                        self._navigator.reset_transient_on_resume()
                    except Exception:  # noqa: BLE001
                        pass
                self._clear_pending_cmd_file()
                if was_busy:
                    res: dict[str, Any] = {
                        "ok": False,
                        "cmd_id": goal_cmd_id,
                        "reason": str(reason),
                    }
                    if was_nav_busy:
                        res["trace"] = list(self._nav_trace)
                    if was_combat_busy and self._last_combat_status is not None:
                        res["combat_status"] = dict(self._last_combat_status)
                    self._last_result = res
            finally:
                self.actions.release_all(bypass_override=True)
            now = time.monotonic()
            self._write_state_atomic(self._build_state_dict(now))
            self._last_state_write_t = now

    def reload_keymap(self, keymap: dict[str, str]) -> None:
        """热重载按键映射并同步至底层 CharacterActions。"""
        with self._lock:
            self._keymap = dict(keymap)
            self.actions.update_keymap(self._keymap)

    def set_physics_model(self, physics: PhysicsModel | None) -> None:
        """热更新物理模型并重建当前地图的平台图与导航器。"""
        with self._lock:
            self._physics = physics if physics is not None else PhysicsModel()
            if self._map_data is not None:
                self._plat_graph = PlatformGraph.build(self._map_data, physics=self._physics)
                self._navigator = PlatformNavigator(
                    self._plat_graph,
                    self.actions,
                    physics=self._physics,
                )
                if self._combat_engine is not None and hasattr(self._combat_engine, "set_map"):
                    self._combat_engine.set_map(self._map_data, graph=self._plat_graph)
                    if hasattr(self._combat_engine, "navigator"):
                        self._combat_engine.navigator = self._navigator
            else:
                self._plat_graph = None
                self._navigator = None

    def set_human_paused(self, paused: bool) -> None:
        """手动接管联动：开启时先急停再暂停 bot 动作；结束时仅恢复门控，绝不恢复已取消指令。"""
        with self._lock:
            flag = bool(paused)
            self._human_paused = flag
            if flag:
                self.emergency_stop("manual_takeover")
                self.actions.set_human_paused(True)
            else:
                self.actions.set_human_paused(False)
                now = time.monotonic()
                self._write_state_atomic(self._build_state_dict(now))
                self._last_state_write_t = now

    def _clear_pending_cmd_file(self) -> None:
        if not self._cmd_path.is_file():
            return
        try:
            os.remove(self._cmd_path)
        except OSError:
            pass

    def _consume_cmd_file(self) -> dict[str, Any] | None:
        """原子消费 runtime/ui_cmd.json（先重命名再读取并删除）。"""
        if not self._cmd_path.is_file():
            return None
        tmp_path = self._runtime_dir / f".ui_cmd.{os.getpid()}.{time.monotonic_ns()}.tmp"
        try:
            os.replace(self._cmd_path, tmp_path)
        except OSError:
            return None
        try:
            raw = tmp_path.read_text(encoding="utf-8-sig")
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
        except Exception as exc:  # noqa: BLE001
            log.warning("解析 ui_cmd.json 失败: %s", exc)
            return None
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    def _ensure_map_components(self, map_data: MapData | None) -> None:
        if map_data is None:
            return
        mid = str(getattr(map_data, "map_id", "") or "")
        if (
            self._map_data is not map_data
            or self._map_id != mid
            or self._plat_locator is None
            or self._plat_graph is None
            or self._navigator is None
        ):
            self._map_data = map_data
            self._map_id = mid
            self._plat_locator = PlatformLocator(map_data)
            self._plat_graph = PlatformGraph.build(map_data, physics=self._physics)
            self._navigator = PlatformNavigator(
                self._plat_graph,
                self.actions,
                physics=self._physics,
            )
            self.rope_stabilizer.reset()

    def _export_map_topology(
        self,
        map_data: MapData | None,
        cur_plat_id: int | None,
    ) -> dict[str, Any]:
        if map_data is None:
            return {
                "map_id": "",
                "cur_plat_id": cur_plat_id,
                "platforms": [],
                "ropes": [],
                "outgoing_edges": [],
            }
        self._ensure_map_components(map_data)
        graph = self._plat_graph
        platforms: list[dict[str, Any]] = []
        if graph is not None:
            for p in graph.platforms:
                platforms.append(
                    {
                        "id": int(p.id),
                        "x1": round(float(p.x_min), 2),
                        "x2": round(float(p.x_max), 2),
                        "y": round(float(p.y_near(p.mid_x)), 2),
                    }
                )
        ropes: list[dict[str, Any]] = []
        for idx, r in enumerate(getattr(map_data, "ladder_rope", None) or (), start=1):
            if isinstance(r, dict):
                rid = r.get("ladder_id", r.get("id", idx))
                rx = float(r.get("x", 0.0))
                ry1 = float(r.get("y1", 0.0))
                ry2 = float(r.get("y2", 0.0))
            else:
                rid = getattr(r, "ladder_id", getattr(r, "id", idx))
                rx = float(getattr(r, "x", 0.0))
                ry1 = float(getattr(r, "y1", 0.0))
                ry2 = float(getattr(r, "y2", 0.0))
            ropes.append(
                {
                    "id": rid,
                    "x": round(rx, 2),
                    "y1": round(ry1, 2),
                    "y2": round(ry2, 2),
                }
            )
        outgoing_edges: list[dict[str, Any]] = []
        if graph is not None and cur_plat_id is not None:
            for e in graph.outgoing(cur_plat_id):
                outgoing_edges.append(
                    {
                        "edge_id": int(e.edge_id),
                        "src_plat": int(e.src_plat),
                        "dst_plat": int(e.dst_plat),
                        "kind": str(e.kind),
                        "takeoff_x": round(float(e.takeoff_x), 2),
                        "land_x": round(float(e.land_x), 2),
                        "land_y": round(float(e.land_y), 2),
                        "direction": int(e.direction),
                        "cost": round(float(e.cost), 3),
                    }
                )
        return {
            "map_id": str(getattr(map_data, "map_id", "") or ""),
            "cur_plat_id": cur_plat_id,
            "platforms": platforms,
            "ropes": ropes,
            "outgoing_edges": outgoing_edges,
        }

    def _finish_nav(
        self,
        ok: bool,
        reason: str,
        now: float,
        elapsed_s: float | None = None,
        reset_navigator: bool = False,
    ) -> None:
        try:
            goal_cmd_id = (
                str(self._nav_goal.get("cmd_id", ""))
                if isinstance(self._nav_goal, dict)
                else self._last_cmd_id
            )
            self._nav_busy = False
            self._nav_goal = None
            self._stop_reason = "" if ok else str(reason)
            if reset_navigator and self._navigator is not None:
                self._navigator.reset_transient_on_resume(now=now)
            res: dict[str, Any] = {
                "ok": bool(ok),
                "cmd_id": goal_cmd_id,
                "reason": str(reason),
                "trace": list(self._nav_trace),
            }
            if elapsed_s is not None:
                res["elapsed_s"] = round(float(elapsed_s), 3)
            self._last_result = res
        finally:
            self.actions.release_all(bypass_override=True)

    def _ensure_combat_engine(self, map_data: MapData | None) -> Any:
        if map_data is not None:
            self._ensure_map_components(map_data)
        if self._combat_engine is None:
            skills = self._skills_profile
            if skills is None:
                try:
                    skills = load_skills_profile(DEFAULT_SKILLS_PROFILE)
                except Exception:  # noqa: BLE001
                    skills = default_skills_profile()
                self._skills_profile = skills
            self._combat_engine = CombatEngine(
                actions=self.actions,
                navigator=self._navigator,
                graph=self._plat_graph,
                map_data=map_data,
                skills=skills,
            )
            self._combat_engine_owned = True
        else:
            if (
                self._combat_engine_owned
                and self._navigator is not None
                and getattr(self._combat_engine, "navigator", None) is not self._navigator
            ):
                self._combat_engine.navigator = self._navigator
            if (
                map_data is not None
                and getattr(self._combat_engine, "map_data", None) is not map_data
                and hasattr(self._combat_engine, "set_map")
            ):
                self._combat_engine.set_map(map_data, graph=self._plat_graph)
        if self._safe_zone is not None and hasattr(self._combat_engine, "set_safe_zone"):
            self._combat_engine.set_safe_zone(
                int(self._safe_zone["plat_id"]),
                float(self._safe_zone["safe_x"]),
                map_id=str(self._safe_zone.get("map_id") or "") or None,
            )
        return self._combat_engine

    def _sync_snapshot_safe_zone(self, raw_sz: Any) -> None:
        if raw_sz is None:
            return
        mid = ""
        pid: int | None = None
        sx: float | None = None
        if isinstance(raw_sz, dict) and "plat_id" in raw_sz and "safe_x" in raw_sz:
            mid = str(raw_sz.get("map_id") or "")
            pid = int(raw_sz["plat_id"])
            sx = float(raw_sz["safe_x"])
        elif isinstance(raw_sz, (tuple, list)):
            if len(raw_sz) == 3:
                mid = str(raw_sz[0] or "")
                pid = int(raw_sz[1])
                sx = float(raw_sz[2])
            elif len(raw_sz) == 2:
                pid = int(raw_sz[0])
                sx = float(raw_sz[1])
        if pid is None or sx is None:
            return
        new_sz = {"map_id": mid, "plat_id": pid, "safe_x": round(sx, 2)}
        if self._safe_zone != new_sz:
            self._safe_zone = new_sz
            if self._combat_engine is not None and hasattr(self._combat_engine, "set_safe_zone"):
                self._combat_engine.set_safe_zone(pid, sx, map_id=mid or None)

    @staticmethod
    def _serialize_combat_status(c_st: Any) -> dict[str, Any] | None:
        if c_st is None:
            return None
        if isinstance(c_st, dict):
            return dict(c_st)
        if isinstance(c_st, CombatStatus) or hasattr(c_st, "state"):
            return {
                "state": str(getattr(c_st, "state", "")),
                "mode": str(getattr(c_st, "mode", "")),
                "active_skill": str(getattr(c_st, "active_skill", "")),
                "target_x": getattr(c_st, "target_x", None),
                "target_y": getattr(c_st, "target_y", None),
                "aoe_hits": int(getattr(c_st, "aoe_hits", 0) or 0),
                "patrol_plat_id": getattr(c_st, "patrol_plat_id", None),
                "attacks_sent": int(getattr(c_st, "attacks_sent", 0) or 0),
                "pots_used": int(getattr(c_st, "pots_used", 0) or 0),
                "kills_est": int(getattr(c_st, "kills_est", 0) or 0),
                "reason": str(getattr(c_st, "reason", "")),
            }
        return None

    def _finish_combat(
        self,
        ok: bool,
        reason: str,
        now: float,
        elapsed_s: float | None = None,
        cmd_id: str | None = None,
        stop_reason: str | None = None,
    ) -> None:
        try:
            goal_cmd_id = (
                str(cmd_id)
                if cmd_id
                else (
                    str(self._combat_goal.get("cmd_id", ""))
                    if isinstance(self._combat_goal, dict)
                    else self._last_cmd_id
                )
            )
            self._combat_busy = False
            self._combat_goal = None
            if stop_reason is not None:
                self._stop_reason = str(stop_reason)
            else:
                self._stop_reason = "" if ok else str(reason)
            self._stop_combat_engine(now=now)
            if self._navigator is not None:
                try:
                    self._navigator.reset_transient_on_resume(now=now)
                except Exception:  # noqa: BLE001
                    pass
            res: dict[str, Any] = {
                "ok": bool(ok),
                "cmd_id": goal_cmd_id,
                "reason": str(reason),
            }
            if elapsed_s is not None:
                res["elapsed_s"] = round(float(elapsed_s), 3)
            if self._last_combat_status is not None:
                res["combat_status"] = dict(self._last_combat_status)
            self._last_result = res
        finally:
            self.actions.release_all(bypass_override=True)

    def _build_state_dict(self, now: float) -> dict[str, Any]:
        return {
            "ts": round(float(now), 3),
            "bot_control_enabled": bool(self._bot_control_enabled),
            "nav_busy": bool(self._nav_busy),
            "combat_busy": bool(self._combat_busy),
            "human_paused": bool(self._human_paused),
            "stop_reason": str(self._stop_reason),
            "last_cmd_id": str(self._last_cmd_id),
            "last_result": dict(self._last_result) if self._last_result is not None else None,
            "goal": dict(self._nav_goal) if self._nav_goal is not None else None,
            "combat_goal": dict(self._combat_goal) if self._combat_goal is not None else None,
            "combat_status": (
                dict(self._last_combat_status) if self._last_combat_status is not None else None
            ),
            "snapshot": dict(self._last_snapshot_info),
            "held_keys": sorted(self.actions.held_keys),
            "last_facing_dir": self.last_facing_dir,
            "map_topology": self._last_map_topology,
            "safe_zone": dict(self._safe_zone) if self._safe_zone is not None else None,
        }

    def _write_state_atomic(self, payload: dict[str, Any]) -> None:
        try:
            self._runtime_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = (
                self._runtime_dir
                / f".ui_state.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            tmp_path.write_text(
                json.dumps(payload, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(tmp_path, self._state_path)
        except Exception as exc:  # noqa: BLE001
            log.warning("写入 ui_state.json 失败: %s", exc)

    def step(self, snapshot: dict[str, Any]) -> dict[str, Any]:
        """单拍推进（~30Hz）：消费指令、校验硬安全门禁、驱动导航步进并刷新状态文件。"""
        frame_ok = bool(snapshot.get("frame_ok", False))
        frozen = bool(snapshot.get("frozen", False))
        is_dup = bool(snapshot.get("is_dup", False))
        loc: LocalizationSnapshot | None = snapshot.get("loc")
        map_data: MapData | None = snapshot.get("map_data")
        raw_feet_off = snapshot.get("feet_offset", 0.0)
        feet_offset = 0.0 if raw_feet_off is None else float(raw_feet_off)
        takeover_active = bool(snapshot.get("takeover_active", False))
        view_mode = str(snapshot.get("view_mode", "game") or "game")
        raw_now = snapshot.get("now")
        now = time.monotonic() if raw_now is None else float(raw_now)

        with self._lock:
            state_changed = False
            if map_data is not None:
                self._ensure_map_components(map_data)

            feet_y: float | None = None
            in_vr = True
            plat_res = None
            plat_id: int | None = None
            rope_hit = None
            on_rope = False

            if loc is not None:
                feet_y = float(loc.world_y) + feet_offset
                if hasattr(loc, "world_in_vr"):
                    in_vr = bool(getattr(loc, "world_in_vr"))
                elif map_data is not None:
                    in_vr = bool(
                        world_in_vr(map_data, (float(loc.world_x), float(loc.world_y)))
                    )
                if (
                    map_data is not None
                    and self._plat_locator is not None
                    and self._plat_graph is not None
                ):
                    plat_action = ACT_NONE
                    active_nav = self._navigator
                    if (
                        self._combat_busy
                        and self._combat_engine is not None
                        and getattr(self._combat_engine, "navigator", None) is not None
                    ):
                        active_nav = getattr(self._combat_engine, "navigator", None)
                    if active_nav is not None:
                        nav_state_cur = str(getattr(active_nav, "state", STATE_IDLE))
                        cur_edge = (
                            active_nav._current_edge()
                            if hasattr(active_nav, "_current_edge")
                            else None
                        )
                        if nav_state_cur == STATE_EXEC_CLIMB:
                            plat_action = ACT_CLIMB
                        elif nav_state_cur == STATE_EXEC_JUMP:
                            if cur_edge is not None and getattr(cur_edge, "kind", "") == EDGE_JUMP_DROP:
                                plat_action = ACT_DOWN_JUMP
                            else:
                                plat_action = ACT_JUMP
                    plat_res = self._plat_locator.update(
                        float(loc.world_x),
                        float(loc.world_y),
                        offset=feet_offset,
                        action=plat_action,
                    )
                    plat_obj = self._plat_graph.platform_for_hit(plat_res)
                    plat_id = int(plat_obj.id) if plat_obj is not None else None
                    plat_y = plat_res.snapped_y if (plat_res is not None and plat_res.ok) else None
                    rope_hit = find_rope(
                        getattr(map_data, "ladder_rope", None),
                        float(loc.world_x),
                        feet_y,
                        platform_y=plat_y,
                    )
                    on_rope = bool(self.rope_stabilizer.update(rope_hit))

            cur_map_id = ""
            if loc is not None and getattr(loc, "map_id", ""):
                cur_map_id = str(loc.map_id)
            elif map_data is not None and getattr(map_data, "map_id", ""):
                cur_map_id = str(map_data.map_id)

            snap_facing = snapshot.get("last_facing_dir")
            if snap_facing in (-1, 1):
                d_face = int(snap_facing)
                self._last_facing_dir = d_face
                if hasattr(self.actions, "record_facing_dir"):
                    self.actions.record_facing_dir(d_face)
                if self._combat_engine is not None and hasattr(self._combat_engine, "sync_facing_dir"):
                    self._combat_engine.sync_facing_dir(d_face)
            eff_dir = self.last_facing_dir
            v_in_snap = snapshot.get("vision_snap")
            if eff_dir in (-1, 1) and v_in_snap is not None and hasattr(v_in_snap, "facing"):
                v_in_snap.facing = "left" if eff_dir == -1 else "right"
            if "safe_zone" in snapshot:
                self._sync_snapshot_safe_zone(snapshot.get("safe_zone"))

            self._last_snapshot_info = {
                "frame_ok": frame_ok,
                "frozen": frozen,
                "is_dup": is_dup,
                "takeover_active": takeover_active,
                "view_mode": view_mode,
                "map_id": cur_map_id,
                "world_x": round(float(loc.world_x), 2) if loc is not None else None,
                "world_y": round(float(loc.world_y), 2) if loc is not None else None,
                "feet_y": round(float(feet_y), 2) if feet_y is not None else None,
                "plat_id": plat_id,
                "on_rope": on_rope,
                "can_act": bool(getattr(loc, "can_act", False)) if loc is not None else False,
                "world_in_vr": in_vr,
                "last_facing_dir": self.last_facing_dir,
            }

            cmd = self._consume_cmd_file()
            if cmd is not None:
                state_changed = True
                action = str(cmd.get("action") or "").strip().lower()
                cmd_id = str(cmd.get("cmd_id") or "")
                if cmd_id:
                    self._last_cmd_id = cmd_id

                if action == "status":
                    pass
                elif action == "stop":
                    self.emergency_stop("cmd_stop")
                    self._last_result = {
                        "ok": True,
                        "cmd_id": cmd_id,
                        "reason": "cmd_stop",
                    }
                elif action == "inspect_map":
                    self._last_map_topology = self._export_map_topology(map_data, plat_id)
                    self._last_result = {
                        "ok": map_data is not None,
                        "cmd_id": cmd_id,
                        "reason": "" if map_data is not None else "no_map_data",
                    }
                elif action == "goto":
                    reject = ""
                    if not self._bot_control_enabled:
                        reject = "bot_control_disabled"
                    elif self._hid is None:
                        reject = "hid_unavailable"
                    elif takeover_active or self._human_paused:
                        reject = "takeover_active"
                    elif view_mode != "game":
                        reject = "view_mode_not_game"
                    elif map_data is None:
                        reject = "no_map_data"
                    elif loc is None or not bool(getattr(loc, "can_act", False)):
                        reject = "loc_cannot_act"
                    elif not in_vr:
                        reject = "world_out_of_vr"

                    if reject:
                        self._last_result = {
                            "ok": False,
                            "cmd_id": cmd_id,
                            "reason": reject,
                        }
                    else:
                        try:
                            target_plat = int(cmd["target_plat"])
                            target_x = float(cmd["target_x"])
                            allow_portals = bool(cmd.get("allow_portals", False))
                            timeout_s = max(0.5, float(cmd.get("timeout_s", 12.0)))
                            x_tol = max(1.0, float(cmd.get("x_tol", 20.0)))
                        except (KeyError, TypeError, ValueError) as exc:
                            self._last_result = {
                                "ok": False,
                                "cmd_id": cmd_id,
                                "reason": f"invalid_goto_args:{exc}",
                            }
                        else:
                            if self._combat_busy:
                                self._combat_busy = False
                                self._combat_goal = None
                                self._stop_combat_engine(now=now)
                                self.actions.release_all(bypass_override=True)
                            self._ensure_map_components(map_data)
                            assert self._navigator is not None
                            self._navigator.allow_portals = allow_portals
                            self._navigator.arrival_tol_px = x_tol
                            ok = self._navigator.set_goal(
                                goal_plat=target_plat,
                                goal_x=target_x,
                                start_plat=plat_id,
                                start_x=float(loc.world_x),
                                now=now,
                            )
                            if not ok:
                                try:
                                    self._nav_busy = False
                                    self._nav_goal = None
                                    self._last_result = {
                                        "ok": False,
                                        "cmd_id": cmd_id,
                                        "reason": self._navigator._reason or "plan_failed",
                                    }
                                finally:
                                    self.actions.release_all(bypass_override=True)
                            else:
                                self._nav_busy = True
                                self._stop_reason = ""
                                self._nav_trace = []
                                self._last_trace_t = 0.0
                                self._nav_goal = {
                                    "cmd_id": cmd_id,
                                    "target_plat": target_plat,
                                    "target_x": target_x,
                                    "allow_portals": allow_portals,
                                    "timeout_s": timeout_s,
                                    "x_tol": x_tol,
                                    "start_map_id": cur_map_id,
                                    "started_at": now,
                                }
                elif action == "combat_start":
                    reject = ""
                    if not self._bot_control_enabled:
                        reject = "bot_control_disabled"
                    elif self._hid is None:
                        reject = "hid_unavailable"
                    elif takeover_active or self._human_paused:
                        reject = "takeover_active"
                    elif view_mode != "game":
                        reject = "view_mode_not_game"
                    elif map_data is None:
                        reject = "no_map_data"
                    elif loc is None or not bool(getattr(loc, "can_act", False)):
                        reject = "loc_cannot_act"
                    elif not in_vr:
                        reject = "world_out_of_vr"

                    if reject:
                        self._last_result = {
                            "ok": False,
                            "cmd_id": cmd_id,
                            "reason": reject,
                        }
                    else:
                        try:
                            duration_s = max(0.0, float(cmd.get("duration_s", 0.0)))
                        except (TypeError, ValueError) as exc:
                            self._last_result = {
                                "ok": False,
                                "cmd_id": cmd_id,
                                "reason": f"invalid_combat_args:{exc}",
                            }
                        else:
                            if self._nav_busy:
                                self._nav_busy = False
                                self._nav_goal = None
                                if self._navigator is not None:
                                    self._navigator.reset_transient_on_resume(now=now)
                                self.actions.release_all(bypass_override=True)
                            eng = self._ensure_combat_engine(map_data)
                            if hasattr(eng, "reset_transient_on_resume"):
                                try:
                                    eng.reset_transient_on_resume(now=now)
                                except TypeError:
                                    eng.reset_transient_on_resume()
                            self._combat_busy = True
                            self._stop_reason = ""
                            self._last_combat_status = None
                            self._combat_goal = {
                                "cmd_id": cmd_id,
                                "duration_s": duration_s,
                                "start_map_id": cur_map_id,
                                "started_at": now,
                            }
                            self._last_result = {
                                "ok": True,
                                "cmd_id": cmd_id,
                                "reason": "combat_started",
                                "duration_s": duration_s,
                            }
                elif action == "combat_stop":
                    elapsed = (
                        now - float(self._combat_goal["started_at"])
                        if isinstance(self._combat_goal, dict) and "started_at" in self._combat_goal
                        else None
                    )
                    self._finish_combat(
                        ok=True,
                        reason="combat_stop",
                        now=now,
                        elapsed_s=elapsed,
                        cmd_id=cmd_id,
                        stop_reason="combat_stop",
                    )
                else:
                    self._last_result = {
                        "ok": False,
                        "cmd_id": cmd_id,
                        "reason": f"unknown_action:{action}",
                    }

            if self._nav_busy and self._nav_goal is not None:
                abort_reason = ""
                if not self._bot_control_enabled:
                    abort_reason = "bot_control_disabled"
                elif takeover_active or self._human_paused:
                    abort_reason = "takeover_active"
                elif view_mode != "game":
                    abort_reason = "view_mode_not_game"
                elif not frame_ok:
                    abort_reason = "frame_not_ok"
                elif frozen:
                    abort_reason = "frame_frozen"
                elif loc is None:
                    abort_reason = "loc_missing"
                elif not bool(getattr(loc, "can_act", False)):
                    abort_reason = "loc_cannot_act"
                elif not in_vr:
                    abort_reason = "world_out_of_vr"
                elif not self._nav_goal.get("allow_portals", False):
                    start_mid = str(self._nav_goal.get("start_map_id") or "")
                    if start_mid and cur_map_id and cur_map_id != start_mid:
                        abort_reason = f"unexpected_map_change:{start_mid}->{cur_map_id}"

                if abort_reason:
                    self._finish_nav(
                        ok=False,
                        reason=abort_reason,
                        now=now,
                        elapsed_s=now - float(self._nav_goal["started_at"]),
                        reset_navigator=True,
                    )
                    state_changed = True
                else:
                    elapsed = now - float(self._nav_goal["started_at"])
                    if elapsed >= float(self._nav_goal["timeout_s"]):
                        self._finish_nav(
                            ok=False,
                            reason="timeout",
                            now=now,
                            elapsed_s=elapsed,
                            reset_navigator=True,
                        )
                        state_changed = True
                    elif is_dup:
                        pass
                    elif self._navigator is not None and loc is not None and feet_y is not None:
                        nav_st = self._navigator.tick(
                            loc=loc,
                            feet_y=feet_y,
                            plat_res=plat_res,
                            rope_hit=rope_hit,
                            now=now,
                            player_pose=snapshot.get("player_pose"),
                        )
                        if (
                            not self._nav_trace
                            or (now - self._last_trace_t) >= self.TRACE_INTERVAL_S
                            or nav_st.arrived
                            or nav_st.state == STATE_FAILED
                        ):
                            self._last_trace_t = now
                            self._nav_trace.append(
                                {
                                    "t": round(elapsed, 3),
                                    "wx": round(float(loc.world_x), 2),
                                    "feet_y": round(float(feet_y), 2),
                                    "plat_id": plat_id,
                                    "on_rope": bool(on_rope),
                                    "state": str(nav_st.state),
                                    "edge_kind": (
                                        str(nav_st.current_edge.kind)
                                        if nav_st.current_edge is not None
                                        else ""
                                    ),
                                    "held_keys": sorted(self.actions.held_keys),
                                }
                            )
                        if nav_st.arrived:
                            self._finish_nav(
                                ok=True,
                                reason="arrived",
                                now=now,
                                elapsed_s=elapsed,
                                reset_navigator=False,
                            )
                            state_changed = True
                        elif nav_st.state == STATE_FAILED:
                            self._finish_nav(
                                ok=False,
                                reason=nav_st.reason or "nav_failed",
                                now=now,
                                elapsed_s=elapsed,
                                reset_navigator=False,
                            )
                            state_changed = True

            if self._combat_busy and self._combat_goal is not None:
                c_abort = ""
                if not self._bot_control_enabled:
                    c_abort = "bot_control_disabled"
                elif takeover_active or self._human_paused:
                    c_abort = "takeover_active"
                elif view_mode != "game":
                    c_abort = "view_mode_not_game"
                elif not frame_ok:
                    c_abort = "frame_not_ok"
                elif frozen:
                    c_abort = "frame_frozen"
                else:
                    start_mid = str(self._combat_goal.get("start_map_id") or "")
                    if start_mid and cur_map_id and cur_map_id != start_mid:
                        c_abort = f"unexpected_map_change:{start_mid}->{cur_map_id}"

                if c_abort:
                    self._finish_combat(
                        ok=False,
                        reason=c_abort,
                        now=now,
                        elapsed_s=now - float(self._combat_goal["started_at"]),
                    )
                    state_changed = True
                else:
                    elapsed = now - float(self._combat_goal["started_at"])
                    duration_s = float(self._combat_goal.get("duration_s", 0.0) or 0.0)
                    if duration_s > 0.0 and elapsed >= duration_s:
                        self._finish_combat(
                            ok=True,
                            reason="duration_reached",
                            now=now,
                            elapsed_s=elapsed,
                        )
                        state_changed = True
                    elif (
                        loc is None
                        or not bool(getattr(loc, "can_act", False))
                        or not in_vr
                    ):
                        self.actions.release_all(bypass_override=True)
                    elif is_dup:
                        pass
                    else:
                        eng = self._ensure_combat_engine(map_data)
                        nav_st = None
                        eng_nav = getattr(eng, "navigator", None)
                        nav_exec_states = (
                            STATE_EXEC_JUMP,
                            STATE_EXEC_CLIMB,
                            STATE_EXEC_TELEPORT,
                            STATE_EXEC_PORTAL,
                        )
                        nav_pre_ticked = False
                        if (
                            eng_nav is not None
                            and feet_y is not None
                            and getattr(eng_nav, "state", STATE_IDLE) in nav_exec_states
                        ):
                            nav_st = eng_nav.tick(
                                loc=loc,
                                feet_y=feet_y,
                                plat_res=plat_res,
                                rope_hit=rope_hit,
                                now=now,
                                player_pose=snapshot.get("player_pose"),
                            )
                            nav_pre_ticked = True
                        elif eng_nav is not None:
                            cur_nav_st = str(getattr(eng_nav, "state", STATE_IDLE))
                            nav_st = NavStatus(
                                state=cur_nav_st,
                                arrived=(cur_nav_st == STATE_ARRIVED),
                                exec_climb=(cur_nav_st == STATE_EXEC_CLIMB),
                            )
                        vision_snap = snapshot.get("vision_snap")
                        status_snap = snapshot.get("status_snap")
                        if hasattr(eng, "tick"):
                            try:
                                c_st = eng.tick(
                                    loc=loc,
                                    nav_status=nav_st,
                                    vision=vision_snap,
                                    status=status_snap,
                                    now=now,
                                    feet_y=feet_y,
                                    on_rope=on_rope,
                                    plat_id=plat_id,
                                    plat_res=plat_res,
                                )
                            except TypeError:
                                try:
                                    c_st = eng.tick(
                                        loc=loc,
                                        nav_status=nav_st,
                                        vision=vision_snap,
                                        status=status_snap,
                                        now=now,
                                        feet_y=feet_y,
                                    )
                                except TypeError:
                                    c_st = eng.tick(
                                        loc=loc,
                                        nav_status=nav_st,
                                        vision=vision_snap,
                                        status=status_snap,
                                        now=now,
                                    )
                        elif hasattr(eng, "step"):
                            c_st = eng.step(
                                loc=loc,
                                map_data=map_data,
                                vision_snap=vision_snap,
                                status_snap=status_snap,
                                safe_zone=self._safe_zone,
                                now=now,
                            )
                        else:
                            c_st = None
                        if (
                            not nav_pre_ticked
                            and eng_nav is not None
                            and feet_y is not None
                            and getattr(eng_nav, "state", STATE_IDLE)
                            not in (STATE_IDLE, STATE_ARRIVED, STATE_FAILED)
                        ):
                            eng_nav.tick(
                                loc=loc,
                                feet_y=feet_y,
                                plat_res=plat_res,
                                rope_hit=rope_hit,
                                now=now,
                                player_pose=snapshot.get("player_pose"),
                            )
                        self._last_combat_status = self._serialize_combat_status(c_st)

            payload = self._build_state_dict(now)
            if state_changed or (now - self._last_state_write_t) >= self.STATE_WRITE_INTERVAL_S:
                self._write_state_atomic(payload)
                self._last_state_write_t = now
            return payload
