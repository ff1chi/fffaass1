"""非阻塞战斗与自动刷怪巡逻状态机（CombatEngine）。

核心能力与不变量：
    1. 非阻塞单 tick 接口：`tick(loc, nav_status, vision, status, now) -> CombatStatus`；
    2. 三种战斗模式：`coexist`（AoE 聚怪优先 + 单体补刀）、`single_only`（纯单体追击）、
       `aoe_only`（仅使用 AoE 技能）；
    3. 巡逻管理：支持自定义刷怪平台列表；列表为空时自动从 `MapData.mob_spawns`
       提取所有含刷怪点的平台作为默认刷怪平台；`sweeps=0` 表示无限巡逻；
       `auto_combat=False` 时跳过索敌与出招，执行纯平台巡逻；
    4. 反振荡与硬直管理：
       - `CAST_LOCK`：释放技能后按 `cast_lock_ms` 锁定移动，防止打断动作或无意义抽搐；
       - `TP_SETTLE`：检测到刚结束瞬移/传送门切换后，强制等待沉降屏障（`tp_settle_s`）
         再判定索敌与出招；
       - 追击目标锁定迟滞（`chase_hysteresis_px`）与转身冷却（`turn_cooldown_s`），
         杜绝左右来回振荡；
       - 攻击前确保角色朝向与目标一致（完全以我方按键记录方向 `actions.last_facing_dir`
         为准，彻底忽略 YOLO 视觉朝向标签）；
    5. 自动补血/补蓝：基于 `StatusSnapshot` 的 `hp_pct` / `mp_pct`（仅当读数有效且
       高于 0 时触发，防止未校准黑屏误喝药），冷却 + `random.uniform()` 随机抖动保护，
       绝不触犯反作弊固定间隔重复按键红线；
    6. 硬门控：`not loc.can_act`、`loc.frozen_frame` 或越出 VR 边界时严禁下发任何键，
       提供 `reset_transient_on_resume(now)` 清理瞬态。
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Any, Sequence

from combat.attack_skills import (
    ALLOWED_COMBAT_MODES,
    SkillSpec,
    SkillsProfile,
    default_skills_profile,
    find_best_aoe_stand_x,
)
from hid.actions import CharacterActions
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

NAV_EXEC_STATES = (
    STATE_EXEC_CLIMB,
    STATE_EXEC_JUMP,
    STATE_EXEC_TELEPORT,
    STATE_EXEC_PORTAL,
)
from navigation.platform_graph import Platform, PlatformGraph
from navigation.rope_locator import find_rope
from vision.hybrid_pipeline import VisionSnapshot
from vision.status_bar_reader import StatusSnapshot

COMBAT_IDLE = "IDLE"
COMBAT_PATROL = "PATROL"
COMBAT_CHASING = "CHASING"
COMBAT_POSITIONING_AOE = "POSITIONING_AOE"
COMBAT_ATTACKING = "ATTACKING"
COMBAT_CAST_LOCK = "CAST_LOCK"
COMBAT_TP_SETTLE = "TP_SETTLE"
COMBAT_BLOCKED = "BLOCKED"
COMBAT_GOTO_SAFE_ZONE = "GOTO_SAFE_ZONE"
COMBAT_SIT_HEALING = "SIT_HEALING"


@dataclass(frozen=True)
class CombatStatus:
    """战斗与巡逻引擎单 tick 输出快照。"""

    state: str = COMBAT_IDLE
    mode: str = "coexist"
    auto_combat: bool = True
    active_skill: str = ""
    target_x: float | None = None
    target_y: float | None = None
    aoe_hits: int = 0
    patrol_plat_id: int | None = None
    completed_sweeps: int = 0
    target_sweeps: int = 0
    patrol_done: bool = False
    kills_est: int = 0
    attacks_sent: int = 0
    pots_used: int = 0
    reason: str = ""


def infer_mob_spawn_platforms(map_data: MapData | None, graph: PlatformGraph | None) -> list[int]:
    """根据 `MapData.mob_spawns` 自动推导所有刷怪平台 ID（去重保序）。"""
    if map_data is None or graph is None or not graph.platforms:
        return []
    spawns = getattr(map_data, "mob_spawns", None) or []
    found: list[int] = []
    seen: set[int] = set()
    for sp in spawns:
        sx = float(getattr(sp, "x", 0.0))
        sy = float(getattr(sp, "y", 0.0))
        plat = graph.find_platform(sx, sy, max_dy=65.0)
        if plat is None:
            # 放宽水平匹配，按最近 X+Y 平台回退
            cands = [
                p
                for p in graph.platforms
                if (p.x_min - 20.0) <= sx <= (p.x_max + 20.0)
            ]
            if cands:
                plat = min(cands, key=lambda p: abs(p.y_near(sx) - sy))
        if plat is not None and plat.id not in seen:
            seen.add(plat.id)
            found.append(plat.id)
    if found:
        return found
    # 若地图无显式 mob_spawns，则按自上而下平台顺序覆盖全部平台
    return [p.id for p in graph.platforms]


class CombatEngine:
    """非阻塞战斗与刷怪巡逻状态机。"""

    DEFAULT_PLAYER_HALF_W: float = 20.0

    def __init__(
        self,
        actions: CharacterActions,
        navigator: PlatformNavigator | None = None,
        graph: PlatformGraph | None = None,
        map_data: MapData | None = None,
        skills: SkillsProfile | None = None,
        mode: str | None = None,
        patrol_platforms: Sequence[int] | None = None,
        sweeps: int = 0,
        auto_combat: bool = True,
        tp_settle_s: float = 0.16,
        chase_hysteresis_px: float = 28.0,
        turn_cooldown_s: float = 0.12,
        chase_timeout_s: float = 3.0,
        cross_plat_chase_timeout_s: float = 6.0,
        hit_lock_s: float = 0.8,
        safe_zone: tuple[int, float] | tuple[str, int, float] | None = None,
        sit_heal_timeout_s: float = 120.0,
        sit_settle_s: float = 0.25,
        rng: random.Random | None = None,
    ) -> None:
        self.actions = actions
        self.navigator = navigator
        self.graph = graph or (navigator.graph if navigator is not None else None)
        self.map_data = map_data
        self.skills = skills or default_skills_profile()

        chosen_mode = str(mode or self.skills.default_mode or "coexist").strip()
        if chosen_mode not in ALLOWED_COMBAT_MODES:
            raise ValueError(f"不支持的战斗模式: {chosen_mode!r}")
        self.mode = chosen_mode

        self.sweeps = max(0, int(sweeps))
        self.auto_combat = bool(auto_combat)
        self.tp_settle_s = max(0.0, float(tp_settle_s))
        self.chase_hysteresis_px = max(0.0, float(chase_hysteresis_px))
        self.turn_cooldown_s = max(0.0, float(turn_cooldown_s))
        self.chase_timeout_s = max(0.3, float(chase_timeout_s))
        self.cross_plat_chase_timeout_s = max(0.5, float(cross_plat_chase_timeout_s))
        self.hit_lock_s = max(0.0, float(hit_lock_s))
        self._rng = rng or random.Random()

        self._custom_patrol_plats: list[int] | None = (
            [int(pid) for pid in patrol_platforms] if patrol_platforms is not None else None
        )
        self._patrol_plats: list[int] = []
        self._patrol_waypoints: list[tuple[int, float]] = []
        self._wp_idx: int = 0
        self._completed_sweeps: int = 0
        self._patrol_done: bool = False

        self._state: str = COMBAT_IDLE
        self._cast_lock_until: float = 0.0
        self._tp_settle_until: float = 0.0
        self._prev_nav_state: str = ""
        self._last_skill_t: dict[str, float] = {}
        self._next_hp_pot_ready_t: float = 0.0
        self._next_mp_pot_ready_t: float = 0.0
        self._next_buff_t: dict[str, float] = {}
        self._buff_lock_active: bool = False

        self._locked_target_xy: tuple[float, float] | None = None
        self._locked_target_hp_bar: bool = False
        self._last_attacked_xy: tuple[float, float] | None = None
        self._last_attacked_t: float = -1e9
        self._last_player_screen_xy: tuple[float, float] | None = None
        self._chase_started_at: float = 0.0
        self._cross_plat_chase_started_at: float | None = None
        self._last_turn_t: float = -1e9
        self._inferred_facing: int = 1
        self._held_move_dir: int = 0
        self._held_climb_key: str = ""
        self._held_attack_key: str = ""
        self._held_attack_skill: SkillSpec | None = None
        self._active_skill_name: str = ""
        self._last_aoe_hits: int = 0
        self._attacks_sent: int = 0
        self._pots_used: int = 0
        self._prev_dying_count: int = 0
        self._kills_est: int = 0
        self._reason: str = ""

        self._safe_zone_map_id: str | None = None
        self._safe_zone_plat_id: int | None = None
        self._safe_zone_x: float | None = None
        self.sit_heal_timeout_s: float = max(5.0, float(sit_heal_timeout_s))
        self.sit_settle_s: float = max(0.0, float(sit_settle_s))
        self._sit_healing_active: bool = False
        self._sit_key_pressed: bool = False
        self._sit_arrived_at: float | None = None
        self._sit_started_at: float | None = None
        self._sit_retreat_started_at: float | None = None
        self._sit_heal_count: int = 0
        if safe_zone is not None:
            if len(safe_zone) == 3:
                self.set_safe_zone(int(safe_zone[1]), float(safe_zone[2]), map_id=str(safe_zone[0]))
            elif len(safe_zone) == 2:
                self.set_safe_zone(int(safe_zone[0]), float(safe_zone[1]))

        self._rebuild_patrol_route()

    @classmethod
    def from_config(
        cls,
        cfg: dict[str, Any],
        actions: CharacterActions,
        navigator: PlatformNavigator | None = None,
        graph: PlatformGraph | None = None,
        map_data: MapData | None = None,
        skills: SkillsProfile | None = None,
    ) -> "CombatEngine":
        c_cfg = dict((cfg or {}).get("combat") or {})
        raw_plats = c_cfg.get("patrol_platforms")
        plats = [int(x) for x in raw_plats] if isinstance(raw_plats, list) and raw_plats else None
        return cls(
            actions=actions,
            navigator=navigator,
            graph=graph,
            map_data=map_data,
            skills=skills,
            mode=c_cfg.get("mode"),
            patrol_platforms=plats,
            sweeps=int(c_cfg.get("sweeps", 0)),
            auto_combat=bool(c_cfg.get("auto_combat", True)),
            cross_plat_chase_timeout_s=float(c_cfg.get("cross_plat_chase_timeout_s", 6.0)),
            hit_lock_s=float(c_cfg.get("hit_lock_s", 0.8)),
        )

    @property
    def state(self) -> str:
        return self._state

    @property
    def safe_zone(self) -> tuple[str | None, int, float] | None:
        if self._safe_zone_plat_id is None or self._safe_zone_x is None:
            return None
        return (self._safe_zone_map_id, self._safe_zone_plat_id, self._safe_zone_x)

    def set_safe_zone(self, plat_id: int, safe_x: float, map_id: str | None = None) -> None:
        """设置当前地图安全区平台与安全站立 X 坐标。"""
        self._safe_zone_plat_id = int(plat_id)
        self._safe_zone_x = float(safe_x)
        self._safe_zone_map_id = str(map_id).strip() if map_id is not None and str(map_id).strip() else None

    def clear_safe_zone(self) -> None:
        """清除当前安全区并退出坐椅子回血状态。"""
        self._safe_zone_map_id = None
        self._safe_zone_plat_id = None
        self._safe_zone_x = None
        self._reset_sit_heal_transient()

    def _reset_sit_heal_transient(self) -> None:
        self._sit_healing_active = False
        self._sit_key_pressed = False
        self._sit_arrived_at = None
        self._sit_started_at = None
        self._sit_retreat_started_at = None

    def _has_valid_safe_zone(self, loc: LocalizationSnapshot) -> bool:
        if self._safe_zone_plat_id is None or self._safe_zone_x is None:
            return False
        cur_mid = str(getattr(loc, "map_id", "") or "").strip()
        if self._safe_zone_map_id and cur_mid and self._safe_zone_map_id != cur_mid:
            return False
        if self.graph is not None and self.graph.get_platform(self._safe_zone_plat_id) is None:
            return False
        return True

    def _step_sit_heal(
        self,
        loc: LocalizationSnapshot,
        cur_plat: Platform | None,
        status: StatusSnapshot | None,
        now: float,
        feet_y: float | None = None,
        is_on_rope: bool = False,
    ) -> bool:
        """安全区坐椅子回血状态机：低血量撤离至安全区坐下回满，返回 True 表示本帧接管控制权。"""
        pot = self.skills.potions
        if not bool(pot.sit_heal_enabled) or not self._has_valid_safe_zone(loc):
            if self._sit_healing_active:
                if self._sit_key_pressed:
                    self.actions.tap("sit", hold_ms=32.0)
                self._reset_sit_heal_transient()
            return False

        hp_pct = float(getattr(status, "hp_pct", 0.0) or 0.0) if status is not None else 0.0
        if not self._sit_healing_active:
            if 0.0 < hp_pct < float(pot.sit_heal_threshold):
                self._sit_healing_active = True
                self._sit_key_pressed = False
                self._sit_arrived_at = None
                self._sit_started_at = None
                self._sit_retreat_started_at = now
                self._set_hold_attack(None)
                self._locked_target_xy = None
                self._locked_target_hp_bar = False
                self._last_attacked_xy = None
                self._last_attacked_t = -1e9
                self._active_skill_name = ""
            else:
                return False

        # 回血达标：站起并恢复正常打怪巡逻
        if hp_pct > 0.0 and hp_pct >= float(pot.sit_heal_target_pct):
            if self._sit_key_pressed:
                self.actions.tap("sit", hold_ms=32.0)
            self._hold_move(0)
            self._reset_sit_heal_transient()
            return False

        # 安全超时保护：防止卡在安全区或椅子上无限停滞
        if self._sit_started_at is not None and (now - self._sit_started_at) >= self.sit_heal_timeout_s:
            if self._sit_key_pressed:
                self.actions.tap("sit", hold_ms=32.0)
            self._hold_move(0)
            self._reset_sit_heal_transient()
            return False
        if (
            self._sit_started_at is None
            and self._sit_retreat_started_at is not None
            and (now - self._sit_retreat_started_at) >= 30.0
        ):
            self._hold_move(0)
            self._reset_sit_heal_transient()
            return False

        assert self._safe_zone_plat_id is not None and self._safe_zone_x is not None
        safe_pid = self._safe_zone_plat_id
        safe_x = float(self._safe_zone_x)
        at_safe_plat = (cur_plat is not None and cur_plat.id == safe_pid) or (self.graph is None)
        at_safe_x = abs(float(loc.world_x) - safe_x) <= 16.0
        at_safe = at_safe_plat and at_safe_x

        if not at_safe:
            if self._sit_key_pressed:
                # 坐姿中被击退离开安全区，重置坐姿标记重新归位
                self._sit_key_pressed = False
                self._sit_arrived_at = None
                self._sit_started_at = None
            self._set_hold_attack(None)
            self._active_skill_name = ""
            if self.navigator is not None:
                if self._held_move_dir != 0:
                    self._hold_move(0)
                if self._held_climb_key:
                    self._hold_climb(None)
                if (
                    self.navigator._goal_plat != safe_pid
                    or abs(self.navigator._goal_x - safe_x) > 2.0
                    or not self._nav_has_active_plan()
                ):
                    px, py = self._resolve_player_xy(loc, feet_y)
                    ok = self._plan_nav_goal(
                        goal_plat_id=safe_pid,
                        goal_x=safe_x,
                        cur_plat=cur_plat,
                        px=px,
                        py=py,
                        now=now,
                    )
                    if not ok and cur_plat is None:
                        safe_plat = (
                            self.graph.get_platform(safe_pid) if self.graph is not None else None
                        )
                        safe_y = safe_plat.y_near(safe_x) if safe_plat is not None else None
                        self._step_off_platform_fallback(
                            px, py, safe_x, safe_y, is_on_rope=is_on_rope
                        )
            else:
                self._hold_move(1 if safe_x > float(loc.world_x) else -1)
            self._state = COMBAT_GOTO_SAFE_ZONE
            self._reason = f"低血量({hp_pct:.0f}%)前往安全区 P#{safe_pid} x={safe_x:.0f}"
            return True

        # 已到达安全区：停稳后按 sit 坐椅子回血
        self._hold_move(0)
        self._set_hold_attack(None)
        if self._sit_arrived_at is None:
            self._sit_arrived_at = now

        if not self._sit_key_pressed:
            if (now - self._sit_arrived_at) >= self.sit_settle_s:
                if self.actions.tap("sit", hold_ms=38.0):
                    self._sit_key_pressed = True
                    self._sit_started_at = now
                    self._sit_heal_count += 1
                    self._state = COMBAT_SIT_HEALING
                    self._reason = f"安全区坐椅子回血中 ({hp_pct:.0f}%/{pot.sit_heal_target_pct:.0f}%)"
                else:
                    self._state = COMBAT_GOTO_SAFE_ZONE
                    self._reason = f"等待安全区坐下 ({hp_pct:.0f}%)"
            else:
                self._state = COMBAT_GOTO_SAFE_ZONE
                self._reason = f"到达安全区 P#{safe_pid} 停稳准备坐椅子"
        else:
            self._state = COMBAT_SIT_HEALING
            self._reason = f"安全区坐椅子回血中 ({hp_pct:.0f}%/{pot.sit_heal_target_pct:.0f}%)"
        return True

    def set_mode(self, mode: str) -> None:
        if mode not in ALLOWED_COMBAT_MODES:
            raise ValueError(f"不支持的战斗模式: {mode!r}")
        self.mode = mode
        self._locked_target_xy = None
        self._locked_target_hp_bar = False
        self._last_attacked_xy = None
        self._last_attacked_t = -1e9

    def set_skills_profile(self, profile: SkillsProfile) -> None:
        """热更新技能档案：先释放旧按住攻击键，再原子替换并重置 Buff 计时。"""
        self._set_hold_attack(None)
        self.skills = profile
        self._next_buff_t.clear()
        self._buff_lock_active = False

    def set_map(self, map_data: MapData | None, graph: PlatformGraph | None = None) -> None:
        """换图时更新地图几何与默认刷怪巡逻路线并重置瞬态。"""
        self.map_data = map_data
        if graph is not None:
            self.graph = graph
        elif self.navigator is not None:
            self.graph = self.navigator.graph
        self._wp_idx = 0
        self._completed_sweeps = 0
        self._patrol_done = False
        self._last_player_screen_xy = None
        self._rebuild_patrol_route()
        self.reset_transient_on_resume()

    def _rebuild_patrol_route(self) -> None:
        self._patrol_waypoints = []
        if self.graph is None or not self.graph.platforms:
            self._patrol_plats = []
            return

        if self._custom_patrol_plats:
            valid_ids = [
                pid for pid in self._custom_patrol_plats if self.graph.get_platform(pid) is not None
            ]
            self._patrol_plats = valid_ids or infer_mob_spawn_platforms(self.map_data, self.graph)
        else:
            self._patrol_plats = infer_mob_spawn_platforms(self.map_data, self.graph)

        if not self._patrol_plats:
            self._patrol_plats = [p.id for p in self.graph.platforms]

        for pid in self._patrol_plats:
            plat = self.graph.get_platform(pid)
            if plat is None:
                continue
            margin = min(14.0, max(2.0, plat.width * 0.12))
            if plat.width <= 90.0:
                self._patrol_waypoints.append((pid, plat.mid_x))
            else:
                self._patrol_waypoints.append((pid, plat.clamp_x(plat.x_min + margin, margin=2.0)))
                self._patrol_waypoints.append((pid, plat.clamp_x(plat.x_max - margin, margin=2.0)))

    def reset_transient_on_resume(self, now: float | None = None) -> None:
        """恢复运行时清理硬直锁、瞬移沉降屏障、锁定目标与残留按键。"""
        t_now = time.monotonic() if now is None else float(now)
        self._release_combat_keys()
        self.actions.release_all(bypass_override=True)
        self._cast_lock_until = 0.0
        self._buff_lock_active = False
        self._tp_settle_until = 0.0
        self._prev_nav_state = ""
        self._locked_target_xy = None
        self._locked_target_hp_bar = False
        self._last_attacked_xy = None
        self._last_attacked_t = -1e9
        self._last_player_screen_xy = None
        self._chase_started_at = t_now
        self._cross_plat_chase_started_at = None
        self._active_skill_name = ""
        self._last_aoe_hits = 0
        self._reset_sit_heal_transient()
        if self._state in (
            COMBAT_BLOCKED,
            COMBAT_CAST_LOCK,
            COMBAT_TP_SETTLE,
            COMBAT_ATTACKING,
            COMBAT_GOTO_SAFE_ZONE,
            COMBAT_SIT_HEALING,
        ):
            self._state = COMBAT_IDLE

    def _release_combat_keys(self) -> None:
        to_rel: list[str] = []
        if self._held_move_dir < 0:
            to_rel.append("left")
        elif self._held_move_dir > 0:
            to_rel.append("right")
        if self._held_climb_key:
            to_rel.append(self._held_climb_key)
        if self._held_attack_key:
            to_rel.append(self._held_attack_key)
        if to_rel:
            self.actions.release(*to_rel)
        self._held_move_dir = 0
        self._held_climb_key = ""
        self._held_attack_key = ""
        self._held_attack_skill = None

    def _cancel_navigator(self) -> None:
        """切换为战斗直接控键（攻击/原地追击/硬直）时中止残留导航目标，避免抢键冲突。"""
        if self.navigator is None:
            return
        if self.navigator.state not in (STATE_IDLE, STATE_ARRIVED, STATE_FAILED):
            if hasattr(self.navigator, "_release_nav_keys"):
                self.navigator._release_nav_keys()
            self.navigator._state = STATE_IDLE
            self.navigator._goal_plat = None
            self.navigator._plan = None
            self.navigator._step_idx = 0

    def _hold_move(self, d: int) -> None:
        d = 1 if d > 0 else (-1 if d < 0 else 0)
        if d == self._held_move_dir:
            if d == 0:
                if getattr(self.actions, "dir_held", 0) != 0:
                    self.actions.release("left", "right")
                return
            key = "right" if d > 0 else "left"
            held_keys = getattr(self.actions, "held_keys", None)
            keymap = getattr(self.actions, "keymap", None)
            mapped = keymap.get(key, key) if isinstance(keymap, dict) else key
            phys_held = getattr(self.actions, "dir_held", d) == d and (
                held_keys is None or mapped in held_keys or key in held_keys
            )
            if phys_held:
                return
            self._held_move_dir = 0
        if self._held_move_dir < 0:
            self.actions.release("left")
        elif self._held_move_dir > 0:
            self.actions.release("right")
        self._held_move_dir = 0
        if d < 0:
            self._hold_climb(None)
            if self.actions.hold("left"):
                self._held_move_dir = -1
                self._inferred_facing = -1
        elif d > 0:
            self._hold_climb(None)
            if self.actions.hold("right"):
                self._held_move_dir = 1
                self._inferred_facing = 1

    def _hold_climb(self, key: str | None) -> None:
        key = key or ""
        if key == self._held_climb_key:
            if not key:
                return
            held_keys = getattr(self.actions, "held_keys", None)
            keymap = getattr(self.actions, "keymap", None)
            mapped = keymap.get(key, key) if isinstance(keymap, dict) else key
            if held_keys is None or mapped in held_keys or key in held_keys:
                return
            self._held_climb_key = ""
        if self._held_climb_key:
            self.actions.release(self._held_climb_key)
        self._held_climb_key = ""
        if key and self.actions.hold(key):
            self._held_climb_key = key

    def _nav_has_active_plan(self) -> bool:
        if self.navigator is None:
            return False
        if self.navigator.state in (STATE_IDLE, STATE_ARRIVED, STATE_FAILED):
            return False
        plan = getattr(self.navigator, "_plan", None)
        return bool(plan is not None and getattr(plan, "valid", False))

    def _nearest_platform(
        self,
        px: float,
        py: float,
        exclude_id: int | None = None,
    ) -> Platform | None:
        """当 `find_platform` 返回 None（如挂绳/绳旁重叠/滞空）时，按最近几何距离查找兜底起点平台。"""
        if self.graph is None or not self.graph.platforms:
            return None
        best: Platform | None = None
        best_score = float("inf")
        for p in self.graph.platforms:
            if exclude_id is not None and p.id == exclude_id:
                continue
            if p.x_min <= px <= p.x_max:
                dx = 0.0
            else:
                dx = min(abs(px - p.x_min), abs(px - p.x_max))
            dy = abs(p.y_near(px) - py)
            score = math.hypot(dx * 1.5, dy)
            if score < best_score:
                best = p
                best_score = score
        return best

    def _is_on_rope(
        self,
        loc: LocalizationSnapshot,
        px: float,
        py: float,
        on_rope: bool | None = None,
    ) -> bool:
        if on_rope is not None:
            return bool(on_rope)
        if bool(getattr(loc, "on_rope", False)):
            return True
        if self.map_data is not None:
            ropes = getattr(self.map_data, "ladder_rope", None)
            if ropes:
                return find_rope(ropes, px, py) is not None
        return False

    def _plan_nav_goal(
        self,
        goal_plat_id: int,
        goal_x: float,
        cur_plat: Platform | None,
        px: float,
        py: float,
        now: float,
    ) -> bool:
        """为 `PlatformNavigator` 设定目标；若 `cur_plat is None` 则用最近平台兜底规划路径。"""
        if self.navigator is None:
            return False
        if cur_plat is not None:
            return bool(
                self.navigator.set_goal(
                    goal_plat=goal_plat_id,
                    goal_x=goal_x,
                    start_plat=cur_plat.id,
                    start_x=px,
                    now=now,
                )
            )
        candidates: list[Platform] = []
        p_other = self._nearest_platform(px, py, exclude_id=goal_plat_id)
        if p_other is not None:
            candidates.append(p_other)
        p_any = self._nearest_platform(px, py)
        if p_any is not None and all(c.id != p_any.id for c in candidates):
            candidates.append(p_any)
        for cand in candidates:
            ok = self.navigator.set_goal(
                goal_plat=goal_plat_id,
                goal_x=goal_x,
                start_plat=cand.id,
                start_x=px,
                now=now,
            )
            if ok and self._nav_has_active_plan():
                plan = getattr(self.navigator, "_plan", None)
                edges = getattr(plan, "edges", None) or []
                if cand.id == goal_plat_id and not edges:
                    continue
                return True
        self._cancel_navigator()
        return False

    def _step_off_platform_fallback(
        self,
        px: float,
        py: float,
        target_x: float,
        target_y: float | None,
        is_on_rope: bool,
    ) -> None:
        """当 `cur_plat is None` 且无法建立有效导航路径时的兜底爬绳/移动，避免 `held_keys=[]` 原地卡死。"""
        self._cancel_navigator()
        self._set_hold_attack(None)
        if is_on_rope:
            if target_y is not None and target_y < py - 12.0:
                self._hold_move(0)
                self._hold_climb("up")
                return
            if target_y is not None and target_y > py + 12.0:
                self._hold_move(0)
                self._hold_climb("down")
                return
        self._hold_climb(None)
        move_dir = 1 if target_x > px else (-1 if target_x < px else (self._inferred_facing or 1))
        self._hold_move(move_dir)

    def is_cast_locked(self, now: float | None = None) -> bool:
        """判断当前是否处于技能后摇（CAST_LOCK）期间。"""
        if now is None:
            return self._state == COMBAT_CAST_LOCK
        return float(now) < self._cast_lock_until

    def _set_hold_attack(self, skill_key: str | None, skill: SkillSpec | None = None) -> None:
        if not skill_key:
            if self._held_attack_key:
                self.actions.release(self._held_attack_key)
                self._held_attack_key = ""
            self._held_attack_skill = None
            return
        if self._held_attack_key == skill_key:
            held_keys = getattr(self.actions, "held_keys", None)
            keymap = getattr(self.actions, "keymap", None)
            mapped = keymap.get(skill_key, skill_key) if isinstance(keymap, dict) else skill_key
            if held_keys is None or mapped in held_keys or skill_key in held_keys:
                if skill is not None:
                    self._held_attack_skill = skill
                return
            self._held_attack_key = ""
            self._held_attack_skill = None
        if self._held_attack_key:
            self.actions.release(self._held_attack_key)
            self._held_attack_key = ""
            self._held_attack_skill = None
        if self.actions.hold(skill_key):
            self._held_attack_key = skill_key
            self._held_attack_skill = skill

    def _resolve_facing(self, vision: VisionSnapshot | None = None) -> int:
        """只依据我方按键记录方向（`actions.last_facing_dir` / 当前按住方向 / 历史推断朝向）判定角色朝向，彻底忽略 YOLO 视觉朝向。"""
        _ = vision
        last_dir = getattr(self.actions, "last_facing_dir", None)
        if last_dir in (-1, 1):
            self._inferred_facing = int(last_dir)
            return int(last_dir)
        if self._held_move_dir != 0:
            self._inferred_facing = self._held_move_dir
        elif self.actions.dir_held != 0:
            self._inferred_facing = 1 if self.actions.dir_held > 0 else -1
        return self._inferred_facing

    def sync_facing_dir(self, direction: int | None) -> None:
        """同步左/右方向键到战斗引擎朝向与动作记录，确保攻击左右与人物左右判定一致。"""
        if direction not in (-1, 1):
            return
        d = int(direction)
        self._inferred_facing = d
        if hasattr(self.actions, "record_facing_dir"):
            self.actions.record_facing_dir(d)

    def _ensure_facing(self, desired_dir: int, vision: VisionSnapshot | None, now: float) -> bool:
        """确保角色已朝向 `desired_dir`（+1/-1）；仅非 CAST_LOCK 后摇期才允许下发转向按键并更新朝向。"""
        want = 1 if desired_dir >= 0 else -1
        cur = self._resolve_facing(vision)
        if cur == want:
            return True
        if now < self._cast_lock_until or self._state == COMBAT_CAST_LOCK:
            return False
        if self._held_attack_key:
            held_skill = self._held_attack_skill
            lock_s = held_skill.sample_cast_lock_s(self._rng) if held_skill is not None else 0.0
            self._hold_move(0)
            self._set_hold_attack(None)
            if lock_s > 0.0:
                self._cast_lock_until = max(self._cast_lock_until, now + lock_s)
                self._state = COMBAT_CAST_LOCK
                return False
        if (now - self._last_turn_t) < self.turn_cooldown_s:
            return False
        self._hold_move(0)
        self._set_hold_attack(None)
        turn_key = "right" if want > 0 else "left"
        if self.actions.tap(turn_key, hold_ms=26.0):
            self._last_turn_t = now
            self._inferred_facing = want
        return False

    def _skill_ready(self, skill: SkillSpec, now: float) -> bool:
        if not skill.enabled:
            return False
        if skill.cooldown_s <= 0.0:
            return True
        last = self._last_skill_t.get(skill.name, -1e9)
        return (now - last) >= skill.cooldown_s - 1e-6

    def _maybe_drink_potions(self, status: StatusSnapshot | None, now: float) -> None:
        if status is None:
            return
        pot = self.skills.potions
        hp_pct = float(getattr(status, "hp_pct", 0.0) or 0.0)
        mp_pct = float(getattr(status, "mp_pct", 0.0) or 0.0)

        # hp_pct > 0 防止未初始化/黑屏 0% 误触发空喝药
        if 0.0 < hp_pct <= pot.hp_pot_threshold and now >= self._next_hp_pot_ready_t:
            if self.actions.tap(pot.hp_pot_key, hold_ms=28.0):
                jitter = self._rng.uniform(pot.jitter_min_s, pot.jitter_max_s)
                self._next_hp_pot_ready_t = now + pot.hp_cooldown_s + jitter
                self._pots_used += 1

        if 0.0 < mp_pct <= pot.mp_pot_threshold and now >= self._next_mp_pot_ready_t:
            if self.actions.tap(pot.mp_pot_key, hold_ms=28.0):
                jitter = self._rng.uniform(pot.jitter_min_s, pot.jitter_max_s)
                self._next_mp_pot_ready_t = now + pot.mp_cooldown_s + jitter
                self._pots_used += 1

    def _maybe_cast_buffs(self, nav_status: NavStatus | None, now: float) -> bool:
        """检查定时随机抖动 Buff；非挂绳、非 CAST_LOCK、非人手暂停时到点触发。"""
        if not self.skills.buffs:
            return False
        if self.actions.human_paused or self.actions.override_active:
            return False
        if nav_status is not None and (
            getattr(nav_status, "exec_climb", False)
            or str(getattr(nav_status, "state", "")) in NAV_EXEC_STATES
        ):
            return False
        if self.navigator is not None and str(getattr(self.navigator, "state", "")) in NAV_EXEC_STATES:
            return False

        for idx, b in enumerate(self.skills.buffs):
            if not b.enabled or not b.key:
                continue
            slot_id = f"{idx}:{b.name}"
            due_t = self._next_buff_t.get(slot_id, 0.0)
            if now < due_t:
                continue
            self._hold_move(0)
            self._set_hold_attack(None)
            if self.actions.tap(b.key, hold_ms=36.0):
                j = max(1.0, min(float(b.jitter_s), float(b.interval_s) * 0.25))
                next_delay = max(3.0, float(b.interval_s) + self._rng.uniform(-j, j))
                self._next_buff_t[slot_id] = now + next_delay
                self._active_skill_name = b.name
                self._buff_lock_active = True
                if b.cast_lock_s > 0.0:
                    self._cast_lock_until = now + b.cast_lock_s
                    self._state = COMBAT_CAST_LOCK
                    self._reason = f"定时 Buff {b.name}"
                else:
                    self._buff_lock_active = False
                    self._state = COMBAT_ATTACKING
                    self._reason = f"定时 Buff {b.name}"
                return True
        return False

    def _resolve_player_xy(
        self,
        loc: LocalizationSnapshot,
        feet_y: float | None = None,
    ) -> tuple[float, float]:
        """解析角色当前世界坐标 `(world_x, feet_y)`，优先采用脚底 Y（兼容无 `feet_y` 场景回退 `world_y`）。"""
        px = float(loc.world_x)
        if feet_y is not None:
            py = float(feet_y)
        else:
            loc_feet_y = getattr(loc, "feet_y", None)
            py = float(loc_feet_y) if loc_feet_y is not None else float(loc.world_y)
        return px, py

    def _extract_mob_candidates(
        self,
        loc: LocalizationSnapshot,
        vision: VisionSnapshot | None,
        feet_y: float | None = None,
    ) -> list[tuple[float, float, bool]]:
        """将视觉检测到的活怪转换/对齐至当前世界坐标 `(wx, wy, hp_bar_locked)`。

        当 `vision.player` 偶发丢框时：
        - 若此前已观测到主角色屏幕锚点，则结合小地图 `(loc.world_x, feet_y)` 与缓存锚点换算怪物世界坐标；
        - 若 `vision.player is None` 且尚未建立屏幕锚点，严禁把屏幕像素坐标当世界坐标使用，直接返回 `[]`；
        - 对转换后的世界坐标施加距离门控（`abs(wx - px) <= 680`）与 `world_in_vr` 门控，过滤异常漂移框。
        """
        if vision is None or not vision.live_mobs:
            if vision is not None and vision.player is not None:
                self._last_player_screen_xy = (
                    float(vision.player.cx),
                    float(vision.player.bottom),
                )
            return []
        px_world, py_world = self._resolve_player_xy(loc, feet_y)
        player_det = vision.player
        anchor_xy: tuple[float, float] | None = None
        if player_det is not None:
            anchor_xy = (float(player_det.cx), float(player_det.bottom))
            self._last_player_screen_xy = anchor_xy
        elif self._last_player_screen_xy is not None:
            anchor_xy = self._last_player_screen_xy
        if anchor_xy is None:
            return []
        cands: list[tuple[float, float, bool]] = []
        for m in vision.live_mobs:
            wx = px_world + (float(m.cx) - anchor_xy[0])
            wy = py_world + (float(m.bottom) - anchor_xy[1])
            if abs(wx - px_world) > 680.0:
                continue
            if self.map_data is not None and not world_in_vr(self.map_data, (wx, wy)):
                continue
            hp_locked = bool(getattr(m, "hp_bar_locked", False))
            cands.append((wx, wy, hp_locked))
        return cands

    def _extract_dying_points(
        self,
        loc: LocalizationSnapshot,
        vision: VisionSnapshot | None,
        feet_y: float | None = None,
    ) -> list[tuple[float, float]]:
        if vision is None or not vision.dying_mobs:
            return []
        px_world, py_world = self._resolve_player_xy(loc, feet_y)
        anchor_xy: tuple[float, float] | None = None
        if vision.player is not None:
            anchor_xy = (float(vision.player.cx), float(vision.player.bottom))
        elif self._last_player_screen_xy is not None:
            anchor_xy = self._last_player_screen_xy
        if anchor_xy is None:
            return []
        pts: list[tuple[float, float]] = []
        for m in vision.dying_mobs:
            wx = px_world + (float(m.cx) - anchor_xy[0])
            wy = py_world + (float(m.bottom) - anchor_xy[1])
            if abs(wx - px_world) > 680.0:
                continue
            if self.map_data is not None and not world_in_vr(self.map_data, (wx, wy)):
                continue
            pts.append((wx, wy))
        return pts

    def _extract_mob_points(
        self,
        loc: LocalizationSnapshot,
        vision: VisionSnapshot | None,
        feet_y: float | None = None,
    ) -> list[tuple[float, float]]:
        """将视觉检测到的活怪转换/对齐至当前世界坐标 `(wx, wy)`。"""
        return [
            (wx, wy)
            for wx, wy, _hp in self._extract_mob_candidates(loc, vision, feet_y=feet_y)
        ]

    def _current_platform(
        self,
        loc: LocalizationSnapshot,
        feet_y: float | None = None,
        plat_id: int | None = None,
        plat_res: Any = None,
    ) -> Platform | None:
        if self.graph is None:
            return None
        if plat_id is not None:
            p = self.graph.get_platform(int(plat_id))
            if p is not None:
                return p
        if plat_res is not None:
            p = self.graph.platform_for_hit(plat_res)
            if p is not None:
                return p
            if getattr(plat_res, "platform", None) is None and not getattr(plat_res, "ok", False):
                return None
        px, py = self._resolve_player_xy(loc, feet_y)
        return self.graph.find_platform(px, py, max_dy=55.0)

    def _cast_skill(self, skill: SkillSpec, now: float, aoe_hits: int = 0) -> None:
        self._cancel_navigator()
        self._hold_move(0)
        self._hold_climb(None)
        self._active_skill_name = skill.name
        self._last_aoe_hits = int(aoe_hits)
        if skill.hold_attack:
            self._set_hold_attack(skill.key, skill=skill)
            self._attacks_sent += 1
            self._state = COMBAT_ATTACKING
        else:
            self._set_hold_attack(None)
            if self.actions.tap(skill.key, hold_ms=skill.hold_ms):
                self._attacks_sent += 1
                self._last_skill_t[skill.name] = now
                lock_s = skill.sample_cast_lock_s(self._rng)
                if lock_s > 0.0:
                    self._cast_lock_until = now + lock_s
                    self._state = COMBAT_CAST_LOCK
                else:
                    self._state = COMBAT_ATTACKING

    def _step_patrol(
        self,
        loc: LocalizationSnapshot,
        cur_plat: Platform | None,
        now: float,
        feet_y: float | None = None,
        is_on_rope: bool = False,
    ) -> None:
        self._set_hold_attack(None)
        self._active_skill_name = ""
        if not self._patrol_waypoints and self.graph is not None and self.graph.platforms:
            self._rebuild_patrol_route()
        if self._patrol_done or not self._patrol_waypoints:
            self._cancel_navigator()
            self._hold_move(0)
            self._hold_climb(None)
            self._state = COMBAT_IDLE
            self._reason = "巡逻完成" if self._patrol_done else "无可用巡逻路线"
            return

        px, py = self._resolve_player_xy(loc, feet_y)
        goal_plat_id, goal_x = self._patrol_waypoints[self._wp_idx]
        if self.navigator is not None:
            # 清理战斗侧水平/爬绳按住记录，交由 PlatformNavigator 统一驱动跨平台/同层巡逻
            if self._held_move_dir != 0:
                self._hold_move(0)
            if self._held_climb_key:
                self._hold_climb(None)
            tol_x = max(12.0, float(getattr(self.navigator, "arrival_tol_px", 12.0)))
            same_goal = (
                self.navigator._goal_plat == goal_plat_id
                and abs(self.navigator._goal_x - goal_x) <= 2.0
            )
            arrived_wp = (same_goal and self.navigator.state == STATE_ARRIVED) or (
                cur_plat is not None
                and cur_plat.id == goal_plat_id
                and abs(px - goal_x) <= tol_x
            )
            if arrived_wp or (same_goal and self.navigator.state == STATE_FAILED):
                self._advance_patrol_waypoint()
                if self._patrol_done:
                    self._cancel_navigator()
                    self._state = COMBAT_IDLE
                    self._reason = "巡逻轮次已完成"
                    return
                goal_plat_id, goal_x = self._patrol_waypoints[self._wp_idx]
                same_goal = (
                    self.navigator._goal_plat == goal_plat_id
                    and abs(self.navigator._goal_x - goal_x) <= 2.0
                )

            if not same_goal or not self._nav_has_active_plan():
                attempts = len(self._patrol_waypoints)
                planned = False
                for _ in range(attempts):
                    goal_plat_id, goal_x = self._patrol_waypoints[self._wp_idx]
                    ok = self._plan_nav_goal(
                        goal_plat_id=goal_plat_id,
                        goal_x=goal_x,
                        cur_plat=cur_plat,
                        px=px,
                        py=py,
                        now=now,
                    )
                    if ok:
                        planned = True
                        break
                    self._advance_patrol_waypoint()
                    if self._patrol_done:
                        self._cancel_navigator()
                        self._state = COMBAT_IDLE
                        self._reason = "巡逻轮次已完成"
                        return
                if not planned:
                    # 所有航点均不可达时的同层或离台/挂绳兜底移动，避免原地停滞
                    if cur_plat is not None and cur_plat.width > 24.0:
                        left_x = cur_plat.x_min + 12.0
                        right_x = cur_plat.x_max - 12.0
                        fallback_x = right_x if abs(px - left_x) <= abs(px - right_x) else left_x
                        self._hold_move(1 if fallback_x > px else -1)
                    elif cur_plat is None:
                        wp_plat = (
                            self.graph.get_platform(goal_plat_id) if self.graph is not None else None
                        )
                        wp_y = wp_plat.y_near(goal_x) if wp_plat is not None else None
                        self._step_off_platform_fallback(
                            px, py, goal_x, wp_y, is_on_rope=is_on_rope
                        )
        else:
            # 无导航器时的同层巡逻回退
            if abs(px - goal_x) <= 12.0:
                self._hold_move(0)
                self._advance_patrol_waypoint()
            else:
                self._hold_move(1 if goal_x > px else -1)

        self._state = COMBAT_PATROL if not self._patrol_done else COMBAT_IDLE
        self._reason = (
            f"巡逻平台 {goal_plat_id} ({self._completed_sweeps}/{self.sweeps or '∞'})"
            if not self._patrol_done
            else "巡逻轮次已完成"
        )

    def _advance_patrol_waypoint(self) -> None:
        if not self._patrol_waypoints:
            return
        self._wp_idx += 1
        if self._wp_idx >= len(self._patrol_waypoints):
            self._wp_idx = 0
            self._completed_sweeps += 1
            if self.sweeps > 0 and self._completed_sweeps >= self.sweeps:
                self._patrol_done = True
                self._hold_move(0)

    def _status(self, cur_plat: Platform | None) -> CombatStatus:
        tx = self._locked_target_xy[0] if self._locked_target_xy is not None else None
        ty = self._locked_target_xy[1] if self._locked_target_xy is not None else None
        pid = cur_plat.id if cur_plat is not None else None
        return CombatStatus(
            state=self._state,
            mode=self.mode,
            auto_combat=self.auto_combat,
            active_skill=self._active_skill_name,
            target_x=tx,
            target_y=ty,
            aoe_hits=self._last_aoe_hits,
            patrol_plat_id=pid,
            completed_sweeps=self._completed_sweeps,
            target_sweeps=self.sweeps,
            patrol_done=self._patrol_done,
            kills_est=self._kills_est,
            attacks_sent=self._attacks_sent,
            pots_used=self._pots_used,
            reason=self._reason,
        )

    def tick(
        self,
        loc: LocalizationSnapshot,
        nav_status: NavStatus | None = None,
        vision: VisionSnapshot | None = None,
        status: StatusSnapshot | None = None,
        now: float | None = None,
        feet_y: float | None = None,
        on_rope: bool | None = None,
        plat_id: int | None = None,
        plat_res: Any = None,
    ) -> CombatStatus:
        """执行单帧非阻塞战斗与巡逻决策。"""
        t_now = time.monotonic() if now is None else float(now)

        # 统计击杀估算（dying_mobs 增量）
        if vision is not None:
            dying_n = len(vision.dying_mobs)
            if dying_n > self._prev_dying_count:
                self._kills_est += dying_n - self._prev_dying_count
            self._prev_dying_count = dying_n

        # 1. 硬门控：定位不可信、冻帧或越出 VR 边界时严禁发键
        in_vr = world_in_vr(self.map_data, (loc.world_x, loc.world_y))
        if not loc.can_act or loc.frozen_frame or not in_vr:
            self._cancel_navigator()
            self._release_combat_keys()
            self._state = COMBAT_BLOCKED
            self._reason = (
                "世界坐标越出VR边界"
                if not in_vr
                else (loc.reason or "定位不可信或冻帧，停发战斗键")
            )
            return self._status(None)

        # 2. 自动补血/补蓝（受独立随机抖动冷却门控）
        self._maybe_drink_potions(status, t_now)

        # 3. 检测瞬移/传送门结束后的沉降屏障
        nav_st = (
            str(nav_status.state)
            if nav_status is not None
            else (str(getattr(self.navigator, "state", "")) if self.navigator is not None else "")
        )
        if self._prev_nav_state in (STATE_EXEC_TELEPORT, STATE_EXEC_PORTAL) and nav_st not in (
            STATE_EXEC_TELEPORT,
            STATE_EXEC_PORTAL,
        ):
            self._tp_settle_until = max(self._tp_settle_until, t_now + self.tp_settle_s)
        self._prev_nav_state = nav_st

        cur_plat = self._current_platform(loc, feet_y=feet_y, plat_id=plat_id, plat_res=plat_res)
        px_cur, py_cur = self._resolve_player_xy(loc, feet_y)
        is_on_rope = self._is_on_rope(loc, px_cur, py_cur, on_rope=on_rope)

        if nav_st in (STATE_EXEC_TELEPORT, STATE_EXEC_PORTAL):
            self._release_combat_keys()
            self._state = COMBAT_TP_SETTLE
            self._reason = "导航执行瞬移/传送门中"
            return self._status(cur_plat)

        if t_now < self._tp_settle_until:
            self._release_combat_keys()
            self._state = COMBAT_TP_SETTLE
            self._reason = "瞬移/传送门后沉降屏障"
            return self._status(cur_plat)

        # 3.5 导航执行态（起跳/滞空抓绳/爬绳/瞬移/传送门）期间禁止改写目标、取消导航或抢方向键
        if nav_st in NAV_EXEC_STATES or (
            nav_status is not None and getattr(nav_status, "exec_climb", False)
        ):
            self._set_hold_attack(None)
            self._held_move_dir = 0
            self._held_climb_key = ""
            self._state = COMBAT_CHASING if self._locked_target_xy is not None else COMBAT_PATROL
            self._reason = "导航爬绳切层中" if nav_st == STATE_EXEC_CLIMB else f"导航执行中({nav_st})"
            return self._status(cur_plat)

        # 4. CAST_LOCK 技能硬直期禁止移动与打断
        if t_now < self._cast_lock_until:
            self._cancel_navigator()
            self._hold_move(0)
            self._hold_climb(None)
            self._state = COMBAT_CAST_LOCK
            self._reason = f"技能硬直中({self._active_skill_name})"
            return self._status(cur_plat)
        if self._state == COMBAT_CAST_LOCK:
            self._state = COMBAT_IDLE
        self._buff_lock_active = False

        # 4.2 安全区坐椅子回血状态机（低血量撤离坐下回满后恢复打怪）
        if self._step_sit_heal(loc, cur_plat, status, t_now, feet_y=feet_y, is_on_rope=is_on_rope):
            return self._status(cur_plat)

        # 4.5 定时随机抖动 Buff（非挂绳、非硬直、非人工接管）
        if self._maybe_cast_buffs(nav_status, t_now):
            return self._status(cur_plat)

        # 5. 纯巡逻模式（auto_combat=False）
        if not self.auto_combat:
            self._locked_target_xy = None
            self._step_patrol(loc, cur_plat, t_now, feet_y=feet_y, is_on_rope=is_on_rope)
            return self._status(cur_plat)

        # 6. 提取活怪坐标；无活怪（且无头顶血条虚拟框）时释放按住攻击并进入巡逻
        mob_cands = self._extract_mob_candidates(loc, vision, feet_y=feet_y)
        mobs = [(wx, wy) for wx, wy, _hp in mob_cands]
        mob_hp_flags = [hp for _wx, _wy, hp in mob_cands]
        dying_pts = self._extract_dying_points(loc, vision, feet_y=feet_y)
        if not mobs:
            self._set_hold_attack(None)
            self._locked_target_xy = None
            self._locked_target_hp_bar = False
            self._last_attacked_xy = None
            self._last_attacked_t = -1e9
            self._last_aoe_hits = 0
            self._cross_plat_chase_started_at = None
            self._step_patrol(loc, cur_plat, t_now, feet_y=feet_y, is_on_rope=is_on_rope)
            return self._status(cur_plat)

        px, py = self._resolve_player_xy(loc, feet_y)
        player_half_w = self._resolve_player_half_w(vision)
        cur_facing = self._resolve_facing(vision)
        single = self.skills.single_skill
        use_hold_margin = bool(
            single.enabled
            and (
                self._held_attack_key == single.key
                or (
                    self._state == COMBAT_ATTACKING
                    and self._last_attacked_xy is not None
                    and (t_now - self._last_attacked_t) <= self.hit_lock_s
                )
            )
        )
        has_live_in_cur_facing = bool(
            single.enabled
            and any(
                not (dying_pts and any(math.hypot(dx - mx, dy - my) <= 65.0 for dx, dy in dying_pts))
                and self._mob_covered_in_facing(
                    single,
                    px,
                    py,
                    cur_facing,
                    (mx, my),
                    extra_behind_x=player_half_w,
                    use_hold_margin=use_hold_margin,
                )
                for mx, my in mobs
            )
        )
        x_min = cur_plat.x_min if cur_plat is not None else (px - 600.0)
        x_max = cur_plat.x_max if cur_plat is not None else (px + 600.0)

        # 7. AoE 决策分支（coexist 或 aoe_only）
        if self.mode in ("coexist", "aoe_only"):
            aoe_candidates = [
                sk for sk in self.skills.active_aoe_skills() if self._skill_ready(sk, t_now)
            ]
            # 若主 AoE 正在冷却，coexist 允许先判断是否原地直接释放；aoe_only 仍可用扫描线站位等待冷却
            eval_skills = aoe_candidates or (
                self.skills.active_aoe_skills() if self.mode == "aoe_only" else []
            )
            best_plan: tuple[SkillSpec, float, int, int] | None = None
            for sk in eval_skills:
                stand_x, face_dir, hits = find_best_aoe_stand_x(
                    mobs=mobs,
                    player_x=px,
                    player_y=py,
                    skill=sk,
                    x_min=x_min,
                    x_max=x_max,
                    extra_behind_x=player_half_w,
                )
                if hits >= sk.min_targets:
                    if best_plan is None or hits > best_plan[3]:
                        best_plan = (sk, stand_x, face_dir, hits)

            if best_plan is not None:
                sk, stand_x, face_dir, hits = best_plan
                dx_stand = stand_x - px
                if abs(dx_stand) > 10.0:
                    # coexist 下若当前攻击范围内已有活怪且正在按住攻击，不松开攻击键去碎步走位
                    if not (
                        self.mode == "coexist"
                        and self._held_attack_key == single.key
                        and has_live_in_cur_facing
                    ):
                        self._locked_target_xy = (stand_x, py)
                        self._cancel_navigator()
                        self._set_hold_attack(None)
                        self._hold_move(1 if dx_stand > 0 else -1)
                        self._state = COMBAT_POSITIONING_AOE
                        self._last_aoe_hits = hits
                        self._reason = f"1D扫线聚怪站位 -> x={stand_x:.0f} (预计命中 {hits})"
                        return self._status(cur_plat)
                else:
                    # 已到位：先确认朝向（双向技能免转身），再释放 AoE（若处于冷却则等待）
                    self._locked_target_xy = (stand_x, py)
                    self._cancel_navigator()
                    self._hold_move(0)
                    if sk.direction_mode != "bidirectional" and not self._ensure_facing(face_dir, vision, t_now):
                        if t_now < self._cast_lock_until:
                            self._state = COMBAT_CAST_LOCK
                            self._reason = "释放攻击后摇中，等待 AoE 转向"
                        else:
                            self._state = COMBAT_POSITIONING_AOE
                            self._reason = "AoE 攻击前转向对齐"
                        return self._status(cur_plat)
                    if self._skill_ready(sk, t_now):
                        self._cast_skill(sk, t_now, aoe_hits=hits)
                        self._reason = f"释放 AoE {sk.name} (命中 {hits})"
                        return self._status(cur_plat)
                    if self.mode == "aoe_only":
                        self._state = COMBAT_POSITIONING_AOE
                        self._reason = f"等待 AoE {sk.name} 冷却"
                        return self._status(cur_plat)

            if self.mode == "aoe_only":
                # aoe_only 模式下怪物不足 min_targets，回退巡逻
                self._set_hold_attack(None)
                self._locked_target_xy = None
                self._step_patrol(loc, cur_plat, t_now, feet_y=feet_y, is_on_rope=is_on_rope)
                return self._status(cur_plat)

        # 8. 单体索敌、防振荡追击与原地/移动攻击（coexist 补刀或 single_only）
        if not single.enabled:
            self._set_hold_attack(None)
            self._step_patrol(loc, cur_plat, t_now, feet_y=feet_y, is_on_rope=is_on_rope)
            return self._status(cur_plat)

        target_xy = self._pick_single_target_with_hysteresis(
            mobs,
            px,
            py,
            t_now,
            mob_hp_locked=mob_hp_flags,
            dying_pts=dying_pts,
            extra_behind_x=player_half_w,
            cur_facing=cur_facing,
            use_hold_margin=use_hold_margin,
        )
        self._locked_target_xy = target_xy
        tx, ty = target_xy
        target_is_dying = any(math.hypot(dx - tx, dy - ty) <= 65.0 for dx, dy in dying_pts)
        # 若当前朝向已覆盖目标（含身后判定 + 角色 YOLO 半宽 + 持续攻击迟滞），保持朝向与按压不松键
        if self._mob_covered_in_facing(
            single,
            px,
            py,
            cur_facing,
            target_xy,
            extra_behind_x=player_half_w,
            use_hold_margin=(use_hold_margin and not target_is_dying),
        ):
            desired_dir = cur_facing
            in_range = True
        else:
            desired_dir = 1 if tx >= px else -1
            in_range = single.covers(px, py, desired_dir, tx, ty, extra_behind_x=player_half_w)

        if in_range:
            self._cross_plat_chase_started_at = None
            if not single.allow_while_moving:
                self._cancel_navigator()
                self._hold_move(0)
            sub = self.skills.sub_attack
            can_sub = (
                self.skills.dual_attack_enabled
                and sub is not None
                and sub.enabled
                and sub.covers(px, py, desired_dir, tx, ty, extra_behind_x=player_half_w)
                and self._skill_ready(sub, t_now)
            )
            # 若候选技能均为单向，先完成转身再做副攻概率抽签，避免转身帧空耗随机状态
            all_unidirectional = single.direction_mode != "bidirectional" and (
                not can_sub or (sub is not None and sub.direction_mode != "bidirectional")
            )
            if all_unidirectional and not self._ensure_facing(desired_dir, vision, t_now):
                if t_now < self._cast_lock_until:
                    self._state = COMBAT_CAST_LOCK
                    self._reason = "释放攻击后摇中，等待转向"
                else:
                    self._state = COMBAT_CHASING
                    self._reason = "单体攻击前转向对齐"
                return self._status(cur_plat)
            chosen = single
            if can_sub and sub is not None:
                prob = float(self.skills.sub_attack_prob)
                if prob >= 1.0:
                    chosen = sub
                elif prob > 0.0 and self._rng.random() < prob:
                    chosen = sub
            if chosen.direction_mode != "bidirectional" and not self._ensure_facing(desired_dir, vision, t_now):
                if t_now < self._cast_lock_until:
                    self._state = COMBAT_CAST_LOCK
                    self._reason = "释放攻击后摇中，等待转向"
                else:
                    self._state = COMBAT_CHASING
                    self._reason = "单体攻击前转向对齐"
                return self._status(cur_plat)
            if self._skill_ready(chosen, t_now):
                self._cast_skill(chosen, t_now, aoe_hits=1)
                self._last_attacked_xy = (tx, ty)
                self._last_attacked_t = t_now
                self._chase_started_at = t_now
                self._reason = f"单体攻击 {chosen.name} -> ({tx:.0f},{ty:.0f})"
                return self._status(cur_plat)
            self._state = COMBAT_ATTACKING
            self._reason = f"等待技能 {chosen.name} 冷却"
            return self._status(cur_plat)

        self._set_hold_attack(None)

        # 目标位于其他平台时，直接驱动 PlatformNavigator 跳台阶/爬绳子跨平台追击
        if self.graph is not None and self.navigator is not None:
            target_plat = self.graph.find_platform(tx, ty, max_dy=65.0)
            if target_plat is not None and (cur_plat is None or target_plat.id != cur_plat.id):
                if self._cross_plat_chase_started_at is None:
                    self._cross_plat_chase_started_at = t_now
                elif (t_now - self._cross_plat_chase_started_at) > self.cross_plat_chase_timeout_s:
                    self._cross_plat_chase_started_at = None
                    self._set_hold_attack(None)
                    self._locked_target_xy = None
                    self._step_patrol(loc, cur_plat, t_now, feet_y=feet_y, is_on_rope=is_on_rope)
                    return self._status(cur_plat)
                if self._held_move_dir != 0:
                    self._hold_move(0)
                if self._held_climb_key:
                    self._hold_climb(None)
                nav_goal_x = target_plat.clamp_x(
                    tx, margin=min(10.0, max(2.0, target_plat.width * 0.1))
                )
                if self.navigator._goal_plat == target_plat.id and self._nav_has_active_plan():
                    self.navigator._goal_x = nav_goal_x
                else:
                    ok = self._plan_nav_goal(
                        goal_plat_id=target_plat.id,
                        goal_x=nav_goal_x,
                        cur_plat=cur_plat,
                        px=px,
                        py=py,
                        now=t_now,
                    )
                    if not ok:
                        if cur_plat is None:
                            self._step_off_platform_fallback(
                                px, py, nav_goal_x, ty, is_on_rope=is_on_rope
                            )
                            self._state = COMBAT_CHASING
                            self._reason = f"离台/挂绳追击恢复 P#{target_plat.id} ({tx:.0f},{ty:.0f})"
                            return self._status(cur_plat)
                        self._cross_plat_chase_started_at = None
                        self._locked_target_xy = None
                        self._step_patrol(loc, cur_plat, t_now, feet_y=feet_y, is_on_rope=is_on_rope)
                        return self._status(cur_plat)
                self._state = COMBAT_CHASING
                self._reason = f"跨平台追击 P#{target_plat.id} ({tx:.0f},{ty:.0f})"
                return self._status(cur_plat)
        self._cross_plat_chase_started_at = None

        # 未进入射程：若超出 chase_timeout_s 则放弃当前卡住目标并巡逻
        if (t_now - self._chase_started_at) > self.chase_timeout_s:
            self._set_hold_attack(None)
            self._locked_target_xy = None
            self._step_patrol(loc, cur_plat, t_now, feet_y=feet_y, is_on_rope=is_on_rope)
            return self._status(cur_plat)

        self._cancel_navigator()
        if cur_plat is not None:
            safe_tx = cur_plat.clamp_x(tx, margin=min(10.0, max(2.0, cur_plat.width * 0.1)))
        else:
            safe_tx = tx

        if abs(safe_tx - px) <= 6.0 and abs(ty - py) > max(single.reach_y_up, single.reach_y_down):
            # 目标在上下层平台且水平已对齐，转入巡逻切层
            self._step_patrol(loc, cur_plat, t_now, feet_y=feet_y, is_on_rope=is_on_rope)
            return self._status(cur_plat)

        if abs(safe_tx - px) <= 6.0 and not in_range:
            # 水平已抵近本平台边界但仍不在射程内，转入巡逻寻怪
            self._step_patrol(loc, cur_plat, t_now, feet_y=feet_y, is_on_rope=is_on_rope)
            return self._status(cur_plat)

        move_dir = 1 if safe_tx >= px else -1
        # 防左右振荡：仅当新方向与当前保持方向相反且未过转向冷却时不频繁翻转
        if self._held_move_dir != 0 and move_dir != self._held_move_dir:
            if (t_now - self._last_turn_t) < self.turn_cooldown_s:
                self._state = COMBAT_CHASING
                self._reason = "追击转向迟滞缓冲"
                return self._status(cur_plat)
            self._last_turn_t = t_now

        self._hold_move(move_dir)
        self._state = COMBAT_CHASING
        self._reason = f"追击单体目标 ({tx:.0f},{ty:.0f})"
        return self._status(cur_plat)

    def _resolve_player_half_w(self, vision: VisionSnapshot | None) -> float:
        """返回角色当前 YOLO 框半宽（px），用于身后攻击覆盖判定；无框时回退默认值 20.0。"""
        player_det = getattr(vision, "player", None) if vision is not None else None
        if player_det is not None:
            w = getattr(player_det, "w", None)
            if w is None:
                x1 = getattr(player_det, "x1", None)
                x2 = getattr(player_det, "x2", None)
                if x1 is not None and x2 is not None:
                    w = float(x2) - float(x1)
            if w is not None and float(w) > 0.0:
                return float(w) / 2.0
        return self.DEFAULT_PLAYER_HALF_W

    def _mob_covered_in_facing(
        self,
        skill: SkillSpec,
        px: float,
        py: float,
        facing_dir: int,
        pt: tuple[float, float],
        extra_behind_x: float = 0.0,
        use_hold_margin: bool = False,
    ) -> bool:
        """判断目标点是否在指定朝向的技能命中范围内（持续攻击期允许小幅边界迟滞防松键抖动）。"""
        mx, my = pt
        if skill.covers(px, py, facing_dir, mx, my, extra_behind_x=extra_behind_x):
            return True
        if not use_hold_margin:
            return False
        hold_margin_x = 16.0
        hold_margin_y = 10.0
        dx_lo, dx_hi = skill.horizontal_span(facing_dir, extra_behind_x=extra_behind_x)
        if skill.direction_mode == "bidirectional":
            lo_x = dx_lo - hold_margin_x
            hi_x = dx_hi + hold_margin_x
        elif facing_dir >= 0:
            lo_x = dx_lo
            hi_x = dx_hi + hold_margin_x
        else:
            lo_x = dx_lo - hold_margin_x
            hi_x = dx_hi
        dx_cur = mx - px
        dy_cur = my - py
        return (
            lo_x <= dx_cur <= hi_x
            and (-float(skill.reach_y_up) - hold_margin_y)
            <= dy_cur
            <= (float(skill.reach_y_down) + hold_margin_y)
        )

    def _pick_single_target_with_hysteresis(
        self,
        mobs: Sequence[tuple[float, float]],
        px: float,
        py: float,
        now: float,
        mob_hp_locked: Sequence[bool] | None = None,
        dying_pts: Sequence[tuple[float, float]] | None = None,
        extra_behind_x: float = 0.0,
        cur_facing: int | None = None,
        use_hold_margin: bool = False,
    ) -> tuple[float, float]:
        """带攻击范围优先、残血/血条优先、受击记忆锁定与目标黏性锁定的单体目标选择。

        核心不变量：只要当前朝向攻击范围内（含持续攻击边界迟滞）存在有效活怪，优先在可命中集合内
        选怪，绝不因为远处已锁定/残血怪或身后更近怪而松开攻击键去“走一步打一步”。
        """
        single = self.skills.single_skill
        eff_facing = self._inferred_facing if cur_facing is None else (1 if cur_facing >= 0 else -1)

        def _dist(pt: tuple[float, float]) -> float:
            return math.hypot(pt[0] - px, (pt[1] - py) * 1.4)

        def _is_dying(pt: tuple[float, float]) -> bool:
            return bool(
                dying_pts and any(math.hypot(dx - pt[0], dy - pt[1]) <= 65.0 for dx, dy in dying_pts)
            )

        def _in_cur_facing_range(pt: tuple[float, float]) -> bool:
            return self._mob_covered_in_facing(
                single,
                px,
                py,
                eff_facing,
                pt,
                extra_behind_x=extra_behind_x,
                use_hold_margin=use_hold_margin,
            )

        def _in_attack_range(pt: tuple[float, float]) -> bool:
            if _in_cur_facing_range(pt):
                return True
            d_dir = 1 if pt[0] >= px else -1
            return single.covers(px, py, d_dir, pt[0], pt[1], extra_behind_x=extra_behind_x)

        def _same_platform_nearby(pt: tuple[float, float]) -> bool:
            max_dy = max(65.0, float(single.reach_y_up) + 20.0, float(single.reach_y_down) + 20.0)
            max_dx = max(260.0, float(single.reach_x) * 2.2)
            return abs(pt[1] - py) <= max_dy and abs(pt[0] - px) <= max_dx

        hp_flags = (
            [bool(v) for v in mob_hp_locked]
            if mob_hp_locked is not None and len(mob_hp_locked) == len(mobs)
            else [False] * len(mobs)
        )
        all_cands = list(zip(mobs, hp_flags))
        live_cands = [(pt, locked) for pt, locked in all_cands if not _is_dying(pt)] or all_cands

        # 0. 优先限定在当前朝向可命中集合 -> 任意朝向可命中集合 -> 全量追击集合
        in_cur_cands = [(pt, locked) for pt, locked in live_cands if _in_cur_facing_range(pt)]
        if in_cur_cands:
            cands = in_cur_cands
        else:
            in_any_cands = [(pt, locked) for pt, locked in live_cands if _in_attack_range(pt)]
            cands = in_any_cands or live_cands

        # 1. 受击记忆锁定（hit_lock_s 内若原攻击目标附近仍有血条或未见死亡，不立刻切走）
        if self._last_attacked_xy is not None and (now - self._last_attacked_t) <= self.hit_lock_s:
            ax, ay = self._last_attacked_xy
            if _is_dying((ax, ay)):
                self._last_attacked_xy = None
                self._last_attacked_t = -1e9
            else:
                hp_near = [
                    pt
                    for pt, locked in cands
                    if locked and not _is_dying(pt) and math.hypot(pt[0] - ax, pt[1] - ay) <= 110.0
                ]
                if hp_near:
                    kept_pt = min(hp_near, key=lambda pt: math.hypot(pt[0] - ax, pt[1] - ay))
                    self._last_attacked_xy = kept_pt
                    self._locked_target_hp_bar = True
                    return kept_pt
                any_near = [
                    (pt, locked)
                    for pt, locked in cands
                    if not _is_dying(pt) and math.hypot(pt[0] - ax, pt[1] - ay) <= 90.0
                ]
                if any_near:
                    kept_pt, kept_hp = min(
                        any_near,
                        key=lambda item: math.hypot(item[0][0] - ax, item[0][1] - ay),
                    )
                    self._last_attacked_xy = kept_pt
                    self._locked_target_hp_bar = kept_hp
                    return kept_pt
                self._last_attacked_xy = None
        elif self._last_attacked_xy is not None:
            self._last_attacked_xy = None

        # 2. 优先黏性锁定头顶有血条（残血）的目标，仍在攻击范围或同平台附近时绝不切走
        hp_cands = [pt for pt, locked in cands if locked and not _is_dying(pt)]
        if hp_cands:
            nearest_hp = min(hp_cands, key=_dist)
            if self._locked_target_xy is not None:
                lx, ly = self._locked_target_xy
                tracked_hp = min(hp_cands, key=lambda pt: math.hypot(pt[0] - lx, pt[1] - ly))
                if math.hypot(tracked_hp[0] - lx, tracked_hp[1] - ly) <= 100.0:
                    if _in_attack_range(tracked_hp) or _same_platform_nearby(tracked_hp):
                        self._locked_target_hp_bar = True
                        return tracked_hp
                    if _dist(nearest_hp) + self.chase_hysteresis_px < _dist(tracked_hp):
                        self._chase_started_at = now
                        self._locked_target_hp_bar = True
                        return nearest_hp
                    self._locked_target_hp_bar = True
                    return tracked_hp
            self._chase_started_at = now
            self._locked_target_hp_bar = True
            return nearest_hp

        # 3. 无血条目标时：优先排除濒死怪，已锁定目标仍在攻击范围或同平台附近时黏性保持，禁止左右横跳切怪
        self._locked_target_hp_bar = False
        pool = [pt for pt, _locked in cands if not _is_dying(pt)] or [pt for pt, _locked in cands]
        nearest = min(pool, key=_dist)
        if self._locked_target_xy is None:
            self._chase_started_at = now
            return nearest

        lx, ly = self._locked_target_xy
        tracked = min(pool, key=lambda pt: math.hypot(pt[0] - lx, pt[1] - ly))
        if math.hypot(tracked[0] - lx, tracked[1] - ly) > 75.0:
            self._chase_started_at = now
            return nearest

        if _in_attack_range(tracked) or _same_platform_nearby(tracked):
            return tracked

        if _dist(nearest) + self.chase_hysteresis_px < _dist(tracked):
            self._chase_started_at = now
            return nearest
        return tracked
