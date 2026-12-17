#!/usr/bin/env python3.12
"""MapleStory (`cw`) 双机隔离自动化主入口（M5 完整闭环）。

运行模式与安全门禁：
    1. 默认 `--read-only` 安全只读模式：仅使用 `DryRunHid` / `NullHid`，绝不向物理盒子发送真实键鼠；
    2. `--live` 实机控制模式：必须同时满足 `config/bot_config.json` 中 `hid.armed == true` 才允许打开 `BoxHid`，
       否则直接报错并以非 0 退出码终止；
    3. 全链路编排：
       - 单一 `FrameHub` 共享 `CameraSource` / `FileSource`（`--file` 默认四边裁剪为 0）；
       - `FrameDeduper` 与 `FrameStatus.frozen` / `stalled` / `not opened` 硬门控；
       - 60 Hz `MinimapTracker` 小地图定位（消费 `actions.consume_tap_impulse()` + `config.latency`）；
       - 30 Hz `HybridVisionPipeline` + `StatusBarReader`（10 Hz HSV + 异步 `OcrWorker`）+ `CombatEngine`；
    4. 异常/冻帧/断连硬闸：任一触发立即 `actions.release_all()` 并跳过当轮动作下发；
    5. 注册 `SIGINT`/`SIGTERM`，最外层 `try ... finally` 必含 `actions.release_all(bypass_override=True)`、
       `actions.close()`、`vision.stop()`、`status_reader.stop()`、`ocr.stop()`、`hub.stop(close_source=True)`。
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
import time
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from capture.frame_hub import FrameHub
from capture.grabber import FrameSource, open_source
from combat.attack_skills import load_skills_profile
from combat.combat_engine import CombatEngine
from common.config import (
    DEFAULT_CONFIG,
    capture_section,
    hid_section,
    load_config,
    resolve_workspace_path,
)
from common.coord import WorldPt
from common.frame_dedup import FrameDeduper
from common.physics_profile import load_physics_profile
from hid.actions import CharacterActions
from hid.hid_box import DryRunHid, HidBackend, NullHid, open_hid
from map_data.map_loader import load_map_by_id, world_in_vr
from map_data.minimap_tracker import MinimapTracker
from map_data.ocr_worker import OcrWorker
from navigation.navigator import PlatformNavigator
from navigation.offset_calibrator import OffsetCalibrator
from navigation.physics import PhysicsModel
from navigation.platform_graph import PlatformGraph
from navigation.platform_locator import PlatformLocator
from navigation.rope_locator import RopeStabilizer, find_rope
from navigation.world_graph import WorldGraph
from navigation.world_navigator import WorldNavigator
from vision.hybrid_pipeline import HybridVisionPipeline
from vision.status_bar_reader import StatusBarReader

log = logging.getLogger("bot.main")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="MapleStory (cw) 双机隔离自动化主程序")
    ap.add_argument("--config", default="", help="配置文件路径（默认 config/bot_config.json）")
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument(
        "--read-only",
        action="store_true",
        default=False,
        help="安全只读模式（默认启用，使用 DryRunHid/NullHid，不向盒子下发真实输入）",
    )
    mode_grp.add_argument(
        "--live",
        action="store_true",
        default=False,
        help="实机盒子控制模式（仅当 config.hid.armed=true 时允许启用）",
    )
    ap.add_argument("--map-id", default="", help="启动时指定的初始地图 ID")
    ap.add_argument("--tour", default="", help="跨图巡回地图 ID 列表（逗号分隔，如 010001000,010002000）")
    ap.add_argument("--no-combat", action="store_true", help="禁用自动打怪，仅执行纯巡逻")
    ap.add_argument("--file", default="", help="离线图片/视频文件测试源路径（四边裁剪默认 0）")
    ap.add_argument("--max-ticks", type=int, default=0, help="最大主循环 tick 次数（0 表示持续运行直到信号中断）")
    return ap.parse_args(argv)


def resolve_hid_backend(cfg: dict[str, Any], live: bool) -> HidBackend:
    """根据 `--live` 与 `hid.armed` 安全门禁构建 HID 后端。"""
    hid_cfg = dict(cfg.get("hid") or {})
    if live:
        if hid_cfg.get("type") != "box" or not bool(hid_cfg.get("armed", False)):
            raise PermissionError(
                "安全门禁拒绝：--live 模式要求 config.hid.type=='box' 且 config.hid.armed==true"
            )
        hid = open_hid(hid_cfg)
        if not hid.opened and not hid.open():
            raise RuntimeError(f"无法打开物理盒子 BoxHid: {hid.stats.last_error}")
        return hid

    # 默认安全只读模式：绝不触碰真实 BoxHid
    if hid_cfg.get("type") == "null":
        nh = NullHid()
        nh.open()
        return nh
    dh = DryRunHid(
        echo=False,
        game_w=int(hid_cfg.get("game_width", 1366)),
        game_h=int(hid_cfg.get("game_height", 768)),
    )
    dh.open()
    return dh


def build_capture_source(cfg_path: str, file_override: str) -> FrameSource:
    """构建采集卡或离线文件帧源（`--file` 默认四边裁剪为 0）。"""
    cap_cfg = capture_section(cfg_path or None)
    if file_override.strip():
        cap_cfg = {
            "type": "file",
            "path": file_override.strip(),
            "game_width": int(cap_cfg.get("game_width", 1366)),
            "game_height": int(cap_cfg.get("game_height", 768)),
            "crop_left": 0,
            "crop_top": 0,
            "crop_right": 0,
            "crop_bottom": 0,
            "normalize": True,
            "fps": float(cap_cfg.get("fps", 60.0)),
            "loop": True,
        }
    return open_source(cap_cfg)


def run_bot(
    argv: list[str] | None = None,
    source_override: FrameSource | None = None,
    hid_override: HidBackend | None = None,
    tracker_override: MinimapTracker | None = None,
    vision_override: HybridVisionPipeline | None = None,
    status_override: StatusBarReader | None = None,
    combat_override: CombatEngine | None = None,
    ocr_override: OcrWorker | None = None,
) -> int:
    """运行自动化主循环；支持测试夹具注入并确保退出时完整释放全部资源与按键。"""
    args = parse_args(argv)
    cfg_path = args.config.strip() or str(DEFAULT_CONFIG)
    cfg = load_config(cfg_path)
    cfg["hid"] = hid_section(cfg_path)

    live_mode = bool(args.live) and not bool(args.read_only)

    stop_event = threading.Event()
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT, _on_signal)
        signal.signal(signal.SIGTERM, _on_signal)

    src: FrameSource | None = None
    hub: FrameHub | None = None
    hid: HidBackend | None = None
    actions: CharacterActions | None = None
    ocr: OcrWorker | None = None
    status_ocr: OcrWorker | None = None
    vision: HybridVisionPipeline | None = None
    status_reader: StatusBarReader | None = None

    try:
        try:
            hid = hid_override if hid_override is not None else resolve_hid_backend(cfg, live=live_mode)
        except Exception as exc:  # noqa: BLE001
            log.error("HID 初始化门禁失败: %s", exc)
            print(f"[FATAL] {exc}", file=sys.stderr)
            return 2

        actions = CharacterActions(hid, keymap=dict((cfg.get("hid") or {}).get("keymap") or {}))

        src = source_override if source_override is not None else build_capture_source(cfg_path, args.file)
        if not src.opened and not src.open():
            log.error("帧源打开失败: %s", getattr(src, "last_error", ""))
            print(f"[FATAL] 无法打开视频源: {getattr(src, 'last_error', '')}", file=sys.stderr)
            return 3

        hub = FrameHub(src)
        if not hub.start():
            print("[FATAL] FrameHub 启动失败", file=sys.stderr)
            return 3

        ocr = ocr_override if ocr_override is not None else OcrWorker(backend="thread", binarize=0, use_preprocess=True)
        ocr.start()

        maps_dir_raw = str(
            (cfg.get("map_data") or {}).get("maps_dir")
            or (cfg.get("paths") or {}).get("map_dir")
            or "assets/maps"
        )
        maps_dir = resolve_workspace_path(maps_dir_raw)

        initial_md = None
        if args.map_id.strip():
            initial_md = load_map_by_id(maps_dir, args.map_id.strip())

        tracker = (
            tracker_override
            if tracker_override is not None
            else MinimapTracker.from_config(cfg_path, ocr_worker=ocr, map_data=initial_md)
        )

        vision = (
            vision_override
            if vision_override is not None
            else HybridVisionPipeline.from_config(cfg, async_yolo=True)
        )
        if getattr(vision, "async_yolo", False):
            vision.start()

        if status_override is not None:
            status_reader = status_override
        else:
            status_ocr = OcrWorker(backend="thread", binarize=0, use_preprocess=False)
            status_ocr.start()
            status_reader = StatusBarReader.from_config(cfg, ocr_worker=status_ocr, enable_ocr=True)

        skills_path = (cfg.get("combat") or {}).get("skills_profile_path")
        skills = load_skills_profile(skills_path)

        physics_prof = load_physics_profile((cfg.get("navigation") or {}).get("physics_profile_path"))
        physics = PhysicsModel(profile=physics_prof, bot_config=cfg)
        offset_cal = OffsetCalibrator.from_config(cfg)
        plat_graph = PlatformGraph.build(initial_md, physics=physics) if initial_md is not None else None
        plat_locator = PlatformLocator(initial_md) if initial_md is not None else None
        rope_stab = RopeStabilizer(need=2)
        plat_nav = (
            PlatformNavigator(graph=plat_graph, actions=actions, physics=physics)
            if plat_graph is not None
            else None
        )

        combat = (
            combat_override
            if combat_override is not None
            else CombatEngine.from_config(
                cfg,
                actions=actions,
                navigator=plat_nav,
                graph=plat_graph,
                map_data=initial_md,
                skills=skills,
            )
        )
        if args.no_combat:
            combat.auto_combat = False

        # 可选跨图巡回导航器
        world_nav: WorldNavigator | None = None
        tour_wps = [w.strip() for w in args.tour.split(",") if w.strip()]
        if tour_wps and maps_dir.is_dir():
            wg = WorldGraph.from_dir(maps_dir)
            if wg.maps:
                world_nav = WorldNavigator(
                    world_graph=wg,
                    actions=actions,
                    physics=physics,
                    config=cfg,
                )
                start_mid = args.map_id.strip() or tour_wps[0]
                world_nav.set_tour(start_mid, tour_wps, loop=True)

        # 换图时级联重建平台图与战斗巡逻路线
        def _on_map_changed(new_md) -> None:
            nonlocal plat_locator
            offset_cal.on_map_change(getattr(new_md, "portal", None) or [])
            plat_locator = PlatformLocator(new_md) if new_md is not None else None
            rope_stab.reset()
            pg = PlatformGraph.build(new_md, physics=physics)
            if combat.navigator is None:
                combat.navigator = PlatformNavigator(graph=pg, actions=actions, physics=physics)
            else:
                combat.navigator.set_graph(pg)
            combat.set_map(new_md, graph=pg)

        if hasattr(tracker, "register_map_change_hook"):
            tracker.register_map_change_hook(_on_map_changed)

        rates = cfg.get("rates") or {}
        loc_hz = max(1.0, float(rates.get("localization_hz", 60.0)))
        main_hz = max(1.0, float(rates.get("main_hz", 30.0)))
        loc_dt = 1.0 / loc_hz
        main_dt = 1.0 / main_hz

        loop_deduper = FrameDeduper(dup_after=10)
        last_main_t = -1e9
        last_seq = 0
        stale_ticks = 0
        ticks = 0
        active_ticks = 0
        dup_drops = 0
        max_ticks = max(0, int(args.max_ticks))

        last_log_t = time.monotonic()
        last_status: Any = None
        last_loc: Any = None
        last_in_vr = False
        last_vis: Any = None
        last_st: Any = None
        last_feet_y = 0.0
        last_plat_tag = "-"
        last_nav_state = "-"
        last_combat_state = "-"

        def _emit_telemetry() -> None:
            fps = float(getattr(last_status, "capture_fps", 0.0) or 0.0)
            sharp = float(getattr(last_status, "sharpness", 0.0) or 0.0)
            map_tag = (
                getattr(last_loc, "map_id", "")
                or getattr(last_loc, "map_name", "")
                or getattr(tracker, "map_id", "")
                or "-"
            )
            wx = float(getattr(last_loc, "world_x", 0.0) or 0.0)
            wy = float(getattr(last_loc, "world_y", 0.0) or 0.0)
            can_act = bool(getattr(last_loc, "can_act", False))
            reason = str(getattr(last_loc, "reason", "") or "-")
            mobs = len(getattr(last_vis, "live_mobs", ()) or ())
            facing = str(getattr(last_vis, "facing", "-") or "-")
            hp = float(getattr(last_st, "hp_pct", 0.0) or 0.0)
            mp = float(getattr(last_st, "mp_pct", 0.0) or 0.0)
            hp_cur = int(getattr(last_st, "hp_cur", 0) or 0)
            hp_max = int(getattr(last_st, "hp_max", 0) or 0)
            mp_cur = int(getattr(last_st, "mp_cur", 0) or 0)
            mp_max = int(getattr(last_st, "mp_max", 0) or 0)
            exp_val = int(getattr(last_st, "exp_val", 0) or 0)
            log.info(
                "[BOT] ticks=%d active=%d dup_drop=%d fps=%.1f sharp=%.1f "
                "map=%s pos=(%.1f,%.1f) plat=%s feet_y=%.1f can_act=%s in_vr=%s reason=%s "
                "mobs=%d facing=%s hp=%.0f%%(%d/%d) mp=%.0f%%(%d/%d) exp=%d nav=%s combat=%s",
                ticks,
                active_ticks,
                dup_drops,
                fps,
                sharp,
                map_tag,
                wx,
                wy,
                last_plat_tag,
                last_feet_y,
                can_act,
                last_in_vr,
                reason,
                mobs,
                facing,
                hp,
                hp_cur,
                hp_max,
                mp,
                mp_cur,
                mp_max,
                exp_val,
                last_nav_state,
                last_combat_state,
            )

        while not stop_event.is_set():
            if max_ticks > 0 and ticks >= max_ticks:
                break
            t0 = time.monotonic()

            frame, frame_ts, f_status = hub.latest(copy=False)
            if frame is None or (last_seq > 0 and f_status.seq == last_seq):
                frame, f_status = hub.wait_next(last_seq, timeout_s=min(0.05, loc_dt), copy=False)
                frame_ts = f_status.timestamp
            last_status = f_status

            # 等待新帧超时仍为同 seq：短暂 1~2 拍不误喂 loop_deduper，也不误触发 release_all
            if frame is None or (last_seq > 0 and f_status.seq == last_seq):
                stale_ticks += 1
                if (
                    not f_status.opened
                    or f_status.stalled
                    or f_status.frozen
                    or stale_ticks >= 3
                ):
                    actions.release_all()
                    dup_drops += 1
                ticks += 1
                now_log = time.monotonic()
                if (now_log - last_log_t) >= 1.0:
                    _emit_telemetry()
                    last_log_t = now_log
                remain = loc_dt - (time.monotonic() - t0)
                if remain > 0:
                    time.sleep(remain)
                continue

            stale_ticks = 0
            last_seq = f_status.seq

            # 断连 / 冻帧 / 重复帧硬门控
            is_dup = loop_deduper.is_duplicate(frame)
            if (
                not f_status.opened
                or f_status.stalled
                or f_status.frozen
                or is_dup
            ):
                actions.release_all()
                dup_drops += 1
                ticks += 1
                now_log = time.monotonic()
                if (now_log - last_log_t) >= 1.0:
                    _emit_telemetry()
                    last_log_t = now_log
                remain = loc_dt - (time.monotonic() - t0)
                if remain > 0:
                    time.sleep(remain)
                continue

            active_ticks += 1

            # 60 Hz 小地图定位更新（消费 tap impulse 与 config.latency）
            dir_cmd = int(actions.dir_held)
            impulses = actions.consume_tap_impulse()
            loc = tracker.update(
                frame=frame,
                dt_s=loc_dt,
                dir_cmd=dir_cmd,
                tap_impulses=impulses,
                map_id_hint=args.map_id.strip(),
                frame_ts=frame_ts,
                now=t0,
                is_frozen=bool(f_status.frozen),
            )
            last_loc = loc

            # 30 Hz 主决策节拍（视觉 + 状态栏 + 跨图/图内导航 + 战斗巡逻）
            if (t0 - last_main_t) >= main_dt - 1e-6:
                last_main_t = t0
                cur_md = getattr(tracker, "map_data", None)
                in_vr = world_in_vr(cur_md, (loc.world_x, loc.world_y))
                last_in_vr = bool(in_vr)
                if cur_md is not None and loc.can_act and not loc.frozen_frame:
                    offset_cal.observe(
                        WorldPt(loc.world_x, loc.world_y),
                        getattr(cur_md, "portal", None) or [],
                    )
                feet_offset = (
                    float(physics.profile.feet_offset)
                    if physics.profile is not None and physics.profile.feet_offset is not None
                    else float(offset_cal.offset)
                )
                feet_y = float(loc.world_y) + feet_offset
                last_feet_y = feet_y
                plat_res = (
                    plat_locator.update(loc.world_x, loc.world_y, offset=feet_offset)
                    if plat_locator is not None
                    else None
                )
                ladders = getattr(cur_md, "ladder_rope", None)
                raw_rope = find_rope(ladders, loc.world_x, feet_y) if ladders else None
                rope_hit = raw_rope if rope_stab.update(raw_rope) else None
                active_graph = getattr(combat, "graph", None)
                if active_graph is None and world_nav is not None and world_nav.platform_navigator is not None:
                    active_graph = world_nav.platform_navigator.graph
                if active_graph is not None:
                    plat_hit = active_graph.find_platform(loc.world_x, feet_y)
                    last_plat_tag = str(plat_hit.id) if plat_hit is not None else "-"
                else:
                    last_plat_tag = "-"

                if not loc.can_act or loc.frozen_frame or not in_vr:
                    actions.release_all()
                    last_nav_state = "HOLD"
                    last_combat_state = "HOLD"
                else:
                    vis_snap = vision.update(frame, now=t0)
                    st_snap = status_reader.update(frame, now=t0)
                    last_vis = vis_snap
                    last_st = st_snap

                    nav_st = None
                    if world_nav is not None and world_nav.state not in ("IDLE", "ARRIVED", "FAILED"):
                        wn_st = world_nav.tick(
                            loc,
                            feet_y=feet_y,
                            plat_res=plat_res,
                            rope_hit=rope_hit,
                            now=t0,
                        )
                        last_nav_state = str(getattr(wn_st, "nav_state", "") or world_nav.state or "-")
                        last_combat_state = f"WORLD:{world_nav.state}"
                        if wn_st.trigger_fast_ocr:
                            tracker._ocr_force = True
                    else:
                        if combat.navigator is not None:
                            nav_st = combat.navigator.tick(
                                loc,
                                feet_y=feet_y,
                                plat_res=plat_res,
                                rope_hit=rope_hit,
                                now=t0,
                            )
                            last_nav_state = str(getattr(nav_st, "state", "-") or "-")
                        else:
                            last_nav_state = "-"
                        c_st = combat.tick(
                            loc=loc,
                            nav_status=nav_st,
                            vision=vis_snap,
                            status=st_snap,
                            now=t0,
                        )
                        last_combat_state = str(getattr(c_st, "state", "-") or "-")

            ticks += 1
            now_log = time.monotonic()
            if (now_log - last_log_t) >= 1.0:
                _emit_telemetry()
                last_log_t = now_log
            remain = loc_dt - (time.monotonic() - t0)
            if remain > 0:
                time.sleep(remain)

        _emit_telemetry()
        return 0
    finally:
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)
        if actions is not None:
            actions.release_all(bypass_override=True)
            actions.close()
        elif hid is not None:
            hid.release_all()
            hid.close()
        if vision is not None:
            vision.stop()
        if status_reader is not None:
            status_reader.stop()
        if status_ocr is not None:
            status_ocr.stop()
        if ocr is not None:
            ocr.stop()
        if hub is not None:
            hub.stop(close_source=True)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    return run_bot()


if __name__ == "__main__":
    raise SystemExit(main())
