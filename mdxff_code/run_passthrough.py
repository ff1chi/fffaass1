#!/usr/bin/env python3.12
"""无物理屏实时透传登录工具（M1B）。

基于 `FrameHub` 常驻画面共享中枢与 `ui.main_window.MainWindow` 桌面主 UI：
    - 默认 `1366x768` 工作画面（支持可选四边裁剪与 `1920x1080` 全桌面预览切换）；
    - `BoxHid` 保持未裁剪逻辑坐标系，点击落点自动补偿裁剪偏移；
    - 鼠标点击视频画面区域内即开启接管，点击画面外 UI 其他区域 / 失焦 / F12 / 关窗即全松键；
    - 独立 ~200 Hz 高频键盘轮询 + 修饰键分离 6KRO + 先松后按，完整保留 `Esc` 透传。
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from capture.frame_hub import FrameHub
from capture.grabber import open_source
from common.config import DEFAULT_CONFIG, capture_section, hid_section, latency_section, load_config, resolve_workspace_path
from common.physics_profile import load_physics_profile
from combat.attack_skills import load_skills_profile
from hid.hid_box import HidBackend, open_hid
from hid.manual_control import ManualControl
from map_data.map_reader import MapNameIndex
from map_data.ocr_worker import OcrWorker
from navigation.physics import PhysicsModel
from vision.facing_detector import FacingDetector
from vision.hybrid_pipeline import HybridVisionPipeline
from vision.status_bar_reader import StatusBarReader
from vision.yolo_detector import YoloDetector
from ui.main_window import (
    EXCLUDED_VKS,
    PASSTHROUGH_VKS,
    VK_F12,
    MainWindow,
    compute_letterbox_rect,
    prepare_desktop_preview,
    render_letterbox,
)

__all__ = [
    "EXCLUDED_VKS",
    "PASSTHROUGH_VKS",
    "VK_F12",
    "compute_letterbox_rect",
    "prepare_desktop_preview",
    "render_letterbox",
    "parse_game_size",
    "parse_wheel_delta",
    "run_desktop_app",
    "main",
]


def parse_game_size(text: str) -> tuple[int, int]:
    """解析 'WxH' 格式分辨率字符串。"""
    parts = text.lower().strip().split("x")
    if len(parts) != 2:
        raise ValueError(f"非法分辨率格式（期望 WxH）: {text!r}")
    w, h = int(parts[0]), int(parts[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"分辨率必须为正整数: {text!r}")
    return w, h


def parse_wheel_delta(flags: int) -> int:
    """解析带符号 16 位鼠标滚轮方向（兼容 OpenCV 高位符号与修饰键标志）。"""
    import cv2

    fn = getattr(cv2, "getMouseWheelDelta", None)
    if callable(fn):
        raw = int(fn(flags))
    else:
        u16 = (int(flags) >> 16) & 0xFFFF
        raw = u16 - 0x10000 if (u16 & 0x8000) else u16
    if raw > 0:
        return max(1, raw // 120)
    if raw < 0:
        return min(-1, -((-raw) // 120))
    return 0


def _open_hid_for_passthrough(
    config_path: str,
    hid_w: int,
    hid_h: int,
    vid_override: str = "",
    pid_override: str = "",
    force_dryrun: bool = False,
) -> HidBackend | None:
    try:
        cfg = hid_section(config_path)
        if force_dryrun:
            cfg["type"] = "dryrun"
        if vid_override.strip():
            cfg["vid"] = vid_override.strip()
        if pid_override.strip():
            cfg["pid"] = pid_override.strip()
        cfg["game_width"] = int(hid_w)
        cfg["game_height"] = int(hid_h)
        hid = open_hid(cfg)
        if not hid.opened:
            hid.open()
        print(f"HID 就绪: type={cfg['type']} opened={hid.opened} logic_grid={hid_w}x{hid_h}")
        return hid
    except Exception as exc:  # noqa: BLE001
        print(f"HID 初始化失败，仅预览模式运行: {exc}")
        return None


def run_desktop_app(argv: list[str] | None = None, window_title: str = "MapleBot Desktop UI") -> int:
    ap = argparse.ArgumentParser(description="MS2131 + 易键鼠盒子 桌面主 UI 与实时透传工具")
    ap.add_argument("--config", default="", help="配置文件路径（默认 config/bot_config.json）")
    ap.add_argument("--camera-index", type=int, default=None, help="覆盖采集卡索引")
    ap.add_argument("--game-size", default="", help="目标工作网格，例如 1366x768 / 1280x720 / 1360x768")
    ap.add_argument("--crop-left", type=int, default=None, help="覆盖左侧裁剪像素")
    ap.add_argument("--crop-top", type=int, default=None, help="覆盖顶部裁剪像素")
    ap.add_argument("--crop-right", type=int, default=None, help="覆盖右侧裁剪像素")
    ap.add_argument("--crop-bottom", type=int, default=None, help="覆盖底部裁剪像素")
    ap.add_argument(
        "--view",
        choices=("auto", "desktop", "game"),
        default="auto",
        help="初始视图模式（auto: 源大于游戏时默认全桌面缩1366，否则1:1游戏）",
    )
    ap.add_argument("--file", default="", help="离线图片/视频文件测试源路径")
    ap.add_argument("--hid-vid", default="", help="覆盖盒子 VID（默认 C201）")
    ap.add_argument("--hid-pid", default="", help="覆盖盒子 PID（默认 0004）")
    ap.add_argument("--no-takeover", action="store_true", help="纯预览模式，不打开 HID 也不接管")
    ap.add_argument("--dryrun", action="store_true", help="使用 DryRunHid 验证键鼠映射")
    ap.add_argument(
        "--allow-bot-control",
        dest="allow_bot_control",
        action="store_true",
        default=True,
        help="允许同进程 UiLiveController 接收实时导航指令（默认开启）",
    )
    ap.add_argument(
        "--no-bot-control",
        dest="allow_bot_control",
        action="store_false",
        help="禁用同进程 UiLiveController 实时导航指令",
    )
    a = ap.parse_args(argv)

    cap_cfg = capture_section(a.config)
    hid_cfg = hid_section(a.config)
    lat_cfg = latency_section(a.config)

    if a.file.strip():
        cap_cfg = {
            "type": "file",
            "path": a.file.strip(),
            "game_width": int(cap_cfg.get("game_width", 1366)),
            "game_height": int(cap_cfg.get("game_height", 768)),
            "crop_left": 0,
            "crop_top": 0,
            "crop_right": 0,
            "crop_bottom": 0,
            "normalize": True,
            "fps": 60,
            "loop": True,
        }
    elif a.camera_index is not None and cap_cfg.get("type") == "camera":
        cap_cfg["index"] = int(a.camera_index)

    if a.crop_left is not None:
        cap_cfg["crop_left"] = max(0, int(a.crop_left))
    if a.crop_top is not None:
        cap_cfg["crop_top"] = max(0, int(a.crop_top))
    if a.crop_right is not None:
        cap_cfg["crop_right"] = max(0, int(a.crop_right))
    if a.crop_bottom is not None:
        cap_cfg["crop_bottom"] = max(0, int(a.crop_bottom))
    if a.game_size.strip():
        gw, gh = parse_game_size(a.game_size)
        cap_cfg["game_width"] = gw
        cap_cfg["game_height"] = gh

    src = open_source(cap_cfg)
    if not src.opened:
        print("[FATAL] 无法打开视频源:", getattr(src, "last_error", ""))
        return 2

    gw, gh = src.game_size if hasattr(src, "game_size") else (1366, 768)
    crop_left = int(cap_cfg.get("crop_left", 0) or 0)
    crop_top = int(cap_cfg.get("crop_top", 0) or 0)
    crop_right = int(cap_cfg.get("crop_right", 0) or 0)
    crop_bottom = int(cap_cfg.get("crop_bottom", 0) or 0)
    src_w, src_h = getattr(src, "source_size", (gw, gh))
    hid_w = int(hid_cfg.get("game_width", gw + crop_left + crop_right))
    hid_h = int(hid_cfg.get("game_height", gh + crop_top + crop_bottom))
    initial_view = (
        ("desktop" if (src_w > gw or src_h > gh) else "game")
        if a.view == "auto"
        else a.view
    )

    hid = None
    mc = None
    ocr_worker = None
    status_ocr = None
    map_index = None
    status_bar_reader = None
    vision_pipeline = None
    maps_dir = None
    nav_offset_seed = 104.0
    skills_profile = None
    physics_model = None
    try:
        full_cfg = load_config(a.config or DEFAULT_CONFIG)
        map_index = MapNameIndex.from_config(full_cfg)
        ocr_worker = OcrWorker(backend="thread", binarize=0)
        status_ocr = OcrWorker(backend="thread", binarize=0, use_preprocess=False)
        status_bar_reader = StatusBarReader.from_config(
            full_cfg, ocr_worker=status_ocr, enable_ocr=True
        )
        raw_maps = str((full_cfg.get("map_data") or {}).get("maps_dir") or (full_cfg.get("paths") or {}).get("map_dir") or "assets/maps")
        maps_dir = str(resolve_workspace_path(raw_maps))
        nav_offset_seed = float((full_cfg.get("navigation") or {}).get("offset_seed", 104.0))
        skills_path = str((full_cfg.get("combat") or {}).get("skills_profile_path") or "")
        if skills_path:
            skills_profile = load_skills_profile(resolve_workspace_path(skills_path))
        prof_path = str((full_cfg.get("navigation") or {}).get("physics_profile_path") or "")
        phys_prof = None
        if prof_path:
            try:
                phys_prof = load_physics_profile(prof_path)
            except Exception as exc:  # noqa: BLE001
                print(f"物理档案加载降级（使用基准常量）: {exc}")
        physics_model = PhysicsModel(bot_config=full_cfg, profile=phys_prof)
        try:
            vis_cfg = dict(full_cfg.get("vision") or {})
            raw_weights = str(vis_cfg.get("weights_path", "") or "")
            raw_meta = str(vis_cfg.get("meta_path", "") or "")
            det = YoloDetector(
                weights=str(resolve_workspace_path(raw_weights)) if raw_weights else "",
                meta=str(resolve_workspace_path(raw_meta)) if raw_meta else "",
                conf=float(vis_cfg.get("conf_threshold", 0.45)),
                iou_same=float(vis_cfg.get("iou_threshold", 0.45)),
                threads=2,
                backend="dml",
                class_groups=vis_cfg.get("class_groups"),
                warmup=True,
            )
            if det.available:
                facing_det = FacingDetector(
                    class_groups=det.class_groups,
                    hold_frames=2,
                    margin=0.08,
                )
                vision_pipeline = HybridVisionPipeline(
                    detector=det,
                    facing_detector=facing_det,
                    target_fps=min(30.0, float(vis_cfg.get("target_fps", 15.0))),
                    cap_fps_30=True,
                    yolo_roi_interval_s=float(vis_cfg.get("yolo_roi_interval_s", 1.0 / 15.0)),
                    yolo_full_interval_s=float(vis_cfg.get("yolo_full_interval_s", 1.0)),
                    combat_roi_half_w=int(vis_cfg.get("combat_roi_half_w", 500)),
                    combat_roi_up_h=int(vis_cfg.get("combat_roi_up_h", 200)),
                    combat_roi_down_h=int(vis_cfg.get("combat_roi_down_h", 100)),
                    enable_cv_bridge=bool(vis_cfg.get("enable_cv_bridge", False)),
                    show_box_labels=bool(vis_cfg.get("show_box_labels", True)),
                    async_yolo=True,
                    auto_start=True,
                )
        except Exception as exc:  # noqa: BLE001
            print(f"YOLO+CV 视觉管线初始化降级（忽略）: {exc}")
    except Exception as exc:  # noqa: BLE001
        print(f"M2/M4 只读观测初始化降级（忽略）: {exc}")
    hub = FrameHub(src)
    try:
        hid = (
            None
            if a.no_takeover
            else _open_hid_for_passthrough(
                a.config,
                hid_w,
                hid_h,
                vid_override=a.hid_vid,
                pid_override=a.hid_pid,
                force_dryrun=a.dryrun,
            )
        )
        mc = ManualControl(
            hid,
            game_w=gw,
            game_h=gh,
            min_move_interval_s=0.004,
            async_dispatch=True,
            hid_w=hid_w,
            hid_h=hid_h,
            crop_left=crop_left,
            crop_top=crop_top,
            crop_right=crop_right,
        )
        rates_cfg = dict(full_cfg.get("rates") or {}) if "full_cfg" in locals() else {}
        win = MainWindow(
            hub=hub,
            mc=mc,
            hid=hid,
            latency_cfg=lat_cfg,
            crop_left=crop_left,
            crop_top=crop_top,
            crop_right=crop_right,
            crop_bottom=crop_bottom,
            allow_takeover=not a.no_takeover,
            title=window_title,
            initial_view_mode=initial_view,
            map_index=map_index,
            ocr_worker=ocr_worker,
            status_bar_reader=status_bar_reader,
            vision_pipeline=vision_pipeline,
            maps_dir=maps_dir,
            nav_offset_seed=nav_offset_seed,
            skills_profile=skills_profile,
            physics_model=physics_model,
            algo_max_fps=min(30.0, float(rates_cfg.get("main_hz", 30.0))),
            minimap_max_fps=min(30.0, float(rates_cfg.get("localization_hz", 30.0))),
            config_path=a.config or DEFAULT_CONFIG,
            allow_bot_control=bool(a.allow_bot_control and not a.no_takeover),
        )
        return win.run()
    finally:
        if vision_pipeline is not None:
            try:
                vision_pipeline.stop()
            except Exception:  # noqa: BLE001
                pass
        if status_ocr is not None:
            try:
                status_ocr.stop()
            except Exception:  # noqa: BLE001
                pass
        if ocr_worker is not None:
            try:
                ocr_worker.stop()
            except Exception:  # noqa: BLE001
                pass
        if mc is not None:
            mc.disable()
        hub.stop(close_source=True)
        if hid is not None:
            try:
                hid.release_all()
            finally:
                hid.close()


def main() -> int:
    return run_desktop_app()


if __name__ == "__main__":
    raise SystemExit(main())
