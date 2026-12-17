"""桌面主 UI 框架（Tkinter + FrameHub + 独立 200Hz 键盘透传）。

架构与交互规范：
    1. 左侧/主区：订阅 `FrameHub` 常驻最新帧（默认 `1366x768` 游戏画面 / `1920x1080` 全桌面），
       等比缩放居中绘制（支持自适应大小调整与 letterbox 黑边扣除）；
    2. 右侧控制面板：展示采集分辨率/裁剪/FPS/冻帧、延迟读数（capture/hid/e2e/dispatch）、
       接管状态徽章、紧急全松键按钮及 M2~M5 扩展状态插槽；
    3. 点击接管规则：
       - 鼠标点击视频画面有效区域内 -> 立即开启接管；
       - 鼠标点击画面外 UI 其他区域（侧边栏、空白区、按钮）、窗口失焦、`F12` 或关窗 ->
         立即取消接管并触发 `release_all()`（含鼠标左/中/右抬起）；
       - 接管期间拦截 `<Alt_L>`/`<Alt_R>`/`<F10>` 防止 Windows 菜单抢焦点，完整保留 `Esc` 透传。
"""
from __future__ import annotations

import ctypes
import logging
import math
import os
import signal
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from capture.frame_hub import FrameHub, FrameStatus
from common.coord import Box, lround_int
from combat.attack_skills import DEFAULT_SKILLS_PROFILE, SkillSpec, SkillsProfile, load_skills_profile
from hid.hid_box import HidBackend
from hid.manual_control import KeyboardPoller, ManualControl
from map_data.dot_detector import find_yellow_dot
from map_data.map_loader import MapData
from map_data.map_reader import MapNameIndex, clamp_title_roi
from map_data.minimap_tracker import LocalizationSnapshot, MinimapTracker
from map_data.minimap_ui import MinimapUiLocator, UiAnchor, UiOffsets
from map_data.ocr_worker import OcrWorker
from navigation.physics import PhysicsModel
from navigation.platform_graph import PlatformGraph
from navigation.platform_locator import PlatformLocator
from navigation.rope_locator import RopeStabilizer, find_rope
from vision.hybrid_pipeline import HybridVisionPipeline, VisionSnapshot, WorldPrior, draw_overlay
from vision.status_bar_reader import StatusBarReader, StatusSnapshot
from vision.yolo_detector import norm_rect_to_pixels
from ui.live_controller import UiLiveController
from ui.window_align import (
    align_window_via_sysmenu_to_top_left,
    align_window_via_taskbar_to_top_left,
    compute_drag_plan,
    detect_client_origin_from_raw,
    detect_game_window_titlebar,
    detect_window_titlebar_containing_point,
    drag_window_to_top_left,
)

log = logging.getLogger("bot.ui")

WIN_TITLE = "MapleBot Desktop UI"
VK_TAB = 0x09
VK_CAPITAL = 0x14
VK_LWIN = 0x5B
VK_RWIN = 0x5C
VK_F9 = 0x78
VK_F12 = 0x7B
VK_NUMLOCK = 0x90
VK_SCROLL = 0x91
WM_SYSCHAR = 0x0106
WM_SYSCOMMAND = 0x0112
SC_KEYMENU = 0xF100
WH_KEYBOARD_LL = 13
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_SYSKEYDOWN = 0x0104
WM_SYSKEYUP = 0x0105
LLKHF_INJECTED = 0x00000010
LLKHF_ALTDOWN = 0x00000020

LL_SYSTEM_PASSTHROUGH_VKS: frozenset[int] = frozenset(
    {
        VK_LWIN,
        VK_RWIN,
        VK_CAPITAL,
        VK_NUMLOCK,
        VK_SCROLL,
    }
)


class _KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("vkCode", ctypes.c_uint32),
        ("scanCode", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


def decide_ll_key_action(
    vk: int,
    is_down: bool,
    takeover_active: bool,
    alt_down: bool = False,
    bot_active: bool = False,
) -> tuple[str, bool]:
    """决定 WH_KEYBOARD_LL 低级键盘钩子对当前按键的动作。

    返回 `(action, block_local)`：
        - `"pass_local"`: 放行给本机系统（`block_local=False`）；
        - `"hotkey_f12"`: 接管态或指令操控态下命中 F12 紧急退出/松键热键（`block_local=True`）；
        - `"passthrough_block"`: 接管态下拦截系统键（Win / CapsLock / NumLock / ScrollLock / Alt+Tab）
          并透传给被控机，同时阻断主控机本地触发开始菜单/切换窗口（`block_local=True`）。
    """
    code = int(vk)
    if code == VK_F12 and (takeover_active or bot_active):
        return ("hotkey_f12", True)
    if not takeover_active:
        return ("pass_local", False)
    if code in LL_SYSTEM_PASSTHROUGH_VKS:
        return ("passthrough_block", True)
    if code == VK_TAB and alt_down:
        return ("passthrough_block", True)
    return ("pass_local", False)


def should_block_win32_sysmenu(takeover_enabled: bool, msg: int, wparam: int) -> bool:
    """接管期间拦截本机窗口系统菜单（Alt+Space / F10 / Alt 助记符）。"""
    if not takeover_enabled:
        return False
    if msg == WM_SYSCHAR:
        return True
    if msg == WM_SYSCOMMAND and (int(wparam) & 0xFFF0) == SC_KEYMENU:
        return True
    return False

# 显式 VK 过滤表：左右修饰键 0xA0..0xA5 与普通键分离，排除通用 0x10..0x12 / IME 0xE5 / 鼠标 VK / F9 / F12
EXCLUDED_VKS: frozenset[int] = frozenset(
    {
        0x01,
        0x02,
        0x03,
        0x04,
        0x05,
        0x06,
        0x10,
        0x11,
        0x12,
        VK_F9,
        VK_F12,
        0xE5,
    }
)

PASSTHROUGH_VKS: tuple[int, ...] = tuple(
    vk
    for vk in (
        0x08,
        0x09,
        0x0D,
        0x13,
        0x14,
        0x1B,
        0x20,
        *range(0x21, 0x29),
        0x2C,
        0x2D,
        0x2E,
        *range(0x30, 0x3A),
        *range(0x41, 0x5B),
        0x5B,
        0x5C,
        0x5D,
        *range(0x60, 0x70),
        *range(0x70, 0x7B),
        0x90,
        0x91,
        *range(0xA0, 0xA6),
        *range(0xBA, 0xC1),
        *range(0xDB, 0xE0),
    )
    if vk not in EXCLUDED_VKS
)


def should_block_ime_or_char_msg(msg: int, takeover_active: bool) -> bool:
    """拦截中文输入法组合弹窗消息；接管态额外阻断 WM_CHAR/WM_DEADCHAR，防止打字上屏。"""
    m = int(msg)
    if m in (0x010D, 0x010F, 0x0286):  # WM_IME_STARTCOMPOSITION / COMPOSITION / IME_CHAR
        return True
    if takeover_active and m in (0x0102, 0x0103, 0x0106, 0x0107):  # WM_CHAR / DEADCHAR / SYSCHAR / SYSDEADCHAR
        return True
    return False


def enable_dpi_awareness() -> None:
    """开启 Windows 进程 DPI 感知，防止系统缩放把 1:1 像素画布整体拉糊。"""
    if os.name != "nt":
        return
    try:
        ctypes.WinDLL("shcore").SetProcessDpiAwareness(2)
        return
    except Exception:  # noqa: BLE001
        pass
    try:
        ctypes.WinDLL("user32").SetProcessDPIAware()
    except Exception:  # noqa: BLE001
        pass


def compute_letterbox_rect(
    src_w: int,
    src_h: int,
    win_w: int,
    win_h: int,
    native_1to1: bool = False,
) -> tuple[int, int, int, int]:
    """计算居中渲染区域 (rx, ry, rw, rh)。native_1to1=True 且窗口足够大时 1:1 直贴不缩放。"""
    if src_w <= 0 or src_h <= 0 or win_w <= 0 or win_h <= 0:
        return (0, 0, max(1, src_w), max(1, src_h))
    if native_1to1 and win_w >= src_w and win_h >= src_h:
        rx = (win_w - src_w) // 2
        ry = (win_h - src_h) // 2
        return (rx, ry, src_w, src_h)
    scale = min(float(win_w) / float(src_w), float(win_h) / float(src_h))
    rw = max(1, int(round(src_w * scale)))
    rh = max(1, int(round(src_h * scale)))
    rx = max(0, (win_w - rw) // 2)
    ry = max(0, (win_h - rh) // 2)
    return (rx, ry, rw, rh)


def render_letterbox(
    frame: np.ndarray,
    win_w: int,
    win_h: int,
    native_1to1: bool = False,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """将源帧居中铺到 win_w x win_h 黑边画布上；1:1 尺寸匹配时零插值直贴。"""
    fh, fw = frame.shape[:2]
    if win_w <= 0 or win_h <= 0 or (win_w == fw and win_h == fh):
        return frame.copy(), (0, 0, fw, fh)
    rx, ry, rw, rh = compute_letterbox_rect(fw, fh, win_w, win_h, native_1to1=native_1to1)
    if rw == fw and rh == fh:
        canvas = np.zeros((win_h, win_w, 3), dtype=np.uint8)
        canvas[ry : ry + rh, rx : rx + rw] = frame
        return canvas, (rx, ry, rw, rh)
    interp = cv2.INTER_AREA if (rw < fw or rh < fh) else cv2.INTER_CUBIC
    resized = cv2.resize(frame, (rw, rh), interpolation=interp)
    canvas = np.zeros((win_h, win_w, 3), dtype=np.uint8)
    canvas[ry : ry + rh, rx : rx + rw] = resized
    return canvas, (rx, ry, rw, rh)


def prepare_desktop_preview(
    raw_frame: np.ndarray,
    target_w: int,
    target_h: int,
    crop_rect: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """将完整桌面帧（如 1920x1080）压缩到 target_w x target_h（1366x768）并标出裁剪框。"""
    sh, sw = raw_frame.shape[:2]
    tw = max(1, int(target_w))
    th = max(1, int(target_h))
    if sw == tw and sh == th:
        out = raw_frame.copy()
    else:
        interp = cv2.INTER_LINEAR if (tw < sw or th < sh) else cv2.INTER_CUBIC
        out = cv2.resize(raw_frame, (tw, th), interpolation=interp)

    if crop_rect is not None:
        cx, cy, cw, ch = crop_rect
        if cw > 0 and ch > 0 and (cx > 0 or cy > 0 or cw < sw or ch < sh):
            sx = float(tw) / float(max(1, sw))
            sy = float(th) / float(max(1, sh))
            x0 = max(0, min(tw - 1, int(round(cx * sx))))
            y0 = max(0, min(th - 1, int(round(cy * sy))))
            x1 = max(x0 + 1, min(tw - 1, int(round((cx + cw) * sx))))
            y1 = max(y0 + 1, min(th - 1, int(round((cy + ch) * sy))))
            cv2.rectangle(out, (x0, y0), (x1, y1), (255, 220, 0), 1)
    return out


def _clamp_box_coords(box: Box, frame_w: int, frame_h: int) -> tuple[int, int, int, int] | None:
    """将 Box 边界钳位到画面像素闭区间 `(x0, y0, x1, y1)`，无效时返回 None。"""
    if not box.valid() or frame_w <= 0 or frame_h <= 0:
        return None
    x0 = max(0, min(frame_w - 1, int(box.x)))
    y0 = max(0, min(frame_h - 1, int(box.y)))
    x1 = max(x0, min(frame_w - 1, int(box.x + box.w - 1)))
    y1 = max(y0, min(frame_h - 1, int(box.y + box.h - 1)))
    return (x0, y0, x1, y1)


def draw_minimap_roi_overlay(
    frame_bgr: np.ndarray,
    anchor: UiAnchor | None,
    show_labels: bool = True,
    in_place: bool = False,
    dot_xy: tuple[int, int] | None = None,
    skip_dot_search: bool = False,
) -> np.ndarray:
    """在副本帧（或原地）上实时叠加小地图 UI / 画布 / 地图名 ROI 框及角色黄点绿色粗方框标记。"""
    out = frame_bgr if in_place else frame_bgr.copy()
    if anchor is None or not anchor.found:
        return out

    fh, fw = out.shape[:2]
    if fh <= 0 or fw <= 0:
        return out

    roi_yellow = (0, 255, 255)

    # a) ui_box：统一黄色 BGR (0, 255, 255) 1px 矩形框
    ui_rect = _clamp_box_coords(anchor.ui_box, fw, fh)
    if ui_rect is not None:
        ux0, uy0, ux1, uy1 = ui_rect
        cv2.rectangle(out, (ux0, uy0), (ux1, uy1), roi_yellow, 1)

    # b) canvas_box：统一黄色 BGR (0, 255, 255) 1px 矩形框 + CANVAS 标签 + 黄点绿色粗方框标记
    cb_rect = _clamp_box_coords(anchor.canvas_box, fw, fh)
    if cb_rect is not None:
        cx0, cy0, cx1, cy1 = cb_rect
        cv2.rectangle(out, (cx0, cy0), (cx1, cy1), roi_yellow, 1)
        if show_labels:
            lbl_x = cx0
            lbl_y = cy1 + 11 if (cy1 + 13) < fh else max(10, cy0 - 3)
            cv2.putText(
                out,
                "CANVAS",
                (lbl_x, lbl_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                roi_yellow,
                1,
                cv2.LINE_AA,
            )
        dx_dy: tuple[int, int] | None = None
        if dot_xy is not None:
            dx_dy = (
                max(0, min(fw - 1, cx0 + int(dot_xy[0]))),
                max(0, min(fh - 1, cy0 + int(dot_xy[1]))),
            )
        elif not skip_dot_search:
            inner = frame_bgr[cy0 : cy1 + 1, cx0 : cx1 + 1]
            dot = find_yellow_dot(inner)
            if dot is not None:
                dx_dy = (
                    max(0, min(fw - 1, cx0 + lround_int(dot.x))),
                    max(0, min(fh - 1, cy0 + lround_int(dot.y))),
                )
        if dx_dy is not None:
            dx, dy = dx_dy
            box_pad = 6
            cv2.rectangle(
                out,
                (max(0, dx - box_pad), max(0, dy - box_pad)),
                (min(fw - 1, dx + box_pad), min(fh - 1, dy + box_pad)),
                (0, 255, 0),
                2,
            )

    # c) name_box（w >= 8 and h >= 8）：统一黄色 BGR (0, 255, 255) 框 + NAME 标签 + 实际 OCR 下半行框
    nb = anchor.name_box
    if nb.valid() and nb.w >= 8 and nb.h >= 8:
        nb_rect = _clamp_box_coords(nb, fw, fh)
        if nb_rect is not None:
            nx0, ny0, nx1, ny1 = nb_rect
            cv2.rectangle(out, (nx0, ny0), (nx1, ny1), roi_yellow, 1)
            if show_labels:
                nl_x = min(fw - 36, nx1 + 3) if (nx1 + 38) < fw else nx0
                nl_y = max(10, ny0 + 9)
                cv2.putText(
                    out,
                    "NAME",
                    (nl_x, nl_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.34,
                    roi_yellow,
                    1,
                    cv2.LINE_AA,
                )
            roi_patch = frame_bgr[ny0 : ny1 + 1, nx0 : nx1 + 1]
            rx, ry, rw, rh = clamp_title_roi(roi_patch)
            if rw > 0 and rh > 0:
                clamped_box = Box(nx0 + rx, ny0 + ry, rw, rh)
                ocr_box = UiOffsets.lower_half(clamped_box)
                ocr_rect = _clamp_box_coords(ocr_box, fw, fh)
                if ocr_rect is not None:
                    ox0, oy0, ox1, oy1 = ocr_rect
                    cv2.rectangle(out, (ox0, oy0), (ox1, oy1), roi_yellow, 1)

    return out


def draw_status_bar_roi_overlay(
    frame_bgr: np.ndarray,
    status_reader: StatusBarReader | None,
    status_snap: StatusSnapshot | None = None,
    in_place: bool = False,
) -> np.ndarray:
    """在副本帧（或原地）上仅叠加统一黄色 HP/MP 条 ROI 框（不显示任何文字或数值）。"""
    _ = status_snap
    out = frame_bgr if in_place else frame_bgr.copy()
    if status_reader is None:
        return out

    fh, fw = out.shape[:2]
    if fh <= 0 or fw <= 0:
        return out

    cfg = getattr(status_reader, "cfg", status_reader)
    if hasattr(status_reader, "status_rect"):
        rx, ry, rw, rh = status_reader.status_rect(fw, fh)
    else:
        roi_norm = getattr(cfg, "roi_norm", None)
        if not roi_norm or len(roi_norm) != 4:
            return out
        rx, ry, rw, rh = norm_rect_to_pixels(roi_norm, fw, fh)

    if rw <= 0 or rh <= 0:
        return out

    def _draw_sub(sub_norm, color_bgr: tuple[int, int, int]) -> None:
        if not sub_norm or len(sub_norm) != 4:
            return
        sub_x, sub_y, sw, sh = norm_rect_to_pixels(sub_norm, rw, rh)
        if sw <= 0 or sh <= 0:
            return
        sx = max(0, min(fw - 1, rx + sub_x))
        sy = max(0, min(fh - 1, ry + sub_y))
        sx1 = max(sx, min(fw - 1, rx + sub_x + sw - 1))
        sy1 = max(sy, min(fh - 1, ry + sub_y + sh - 1))
        cv2.rectangle(out, (sx, sy), (sx1, sy1), color_bgr, 2)

    roi_yellow = (0, 255, 255)
    _draw_sub(getattr(cfg, "hp_sub_norm", None), roi_yellow)
    _draw_sub(getattr(cfg, "mp_sub_norm", None), roi_yellow)
    return out


def resolve_effective_facing_dir(
    last_facing_dir: int | None,
    vsnap: VisionSnapshot | None = None,
    default: int = 1,
) -> int:
    """解析角色有效朝向（-1 左 / +1 右）：只看最后一次按下的左/右方向键 `last_facing_dir`，未记录时回退默认值，彻底忽略 YOLO 视觉朝向。"""
    _ = vsnap
    if last_facing_dir in (-1, 1):
        return int(last_facing_dir)
    return -1 if int(default) < 0 else 1


def draw_attack_range_overlay(
    frame_bgr: np.ndarray,
    vsnap: VisionSnapshot | None,
    skills: SkillsProfile | None,
    facing_dir: int | None = None,
    in_place: bool = False,
) -> np.ndarray:
    """在主角色脚底绘制当前主攻技能（single_skill）的攻击范围矩形框（不遮挡文字）。"""
    out = frame_bgr if in_place else frame_bgr.copy()
    if vsnap is None or vsnap.player is None or skills is None:
        return out
    skill = getattr(skills, "single_skill", None)
    if skill is None:
        return out
    fh, fw = out.shape[:2]
    if fh <= 0 or fw <= 0:
        return out

    eff_dir = resolve_effective_facing_dir(facing_dir, vsnap, default=1)
    player = vsnap.player
    px = float(player.x) + float(player.w) * 0.5
    py = float(player.y) + float(player.h)
    dx_lo, dx_hi = skill.horizontal_span(eff_dir)

    x0 = max(0, min(fw - 1, lround_int(px + dx_lo)))
    x1 = max(0, min(fw - 1, lround_int(px + dx_hi)))
    y0 = max(0, min(fh - 1, lround_int(py - float(skill.reach_y_up))))
    y1 = max(0, min(fh - 1, lround_int(py + float(skill.reach_y_down))))
    if x1 <= x0 or y1 <= y0:
        return out

    # 亮橙色 2px 矩形轮廓框（无填充，不遮挡角色与文字）
    cv2.rectangle(out, (x0, y0), (x1, y1), (0, 165, 255), 2)
    return out


def preview_combat_decision(
    vsnap: VisionSnapshot | None,
    skills: SkillsProfile | None,
    last_facing_dir: int | None = None,
) -> str:
    """纯只读战斗决策预览（绝不下发任何键鼠，仅供主 UI 侧边栏观测）。"""
    if vsnap is None or vsnap.player is None:
        return "待检出主角色"
    mobs = list(vsnap.live_mobs or ())
    if not mobs:
        return "只读建议:巡逻寻怪 (视野无怪)"
    if skills is None:
        return f"视野有怪 {len(mobs)} 只 (未加载技能档案)"

    px = float(vsnap.player.cx)
    py = float(vsnap.player.bottom)
    facing_dir: int | None = int(last_facing_dir) if last_facing_dir in (-1, 1) else None

    def _count_hits(spec: SkillSpec) -> int:
        if not spec.enabled:
            return 0
        hits = 0
        for m in mobs:
            if facing_dir is not None:
                in_hit = spec.covers(px, py, facing_dir, m.cx, m.bottom)
            else:
                in_hit = spec.covers(px, py, 1, m.cx, m.bottom) or spec.covers(px, py, -1, m.cx, m.bottom)
            if in_hit:
                hits += 1
        return hits

    aoe = skills.aoe_skill
    n_aoe = _count_hits(aoe)
    if aoe.enabled and n_aoe >= int(aoe.min_targets):
        return f"只读建议:{aoe.key}(AOE 命中{n_aoe})"

    single = skills.single_skill
    n_single = _count_hits(single)
    if single.enabled and n_single >= int(single.min_targets):
        return f"只读建议:{single.key}(单体 命中{n_single})"

    nearest = min(mobs, key=lambda m: abs(float(m.cx) - px) + abs(float(m.bottom) - py))
    ndx = float(nearest.cx) - px
    ndy = float(nearest.bottom) - py
    if abs(ndx) >= abs(ndy):
        dir_hint = "左" if ndx < 0 else "右"
    else:
        dir_hint = "上" if ndy < 0 else "下"
    return f"只读建议:趋近怪({dir_hint}) 共{len(mobs)}只"


_SKIP_PORTAL_PN = frozenset({"sp", "tp", "cab00"})


def classify_map_portals(md: MapData) -> tuple[list[dict], list[dict]]:
    """将地图传送门分类为 `(cross_portals, intra_portals)`，过滤出生点与空目标门。"""
    portals = list(getattr(md, "portal", None) or ())
    by_pn = {str(p.get("pn") or ""): p for p in portals if p.get("pn")}
    map_id = str(getattr(md, "map_id", "") or "")
    cross_portals: list[dict] = []
    intra_portals: list[dict] = []
    for p in portals:
        pn = str(p.get("pn") or "")
        tn = str(p.get("tn") or "").strip()
        if not tn or pn in _SKIP_PORTAL_PN:
            continue
        tm = str(p.get("tm") or "").strip()
        if tm:
            if tm not in ("999999999", map_id):
                cross_portals.append(p)
            elif tn in by_pn:
                intra_portals.append(p)
        else:
            # 无 tm 字段时：若 tn 在本图且非典型跨图边界门则视为图内门
            is_edge_cross = any(pn.startswith(pfx) for pfx in ("west", "east", "north", "south", "out", "in"))
            if tn in by_pn and not is_edge_cross:
                intra_portals.append(p)
            else:
                cross_portals.append(p)
    return cross_portals, intra_portals


def _clip_segment_to_rect(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    rx0: float,
    ry0: float,
    rx1: float,
    ry1: float,
) -> tuple[float, float, float, float] | None:
    """Liang-Barsky 线段矩形精确裁剪，避免端点独立钳制扭曲斜坡。"""
    dx = float(x2) - float(x1)
    dy = float(y2) - float(y1)
    t0 = 0.0
    t1 = 1.0
    for p, q in (
        (-dx, float(x1) - float(rx0)),
        (dx, float(rx1) - float(x1)),
        (-dy, float(y1) - float(ry0)),
        (dy, float(ry1) - float(y1)),
    ):
        if abs(p) < 1e-12:
            if q < 0.0:
                return None
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return None
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return None
                if r < t1:
                    t1 = r
    return (
        float(x1) + t0 * dx,
        float(y1) + t0 * dy,
        float(x1) + t1 * dx,
        float(y1) + t1 * dy,
    )


def _resolve_vr_bounds(md: MapData) -> tuple[float, float, float, float]:
    """解析地图渲染视口边界：VR -> miniMap -> foothold 包围盒兜底。"""
    if int(getattr(md, "vr_bottom", 0)) > int(getattr(md, "vr_top", 0)) and int(getattr(md, "vr_right", 0)) > int(getattr(md, "vr_left", 0)):
        return float(md.vr_left), float(md.vr_top), float(md.vr_right), float(md.vr_bottom)
    ww = float(getattr(md.scale, "world_w", 0.0) or 0.0)
    wh = float(getattr(md.scale, "world_h", 0.0) or 0.0)
    if ww > 1.0 and wh > 1.0:
        cx = float(getattr(md.scale, "center_x", 0.0) or 0.0)
        cy = float(getattr(md.scale, "center_y", 0.0) or 0.0)
        return -cx, -cy, ww - cx, wh - cy
    fhs = getattr(md, "foothold", None) or ()
    xs = [float(v) for seg in fhs if len(seg) >= 4 for v in (seg[0], seg[2])]
    ys = [float(v) for seg in fhs if len(seg) >= 4 for v in (seg[1], seg[3])]
    if xs and ys:
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        mx = max(32.0, (x1 - x0) * 0.05)
        my = max(32.0, (y1 - y0) * 0.05)
        return x0 - mx, y0 - my, x1 + mx, y1 + my
    return -400.0, -300.0, 400.0, 300.0


def count_vr_walkable_segments(md: MapData) -> tuple[int, int]:
    """统计地图 VR 内与全图可行走（非竖直墙）平台线段数 `(in_vr, total)`。"""
    vx0, vy0, vx1, vy1 = _resolve_vr_bounds(md)
    total = 0
    in_vr = 0
    for seg in getattr(md, "foothold", None) or ():
        if len(seg) < 4:
            continue
        x1, y1, x2, y2 = float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
        if abs(x1 - x2) < 1e-3:
            continue
        total += 1
        if _clip_segment_to_rect(x1, y1, x2, y2, vx0, vy0, vx1, vy1) is not None:
            in_vr += 1
    return in_vr, total


def vr_canvas_to_world(
    md: MapData,
    px: float,
    py: float,
    out_w: int = 276,
    out_h: int = 165,
) -> tuple[float, float]:
    """将 VR 地图画布像素坐标 `(px, py)` 反算回地图世界坐标 `(wx, wy)`。"""
    ow = max(64, int(out_w))
    oh = max(48, int(out_h))
    vx0, vy0, vx1, vy1 = _resolve_vr_bounds(md)
    vw = max(1.0, vx1 - vx0)
    vh = max(1.0, vy1 - vy0)
    pad = 6.0
    scale = min((float(ow) - 2.0 * pad) / vw, (float(oh) - 2.0 * pad) / vh)
    ox = (float(ow) - vw * scale) * 0.5
    oy = (float(oh) - vh * scale) * 0.5
    inv_scale = 1.0 / max(scale, 1e-9)
    wx = vx0 + (float(px) - ox) * inv_scale
    wy = vy0 + (float(py) - oy) * inv_scale
    return (wx, wy)


def pick_safe_zone_from_vr_click(
    md: MapData | None,
    graph: PlatformGraph | None,
    px: float,
    py: float,
    out_w: int = 276,
    out_h: int = 165,
) -> tuple[str, int, float] | None:
    """根据 VR 地图画布点击像素反算世界坐标，匹配最近平台并返回 `(map_id, plat_id, safe_x)`。"""
    if md is None:
        return None
    g = graph if graph is not None else PlatformGraph.build(md)
    if g is None or not g.platforms:
        return None
    wx, wy = vr_canvas_to_world(md, px, py, out_w=out_w, out_h=out_h)

    def _plat_dist(p: Any) -> float:
        cx = min(max(wx, float(p.x_min)), float(p.x_max))
        cy = float(p.y_near(cx))
        return math.hypot(wx - cx, wy - cy)

    best_plat = min(g.platforms, key=_plat_dist)
    margin = min(14.0, max(2.0, float(best_plat.width) * 0.15))
    safe_x = float(best_plat.clamp_x(wx, margin=margin))
    return (str(getattr(md, "map_id", "") or ""), int(best_plat.id), safe_x)


def render_map_json_vr(
    md: MapData,
    world_xy: tuple[float, float] | None = None,
    feet_offset: float = 0.0,
    highlight_segments: list[list[float]] | None = None,
    out_w: int = 276,
    out_h: int = 165,
    base_img: np.ndarray | None = None,
    safe_zone_segments: list[list[float]] | None = None,
    safe_zone_xy: tuple[float, float] | None = None,
    highlight_plat_id: int | None = None,
    highlight_rope: Any = None,
    on_rope: bool = False,
) -> np.ndarray:
    """仅渲染地图 JSON 的 VR 区域结构图（平台/梯子/绳索/跨图门/图内门/人物黄点）。"""
    ow = max(64, int(out_w))
    oh = max(48, int(out_h))
    vx0, vy0, vx1, vy1 = _resolve_vr_bounds(md)

    vw = max(1.0, vx1 - vx0)
    vh = max(1.0, vy1 - vy0)
    pad = 6.0
    scale = min((float(ow) - 2.0 * pad) / vw, (float(oh) - 2.0 * pad) / vh)
    ox = (float(ow) - vw * scale) * 0.5
    oy = (float(oh) - vh * scale) * 0.5

    def _to_px(wx: float, wy: float) -> tuple[int, int]:
        px = int(round(ox + (float(wx) - vx0) * scale))
        py = int(round(oy + (float(wy) - vy0) * scale))
        return max(0, min(ow - 1, px)), max(0, min(oh - 1, py))

    def _in_vr(wx: float, wy: float) -> bool:
        return (vx0 <= float(wx) <= vx1) and (vy0 <= float(wy) <= vy1)

    bx0, by0 = _to_px(vx0, vy0)
    bx1, by1 = _to_px(vx1, vy1)
    min_dim = min(ow, oh)
    ladder_thick = 2 if min_dim >= 210 else 1
    hl_thick = 3 if min_dim >= 210 else 2
    r_port = max(3, min(5, int(round(min_dim / 52.0))))
    r_dot = max(4, min(6, int(round(min_dim / 42.0))))

    if base_img is not None and base_img.shape[:2] == (oh, ow):
        img = base_img.copy()
    else:
        img = np.full((oh, ow, 3), (23, 17, 13), dtype=np.uint8)  # #0d1117 BGR
        cv2.rectangle(img, (bx0, by0), (bx1, by1), (60, 68, 78), 1)

        cross_p, intra_p = classify_map_portals(md)
        by_pn = {str(p.get("pn") or ""): p for p in (getattr(md, "portal", None) or ()) if p.get("pn")}

        # 0. 图内门配对连线放最底层，避免遮挡平台
        for p in intra_p:
            px, py = float(p.get("x", 0.0)), float(p.get("y", 0.0))
            if not _in_vr(px, py):
                continue
            tn = str(p.get("tn") or "").strip()
            dst = by_pn.get(tn)
            if dst is not None:
                dx, dy = float(dst.get("x", 0.0)), float(dst.get("y", 0.0))
                if _in_vr(dx, dy):
                    cv2.line(img, _to_px(px, py), _to_px(dx, dy), (0, 105, 135), 1)

        # 1. 平台（仅 VR 内：先画竖直墙，再画可行走水平/斜坡平台）
        walkables: list[tuple[float, float, float, float]] = []
        for seg in getattr(md, "foothold", None) or ():
            if len(seg) < 4:
                continue
            clipped = _clip_segment_to_rect(
                float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3]),
                vx0, vy0, vx1, vy1,
            )
            if clipped is None:
                continue
            cx1, cy1, cx2, cy2 = clipped
            if abs(cx1 - cx2) < 1e-3:
                cv2.line(img, _to_px(cx1, cy1), _to_px(cx2, cy2), (105, 115, 125), 1)
            else:
                walkables.append(clipped)

        for cx1, cy1, cx2, cy2 in walkables:
            p1 = _to_px(cx1, cy1)
            p2 = _to_px(cx2, cy2)
            if p1 == p2:
                # 防止短平台在低缩放下坍缩成 1px 点
                p2 = (min(bx1, p1[0] + 1), p1[1])
            cv2.line(img, p1, p2, (240, 240, 240), 1)

        # 2. 绳索 / 梯子（仅 VR 内，统一绿色）
        for r in getattr(md, "ladder_rope", None) or ():
            rx = float(r.get("x", 0.0))
            ry1, ry2 = float(r.get("y1", 0.0)), float(r.get("y2", 0.0))
            clipped = _clip_segment_to_rect(rx, ry1, rx, ry2, vx0, vy0, vx1, vy1)
            if clipped is None:
                continue
            cv2.line(
                img,
                _to_px(clipped[0], clipped[1]),
                _to_px(clipped[2], clipped[3]),
                (60, 220, 80),
                ladder_thick,
            )

        # 3. 跨图门与图内门（仅 VR 内）
        for p in intra_p:
            px, py = float(p.get("x", 0.0)), float(p.get("y", 0.0))
            if not _in_vr(px, py):
                continue
            cv2.circle(img, _to_px(px, py), r_port, (0, 255, 255), 1)

        for p in cross_p:
            px, py = float(p.get("x", 0.0)), float(p.get("y", 0.0))
            if not _in_vr(px, py):
                continue
            c = _to_px(px, py)
            cv2.circle(img, c, r_port, (255, 140, 0), -1)
            cv2.circle(img, c, r_port, (240, 240, 240), 1)

    # 4. 当前脚下高亮平台（紫色粗线，并可选标注 P#id）
    if highlight_segments:
        hl_pts_x: list[int] = []
        hl_pts_y: list[int] = []
        for seg in highlight_segments:
            if len(seg) < 4:
                continue
            clipped = _clip_segment_to_rect(
                float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3]),
                vx0, vy0, vx1, vy1,
            )
            if clipped is None:
                continue
            p1 = _to_px(clipped[0], clipped[1])
            p2 = _to_px(clipped[2], clipped[3])
            if p1 == p2:
                p2 = (min(bx1, p1[0] + 2), p1[1])
            cv2.line(img, p1, p2, (220, 80, 220), hl_thick + 1)
            hl_pts_x.extend((p1[0], p2[0]))
            hl_pts_y.extend((p1[1], p2[1]))
        if highlight_plat_id is not None and hl_pts_x and hl_pts_y:
            lbl_x = max(2, min(ow - 34, min(hl_pts_x)))
            lbl_y = max(11, min(hl_pts_y) - 4)
            cv2.putText(
                img,
                f"P#{int(highlight_plat_id)}",
                (lbl_x, lbl_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (220, 80, 220),
                1,
                cv2.LINE_AA,
            )

    # 4.5 安全区绿色高亮平台与标签
    if safe_zone_segments:
        safe_pts_x: list[int] = []
        safe_pts_y: list[int] = []
        for seg in safe_zone_segments:
            if len(seg) < 4:
                continue
            clipped = _clip_segment_to_rect(
                float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3]),
                vx0, vy0, vx1, vy1,
            )
            if clipped is None:
                continue
            p1 = _to_px(clipped[0], clipped[1])
            p2 = _to_px(clipped[2], clipped[3])
            if p1 == p2:
                p2 = (min(bx1, p1[0] + 2), p1[1])
            cv2.line(img, p1, p2, (60, 235, 80), hl_thick + 1)
            safe_pts_x.extend((p1[0], p2[0]))
            safe_pts_y.extend((p1[1], p2[1]))
        if safe_pts_x and safe_pts_y:
            sx0 = max(1, min(safe_pts_x) - 4)
            sy0 = max(1, min(safe_pts_y) - 6)
            sx1 = min(ow - 2, max(safe_pts_x) + 4)
            sy1 = min(oh - 2, max(safe_pts_y) + 6)
            cv2.rectangle(img, (sx0, sy0), (sx1, sy1), (60, 235, 80), 1)
            lbl_y = max(11, sy0 - 3)
            lbl_x = max(2, min(ow - 34, sx0))
            cv2.putText(
                img,
                "SAFE",
                (lbl_x, lbl_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (80, 255, 100),
                1,
                cv2.LINE_AA,
            )
    if safe_zone_xy is not None:
        swx, swy = float(safe_zone_xy[0]), float(safe_zone_xy[1])
        spt = _to_px(max(vx0, min(vx1, swx)), max(vy0, min(vy1, swy)))
        cv2.circle(img, spt, max(3, r_dot - 1), (60, 235, 80), -1)
        cv2.circle(img, spt, max(3, r_dot - 1), (20, 60, 20), 1)

    # 4.8 当前所在或临近绳索高亮（醒目的亮品红/亮紫色粗线）
    if highlight_rope is not None:
        rx = ry1 = ry2 = None
        if isinstance(highlight_rope, dict):
            if "x" in highlight_rope and "y1" in highlight_rope and "y2" in highlight_rope:
                rx = float(highlight_rope["x"])
                ry1 = float(highlight_rope["y1"])
                ry2 = float(highlight_rope["y2"])
        elif isinstance(highlight_rope, (tuple, list)) and len(highlight_rope) >= 3:
            rx = float(highlight_rope[0])
            ry1 = float(highlight_rope[1])
            ry2 = float(highlight_rope[2])
        elif hasattr(highlight_rope, "x") and hasattr(highlight_rope, "y1") and hasattr(highlight_rope, "y2"):
            rx = float(highlight_rope.x)
            ry1 = float(highlight_rope.y1)
            ry2 = float(highlight_rope.y2)
        if rx is not None and ry1 is not None and ry2 is not None:
            clipped_r = _clip_segment_to_rect(rx, ry1, rx, ry2, vx0, vy0, vx1, vy1)
            if clipped_r is not None:
                rp1 = _to_px(clipped_r[0], clipped_r[1])
                rp2 = _to_px(clipped_r[2], clipped_r[3])
                if rp1 == rp2:
                    rp2 = (rp1[0], min(by1, rp1[1] + 2))
                rope_col = (220, 80, 220)
                rope_thick = hl_thick + 2 if on_rope else hl_thick + 1
                cv2.line(img, rp1, rp2, rope_col, rope_thick)
                cv2.circle(img, rp1, max(2, r_port - 1), rope_col, -1)
                cv2.circle(img, rp2, max(2, r_port - 1), rope_col, -1)
                if on_rope:
                    lbl_rx = max(2, min(ow - 38, rp1[0] + 4))
                    lbl_ry = max(11, min(rp1[1], rp2[1]) + 10)
                    cv2.putText(
                        img,
                        "ROPE",
                        (lbl_rx, lbl_ry),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.35,
                        rope_col,
                        1,
                        cv2.LINE_AA,
                    )

    # 5. 人物黄点
    if world_xy is not None:
        wx, wy = float(world_xy[0]), float(world_xy[1]) + float(feet_offset)
        pt = _to_px(max(vx0, min(vx1, wx)), max(vy0, min(vy1, wy)))
        cv2.circle(img, pt, r_dot, (0, 255, 255), -1)
        cv2.circle(img, pt, r_dot, (20, 20, 20), 1)

    return img


class TakeoverController:
    """无 GUI 依赖的接管状态控制器（点击画面内接管 / 点击画面外、失焦、F12 全松键）。"""

    def __init__(
        self,
        mc: ManualControl,
        allow_takeover: bool = True,
        on_reason: Callable[[str, bool], None] | None = None,
    ) -> None:
        self.mc = mc
        self.allow_takeover = bool(allow_takeover)
        self._lock = threading.Lock()
        self._on_reason = on_reason
        self.last_reason = "init"

    @staticmethod
    def is_point_in_rect(
        x: float, y: float, rect: tuple[float, float, float, float]
    ) -> bool:
        rx, ry, rw, rh = rect
        return rw > 0 and rh > 0 and (rx <= x < rx + rw) and (ry <= y < ry + rh)

    def _notify(self, reason: str, active: bool) -> None:
        self.last_reason = reason
        if self._on_reason is not None:
            try:
                self._on_reason(reason, active)
            except Exception:  # noqa: BLE001
                pass

    def start_takeover(self, reason: str = "click_inside") -> bool:
        with self._lock:
            if not self.allow_takeover:
                self._notify("takeover_disabled", False)
                return False
            if self.mc.enabled:
                return True
            ok = self.mc.enable()
            self._notify(reason if ok else "hid_unavailable", ok)
            return ok

    def cancel_takeover(self, reason: str = "manual_exit") -> None:
        with self._lock:
            was = self.mc.enabled
            self.mc.disable()
            if was or reason in ("emergency_release", "shutdown"):
                if self.mc.hid is not None:
                    try:
                        self.mc.hid.release_all()
                    except Exception:  # noqa: BLE001
                        pass
                self._notify(reason, False)

    def handle_canvas_click(
        self,
        x: float,
        y: float,
        content_rect: tuple[float, float, float, float],
        button: str = "left",
        down: bool = True,
    ) -> bool:
        """处理视频画布点击：点在视频有效区内即开启接管，点在黑边区外立即取消接管。"""
        in_video = self.is_point_in_rect(x, y, content_rect)
        if not in_video:
            self.cancel_takeover("click_outside_video")
            return False

        was_enabled = self.mc.enabled
        if not was_enabled:
            if down and button in ("left", "right", "middle"):
                ok = self.start_takeover("click_inside_canvas")
                if ok:
                    self.mc.on_motion(x, y, content_rect=content_rect)
                return ok
            return False

        self.mc.on_motion(x, y, content_rect=content_rect)
        self.mc.on_button(button, down)
        return True

    def handle_outside_click(self, reason: str = "click_outside_ui") -> None:
        """点击右侧面板/按钮/其他控件时立即取消接管并全部松键。"""
        self.cancel_takeover(reason)

    def handle_focus_loss(self) -> None:
        """窗口失焦时立即取消接管并全部松键。"""
        if self.mc.enabled:
            self.cancel_takeover("focus_loss")

    def toggle_hotkey(self) -> bool:
        """F12 热键切换接管。"""
        if self.mc.enabled:
            self.cancel_takeover("hotkey_f12")
            return False
        return self.start_takeover("hotkey_f12")

    def shutdown(self) -> None:
        """关闭或异常退出时强制全松键。"""
        self.cancel_takeover("shutdown")


class MainWindow:
    """基于 Tkinter 的桌面主 UI 框架（左侧常驻画面 + 右侧控制与 M2~M5 插槽看板）。"""

    MODULE_SLOTS = ("map", "navigation", "vision", "combat")

    def __init__(
        self,
        hub: FrameHub,
        mc: ManualControl,
        hid: HidBackend | None,
        latency_cfg: dict | None = None,
        crop_right: int = 0,
        allow_takeover: bool = True,
        title: str = WIN_TITLE,
        crop_left: int = 0,
        crop_top: int = 0,
        crop_bottom: int = 0,
        initial_view_mode: str = "desktop",
        minimap_locator: MinimapUiLocator | None = None,
        show_minimap_roi: bool = False,
        map_index: MapNameIndex | None = None,
        ocr_worker: OcrWorker | None = None,
        status_bar_reader: StatusBarReader | None = None,
        vision_pipeline: HybridVisionPipeline | None = None,
        show_vision_overlay: bool = True,
        maps_dir: str | Path | None = None,
        nav_offset_seed: float = 104.0,
        skills_profile: SkillsProfile | None = None,
        physics_model: PhysicsModel | None = None,
        algo_max_fps: float = 30.0,
        minimap_max_fps: float = 30.0,
        minimap_tracker: MinimapTracker | None = None,
        config_path: str | Path | None = None,
        allow_bot_control: bool = True,
        hid_lock: threading.RLock | None = None,
    ) -> None:
        self.hub = hub
        self.mc = mc
        self.hid = hid
        self.latency_cfg = dict(latency_cfg or {})
        self._game_w = int(mc.game_w)
        self._game_h = int(mc.game_h)
        self._desktop_w = int(mc.hid_w)
        self._desktop_h = int(mc.hid_h)
        self._crop_left = max(0, int(crop_left))
        self._crop_top = max(0, int(crop_top))
        self.crop_right = max(0, int(crop_right))
        self._crop_bottom = max(0, int(crop_bottom))
        self.title = title
        self.ctrl = TakeoverController(
            mc,
            allow_takeover=allow_takeover,
            on_reason=self._on_takeover_state_changed,
        )

        self._config_path: str | Path | None = config_path
        self._show_minimap_roi: bool = bool(show_minimap_roi)
        self._last_ui_anchor: UiAnchor | None = None
        self._last_loc_snap: LocalizationSnapshot | None = None
        self._var_roi_btn = None
        self._ocr_worker: OcrWorker | None = ocr_worker
        self._status_bar_reader: StatusBarReader | None = status_bar_reader
        self._last_dot_xy: tuple[int, int] | None = None
        self._last_status_t: float = 0.0
        self._vision_pipeline: HybridVisionPipeline | None = vision_pipeline
        self._show_vision_overlay: bool = bool(show_vision_overlay)
        self._last_vision_snap: VisionSnapshot | None = None
        self._last_facing_dir: int | None = None
        self._var_vision_btn = None
        self._overlay_lock = threading.Lock()
        self._bg_anchor: UiAnchor | None = None
        self._bg_dot_xy: tuple[int, int] | None = None
        self._bg_vision_snap: VisionSnapshot | None = None
        self._bg_status_snap: StatusSnapshot | None = None
        self._analysis_thread: threading.Thread | None = None
        self._maps_dir: str = str(maps_dir) if maps_dir is not None else ""
        self._nav_offset_seed: float = float(nav_offset_seed)
        self._skills_profile: SkillsProfile | None = skills_profile
        self._physics_model: PhysicsModel | None = physics_model
        self._map_id_hint: str = ""
        self._plat_graph: PlatformGraph | None = None
        self._plat_locator: PlatformLocator | None = None
        self._rope_stabilizer: RopeStabilizer = RopeStabilizer()
        self._plat_map_id: str = ""
        self._last_world_xy: tuple[float, float] | None = None
        self._map_vr_base_key: tuple[str, int, int] = ("", 0, 0)
        self._map_vr_base_img: np.ndarray | None = None
        self._bg_map_vr_img: np.ndarray | None = None
        self._bg_map_vr_seq: int = 0
        self._last_pasted_vr_seq: int = -1
        self._map_vr_render_key: tuple | None = None
        self._map_vr_size: tuple[int, int] = (396, 220)
        self._map_vr_title_text: str = "地图 JSON (VR区域)"
        self._var_vr_title = None
        self._map_vr_photo = None
        self._map_vr_photo_size: tuple[int, int] = (0, 0)
        self._map_vr_canvas = None
        self._map_vr_img_id = None
        self._safe_zone: tuple[str, int, float] | None = None
        self._combat_engine = None
        self._algo_max_fps: float = max(1.0, min(30.0, float(algo_max_fps)))
        self._minimap_max_fps: float = max(1.0, min(30.0, float(minimap_max_fps)))
        self._minimap_min_interval_s: float = 1.0 / self._minimap_max_fps
        self._last_minimap_t: float = -1e9
        self._last_draw_t: float = 0.0

        self._minimap_tracker: MinimapTracker | None = minimap_tracker
        if self._minimap_tracker is None:
            try:
                self._minimap_tracker = MinimapTracker.from_config(
                    self._config_path,
                    ocr_worker=self._ocr_worker,
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("MinimapTracker 初始化失败，已降级关闭小地图追踪: %s", exc)
                self._minimap_tracker = None
        if self._minimap_tracker is not None:
            if minimap_locator is not None:
                self._minimap_tracker.ui_locator = minimap_locator
            if map_index is not None:
                self._minimap_tracker.name_index = map_index
            if self._maps_dir:
                self._minimap_tracker.map_dir = self._maps_dir
            if self._ocr_worker is not None and self._minimap_tracker.ocr_worker is None:
                self._minimap_tracker.ocr_worker = self._ocr_worker
            self._minimap_tracker.register_map_change_hook(self._on_tracker_map_changed)
            if self._minimap_tracker.map_data is not None:
                self._on_tracker_map_changed(self._minimap_tracker.map_data)

        self._stop = threading.Event()
        self._cur: tuple[int, int] | None = None
        self._content_rect: tuple[int, int, int, int] = (0, 0, self._game_w, self._game_h)
        self._disp_frames = 0
        self._disp_times: deque[float] = deque(maxlen=60)
        self._t_start = time.monotonic()
        self._photo = None
        self._photo_size: tuple[int, int] = (0, 0)
        self._last_sidebar_t: float = 0.0
        self._img_id = None
        self._last_render_sig: tuple | None = None
        self._native_1to1: bool = True
        self._last_scale: float = 1.0
        self._last_snapshot_msg: str = ""
        self._var_view_btn = None
        self._pick_window_mode: bool = False
        self._align_busy: bool = False
        self._last_pick_move_t: float = 0.0
        self._pick_hid_res_synced: bool = False
        self._var_align_btn = None
        self._var_snap = None
        self._var_cap = None
        self._latency_tested_once: bool = False
        self._latency_testing: bool = False
        init_e2e = float(self.latency_cfg.get("e2e_latency_ms", 0.0) or 0.0)
        self._latency_btn_label: str = (
            f"测延迟 ({init_e2e:.1f}ms)" if init_e2e > 0.0 else "测延迟 (趴下)"
        )
        self._var_latency_btn = None
        self._btn_latency = None
        self._rec_lock = threading.Lock()
        self._rec_writer: cv2.VideoWriter | None = None
        self._rec_path: Path | None = None
        self._rec_fps: float = 30.0
        self._rec_min_interval_s: float = 1.0 / 30.0
        self._rec_last_write_t: float = -1e9
        self._rec_frames: int = 0
        self._rec_size: tuple[int, int] = (self._game_w, self._game_h)
        self._rec_codec: str = ""
        self._rec_out_dir: Path | None = None
        self._last_disp_frame: np.ndarray | None = None
        self._var_rec_btn = None
        self._btn_rec = None
        if (self._desktop_w, self._desktop_h) == (self._game_w, self._game_h):
            self._view_mode = "game"
        elif initial_view_mode in ("desktop", "game"):
            self._view_mode = initial_view_mode
        else:
            self._view_mode = "desktop"
        self._module_slots: dict[str, str] = {
            "map": "未加载 (M2 预留)",
            "navigation": "未加载 (M3 预留)",
            "vision": "未加载 (M4 预留)",
            "combat": "未加载 (M5 预留)",
        }

        self._root = None
        self._canvas = None
        self._poller: KeyboardPoller | None = None
        self._user32 = ctypes.WinDLL("user32", use_last_error=True) if os.name == "nt" else None
        if self._user32 is not None:
            try:
                self._user32.GetForegroundWindow.argtypes = []
                self._user32.GetForegroundWindow.restype = ctypes.c_void_p
                self._user32.GetParent.argtypes = [ctypes.c_void_p]
                self._user32.GetParent.restype = ctypes.c_void_p
                self._user32.GetAncestor.argtypes = [ctypes.c_void_p, ctypes.c_uint]
                self._user32.GetAncestor.restype = ctypes.c_void_p
                self._user32.GetWindowTextLengthW.argtypes = [ctypes.c_void_p]
                self._user32.GetWindowTextLengthW.restype = ctypes.c_int
                self._user32.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
                self._user32.GetWindowTextW.restype = ctypes.c_int
                self._user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
                self._user32.GetAsyncKeyState.restype = ctypes.c_short
            except Exception:  # noqa: BLE001
                pass
        self._prev_f9 = False
        self._prev_f12 = False
        self._hwnd = None
        self._old_wndproc = None
        self._wndproc_cb = None
        self._ll_hook = None
        self._ll_hook_cb = None
        self._ll_down_vks: set[int] = set()
        self._ll_lock = threading.Lock()
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True) if os.name == "nt" else None

        self._hid_lock: threading.RLock = (
            hid_lock
            if hid_lock is not None
            else (getattr(hid, "_lock", None) or threading.RLock())
        )
        keymap: dict[str, str] = {}
        try:
            from common.config import hid_section

            keymap = dict(hid_section(self._config_path).get("keymap") or {})
        except Exception:  # noqa: BLE001
            keymap = {}
        self._live_controller = UiLiveController(
            hid=hid,
            hid_lock=self._hid_lock,
            keymap=keymap,
            physics=self._physics_model,
            latency_cfg=self.latency_cfg,
            allow_bot_control=allow_bot_control,
            skills_profile=self._skills_profile,
        )
        self._var_bot_status = None
        self._var_bot_btn = None
        self._var_combat_btn = None
        self._btn_combat = None
        self._last_combat_btn_busy: bool | None = None

        self.set_view_mode(self._view_mode)
        self._live_controller._stop_reason = ""

    @property
    def safe_zone(self) -> tuple[str, int, float] | None:
        return self._safe_zone

    def set_combat_engine(self, engine) -> None:
        """绑定 CombatEngine 并在已有安全区时同步。"""
        self._combat_engine = engine
        self._live_controller.attach_combat_engine(engine)
        if engine is not None and self._safe_zone is not None and hasattr(engine, "set_safe_zone"):
            mid, pid, sx = self._safe_zone
            engine.set_safe_zone(pid, sx, map_id=mid)

    def set_safe_zone(self, map_id: str, plat_id: int, safe_x: float) -> tuple[str, int, float]:
        """设置当前安全区 `(map_id, plat_id, safe_x)`，刷新 VR 地图并同步至控制器与战斗引擎。"""
        sz = (str(map_id), int(plat_id), float(safe_x))
        self._safe_zone = sz
        self._map_vr_render_key = None
        self._live_controller.set_safe_zone(sz[0], sz[1], sz[2])
        if self._combat_engine is not None and hasattr(self._combat_engine, "set_safe_zone"):
            self._combat_engine.set_safe_zone(sz[1], sz[2], map_id=sz[0])
        self._last_snapshot_msg = f"已设安全区: P#{sz[1]} x={sz[2]:.0f}"
        return sz

    def clear_safe_zone(self) -> None:
        """清除当前安全区并同步通知控制器与战斗引擎。"""
        self._safe_zone = None
        self._map_vr_render_key = None
        self._live_controller.clear_safe_zone()
        if self._combat_engine is not None and hasattr(self._combat_engine, "clear_safe_zone"):
            self._combat_engine.clear_safe_zone()
        self._last_snapshot_msg = "已清除安全区"

    def handle_map_vr_click(self, px: float, py: float) -> tuple[str, int, float] | None:
        """响应 VR 地图画布左键点击：匹配最近平台并设为当前安全区。"""
        tracker = self._minimap_tracker
        md_cur = tracker.map_data if tracker is not None else None
        if md_cur is None:
            return None
        vr_w, vr_h = self._map_vr_size
        picked = pick_safe_zone_from_vr_click(
            md_cur,
            self._plat_graph,
            px,
            py,
            out_w=vr_w,
            out_h=vr_h,
        )
        if picked is None:
            return None
        return self.set_safe_zone(picked[0], picked[1], picked[2])

    def _bot_button_text(self) -> str:
        return (
            "允许指令操控: 开"
            if self._live_controller.bot_control_enabled
            else "允许指令操控"
        )

    def reload_user_settings(self) -> bool:
        """从磁盘热重载按键映射、技能/吃药/Buff 档案与物理属性，立即生效。"""
        try:
            from common.config import DEFAULT_CONFIG, hid_section, load_config
            from common.physics_profile import DEFAULT_PROFILE, load_physics_profile

            cfg_p = self._config_path if self._config_path is not None else DEFAULT_CONFIG
            cfg = load_config(cfg_p)
            keymap = dict(hid_section(cfg_p).get("keymap") or {})
            skills_rel = (cfg.get("combat") or {}).get("skills_profile_path")
            self._skills_profile = load_skills_profile(skills_rel or DEFAULT_SKILLS_PROFILE)
            self._live_controller.reload_keymap(keymap)
            self._live_controller.set_skills_profile(self._skills_profile)

            phys_rel = (cfg.get("navigation") or {}).get("physics_profile_path")
            phys_prof = load_physics_profile(phys_rel or DEFAULT_PROFILE)
            self._physics_model = PhysicsModel.from_profile(
                phys_prof,
                bot_config=cfg,
                config_path=cfg_p,
            )
            if hasattr(self._live_controller, "set_physics_model"):
                self._live_controller.set_physics_model(self._physics_model)
            tracker = self._minimap_tracker
            md_cur = tracker.map_data if tracker is not None else None
            if md_cur is not None:
                self._plat_graph = PlatformGraph.build(md_cur, physics=self._physics_model)
                self._plat_map_id = str(md_cur.map_id)
                self._map_vr_base_key = ("", 0, 0)
            else:
                self._plat_graph = None
            self._last_snapshot_msg = "设置已保存并热重载"
            return True
        except Exception as exc:  # noqa: BLE001
            log.warning("热重载用户设置失败: %s", exc)
            self._last_snapshot_msg = f"设置热重载失败: {exc}"
            return False

    def open_settings_dialog(self) -> None:
        """先取消手动接管，再弹出按键/吃药/Buff/物理属性设置模态框。"""
        self.ctrl.cancel_takeover("open_settings")
        if self._root is None:
            return
        from common.config import DEFAULT_CONFIG, load_config
        from common.physics_profile import DEFAULT_PROFILE
        from ui.settings_dialog import SettingsDialog

        cfg_p = self._config_path if self._config_path is not None else DEFAULT_CONFIG
        skills_p: str | Path = DEFAULT_SKILLS_PROFILE
        phys_p: str | Path = DEFAULT_PROFILE
        try:
            cfg = load_config(cfg_p)
            rel = (cfg.get("combat") or {}).get("skills_profile_path")
            if rel:
                skills_p = rel
            p_rel = (cfg.get("navigation") or {}).get("physics_profile_path")
            if p_rel:
                phys_p = p_rel
        except Exception:  # noqa: BLE001
            pass
        SettingsDialog(
            self._root,
            bot_cfg_path=cfg_p,
            skills_cfg_path=skills_p,
            physics_cfg_path=phys_p,
            on_saved=lambda _km, _prof: self.reload_user_settings(),
        )

    def toggle_bot_control(self) -> bool:
        """切换同进程实时指令操控授权。"""
        enabled = self._live_controller.set_enabled(
            not self._live_controller.bot_control_enabled
        )
        if enabled:
            self._install_ll_keyboard_hook()
        elif not self.mc.enabled:
            self._uninstall_ll_keyboard_hook()
        if self._var_bot_status is not None:
            self._var_bot_status.set(self._live_controller.status_text())
        if self._var_bot_btn is not None:
            self._var_bot_btn.set(self._bot_button_text())
        return enabled

    def _is_combat_or_takeover_active(self) -> bool:
        return bool(
            self._live_controller.combat_busy
            or self._live_controller.nav_busy
            or self.mc.enabled
        )

    def _combat_button_style(self) -> tuple[str, str, str]:
        """返回挂机二态切换按钮 `(文案, 背景色, 按下背景色)`。"""
        if self._is_combat_or_takeover_active():
            return ("停止挂机", "#b62324", "#d12f30")
        return ("开始挂机", "#238636", "#2ea043")

    def _sync_combat_btn_ui(self, force: bool = False) -> None:
        busy = self._is_combat_or_takeover_active()
        if not force and self._last_combat_btn_busy is busy:
            return
        self._last_combat_btn_busy = busy
        text, bg, abg = self._combat_button_style()
        if self._var_combat_btn is not None:
            try:
                self._var_combat_btn.set(text)
            except Exception:  # noqa: BLE001
                pass
        if self._btn_combat is not None:
            try:
                self._btn_combat.configure(bg=bg, activebackground=abg)
            except Exception:  # noqa: BLE001
                pass

    def toggle_combat(self) -> bool:
        """切换持续自动挂机打怪状态：未挂机则启动；挂机中或接管中点击即停机 + 退出接管 + 紧急全松键。"""
        if self._is_combat_or_takeover_active():
            self.stop_bot_and_release("ui_combat_stop")
            self._last_snapshot_msg = "已停止挂机并全松键"
        else:
            tracker = self._minimap_tracker
            md_cur = tracker.map_data if tracker is not None else None
            res = self._live_controller.start_combat(
                map_data=md_cur,
                loc=self._last_loc_snap,
                duration_s=0.0,
                view_mode=self._view_mode,
                takeover_active=bool(self.mc.enabled),
                cmd_id="ui_combat_start",
            )
            if res.get("ok"):
                self._install_ll_keyboard_hook()
                self._last_snapshot_msg = "自动挂机已启动"
            else:
                self._last_snapshot_msg = f"开始挂机失败: {res.get('reason', 'unknown')}"

        self._sync_combat_btn_ui(force=True)
        if self._var_snap is not None:
            self._var_snap.set(self._last_snapshot_msg)
        return bool(self._live_controller.combat_busy)

    def stop_bot_and_release(self, reason: str = "ui_stop_and_release") -> None:
        """立即中止动作、退出接管并释放全部按键（保持指令操控授权不变）。"""
        try:
            self._live_controller.emergency_stop(reason)
            self.ctrl.cancel_takeover(reason)
        finally:
            if self.hid is not None:
                try:
                    self.hid.release_all()
                except Exception:  # noqa: BLE001
                    pass
            self._sync_combat_btn_ui(force=True)
            if self._var_bot_status is not None:
                self._var_bot_status.set(self._live_controller.status_text())

    def _emergency_stop_all(self, reason: str = "emergency_release") -> None:
        """统一急停：直接委托 stop_bot_and_release 停控、退接管并全松键。"""
        self.stop_bot_and_release(reason)

    def _persist_latency_results(self, latency_ms: float, obs_lag_sec: float) -> None:
        """将实测端到端延迟写回 bot_config.json（保持 armed=false）与 physics_profile.json。"""
        import json

        from common.config import DEFAULT_CONFIG

        cfg_path = (
            Path(self._config_path)
            if self._config_path is not None and str(self._config_path).strip()
            else Path(DEFAULT_CONFIG)
        )
        phys_rel: str | Path = "config/physics_profile.json"
        if cfg_path.is_file():
            try:
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
                lat = data.get("latency")
                if not isinstance(lat, dict):
                    lat = {}
                    data["latency"] = lat
                lat["e2e_latency_ms"] = round(float(latency_ms), 1)
                lat["measurement_method"] = "single_crouch_60fps"
                lat["measured_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                hid_sec = data.get("hid")
                if isinstance(hid_sec, dict):
                    hid_sec["armed"] = False
                nav_sec = data.get("navigation")
                if isinstance(nav_sec, dict) and nav_sec.get("physics_profile_path"):
                    phys_rel = str(nav_sec["physics_profile_path"])
                tmp = cfg_path.with_suffix(cfg_path.suffix + ".tmp")
                tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                tmp.replace(cfg_path)
            except Exception as exc:  # noqa: BLE001
                log.warning("写回 bot_config 延迟失败 (%s): %s", cfg_path, exc)

        phys_path = Path(phys_rel)
        if not phys_path.is_absolute():
            phys_path = Path(__file__).resolve().parents[1] / phys_path
        if phys_path.is_file():
            try:
                pdata = json.loads(phys_path.read_text(encoding="utf-8"))
                pdata["obs_lag_sec"] = round(float(obs_lag_sec), 3)
                tmp = phys_path.with_suffix(phys_path.suffix + ".tmp")
                tmp.write_text(json.dumps(pdata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                tmp.replace(phys_path)
            except Exception as exc:  # noqa: BLE001
                log.warning("写回 physics_profile obs_lag_sec 失败 (%s): %s", phys_path, exc)

    def _sync_latency_btn_ui(self, text: str, disabled: bool) -> None:
        self._latency_btn_label = text

        def _apply() -> None:
            if self._var_latency_btn is not None:
                self._var_latency_btn.set(text)
            if self._btn_latency is not None:
                try:
                    self._btn_latency.configure(state="disabled" if disabled else "normal")
                except Exception:  # noqa: BLE001
                    pass

        if self._root is not None and threading.current_thread() is not threading.main_thread():
            try:
                self._root.after(0, _apply)
                return
            except Exception:  # noqa: BLE001
                pass
        _apply()

    def run_crouch_latency_once(self, async_run: bool = True) -> tuple[bool, str]:
        """执行 60 帧趴下测延迟（支持手动多次测量，仅禁止并发点击）。"""
        if self._latency_testing:
            return False, "延迟测试正在进行中，请稍候"
        if self._view_mode != "game":
            msg = "请先切换至 1366 游戏视图后再测延迟"
            self._last_snapshot_msg = msg
            return False, msg
        if self.hid is None or not getattr(self.hid, "opened", False):
            msg = "HID 盒子未就绪，无法测延迟"
            self._last_snapshot_msg = msg
            return False, msg

        self.stop_bot_and_release("latency_test")

        with self._overlay_lock:
            vsnap = self._bg_vision_snap or self._last_vision_snap
        fw = max(1, int(self._game_w))
        fh = max(1, int(self._game_h))
        p_det = vsnap.player if vsnap is not None else None
        if p_det is not None:
            x0 = max(0, int(round(p_det.x)) - 16)
            y0 = max(0, int(round(p_det.y)) - 16)
            x1 = min(fw, int(round(p_det.x + p_det.w)) + 16)
            y1 = min(fh, int(round(p_det.y + p_det.h)) + 16)
            roi = (y0, y1, x0, x1) if (y1 > y0 and x1 > x0) else None
        else:
            roi = (
                int(round(fh * 0.30)),
                int(round(fh * 0.75)),
                int(round(fw * 0.35)),
                int(round(fw * 0.65)),
            )

        km = getattr(self._live_controller, "_keymap", None) or {}
        down_key = str(km.get("down") or "0x28")

        self._latency_testing = True
        self._sync_latency_btn_ui("测延迟中...", disabled=True)
        self._last_snapshot_msg = "正在 60 帧趴下测延迟，请保持角色静止..."

        def _worker() -> tuple[bool, str]:
            from tools.latency_pose import measure_crouch_latency

            def _get_frame():
                f, st = self.hub.get_latest(copy=True)
                return f, int(st.seq)

            try:
                res = measure_crouch_latency(
                    get_frame_fn=_get_frame,
                    hid=self.hid,
                    hid_lock=self._hid_lock,
                    roi=roi,
                    down_key=down_key,
                )
            except Exception as exc:  # noqa: BLE001
                res = {"ok": False, "reason": str(exc)}
            finally:
                self._latency_testing = False

            if res.get("ok"):
                lat_ms = float(res["latency_ms"])
                obs_lag = float(res["obs_lag_sec"])
                self.latency_cfg["e2e_latency_ms"] = lat_ms
                if self._physics_model is not None:
                    self._physics_model.obs_lag_sec = obs_lag
                self._persist_latency_results(lat_ms, obs_lag)
                btn_txt = f"测延迟 ({lat_ms:.1f}ms)"
                self._sync_latency_btn_ui(btn_txt, disabled=False)
                self._last_snapshot_msg = ""
                return True, btn_txt

            self._sync_latency_btn_ui("测延迟 (失败重试)", disabled=False)
            self._last_snapshot_msg = f"测延迟失败: {res.get('reason', '未知错误')}"
            return False, self._last_snapshot_msg

        if not async_run:
            return _worker()

        threading.Thread(target=_worker, name="ui-crouch-latency", daemon=True).start()
        return True, self._last_snapshot_msg

    def _on_takeover_state_changed(self, _reason: str, active: bool) -> None:
        if hasattr(self, "_live_controller") and self._live_controller is not None:
            self._live_controller.set_human_paused(active)
        if active:
            if (
                self._root is not None
                and threading.current_thread() is not threading.main_thread()
            ):
                try:
                    self._root.after(0, self._install_ll_keyboard_hook)
                    return
                except Exception:  # noqa: BLE001
                    pass
            self._install_ll_keyboard_hook()
        else:
            with self._ll_lock:
                self._ll_down_vks.clear()
            if (
                self._root is not None
                and threading.current_thread() is not threading.main_thread()
            ):
                try:
                    self._root.after(0, self._uninstall_ll_keyboard_hook)
                    return
                except Exception:  # noqa: BLE001
                    pass
            self._uninstall_ll_keyboard_hook()

    def _handle_ll_key_event(
        self,
        vk: int,
        is_down: bool,
        alt_down: bool = False,
    ) -> bool:
        """处理低级键盘钩子事件并同步状态到被控机；返回 True 表示阻断本机处理。"""
        if int(vk) == VK_F12:
            return False
        takeover_active = bool(self.mc.enabled and self._foreground_is_ours())
        bot_active = bool(
            self._live_controller.nav_busy
            or self._live_controller.combat_busy
            or self._live_controller.bot_control_enabled
        )
        action, block_local = decide_ll_key_action(
            vk,
            is_down=is_down,
            takeover_active=takeover_active,
            alt_down=alt_down,
            bot_active=bot_active,
        )
        if action == "hotkey_f12":
            if is_down:
                self._prev_f12 = True
                self._emergency_stop_all("hotkey_f12")
            return True
        if action == "passthrough_block":
            code = int(vk)
            with self._ll_lock:
                was_down = code in self._ll_down_vks
                if is_down:
                    if was_down:
                        return True
                    self._ll_down_vks.add(code)
                else:
                    if not was_down:
                        return True
                    self._ll_down_vks.discard(code)
            self.mc.on_key_vk(code, bool(is_down))
            if is_down and code in (0x25, 0x27):
                self._sync_facing_dir(-1 if code == 0x25 else 1)
            if self._poller is not None:
                self._poller.sync_vk_state(code, bool(is_down))
            return True
        return block_local

    def _install_ll_keyboard_hook(self) -> bool:
        """接管期间安装 WH_KEYBOARD_LL 低级键盘钩子，拦截 Win/锁定键/Alt+Tab 并透传被控机。"""
        if os.name != "nt" or self._user32 is None or self._ll_hook is not None:
            return self._ll_hook is not None
        try:
            hook_t = ctypes.WINFUNCTYPE(
                ctypes.c_ssize_t,
                ctypes.c_int,
                ctypes.c_size_t,
                ctypes.c_void_p,
            )
            self._user32.SetWindowsHookExW.argtypes = [
                ctypes.c_int,
                hook_t,
                ctypes.c_void_p,
                ctypes.c_uint32,
            ]
            self._user32.SetWindowsHookExW.restype = ctypes.c_void_p
            self._user32.CallNextHookEx.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_size_t,
                ctypes.c_void_p,
            ]
            self._user32.CallNextHookEx.restype = ctypes.c_ssize_t

            def _ll_proc(n_code: int, wparam: int, lparam: int):
                if n_code >= 0 and lparam:
                    info = ctypes.cast(lparam, ctypes.POINTER(_KBDLLHOOKSTRUCT)).contents
                    if not (info.flags & LLKHF_INJECTED):
                        msg = int(wparam)
                        if msg in (WM_KEYDOWN, WM_SYSKEYDOWN, WM_KEYUP, WM_SYSKEYUP):
                            is_down = msg in (WM_KEYDOWN, WM_SYSKEYDOWN)
                            alt_down = bool(info.flags & LLKHF_ALTDOWN)
                            if self._handle_ll_key_event(
                                int(info.vkCode),
                                is_down=is_down,
                                alt_down=alt_down,
                            ):
                                return 1
                return self._user32.CallNextHookEx(self._ll_hook, n_code, wparam, lparam)

            cb = hook_t(_ll_proc)
            h_mod = None
            if self._kernel32 is not None:
                self._kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
                self._kernel32.GetModuleHandleW.restype = ctypes.c_void_p
                h_mod = self._kernel32.GetModuleHandleW(None)
            hook = self._user32.SetWindowsHookExW(WH_KEYBOARD_LL, cb, h_mod, 0)
            if hook:
                self._ll_hook = hook
                self._ll_hook_cb = cb
                return True
        except Exception:  # noqa: BLE001
            pass
        return False

    def _uninstall_ll_keyboard_hook(self) -> None:
        """退出接管或关窗时卸载 WH_KEYBOARD_LL 低级键盘钩子。"""
        if os.name != "nt" or self._user32 is None or self._ll_hook is None:
            self._ll_hook = None
            self._ll_hook_cb = None
            return
        try:
            self._user32.UnhookWindowsHookEx.argtypes = [ctypes.c_void_p]
            self._user32.UnhookWindowsHookEx.restype = ctypes.c_int
            self._user32.UnhookWindowsHookEx(self._ll_hook)
        except Exception:  # noqa: BLE001
            pass
        finally:
            self._ll_hook = None
            self._ll_hook_cb = None

    def _view_button_text(self) -> str:
        if self._view_mode == "desktop":
            return f"{self._desktop_w}"
        return f"{self._game_w}"

    def set_view_mode(self, mode: str) -> str:
        """在 'desktop'（全桌面压缩）与 'game'（1:1 裁剪游戏画面）间切换并同步 HID 坐标。"""
        target = "desktop" if mode == "desktop" else "game"
        self._pick_window_mode = False
        self._live_controller.emergency_stop("switch_view_mode")
        self.ctrl.cancel_takeover("switch_view_mode")
        if target == "desktop":
            self.mc.set_game_size(
                self._desktop_w,
                self._desktop_h,
                hid_w=self._desktop_w,
                hid_h=self._desktop_h,
                crop_left=0,
                crop_top=0,
                crop_right=0,
            )
        else:
            raw_now, _ = self.hub.get_latest_raw(copy=False)
            if raw_now is not None:
                self.sync_crop_from_raw_frame(raw_now, persist=False)
            self.mc.set_game_size(
                self._game_w,
                self._game_h,
                hid_w=self._desktop_w,
                hid_h=self._desktop_h,
                crop_left=self._crop_left,
                crop_top=self._crop_top,
                crop_right=self.crop_right,
            )
        self._view_mode = target
        self._last_render_sig = None
        if self._var_view_btn is not None:
            self._var_view_btn.set(self._view_button_text())
        return self._view_mode

    def _persist_crop_config(
        self,
        crop_left: int,
        crop_top: int,
        crop_right: int,
        crop_bottom: int,
        config_path: str | Path | None = None,
    ) -> bool:
        """将校准后的四边裁剪参数原子写回 config/bot_config.json。"""
        import json

        from common.config import DEFAULT_CONFIG

        target_path = (
            Path(config_path)
            if config_path is not None and str(config_path).strip()
            else (
                Path(self._config_path)
                if self._config_path is not None and str(self._config_path).strip()
                else DEFAULT_CONFIG
            )
        )
        if not target_path.is_file():
            return False
        try:
            raw_text = target_path.read_text(encoding="utf-8")
            data = json.loads(raw_text)
            cap = data.get("capture")
            if not isinstance(cap, dict):
                return False
            cap["crop_left"] = int(crop_left)
            cap["crop_top"] = int(crop_top)
            cap["crop_right"] = int(crop_right)
            cap["crop_bottom"] = int(crop_bottom)
            tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
            tmp_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            tmp_path.replace(target_path)
            return True
        except Exception as exc:  # noqa: BLE001
            log.warning("写回 crop 配置失败 (%s): %s", target_path, exc)
            return False

    def sync_crop_from_raw_frame(
        self,
        raw_bgr: np.ndarray | None,
        persist: bool = True,
        config_path: str | Path | None = None,
    ) -> tuple[int, int, int, int] | None:
        """基于全桌面原始帧自动检测客户区原点并热更新 1366x768 裁剪参数（零重启生效）。"""
        if raw_bgr is None or raw_bgr.ndim != 3 or raw_bgr.shape[2] < 3:
            return None
        if self._game_w != 1366 or self._game_h != 768:
            return None

        src_h, src_w = raw_bgr.shape[:2]
        if src_w < self._game_w or src_h < self._game_h:
            return None

        origin = detect_client_origin_from_raw(
            raw_bgr,
            game_w=self._game_w,
            game_h=self._game_h,
        )
        if origin is None:
            return None
        ox, oy = origin
        if ox is None or oy is None:
            return None

        if (
            not persist
            and int(ox) == 0
            and int(oy) == 0
            and (self._crop_top > 0 or self._crop_left > 0)
        ):
            return (self._crop_left, self._crop_top, self.crop_right, self._crop_bottom)

        new_left = max(0, min(src_w - self._game_w, int(ox)))
        new_top = max(0, min(src_h - self._game_h, int(oy)))
        new_right = max(0, int(src_w) - (new_left + self._game_w))
        new_bottom = max(0, int(src_h) - (new_top + self._game_h))

        changed = (
            new_left != self._crop_left
            or new_top != self._crop_top
            or new_right != self.crop_right
            or new_bottom != self._crop_bottom
        )

        self._crop_left = new_left
        self._crop_top = new_top
        self.crop_right = new_right
        self._crop_bottom = new_bottom

        src_obj = getattr(self.hub, "source", None)
        if src_obj is not None and hasattr(src_obj, "set_crop"):
            try:
                src_obj.set_crop(
                    left=new_left,
                    top=new_top,
                    right=new_right,
                    bottom=new_bottom,
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("热更新帧源 set_crop 失败: %s", exc)

        if self._view_mode == "game":
            self.mc.set_game_size(
                self._game_w,
                self._game_h,
                hid_w=self._desktop_w,
                hid_h=self._desktop_h,
                crop_left=new_left,
                crop_top=new_top,
                crop_right=new_right,
            )

        if changed:
            self._last_render_sig = None
            log.info(
                "已热校准 1366x768 客户区裁剪: left=%d top=%d right=%d bottom=%d",
                new_left,
                new_top,
                new_right,
                new_bottom,
            )

        if persist and (changed or config_path is not None):
            self._persist_crop_config(
                new_left,
                new_top,
                new_right,
                new_bottom,
                config_path=config_path,
            )

        return (new_left, new_top, new_right, new_bottom)

    def toggle_view_mode(self) -> str:
        """一键切换全桌面压缩视图与 1:1 游戏裁剪视图。"""
        return self.set_view_mode("game" if self._view_mode == "desktop" else "desktop")

    def _roi_button_text(self) -> str:
        return (
            "小地图ROI框: 开启 (点击切换)"
            if self._show_minimap_roi
            else "小地图ROI框: 关闭 (点击切换)"
        )

    def toggle_minimap_roi_overlay(self) -> bool:
        """切换 1366 游戏视图下的小地图 ROI 实时叠加显示。"""
        self._show_minimap_roi = not self._show_minimap_roi
        self._last_render_sig = None
        if self._var_roi_btn is not None:
            self._var_roi_btn.set(self._roi_button_text())
        return self._show_minimap_roi

    def _on_tracker_map_changed(self, new_md: MapData) -> None:
        """MinimapTracker 换图回调：重建平台图与定位器，并重置 VR 画布缓存。"""
        self._plat_graph = PlatformGraph.build(new_md, physics=self._physics_model)
        self._plat_locator = PlatformLocator(new_md)
        self._rope_stabilizer.reset()
        self._plat_map_id = str(new_md.map_id)
        self._last_world_xy = None
        self._map_vr_base_key = ("", 0, 0)
        self._map_vr_base_img = None
        self._map_vr_render_key = None
        if self._vision_pipeline is not None and hasattr(self._vision_pipeline, "reset_transient"):
            try:
                self._vision_pipeline.reset_transient()
            except Exception:  # noqa: BLE001
                pass

    def _update_minimap_tracker(
        self,
        game_frame: np.ndarray,
        now: float | None = None,
        is_frozen: bool = False,
        force: bool = False,
    ) -> tuple[LocalizationSnapshot | None, UiAnchor | None, tuple[int, int] | None]:
        """按 <=30 FPS 节流调用 MinimapTracker.update(...) 并仅消费 LocalizationSnapshot 更新侧边栏与黄点。"""
        tracker = self._minimap_tracker
        if tracker is None:
            return None, None, None

        cur_t = time.monotonic() if now is None else float(now)
        if (
            not force
            and self._last_loc_snap is not None
            and (cur_t - self._last_minimap_t) < self._minimap_min_interval_s
        ):
            return self._last_loc_snap, self._last_ui_anchor, self._last_dot_xy
        self._last_minimap_t = cur_t

        snap = tracker.update(
            frame=game_frame,
            map_id_hint=self._map_id_hint,
            now=cur_t,
            is_frozen=is_frozen,
        )
        anc = tracker.last_anchor
        dot_xy = tracker.last_dot_xy
        self._last_loc_snap = snap
        self._last_ui_anchor = anc
        self._last_dot_xy = dot_xy

        if snap.trusted or snap.can_act:
            self._last_world_xy = (float(snap.world_x), float(snap.world_y))

        if anc is not None and anc.found:
            if snap.map_id:
                head = f"[{snap.map_id}] {snap.map_name}" if snap.map_name else f"[{snap.map_id}]"
                if dot_xy is not None:
                    suffix = (
                        f" ({snap.reason})"
                        if (not snap.can_act and snap.reason and snap.reason != "OK")
                        else ""
                    )
                    self._module_slots["map"] = f"{head} | 点({dot_xy[0]},{dot_xy[1]}){suffix}"
                else:
                    self._module_slots["map"] = f"{head} | {snap.reason or '未检出黄点'}"
            elif tracker.ocr_worker is None:
                ui = anc.ui_box
                cb = anc.canvas_box
                nb = anc.name_box
                self._module_slots["map"] = (
                    f"UI{ui.w}x{ui.h} C({cb.x},{cb.y},{cb.w}x{cb.h}) N({nb.x},{nb.y},{nb.w}x{nb.h})"
                )
            else:
                ocr_txt = str(getattr(tracker, "_last_ocr_text", "") or "").strip()
                head = f"OCR:{ocr_txt}" if ocr_txt else f"UI{anc.ui_box.w}x{anc.ui_box.h}"
                tail = f"点({dot_xy[0]},{dot_xy[1]})" if dot_xy is not None else (snap.reason or "未检出黄点")
                self._module_slots["map"] = f"{head} | {tail}"
        else:
            self._module_slots["map"] = snap.reason or "小地图UI未定位"

        return snap, anc, dot_xy

    def _refresh_minimap_anchor(
        self,
        game_frame: np.ndarray,
        now: float | None = None,
    ) -> UiAnchor | None:
        """兼容入口：委托给 MinimapTracker.update(...) 并返回最新 UiAnchor。"""
        _snap, anc, _dot_xy = self._update_minimap_tracker(game_frame, now=now)
        return anc

    def _vision_button_text(self) -> str:
        return (
            "YOLO+CV叠框: 开启 (点击切换)"
            if self._show_vision_overlay
            else "YOLO+CV叠框: 关闭 (点击切换)"
        )

    def _apply_game_overlays(
        self,
        frame: np.ndarray,
        anc: UiAnchor | None,
        dot_xy: tuple[int, int] | None,
        vsnap: VisionSnapshot | None,
        ssnap: StatusSnapshot | None,
    ) -> np.ndarray:
        """按当前开关统一合成游戏画面叠加层：ROI 框受 _show_minimap_roi 控制，全部 YOLO+CV 框统一受 _show_vision_overlay 控制。"""
        disp_frame = frame
        need_copy = False
        if self._show_minimap_roi:
            if anc is not None:
                disp_frame = draw_minimap_roi_overlay(
                    disp_frame,
                    anc,
                    in_place=False,
                    dot_xy=dot_xy,
                    skip_dot_search=True,
                )
                need_copy = True
            if self._status_bar_reader is not None:
                disp_frame = draw_status_bar_roi_overlay(
                    disp_frame,
                    self._status_bar_reader,
                    status_snap=ssnap,
                    in_place=need_copy,
                )
                need_copy = True
        if self._show_vision_overlay and vsnap is not None:
            eff_facing_dir = self.get_last_facing_dir()
            disp_frame = draw_overlay(
                disp_frame,
                vsnap,
                show_labels=True,
                in_place=need_copy,
                facing_dir=eff_facing_dir,
            )
            need_copy = True
            if self._skills_profile is not None and vsnap.player is not None:
                disp_frame = draw_attack_range_overlay(
                    disp_frame,
                    vsnap,
                    self._skills_profile,
                    facing_dir=eff_facing_dir,
                    in_place=True,
                )
        return disp_frame

    def _compose_game_overlay_frame(self, frame: np.ndarray) -> np.ndarray:
        """结合后台最新快照合成带 ROI 与 YOLO+CV 识别框的展示帧。"""
        with self._overlay_lock:
            anc = self._bg_anchor
            dot_xy = self._bg_dot_xy
            vsnap = self._bg_vision_snap
            ssnap = self._bg_status_snap
        return self._apply_game_overlays(frame, anc, dot_xy, vsnap, ssnap)

    def toggle_vision_overlay(self) -> bool:
        """切换 1366 游戏视图下的 YOLO + CV 帧间追踪叠框显示。"""
        self._show_vision_overlay = not self._show_vision_overlay
        self._last_render_sig = None
        if self._var_vision_btn is not None:
            self._var_vision_btn.set(self._vision_button_text())
        return self._show_vision_overlay

    def _sync_facing_dir(self, direction: int | None) -> None:
        """按下左/右方向键时，同步更新攻击朝向与视觉人物朝向判定，使两者始终一致。"""
        if direction not in (-1, 1):
            return
        d = int(direction)
        f_txt = "left" if d == -1 else "right"
        self._last_facing_dir = d
        if hasattr(self, "_live_controller") and self._live_controller is not None:
            self._live_controller.record_facing_dir(d)
        if self._vision_pipeline is not None and hasattr(self._vision_pipeline, "set_facing_dir"):
            self._vision_pipeline.set_facing_dir(d)
        if self._last_vision_snap is not None and hasattr(self._last_vision_snap, "facing"):
            self._last_vision_snap.facing = f_txt
        with self._overlay_lock:
            if self._bg_vision_snap is not None and hasattr(self._bg_vision_snap, "facing"):
                self._bg_vision_snap.facing = f_txt

    def get_last_facing_dir(self) -> int | None:
        """获取最后一次按下的左/右方向键朝向（-1 左 / +1 右 / None 未记录）。"""
        hid_dir = getattr(self.hid, "last_facing_dir", None) if self.hid is not None else None
        if hid_dir in (-1, 1):
            return int(hid_dir)
        if hasattr(self, "_live_controller") and self._live_controller is not None:
            lc_dir = self._live_controller.last_facing_dir
            if lc_dir in (-1, 1):
                return int(lc_dir)
        mc_dir = getattr(self.mc, "last_facing_dir", None) if self.mc is not None else None
        if mc_dir in (-1, 1):
            return int(mc_dir)
        return self._last_facing_dir

    def _refresh_status_bar(
        self,
        game_frame: np.ndarray,
        now: float | None = None,
    ) -> StatusSnapshot | None:
        """按 >=0.10s 节流读取状态栏 HP/MP 百分比并更新侧边栏 vision 插槽。"""
        if self._status_bar_reader is None and self._last_vision_snap is None:
            return None
        cur_t = time.monotonic() if now is None else float(now)
        if (cur_t - self._last_status_t) < 0.10:
            return None
        self._last_status_t = cur_t
        snap = (
            self._status_bar_reader.update(game_frame, now=cur_t)
            if self._status_bar_reader is not None
            else StatusSnapshot()
        )
        vsnap = self._last_vision_snap
        if vsnap is not None:
            eff_dir = self.get_last_facing_dir()
            eff_facing = "left" if eff_dir == -1 else ("right" if eff_dir == 1 else "unknown")
            self._module_slots["vision"] = (
                f"HP {snap.hp_pct:.0f}% | MP {snap.mp_pct:.0f}% | "
                f"怪{len(vsnap.live_mobs)} 朝向:{eff_facing} Y:{vsnap.yolo_fps:.0f}"
            )
        else:
            self._module_slots["vision"] = (
                f"HP {snap.hp_pct:.0f}% | MP {snap.mp_pct:.0f}% (YOLO待新权重)"
            )
        return snap

    def _is_jumping_or_climbing(self) -> bool:
        """判断当前是否处于爬绳或跳跃执行态（用于避免用平台面 Y 覆盖空中/爬绳先验）。"""
        if self._rope_stabilizer.stable:
            return True
        lc = getattr(self, "_live_controller", None)
        if lc is not None:
            lc_rope = getattr(lc, "rope_stabilizer", None)
            if lc_rope is not None and getattr(lc_rope, "stable", False):
                return True
            active_nav = getattr(lc, "_navigator", None)
            if getattr(lc, "_combat_busy", False):
                ce = getattr(lc, "_combat_engine", None)
                if ce is not None and getattr(ce, "navigator", None) is not None:
                    active_nav = getattr(ce, "navigator", None)
            if active_nav is not None:
                nav_st = str(getattr(active_nav, "state", "") or "")
                if nav_st in ("EXEC_JUMP", "EXEC_CLIMB"):
                    return True
        return False

    def _analysis_step(
        self,
        game_frame: np.ndarray,
        is_frozen: bool = False,
    ) -> None:
        """在独立后台线程中调用 MinimapTracker、YOLO+CV 管线与状态栏分析。"""
        snap, anc, dot_xy = self._update_minimap_tracker(game_frame, is_frozen=is_frozen)

        pre_plat_hit = None
        vsnap: VisionSnapshot | None = None
        if self._vision_pipeline is not None:
            excl: list[tuple[int, int, int, int]] = []
            if anc is not None and anc.found:
                ub = anc.ui_box
                excl.append((ub.x, ub.y, ub.w, ub.h))
            if self._status_bar_reader is not None:
                excl.append(
                    self._status_bar_reader.status_rect(game_frame.shape[1], game_frame.shape[0])
                )
            self._vision_pipeline.exclude_rects = excl
            world_prior: WorldPrior | None = None
            tracker_vis = self._minimap_tracker
            md_vis = tracker_vis.map_data if tracker_vis is not None else None
            if md_vis is not None and self._last_world_xy is not None:
                vx0_p, vy0_p, vx1_p, vy1_p = _resolve_vr_bounds(md_vis)
                wx_p, wy_p = self._last_world_xy
                if (
                    self._plat_graph is None
                    or self._plat_locator is None
                    or self._plat_map_id != str(md_vis.map_id)
                ):
                    self._on_tracker_map_changed(md_vis)
                    self._last_world_xy = (wx_p, wy_p)
                raw_feet_y = float(wy_p) + float(self._nav_offset_seed)
                prior_feet_y = raw_feet_y
                if self._plat_locator is not None:
                    pre_plat_hit = self._plat_locator.update(
                        wx_p, wy_p, offset=self._nav_offset_seed
                    )
                    plat_y_p = (
                        pre_plat_hit.snapped_y
                        if (pre_plat_hit is not None and pre_plat_hit.ok)
                        else None
                    )
                    rope_now = find_rope(
                        getattr(md_vis, "ladder_rope", None),
                        float(wx_p),
                        raw_feet_y,
                        platform_y=plat_y_p,
                    )
                    if (
                        pre_plat_hit is not None
                        and pre_plat_hit.ok
                        and not pre_plat_hit.frozen
                        and pre_plat_hit.snapped_y is not None
                        and rope_now is None
                        and not self._is_jumping_or_climbing()
                    ):
                        prior_feet_y = float(pre_plat_hit.snapped_y)
                world_prior = WorldPrior(
                    world_x=float(wx_p),
                    feet_y=prior_feet_y,
                    vr_left=float(vx0_p),
                    vr_right=float(vx1_p),
                    vr_top=float(vy0_p),
                    vr_bottom=float(vy1_p),
                )
            cur_facing_dir = self.get_last_facing_dir()
            if world_prior is not None:
                try:
                    vsnap = self._vision_pipeline.update(
                        game_frame,
                        world_prior=world_prior,
                        facing_dir=cur_facing_dir,
                    )
                except TypeError:
                    try:
                        vsnap = self._vision_pipeline.update(game_frame, world_prior=world_prior)
                    except TypeError:
                        vsnap = self._vision_pipeline.update(game_frame)
            else:
                try:
                    vsnap = self._vision_pipeline.update(game_frame, facing_dir=cur_facing_dir)
                except TypeError:
                    vsnap = self._vision_pipeline.update(game_frame)
            if vsnap is not None and cur_facing_dir in (-1, 1):
                vsnap.facing = "left" if cur_facing_dir == -1 else "right"
            self._last_vision_snap = vsnap

        ssnap = self._refresh_status_bar(game_frame)
        self._refresh_nav_and_combat_slots(snap, vsnap, plat_hit=pre_plat_hit)
        with self._overlay_lock:
            self._bg_anchor = anc
            self._bg_dot_xy = dot_xy
            if vsnap is not None:
                self._bg_vision_snap = vsnap
            if ssnap is not None:
                self._bg_status_snap = ssnap

        tracker = self._minimap_tracker
        md_cur = tracker.map_data if tracker is not None else None
        is_dup = bool(getattr(getattr(tracker, "deduper", None), "is_dup", False))
        player_pose: str | None = None
        v_cur = vsnap if vsnap is not None else self._last_vision_snap
        p_det = v_cur.player if v_cur is not None else None
        if p_det is not None:
            grp = str(getattr(p_det, "group", "") or "").strip().lower()
            pname = str(getattr(p_det, "name", "") or "").strip().lower()
            if grp == "player_center" or pname in ("player_c", "player_center"):
                player_pose = "C"
            elif grp == "player_left" or pname in ("player_l", "player_left"):
                player_pose = "L"
            elif grp == "player_right" or pname in ("player_r", "player_right"):
                player_pose = "R"
            else:
                pscores = getattr(p_det, "player_scores", None)
                if isinstance(pscores, dict) and pscores:
                    best_k = max(pscores.items(), key=lambda kv: float(kv[1]))[0]
                    if best_k == "center":
                        player_pose = "C"
                    elif best_k == "left":
                        player_pose = "L"
                    elif best_k == "right":
                        player_pose = "R"
        cur_facing_for_pose = self.get_last_facing_dir()
        if player_pose != "C" and cur_facing_for_pose in (-1, 1):
            player_pose = "L" if cur_facing_for_pose == -1 else "R"
        s_cur = ssnap if ssnap is not None else self._bg_status_snap
        self._live_controller.step(
            {
                "frame_ok": game_frame is not None,
                "frozen": bool(is_frozen),
                "is_dup": is_dup,
                "loc": snap,
                "map_data": md_cur,
                "feet_offset": self._nav_offset_seed,
                "takeover_active": bool(self.mc.enabled),
                "view_mode": self._view_mode,
                "player_pose": player_pose,
                "last_facing_dir": self.get_last_facing_dir(),
                "vision_snap": v_cur,
                "status_snap": s_cur,
                "now": time.monotonic(),
            }
        )

    def _refresh_nav_and_combat_slots(
        self,
        snap: LocalizationSnapshot | None,
        vsnap: VisionSnapshot | None,
        plat_hit: Any = None,
    ) -> None:
        """仅消费 MinimapTracker 返回的 LocalizationSnapshot 与 tracker.map_data 更新导航、VR 画布与战斗预览。"""
        tracker = self._minimap_tracker
        md_cur = tracker.map_data if tracker is not None else None
        if md_cur is not None and (
            self._plat_graph is None
            or self._plat_locator is None
            or self._plat_map_id != str(md_cur.map_id)
        ):
            self._on_tracker_map_changed(md_cur)

        plat = None
        rope_hit = None
        near_rope = None
        on_rope = False
        if md_cur is not None and snap is not None:
            cut_x, cut_y = tracker.last_cut_xy if tracker is not None else (0, 0)
            if (
                self._last_world_xy is not None
                and self._plat_graph is not None
                and self._plat_locator is not None
            ):
                wx, wy = self._last_world_xy
                feet_y = float(wy) + float(self._nav_offset_seed)
                hit = (
                    plat_hit
                    if plat_hit is not None
                    else self._plat_locator.update(wx, wy, offset=self._nav_offset_seed)
                )
                plat = self._plat_graph.platform_for_hit(hit) if hit is not None else None
                plat_y = hit.snapped_y if (hit is not None and hit.ok) else None
                rope_hit = find_rope(
                    getattr(md_cur, "ladder_rope", None),
                    float(wx),
                    feet_y,
                    platform_y=plat_y,
                )
                on_rope = bool(self._rope_stabilizer.update(rope_hit))
                near_rope = rope_hit
                if near_rope is None:
                    near_rope = find_rope(
                        getattr(md_cur, "ladder_rope", None),
                        float(wx),
                        feet_y,
                        dx_tol=22.0,
                        y_pad=12.0,
                        platform_y=None,
                    )
                if plat is not None:
                    p_tag = f"P#{plat.id}"
                elif on_rope or rope_hit is not None:
                    p_tag = rope_hit.label() if rope_hit is not None else "爬绳"
                else:
                    p_tag = "空中/爬绳"
                act_tag = "OK" if snap.can_act else (snap.reason or "HOLD")
                self._module_slots["navigation"] = (
                    f"W({wx:.0f},{wy:.0f}) {p_tag} cut({cut_x},{cut_y}) off({snap.scroll_ox},{snap.scroll_oy}) [{act_tag}]"
                )
            else:
                self._module_slots["navigation"] = (
                    f"待定位 cut({cut_x},{cut_y}) off({snap.scroll_ox},{snap.scroll_oy}) {snap.reason}"
                )
        elif snap is not None and snap.reason:
            self._module_slots["navigation"] = f"待定位 ({snap.reason})"

        if md_cur is not None:
            vr_w, vr_h = self._map_vr_size
            vr_key = (str(md_cur.map_id), int(vr_w), int(vr_h))
            if self._map_vr_base_key != vr_key or self._map_vr_base_img is None:
                self._map_vr_base_img = render_map_json_vr(md_cur, out_w=vr_w, out_h=vr_h)
                self._map_vr_base_key = vr_key
                self._map_vr_render_key = None
                in_vr_cnt, total_cnt = count_vr_walkable_segments(md_cur)
                self._map_vr_title_text = f"地图 JSON (VR区域) [{md_cur.map_id} | 平台 {in_vr_cnt}/{total_cnt}]"
            safe_zone_cur = (
                self._safe_zone
                if (self._safe_zone is not None and self._safe_zone[0] == str(md_cur.map_id))
                else None
            )
            in_vr_cnt, total_cnt = count_vr_walkable_segments(md_cur)
            if safe_zone_cur is not None:
                self._map_vr_title_text = (
                    f"地图 JSON (VR区域) [{md_cur.map_id} | 平台 {in_vr_cnt}/{total_cnt} | 安全区 P#{safe_zone_cur[1]}]"
                )
            else:
                self._map_vr_title_text = f"地图 JSON (VR区域) [{md_cur.map_id} | 平台 {in_vr_cnt}/{total_cnt}]"
            rope_active = bool(on_rope or rope_hit is not None)
            rope_key = (
                (near_rope.ladder_id, round(near_rope.x), rope_active)
                if near_rope is not None
                else None
            )
            rkey = (
                vr_key,
                (round(self._last_world_xy[0]), round(self._last_world_xy[1])) if self._last_world_xy is not None else None,
                plat.id if plat is not None else None,
                (safe_zone_cur[1], round(safe_zone_cur[2])) if safe_zone_cur is not None else None,
                rope_key,
            )
            if self._map_vr_render_key != rkey:
                self._map_vr_render_key = rkey
                hl_segs = [[s.x1, s.y1, s.x2, s.y2] for s in plat.segments] if plat is not None else None
                safe_segs = None
                safe_xy = None
                if safe_zone_cur is not None and self._plat_graph is not None:
                    sp = self._plat_graph.get_platform(safe_zone_cur[1])
                    if sp is not None:
                        safe_segs = [[s.x1, s.y1, s.x2, s.y2] for s in sp.segments]
                        safe_xy = (safe_zone_cur[2], sp.y_near(safe_zone_cur[2]))
                vr_img = render_map_json_vr(
                    md_cur,
                    world_xy=self._last_world_xy,
                    feet_offset=self._nav_offset_seed,
                    highlight_segments=hl_segs,
                    out_w=vr_w,
                    out_h=vr_h,
                    base_img=self._map_vr_base_img,
                    safe_zone_segments=safe_segs,
                    safe_zone_xy=safe_xy,
                    highlight_plat_id=plat.id if plat is not None else None,
                    highlight_rope=near_rope,
                    on_rope=rope_active,
                )
                with self._overlay_lock:
                    self._bg_map_vr_img = vr_img
                    self._bg_map_vr_seq += 1

        self._module_slots["combat"] = preview_combat_decision(
            vsnap,
            self._skills_profile,
            last_facing_dir=self.get_last_facing_dir(),
        )

    def _analysis_loop(self) -> None:
        """独立后台分析线程主循环：彻底与 Tkinter UI 渲染线程解耦。"""
        winmm = None
        if os.name == "nt":
            try:
                winmm = ctypes.WinDLL("winmm")
                winmm.timeBeginPeriod(1)
            except Exception:  # noqa: BLE001
                winmm = None

        cv2.setNumThreads(1)
        last_seq = -1
        algo_period = 1.0 / max(1.0, min(30.0, self._algo_max_fps))
        while not self._stop.is_set():
            if self._view_mode != "game":
                try:
                    self._live_controller.step(
                        {
                            "frame_ok": False,
                            "frozen": False,
                            "is_dup": False,
                            "loc": self._last_loc_snap,
                            "map_data": (
                                self._minimap_tracker.map_data
                                if self._minimap_tracker is not None
                                else None
                            ),
                            "feet_offset": self._nav_offset_seed,
                            "takeover_active": bool(self.mc.enabled),
                            "view_mode": self._view_mode,
                            "now": time.monotonic(),
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    log.debug("桌面视图下 live_controller 步进异常（忽略）: %s", exc)
                time.sleep(0.05)
                continue
            frame, st = self.hub.get_latest(copy=False)
            if frame is None or st.seq == last_seq:
                time.sleep(0.004)
                continue
            last_seq = st.seq
            t_step = time.monotonic()
            try:
                self._analysis_step(frame, is_frozen=bool(st.frozen))
            except Exception as exc:  # noqa: BLE001
                log.debug("后台视觉分析异常（忽略）: %s", exc)
            rem = algo_period - (time.monotonic() - t_step)
            if rem > 0.002:
                time.sleep(rem)

    def _align_button_text(self) -> str:
        if self._align_busy:
            return "正在归位窗口至左上角..."
        if self._pick_window_mode:
            return "取消归位 (点窗口任意处或任务栏图标)"
        return "一键归位指定窗口（免点标题栏 / F9）"

    def toggle_align_window_mode(self) -> bool:
        """切换“点窗口任意位置或任务栏图标即可一键归位至左上角”的拾取模式。"""
        if self._align_busy:
            return self._pick_window_mode
        if self._pick_window_mode:
            self._pick_window_mode = False
            self._pick_hid_res_synced = False
            self._last_snapshot_msg = "已取消窗口归位"
        else:
            self.ctrl.cancel_takeover("align_window_pick")
            self.set_view_mode("desktop")
            self._pick_window_mode = True
            self._pick_hid_res_synced = False
            self._last_pick_move_t = 0.0
            self._last_snapshot_msg = (
                "直接点目标窗口任意位置（或底部任务栏图标）即可一键归位至左上角，无需瞄准标题栏（右键取消）"
            )
        self._last_render_sig = None
        if self._var_align_btn is not None:
            self._var_align_btn.set(self._align_button_text())
        return self._pick_window_mode

    def canvas_to_desktop(
        self,
        x: float,
        y: float,
        content_rect: tuple[float, float, float, float],
    ) -> tuple[int, int] | None:
        """将左侧画布点击坐标反算为 1920x1080 原始桌面坐标。"""
        if not TakeoverController.is_point_in_rect(x, y, content_rect):
            return None
        rx, ry, rw, rh = content_rect
        nx = (float(x) - float(rx)) / float(max(1.0, rw))
        ny = (float(y) - float(ry)) / float(max(1.0, rh))
        dx = max(0, min(self._desktop_w - 1, int(math.floor(nx * self._desktop_w))))
        dy = max(0, min(self._desktop_h - 1, int(math.floor(ny * self._desktop_h))))
        return dx, dy

    def sync_pick_cursor(
        self,
        x: float,
        y: float,
        content_rect: tuple[float, float, float, float],
    ) -> bool:
        """拾取模式下节流同步被控机鼠标指针，实现真实悬停高亮与跟手瞄准。"""
        if not self._pick_window_mode or self._align_busy:
            return False
        pt = self.canvas_to_desktop(x, y, content_rect)
        if pt is None:
            return False
        if self.hid is None or not self.hid.opened:
            return False
        now = time.monotonic()
        if (now - self._last_pick_move_t) < 0.025:
            return False
        self._last_pick_move_t = now
        if not self._pick_hid_res_synced:
            self.hid.set_resolution(self._desktop_w, self._desktop_h)
            self._pick_hid_res_synced = True
        return bool(self.hid.move_abs(pt[0], pt[1]))

    def _refine_visible_titlebar_if_needed(self, prev_seq: int) -> None:
        """系统菜单/任务栏/拖拽归位后，确认窗口落入桌面安全区并贴近 (0, 0)，随后由热裁剪精确裁出客户区。"""
        if self.hid is None or not self.hid.opened:
            return
        last_seq = int(prev_seq)
        last_frame: np.ndarray | None = None
        for _round in range(2):
            deadline = time.monotonic() + 0.12
            new_frame = None
            new_seq = last_seq
            while time.monotonic() < deadline:
                cand, st = self.hub.get_latest_raw(copy=True)
                if cand is not None and (last_seq <= 0 or st.seq != last_seq):
                    new_frame = cand
                    new_seq = int(st.seq)
                    break
                time.sleep(0.015)
            if new_frame is None:
                break
            last_seq = new_seq
            last_frame = new_frame

            hit = detect_game_window_titlebar(
                new_frame,
                expected_w=self._game_w,
                expected_h=self._game_h,
            )
            if hit is None or hit.bar_height < 8:
                break

            in_safe_area = hit.bar_left >= 0 and hit.bar_top >= 0
            start_xy, end_xy, already_aligned = compute_drag_plan(
                hit,
                target_x=0,
                target_y=0,
                desktop_w=self._desktop_w,
                desktop_h=self._desktop_h,
                snap_tol_px=2 if in_safe_area else 0,
            )
            if in_safe_area and already_aligned:
                break
            if start_xy == end_xy:
                break
            drag_window_to_top_left(
                self.hid,
                start_xy,
                end_xy,
                desktop_w=self._desktop_w,
                desktop_h=self._desktop_h,
                steps=8,
            )

        latest_raw, _ = self.hub.get_latest_raw(copy=True)
        if latest_raw is None:
            latest_raw = last_frame
        if latest_raw is not None:
            self.sync_crop_from_raw_frame(latest_raw, persist=True)

    def _align_window_at_desktop_pt(
        self,
        pt: tuple[int, int],
        raw_frame: np.ndarray | None = None,
        async_run: bool = True,
    ) -> tuple[bool, str]:
        """根据 1920x1080 原始桌面目标点（窗口任意处或任务栏图标）一键归位至左上角 (0, 0)。"""
        self._pick_window_mode = False
        self._pick_hid_res_synced = False
        self._last_render_sig = None

        desk_x = max(0, min(self._desktop_w - 1, int(pt[0])))
        desk_y = max(0, min(self._desktop_h - 1, int(pt[1])))
        log.info("触发窗口一键归位，目标桌面坐标=(%d, %d) view=%s", desk_x, desk_y, self._view_mode)

        frame = raw_frame
        seq_before = 0
        if frame is None:
            frame, st_before = self.hub.get_latest_raw(copy=True)
            seq_before = int(st_before.seq)
        else:
            _, st_before = self.hub.get_latest_raw(copy=False)
            seq_before = int(st_before.seq)

        if frame is None and desk_y < self._desktop_h - 48:
            self._last_snapshot_msg = "无可用全桌面帧，无法定位窗口"
            return False, self._last_snapshot_msg

        if self.hid is None or not self.hid.opened:
            self._last_snapshot_msg = "HID 盒子未就绪，无法归位窗口"
            return False, self._last_snapshot_msg

        # 情况 1：落点在底部任务栏 -> Shift+右键 -> M -> ↓ 一步直接归位至左上角
        if desk_y >= self._desktop_h - 48:
            def _do_taskbar_align() -> bool:
                self._align_busy = True
                self._last_snapshot_msg = f"正在归位窗口至左上角（任务栏直达 {desk_x},{desk_y}）..."
                try:
                    ok = align_window_via_taskbar_to_top_left(
                        self.hid,
                        desk_x,
                        desk_y,
                        game_w=self._game_w,
                        desktop_w=self._desktop_w,
                        desktop_h=self._desktop_h,
                    )
                    if ok:
                        self._refine_visible_titlebar_if_needed(seq_before)
                    self._last_snapshot_msg = (
                        f"已通过任务栏一步归位至左上角（任务栏直达({desk_x},{desk_y}) -> (0,0)）"
                        if ok
                        else f"任务栏归位失败({desk_x},{desk_y})：请确认盒子已连接并重试"
                    )
                    log.info("任务栏归位完成 ok=%s pt=(%d,%d)", ok, desk_x, desk_y)
                    return ok
                finally:
                    self._align_busy = False
                    self._last_render_sig = None

            if not async_run:
                ok = _do_taskbar_align()
                return ok, self._last_snapshot_msg

            threading.Thread(target=_do_taskbar_align, daemon=True).start()
            return True, self._last_snapshot_msg

        # 情况 2：落点在桌面主区域 -> 先上溯所属窗口可见标题栏；未检出则走系统菜单免点标题栏归位
        hit = detect_window_titlebar_containing_point(
            frame,
            desk_x,
            desk_y,
            expected_w=self._game_w,
            expected_h=self._game_h,
        )
        if hit is not None and hit.bar_height >= 8:
            start_xy, end_xy, already_aligned = compute_drag_plan(
                hit,
                target_x=0,
                target_y=0,
                desktop_w=self._desktop_w,
                desktop_h=self._desktop_h,
            )
            if already_aligned:
                if frame is not None:
                    self.sync_crop_from_raw_frame(frame, persist=True)
                self._last_snapshot_msg = (
                    f"窗口已在左上角 ({hit.bar_left},{hit.bar_top})，裁剪(L{self._crop_left}/T{self._crop_top})"
                )
                return True, self._last_snapshot_msg

            def _do_drag() -> bool:
                self._align_busy = True
                self._last_snapshot_msg = (
                    f"正在归位窗口至左上角 ({hit.bar_left},{hit.bar_top}) -> (0,0)"
                )
                try:
                    ok = drag_window_to_top_left(
                        self.hid,
                        start_xy,
                        end_xy,
                        desktop_w=self._desktop_w,
                        desktop_h=self._desktop_h,
                    )
                    if ok:
                        self._refine_visible_titlebar_if_needed(seq_before)
                    self._last_snapshot_msg = (
                        f"已归位至左上角 ({hit.bar_left},{hit.bar_top} -> 0,0) 裁剪(L{self._crop_left}/T{self._crop_top})"
                        if ok
                        else "拖拽失败：请确认盒子已连接并重试"
                    )
                    log.info("标题栏拖拽归位完成 ok=%s bar=(%d,%d)", ok, hit.bar_left, hit.bar_top)
                    return ok
                finally:
                    self._align_busy = False
                    self._last_render_sig = None

            if not async_run:
                ok = _do_drag()
                return ok, self._last_snapshot_msg

            threading.Thread(target=_do_drag, daemon=True).start()
            return True, self._last_snapshot_msg

        def _do_sysmenu_align() -> bool:
            self._align_busy = True
            self._last_snapshot_msg = f"正在归位窗口至左上角（免点标题栏 {desk_x},{desk_y}）..."
            try:
                ok = align_window_via_sysmenu_to_top_left(
                    self.hid,
                    desk_x,
                    desk_y,
                    game_w=self._game_w,
                    desktop_w=self._desktop_w,
                    desktop_h=self._desktop_h,
                )
                if ok:
                    self._refine_visible_titlebar_if_needed(seq_before)
                self._last_snapshot_msg = (
                    f"已免点标题栏归位至左上角（点击({desk_x},{desk_y}) -> (0,0)）"
                    if ok
                    else f"系统菜单归位失败({desk_x},{desk_y})：请确认盒子已连接并重试"
                )
                log.info("系统菜单归位完成 ok=%s pt=(%d,%d)", ok, desk_x, desk_y)
                return ok
            finally:
                self._align_busy = False
                self._last_render_sig = None

        if not async_run:
            ok = _do_sysmenu_align()
            return ok, self._last_snapshot_msg

        threading.Thread(target=_do_sysmenu_align, daemon=True).start()
        return True, self._last_snapshot_msg

    def align_window_at_canvas_click(
        self,
        x: float,
        y: float,
        content_rect: tuple[float, float, float, float],
        raw_frame: np.ndarray | None = None,
        async_run: bool = True,
    ) -> tuple[bool, str]:
        """根据画布点击位置（窗口任意处或任务栏图标）一键将目标窗口归位至左上角 (0, 0)。"""
        self._pick_window_mode = False
        self._pick_hid_res_synced = False
        self._last_render_sig = None

        pt = self.canvas_to_desktop(x, y, content_rect)
        if pt is None:
            self._last_snapshot_msg = "未点中桌面画面内，已取消窗口归位"
            return False, self._last_snapshot_msg

        return self._align_window_at_desktop_pt(pt, raw_frame=raw_frame, async_run=async_run)

    def trigger_align_at_cursor(self, async_run: bool = True) -> tuple[bool, str]:
        """接管态或预览态按 F9 直接对当前鼠标所指窗口/任务栏图标执行一键归位（免离屏二次点击）。"""
        if self._align_busy:
            return False, "归位进行中"
        if self._cur is None:
            self._last_snapshot_msg = "请先将鼠标移到画面中的目标窗口或任务栏图标上"
            return False, self._last_snapshot_msg

        cx, cy = self._cur
        if self._view_mode == "game":
            if not TakeoverController.is_point_in_rect(cx, cy, self._content_rect):
                self._last_snapshot_msg = "请先将鼠标移到画面中的目标窗口或任务栏图标上"
                return False, self._last_snapshot_msg
            gx, gy = self.mc.to_game(cx, cy, content_rect=self._content_rect)
            desk_pt = (
                max(0, min(self._desktop_w - 1, int(gx))),
                max(0, min(self._desktop_h - 1, int(gy))),
            )
        else:
            desk_pt = self.canvas_to_desktop(cx, cy, self._content_rect)
            if desk_pt is None:
                self._last_snapshot_msg = "请先将鼠标移到画面中的目标窗口或任务栏图标上"
                return False, self._last_snapshot_msg

        self.ctrl.cancel_takeover("hotkey_f9_align")
        return self._align_window_at_desktop_pt(desk_pt, async_run=async_run)

    def save_raw_snapshot(self) -> str:
        """保存当前视图对应的原始无损 PNG（全桌面模式存 1920x1080，游戏模式存 1366x768）。"""
        if self._view_mode == "desktop":
            frame, _ = self.hub.get_latest_raw(copy=True)
            prefix = "raw_desktop"
        else:
            frame, _ = self.hub.get_latest(copy=True)
            prefix = "raw_game"
        if frame is None:
            self._last_snapshot_msg = "无可用帧可保存"
            return ""
        out_dir = Path(__file__).resolve().parents[1] / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"{prefix}_{ts}.png"
        ok, buf = cv2.imencode(".png", frame)
        if not ok:
            self._last_snapshot_msg = "PNG 编码失败"
            return ""
        buf.tofile(str(out_path))
        self._last_snapshot_msg = f"已存: out/{out_path.name}"
        return str(out_path)

    @property
    def is_recording(self) -> bool:
        """当前是否正在录制 AVI 视频。"""
        return self._rec_writer is not None

    def _record_button_style(self) -> tuple[str, str, str]:
        """返回录屏切换按钮 `(文案, 背景色, 按下背景色)`。"""
        if self.is_recording:
            return ("停止录屏", "#b62324", "#d12f30")
        return ("开始录屏 (AVI)", "#3b2c1a", "#523d24")

    def _sync_record_btn_ui(self) -> None:
        txt, bg, abg = self._record_button_style()
        if self._var_rec_btn is not None:
            try:
                self._var_rec_btn.set(txt)
            except Exception:  # noqa: BLE001
                pass
        if self._btn_rec is not None:
            try:
                self._btn_rec.configure(bg=bg, activebackground=abg)
            except Exception:  # noqa: BLE001
                pass

    @staticmethod
    def _open_avi_writer(
        out_path: Path,
        frame_size: tuple[int, int],
        fps: float = 30.0,
    ) -> tuple[cv2.VideoWriter | None, str]:
        """按 MJPG(quality=100) -> XVID -> HFYU 顺序打开最高画质 AVI 写入器。"""
        w = max(1, int(frame_size[0]))
        h = max(1, int(frame_size[1]))
        for codec in ("MJPG", "XVID", "HFYU"):
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (w, h))
            if writer is not None and writer.isOpened():
                if codec == "MJPG" and hasattr(cv2, "VIDEOWRITER_PROP_QUALITY"):
                    try:
                        writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 100)
                    except Exception:  # noqa: BLE001
                        pass
                return writer, codec
            if writer is not None:
                try:
                    writer.release()
                except Exception:  # noqa: BLE001
                    pass
        return None, ""

    def _write_recording_frame_locked(self, frame: np.ndarray, t_now: float) -> bool:
        """在持有 `_rec_lock` 的前提下写入单帧 BGR 画面。"""
        if self._rec_writer is None or frame is None:
            return False
        img = frame
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        rw, rh = self._rec_size
        if img.shape[1] != rw or img.shape[0] != rh:
            img = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA)
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        self._rec_writer.write(np.ascontiguousarray(img))
        self._rec_frames += 1
        self._rec_last_write_t = t_now
        return True

    def _record_frame_if_due(
        self,
        frame: np.ndarray | None = None,
        now: float | None = None,
    ) -> bool:
        """按 30 FPS (1/30s) 节流写入最新带 YOLO+CV 叠框的游戏画面。"""
        if self._rec_writer is None:
            return False
        t_now = time.monotonic() if now is None else float(now)
        with self._rec_lock:
            if self._rec_writer is None:
                return False
            if (t_now - self._rec_last_write_t) < self._rec_min_interval_s:
                return False
            src = frame
            if src is None:
                raw_src, _ = self.hub.get_latest(copy=False)
                src = self._compose_game_overlay_frame(raw_src) if raw_src is not None else None
            if src is None:
                return False
            return self._write_recording_frame_locked(src, t_now)

    def start_recording(self, out_dir: str | Path | None = None) -> str:
        """开始 30 FPS 最高画质 AVI 录屏，保存至 `out/rec_YYYYMMDD_HHMMSS.avi`。"""
        with self._rec_lock:
            if self._rec_writer is not None:
                return str(self._rec_path) if self._rec_path is not None else ""
            target_dir = (
                Path(out_dir)
                if out_dir is not None
                else (
                    self._rec_out_dir
                    if self._rec_out_dir is not None
                    else (Path(__file__).resolve().parents[1] / "out")
                )
            )
            target_dir.mkdir(parents=True, exist_ok=True)
            ts = time.strftime("%Y%m%d_%H%M%S")
            out_path = target_dir / f"rec_{ts}.avi"
            if out_path.exists():
                ms = int(time.time() * 1000) % 1000
                out_path = target_dir / f"rec_{ts}_{ms:03d}.avi"

            frame, _ = self.hub.get_latest(copy=False)
            if frame is not None and frame.ndim >= 2 and frame.shape[0] > 0 and frame.shape[1] > 0:
                frame_size = (int(frame.shape[1]), int(frame.shape[0]))
            else:
                frame_size = (max(1, int(self._game_w)), max(1, int(self._game_h)))

            writer, codec = self._open_avi_writer(out_path, frame_size, fps=self._rec_fps)
            if writer is None:
                self._last_snapshot_msg = "录屏启动失败: 无法打开 AVI 编码器"
                out_str = ""
            else:
                self._rec_writer = writer
                self._rec_path = out_path
                self._rec_size = frame_size
                self._rec_codec = codec
                self._rec_frames = 0
                self._rec_last_write_t = -1e9
                if frame is not None:
                    first_disp = self._compose_game_overlay_frame(frame)
                    self._last_disp_frame = first_disp
                    self._write_recording_frame_locked(first_disp, time.monotonic())
                self._last_snapshot_msg = f"录屏中 ({codec} 30fps): out/{out_path.name}"
                out_str = str(out_path)

        self._sync_record_btn_ui()
        if self._var_snap is not None:
            try:
                self._var_snap.set(self._last_snapshot_msg)
            except Exception:  # noqa: BLE001
                pass
        return out_str

    def stop_recording(self) -> str:
        """停止录屏并安全释放 VideoWriter，防止损坏 AVI 文件。"""
        with self._rec_lock:
            writer = self._rec_writer
            if writer is None:
                return ""
            self._rec_writer = None
            path = self._rec_path
            frames = self._rec_frames
            codec = self._rec_codec
            self._rec_path = None
            self._rec_last_write_t = -1e9
            try:
                writer.release()
            except Exception:  # noqa: BLE001
                pass
            if path is not None:
                self._last_snapshot_msg = f"已停录 ({frames}帧 {codec}): out/{path.name}"
                out_str = str(path)
            else:
                self._last_snapshot_msg = f"已停录 ({frames}帧)"
                out_str = ""

        self._sync_record_btn_ui()
        if self._var_snap is not None:
            try:
                self._var_snap.set(self._last_snapshot_msg)
            except Exception:  # noqa: BLE001
                pass
        return out_str

    def toggle_recording(self, out_dir: str | Path | None = None) -> bool:
        """切换 30 FPS AVI 录屏状态；返回切换后是否处于录屏中。"""
        if self.is_recording:
            self.stop_recording()
            return False
        return bool(self.start_recording(out_dir=out_dir))

    def _foreground_is_ours(self) -> bool:
        if self._user32 is None:
            return True
        fg = self._user32.GetForegroundWindow()
        if not fg:
            return False
        if self._hwnd:
            fg_int = int(fg)
            hwnd_int = int(self._hwnd)
            if fg_int == hwnd_int:
                return True
            try:
                ga = self._user32.GetAncestor(fg, 2)  # GA_ROOT = 2
                if ga and int(ga) == hwnd_int:
                    return True
            except Exception:  # noqa: BLE001
                pass
            return False
        n = self._user32.GetWindowTextLengthW(fg)
        if n <= 0:
            return False
        buf = ctypes.create_unicode_buffer(n + 1)
        self._user32.GetWindowTextW(fg, buf, n + 1)
        return buf.value.startswith(self.title)

    def _check_focus_and_hotkey(self) -> None:
        if self._user32 is None:
            return
        is_fg = self._foreground_is_ours()
        if self.mc.enabled and not is_fg:
            self.ctrl.handle_focus_loss()
            self._prev_f9 = False
            return
        if is_fg:
            f9_down = bool(self._user32.GetAsyncKeyState(VK_F9) & 0x8000)
            if f9_down and not self._prev_f9 and not self._align_busy:
                if self._root is not None:
                    try:
                        self._root.after_idle(lambda: self.trigger_align_at_cursor(async_run=True))
                    except Exception:  # noqa: BLE001
                        pass
                else:
                    self.trigger_align_at_cursor(async_run=False)
            self._prev_f9 = f9_down
        else:
            self._prev_f9 = False

    def _is_vk_down(self, vk: int) -> bool:
        code = int(vk)
        with self._ll_lock:
            if code in self._ll_down_vks:
                return True
        if self._user32 is None:
            return False
        return bool(self._user32.GetAsyncKeyState(code) & 0x8000)

    def _install_signal_handlers(self) -> None:
        def _on_sig(_signum, _frame) -> None:
            self._stop.set()
            try:
                self.ctrl.shutdown()
            except Exception:  # noqa: BLE001
                pass
            if self._root is not None:
                try:
                    self._root.after_idle(self._close)
                except Exception:  # noqa: BLE001
                    pass

        for name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, name, None)
            if sig is not None:
                try:
                    signal.signal(sig, _on_sig)
                except Exception:  # noqa: BLE001
                    pass

    def _disable_window_ime(self, hwnd_val: int) -> None:
        if os.name != "nt" or not hwnd_val:
            return
        try:
            imm32 = ctypes.WinDLL("imm32")
            imm32.ImmAssociateContext.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            imm32.ImmAssociateContext.restype = ctypes.c_void_p
            imm32.ImmAssociateContext(ctypes.c_void_p(int(hwnd_val)), ctypes.c_void_p(0))
        except Exception:  # noqa: BLE001
            pass

    def _install_sysmenu_guard(self, root) -> None:
        if os.name != "nt" or self._user32 is None or self._old_wndproc is not None:
            return
        try:
            root.update_idletasks()
            hwnd = self._user32.GetParent(root.winfo_id()) or root.winfo_id()
            if not hwnd:
                return
            self._disable_window_ime(hwnd)
            self._disable_window_ime(root.winfo_id())
            if self._canvas is not None:
                self._disable_window_ime(self._canvas.winfo_id())
            wndproc_t = ctypes.WINFUNCTYPE(
                ctypes.c_ssize_t,
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.c_size_t,
                ctypes.c_ssize_t,
            )
            self._user32.CallWindowProcW.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.c_size_t,
                ctypes.c_ssize_t,
            ]
            self._user32.CallWindowProcW.restype = ctypes.c_ssize_t
            self._user32.SetWindowLongPtrW.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
            self._user32.SetWindowLongPtrW.restype = ctypes.c_void_p

            def _wndproc(h, msg, wparam, lparam):
                m_int = int(msg)
                if should_block_win32_sysmenu(self.mc.enabled, m_int, int(wparam)):
                    return 0
                if should_block_ime_or_char_msg(m_int, bool(self.mc.enabled)):
                    return 0
                if m_int == 0x0281:  # WM_IME_SETCONTEXT
                    lparam = 0
                return self._user32.CallWindowProcW(
                    self._old_wndproc, h, msg, wparam, lparam
                )

            cb = wndproc_t(_wndproc)
            old = self._user32.SetWindowLongPtrW(
                hwnd, -4, ctypes.cast(cb, ctypes.c_void_p)
            )
            if old:
                self._hwnd = hwnd
                self._old_wndproc = old
                self._wndproc_cb = cb
        except Exception:  # noqa: BLE001
            pass

    def _uninstall_sysmenu_guard(self) -> None:
        if (
            os.name != "nt"
            or self._user32 is None
            or self._hwnd is None
            or self._old_wndproc is None
        ):
            return
        try:
            self._user32.SetWindowLongPtrW(self._hwnd, -4, self._old_wndproc)
        except Exception:  # noqa: BLE001
            pass
        finally:
            self._hwnd = None
            self._old_wndproc = None
            self._wndproc_cb = None

    def _close(self) -> None:
        self._stop.set()
        self.stop_recording()
        self._uninstall_ll_keyboard_hook()
        self._emergency_stop_all("shutdown")
        self.ctrl.shutdown()
        if self._root is not None:
            try:
                self._root.quit()
                self._root.destroy()
            except Exception:  # noqa: BLE001
                pass
            self._root = None

    def run(self) -> int:
        import tkinter as tk
        from PIL import Image, ImageTk

        winmm = None
        if os.name == "nt":
            try:
                winmm = ctypes.WinDLL("winmm")
                winmm.timeBeginPeriod(1)
            except Exception:  # noqa: BLE001
                winmm = None

        cv2.setNumThreads(1)
        enable_dpi_awareness()
        self._install_signal_handlers()

        if not self.hub.start():
            log.error("FrameHub 启动失败: %s", self.hub.source.last_error)
            return 2

        root = tk.Tk()
        self._root = root
        root.title(self.title)
        root.configure(bg="#111418")
        sw = max(960, int(root.winfo_screenwidth()))
        sh = max(600, int(root.winfo_screenheight()))
        init_w = min(self._game_w + 456, max(960, sw - 40))
        init_h = min(max(self._game_h + 64, 832), max(600, sh - 80))
        root.geometry(f"{init_w}x{init_h}")
        root.minsize(960, 600)
        root.protocol("WM_DELETE_WINDOW", self._close)

        main_frame = tk.Frame(root, bg="#111418")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 左侧常驻视频画布
        canvas = tk.Canvas(
            main_frame,
            bg="#000000",
            highlightthickness=0,
            cursor="crosshair",
            takefocus=1,
        )
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(8, 4), pady=8)
        self._canvas = canvas
        self._img_id = canvas.create_image(0, 0, anchor=tk.NW)
        self._last_render_sig = None

        # 右侧控制与状态面板（紧凑双列排布，确保底部 VR 地图永不被裁剪）
        side = tk.Frame(main_frame, width=420, bg="#181d24", padx=10, pady=8)
        side.pack(side=tk.RIGHT, fill=tk.Y, padx=(4, 8), pady=8)
        side.pack_propagate(False)

        var_mode = tk.StringVar(value="[VIEW] 预览中（点击画面开启接管）")
        self._var_cap = None
        var_vr_title = tk.StringVar(value=self._map_vr_title_text)
        self._var_vr_title = var_vr_title
        var_slots = {
            k: tk.StringVar(value=f"{k}: {v}") for k, v in self._module_slots.items()
        }

        lbl_title = tk.Label(
            side,
            text="MapleBot 主控台 (cw / MS2131)",
            fg="#e6edf3",
            bg="#181d24",
            font=("Microsoft YaHei UI", 10, "bold"),
            anchor="w",
        )
        lbl_title.pack(fill=tk.X, pady=(0, 4))

        lbl_mode = tk.Label(
            side,
            textvariable=var_mode,
            fg="#7ee787",
            bg="#212832",
            font=("Microsoft YaHei UI", 9, "bold"),
            padx=6,
            pady=4,
            anchor="w",
            justify=tk.LEFT,
            wraplength=390,
        )
        lbl_mode.pack(fill=tk.X, pady=(0, 6))

        top_btn_row = tk.Frame(side, bg="#181d24")
        top_btn_row.pack(fill=tk.X, pady=(0, 4))
        top_btn_row.columnconfigure(0, weight=1, uniform="topbtn")
        top_btn_row.columnconfigure(1, weight=1, uniform="topbtn")

        combat_txt, combat_bg, combat_abg = self._combat_button_style()
        var_combat_btn = tk.StringVar(value=combat_txt)
        self._var_combat_btn = var_combat_btn
        btn_combat = tk.Button(
            top_btn_row,
            textvariable=var_combat_btn,
            bg=combat_bg,
            fg="#ffffff",
            activebackground=combat_abg,
            relief=tk.FLAT,
            font=("Microsoft YaHei UI", 9, "bold"),
            pady=5,
            takefocus=0,
            command=self.toggle_combat,
        )
        btn_combat.grid(row=0, column=0, sticky="ew", padx=(0, 2))
        self._btn_combat = btn_combat
        self._last_combat_btn_busy = self._is_combat_or_takeover_active()

        rec_txt, rec_bg, rec_abg = self._record_button_style()
        var_rec_btn = tk.StringVar(value=rec_txt)
        self._var_rec_btn = var_rec_btn
        btn_rec = tk.Button(
            top_btn_row,
            textvariable=var_rec_btn,
            bg=rec_bg,
            fg="#e6edf3",
            activebackground=rec_abg,
            relief=tk.FLAT,
            font=("Microsoft YaHei UI", 9, "bold"),
            pady=5,
            takefocus=0,
            command=self.toggle_recording,
        )
        btn_rec.grid(row=0, column=1, sticky="ew", padx=(2, 0))
        self._btn_rec = btn_rec

        btn_grid = tk.Frame(side, bg="#181d24")
        btn_grid.pack(fill=tk.X, pady=(0, 2))
        btn_grid.columnconfigure(0, weight=1, uniform="btn")
        btn_grid.columnconfigure(1, weight=1, uniform="btn")

        var_view_btn = tk.StringVar(value=self._view_button_text())
        self._var_view_btn = var_view_btn
        tk.Button(
            btn_grid,
            textvariable=var_view_btn,
            bg="#1f6feb",
            fg="#ffffff",
            activebackground="#388bfd",
            relief=tk.FLAT,
            font=("Microsoft YaHei UI", 8),
            pady=3,
            takefocus=0,
            command=self.toggle_view_mode,
        ).grid(row=0, column=0, sticky="ew", padx=(0, 2), pady=1)

        var_align_btn = tk.StringVar(value=self._align_button_text())
        self._var_align_btn = var_align_btn
        tk.Button(
            btn_grid,
            textvariable=var_align_btn,
            bg="#6e40c9",
            fg="#ffffff",
            activebackground="#8957e5",
            relief=tk.FLAT,
            font=("Microsoft YaHei UI", 8),
            pady=3,
            takefocus=0,
            command=self.toggle_align_window_mode,
        ).grid(row=0, column=1, sticky="ew", padx=(2, 0), pady=1)

        var_vision_btn = tk.StringVar(value=self._vision_button_text())
        self._var_vision_btn = var_vision_btn
        tk.Button(
            btn_grid,
            textvariable=var_vision_btn,
            bg="#1b4d3e",
            fg="#7ee787",
            activebackground="#246350",
            relief=tk.FLAT,
            font=("Microsoft YaHei UI", 8),
            pady=3,
            takefocus=0,
            command=self.toggle_vision_overlay,
        ).grid(row=1, column=0, sticky="ew", padx=(0, 2), pady=1)

        tk.Button(
            btn_grid,
            text="按键/吃药/Buff",
            bg="#2d333b",
            fg="#e6edf3",
            activebackground="#3d444d",
            relief=tk.FLAT,
            font=("Microsoft YaHei UI", 8, "bold"),
            pady=3,
            takefocus=0,
            command=self.open_settings_dialog,
        ).grid(row=1, column=1, sticky="ew", padx=(2, 0), pady=1)

        var_snap = tk.StringVar(value="")
        self._var_snap = var_snap

        tk.Button(
            btn_grid,
            text="保存原始无损帧 (PNG)",
            bg="#233a2c",
            fg="#e6edf3",
            activebackground="#2e4d3a",
            relief=tk.FLAT,
            font=("Microsoft YaHei UI", 8),
            pady=3,
            takefocus=0,
            command=lambda: (self.save_raw_snapshot(), var_snap.set(self._last_snapshot_msg)),
        ).grid(row=2, column=0, sticky="ew", padx=(0, 2), pady=1)

        var_latency_btn = tk.StringVar(value=self._latency_btn_label)
        self._var_latency_btn = var_latency_btn
        btn_latency = tk.Button(
            btn_grid,
            textvariable=var_latency_btn,
            bg="#1f3a4b",
            fg="#e6edf3",
            activebackground="#2b5066",
            relief=tk.FLAT,
            font=("Microsoft YaHei UI", 8),
            pady=3,
            takefocus=0,
            state="disabled" if self._latency_testing else "normal",
            command=self.run_crouch_latency_once,
        )
        btn_latency.grid(row=2, column=1, sticky="ew", padx=(2, 0), pady=1)
        self._btn_latency = btn_latency

        tk.Label(
            side,
            textvariable=var_snap,
            fg="#7ee787",
            bg="#181d24",
            font=("Consolas", 8),
            anchor="w",
            justify=tk.LEFT,
            wraplength=396,
        ).pack(fill=tk.X, pady=(0, 2))

        tk.Label(
            side,
            text="模块扩展插槽 (M2~M5)",
            fg="#8b949e",
            bg="#181d24",
            font=("Microsoft YaHei UI", 8, "bold"),
            anchor="w",
        ).pack(fill=tk.X)
        for key in self.MODULE_SLOTS:
            tk.Label(
                side,
                textvariable=var_slots[key],
                fg="#9ea7b3",
                bg="#1e242d",
                font=("Microsoft YaHei UI", 8),
                padx=5,
                pady=2,
                anchor="w",
            ).pack(fill=tk.X, pady=1)

        tk.Label(
            side,
            textvariable=var_vr_title,
            fg="#8b949e",
            bg="#181d24",
            font=("Microsoft YaHei UI", 8, "bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(4, 0))
        tk.Label(
            side,
            text="白:平台 绿:梯/绳 紫:当前 蓝●:跨图 黄○:图内 黄●:人",
            fg="#6e7681",
            bg="#181d24",
            font=("Microsoft YaHei UI", 7),
            anchor="w",
        ).pack(fill=tk.X)
        map_vr_canvas = tk.Canvas(
            side,
            width=396,
            height=220,
            bg="#0d1117",
            highlightthickness=1,
            highlightbackground="#30363d",
            takefocus=0,
        )
        map_vr_canvas.pack(fill=tk.BOTH, expand=True, pady=(2, 2))
        self._map_vr_canvas = map_vr_canvas
        self._map_vr_img_id = map_vr_canvas.create_image(0, 0, anchor=tk.NW)

        def _on_map_vr_cfg(event) -> None:
            raw_w = int(getattr(event, "width", 0)) - 2
            raw_h = int(getattr(event, "height", 0)) - 2
            if raw_w >= 64 and raw_h >= 48:
                self._map_vr_size = (max(240, min(720, raw_w)), max(150, min(480, raw_h)))

        def _on_map_vr_click(event) -> None:
            self.ctrl.handle_outside_click("click_map_vr_safe_zone")
            self.handle_map_vr_click(
                float(getattr(event, "x", 0.0)),
                float(getattr(event, "y", 0.0)),
            )

        map_vr_canvas.bind("<Configure>", _on_map_vr_cfg)
        map_vr_canvas.bind("<Button-1>", _on_map_vr_click)

        tk.Label(
            side,
            text="• 点左侧画面开启接管 | 点右侧/黑边/失焦全松键\n• 悬停目标窗口或任务栏图标按 F9 -> 一键归位(0,0)\n• Esc 透传至游戏",
            fg="#8b949e",
            bg="#181d24",
            font=("Microsoft YaHei UI", 7),
            justify=tk.LEFT,
            anchor="w",
        ).pack(side=tk.BOTTOM, fill=tk.X, pady=(2, 0))

        # 事件绑定：严格遵守点画面内接管、点画面外全松键
        def _on_global_press(event) -> None:
            if event.widget is not canvas:
                self.ctrl.handle_outside_click("click_outside_canvas")

        def _on_canvas_motion(event) -> None:
            self._cur = (event.x, event.y)
            if self._pick_window_mode:
                self.sync_pick_cursor(event.x, event.y, self._content_rect)
            elif self.mc.enabled:
                self.mc.on_motion(event.x, event.y, content_rect=self._content_rect)

        def _on_canvas_btn(button: str, down: bool, event) -> None:
            self._cur = (event.x, event.y)
            if self._align_busy:
                return
            if self._pick_window_mode:
                if down and button == "left":
                    self.align_window_at_canvas_click(
                        event.x,
                        event.y,
                        self._content_rect,
                        async_run=True,
                    )
                elif down and button == "right":
                    self._pick_window_mode = False
                    self._last_snapshot_msg = "已取消窗口归位"
                    self._last_render_sig = None
                return
            if down:
                ok = self.ctrl.handle_canvas_click(
                    event.x,
                    event.y,
                    self._content_rect,
                    button=button,
                    down=True,
                )
                if ok:
                    canvas.focus_set()
            elif self.mc.enabled:
                self.mc.on_button(button, False)

        def _on_wheel(event) -> None:
            if not self.mc.enabled:
                return
            delta = int(getattr(event, "delta", 0))
            if delta > 0:
                self.mc.on_wheel(max(1, delta // 120))
            elif delta < 0:
                self.mc.on_wheel(min(-1, -((-delta) // 120)))

        def _consume_local_key(_event):
            if self.mc.enabled:
                return "break"
            return None

        def _on_focus_out(event) -> None:
            if event.widget is root and not self._foreground_is_ours():
                self.ctrl.handle_focus_loss()

        root.bind_all("<ButtonPress-1>", _on_global_press, add="+")
        root.bind_all("<ButtonPress-2>", _on_global_press, add="+")
        root.bind_all("<ButtonPress-3>", _on_global_press, add="+")
        root.bind("<FocusOut>", _on_focus_out)
        root.bind_all("<KeyPress>", _consume_local_key)
        root.bind_all("<KeyRelease>", _consume_local_key)
        root.bind_all("<Alt_L>", _consume_local_key)
        root.bind_all("<Alt_R>", _consume_local_key)
        root.bind_all("<F10>", _consume_local_key)
        self._install_sysmenu_guard(root)

        canvas.bind("<Motion>", _on_canvas_motion)
        canvas.bind("<ButtonPress-1>", lambda e: _on_canvas_btn("left", True, e))
        canvas.bind("<ButtonRelease-1>", lambda e: _on_canvas_btn("left", False, e))
        canvas.bind("<ButtonPress-2>", lambda e: _on_canvas_btn("middle", True, e))
        canvas.bind("<ButtonRelease-2>", lambda e: _on_canvas_btn("middle", False, e))
        canvas.bind("<ButtonPress-3>", lambda e: _on_canvas_btn("right", True, e))
        canvas.bind("<ButtonRelease-3>", lambda e: _on_canvas_btn("right", False, e))
        canvas.bind("<MouseWheel>", _on_wheel)

        # 独立高频键盘轮询线程（与 UI 刷新解耦）
        self._poller = KeyboardPoller(
            mc=self.mc,
            vks=PASSTHROUGH_VKS,
            is_down_fn=self._is_vk_down,
            should_poll_fn=self._foreground_is_ours,
            poll_interval_s=0.006,
            on_tick_fn=self._check_focus_and_hotkey,
        )
        self._poller.start()

        def _refresh() -> None:
            if self._stop.is_set() or self._root is None:
                return
            t_frame_start = time.monotonic()
            drew = False
            try:
                if self._view_mode == "desktop":
                    frame, st = self.hub.get_latest_raw(copy=False)
                else:
                    frame, st = self.hub.get_latest(copy=False)

                recorded_this_tick = False
                cw = max(1, canvas.winfo_width())
                ch = max(1, canvas.winfo_height())
                cur_sig = None
                if self.mc.enabled or self._pick_window_mode:
                    if (t_frame_start - self._last_draw_t) >= 0.016:
                        cur_sig = self._cur
                    elif self._last_render_sig is not None:
                        cur_sig = self._last_render_sig[-1]
                sig = (
                    st.seq,
                    cw,
                    ch,
                    self.mc.enabled,
                    self._native_1to1,
                    self._view_mode,
                    self._pick_window_mode,
                    self._align_busy,
                    self._show_minimap_roi,
                    self._show_vision_overlay,
                    self.get_last_facing_dir() if self._show_vision_overlay else None,
                    cur_sig,
                )

                if (
                    frame is not None
                    and cw > 10
                    and ch > 10
                    and self._img_id is not None
                    and sig != self._last_render_sig
                ):
                    if self._view_mode == "desktop":
                        disp_frame = prepare_desktop_preview(
                            frame,
                            self._game_w,
                            self._game_h,
                            crop_rect=(self._crop_left, self._crop_top, self._game_w, self._game_h),
                        )
                    else:
                        disp_frame = self._compose_game_overlay_frame(frame)
                        self._last_disp_frame = disp_frame
                        if self._rec_writer is not None:
                            self._record_frame_if_due(disp_frame, now=t_frame_start)
                            recorded_this_tick = True

                    fh, fw = disp_frame.shape[:2]
                    rx, ry, rw, rh = compute_letterbox_rect(fw, fh, cw, ch, native_1to1=self._native_1to1)
                    self._content_rect = (rx, ry, rw, rh)
                    self._last_scale = float(rw) / float(max(1, fw))
                    if rw == fw and rh == fh:
                        view_bgr = disp_frame
                    else:
                        interp = cv2.INTER_AREA if (rw < fw or rh < fh) else cv2.INTER_CUBIC
                        view_bgr = cv2.resize(disp_frame, (rw, rh), interpolation=interp)

                    if self._pick_window_mode:
                        if view_bgr is disp_frame:
                            view_bgr = view_bgr.copy()
                        cv2.rectangle(view_bgr, (0, 0), (rw - 1, rh - 1), (201, 64, 110), 2)
                        cur = self._cur
                        if cur is not None:
                            cx, cy = cur[0] - rx, cur[1] - ry
                            if 0 <= cx < rw and 0 <= cy < rh:
                                cv2.line(view_bgr, (cx - 14, cy), (cx + 14, cy), (201, 64, 110), 2)
                                cv2.line(view_bgr, (cx, cy - 14), (cx, cy + 14), (201, 64, 110), 2)
                    elif self.mc.enabled:
                        if view_bgr is disp_frame:
                            view_bgr = view_bgr.copy()
                        cv2.rectangle(view_bgr, (0, 0), (rw - 1, rh - 1), (0, 255, 0), 2)
                        cur = self._cur
                        if cur is not None:
                            cx, cy = cur[0] - rx, cur[1] - ry
                            if 0 <= cx < rw and 0 <= cy < rh:
                                cv2.line(view_bgr, (cx - 10, cy), (cx + 10, cy), (0, 0, 255), 1)
                                cv2.line(view_bgr, (cx, cy - 10), (cx, cy + 10), (0, 0, 255), 1)

                    contig = np.ascontiguousarray(view_bgr)
                    if self._photo is None or self._photo_size != (rw, rh):
                        self._photo = ImageTk.PhotoImage(Image.new("RGB", (rw, rh)))
                        self._photo_size = (rw, rh)
                        canvas.itemconfig(self._img_id, image=self._photo)
                    canvas.coords(self._img_id, rx, ry)
                    self._photo.paste(Image.frombuffer("RGB", (rw, rh), contig, "raw", "BGR", 0, 1))
                    self._last_render_sig = sig
                    self._last_draw_t = time.monotonic()
                    self._disp_frames += 1
                    self._disp_times.append(self._last_draw_t)
                    drew = True

                if self._rec_writer is not None and not recorded_this_tick:
                    if self._view_mode == "desktop":
                        rec_base, _ = self.hub.get_latest(copy=False)
                        rec_frame = (
                            self._compose_game_overlay_frame(rec_base)
                            if rec_base is not None
                            else None
                        )
                    else:
                        rec_frame = self._last_disp_frame
                        if rec_frame is None and frame is not None:
                            rec_frame = self._compose_game_overlay_frame(frame)
                    self._record_frame_if_due(rec_frame, now=t_frame_start)

                now_t = time.monotonic()
                if (now_t - self._last_sidebar_t) >= 0.10:
                    self._last_sidebar_t = now_t
                    self._update_sidebar(st, var_mode, self._var_cap, None, var_slots, lbl_mode)
            except Exception as exc:  # noqa: BLE001
                log.exception("UI 刷新回调异常（已恢复）: %s", exc)
            finally:
                if not self._stop.is_set() and self._root is not None:
                    if drew:
                        rem_ms = int(max(1.0, (1.0 / 60.0 - (time.monotonic() - t_frame_start)) * 1000.0))
                        root.after(rem_ms, _refresh)
                    else:
                        root.after(8, _refresh)

        if self._ocr_worker is not None and not self._ocr_worker.running:
            try:
                self._ocr_worker.start()
            except Exception as exc:  # noqa: BLE001
                log.warning("启动 OCR 工作器失败（忽略）: %s", exc)
        self._analysis_thread = threading.Thread(
            target=self._analysis_loop,
            name="ui-analysis-bg",
            daemon=True,
        )
        self._analysis_thread.start()
        root.after(16, _refresh)
        try:
            root.mainloop()
        finally:
            self._stop.set()
            self.stop_recording()
            if self._analysis_thread is not None:
                self._analysis_thread.join(timeout=2.0)
                self._analysis_thread = None
            self._uninstall_ll_keyboard_hook()
            self._uninstall_sysmenu_guard()
            if self._poller is not None:
                self._poller.stop()
            if self._ocr_worker is not None:
                try:
                    self._ocr_worker.stop()
                except Exception:  # noqa: BLE001
                    pass
            if self._vision_pipeline is not None:
                try:
                    self._vision_pipeline.stop()
                except Exception:  # noqa: BLE001
                    pass
            self._emergency_stop_all("shutdown")
            self.ctrl.shutdown()
            self.hub.stop(close_source=True)
            if self.hid is not None:
                try:
                    self.hid.release_all()
                finally:
                    self.hid.close()
            if winmm is not None:
                try:
                    winmm.timeEndPeriod(1)
                except Exception:  # noqa: BLE001
                    pass
        return 0

    def _update_sidebar(
        self,
        st: FrameStatus,
        var_mode,
        var_cap,
        var_lat,
        var_slots: dict,
        lbl_mode,
    ) -> None:
        if self._var_align_btn is not None:
            self._var_align_btn.set(self._align_button_text())
        if self._var_roi_btn is not None:
            self._var_roi_btn.set(self._roi_button_text())
        if self._var_bot_status is not None:
            self._var_bot_status.set(self._live_controller.status_text())
        self._sync_combat_btn_ui()
        self._sync_record_btn_ui()
        if self._var_bot_btn is not None:
            self._var_bot_btn.set(self._bot_button_text())
        if self._var_snap is not None:
            self._var_snap.set(self._last_snapshot_msg)
        if self._align_busy:
            var_mode.set("[ALIGN] 正在通过盒子归位窗口至左上角...")
            lbl_mode.configure(fg="#d2a8ff", bg="#271c3d")
        elif self._pick_window_mode:
            var_mode.set("[PICK] 直接点目标窗口任意位置或底部任务栏图标即可一键归位（右键取消）")
            lbl_mode.configure(fg="#d2a8ff", bg="#271c3d")
        elif self.mc.enabled:
            var_mode.set("[TAKEOVER] 接管中（点外部区域/失焦全松键）")
            lbl_mode.configure(fg="#7ee787", bg="#163022")
        else:
            var_mode.set(f"[VIEW] 预览中 ({self.ctrl.last_reason}) - 点击左侧画面开启接管")
            lbl_mode.configure(fg="#f0b849", bg="#212832")

        if var_cap is not None:
            now_fps_t = time.monotonic()
            while len(self._disp_times) >= 2 and (now_fps_t - self._disp_times[0]) > 1.5:
                self._disp_times.popleft()
            if len(self._disp_times) >= 2:
                span = max(1e-3, self._disp_times[-1] - self._disp_times[0])
                disp_fps = (len(self._disp_times) - 1) / span
            else:
                dt = max(1e-3, now_fps_t - self._t_start)
                disp_fps = self._disp_frames / dt
            fourcc_tag = f"{st.fourcc} [有损!]" if st.fourcc == "MJPG" else st.fourcc
            scale_tag = (
                "1:1 原生 (零缩放)"
                if abs(self._last_scale - 1.0) < 1e-4
                else f"{self._last_scale:.3f}x 缩放"
            )
            view_tag = (
                f"{self._desktop_w}桌面->缩{self._game_w}"
                if self._view_mode == "desktop"
                else f"{self._game_w}游戏(1:1裁剪)"
            )
            var_cap.set(
                f"视图模式: {view_tag}\n"
                f"源尺寸:   {st.source_size[0]}x{st.source_size[1]} (L{self._crop_left}/T{self._crop_top}/R{self.crop_right}/B{self._crop_bottom})\n"
                f"工作网格: {st.game_size[0]}x{st.game_size[1]}\n"
                f"格式/锐度:{fourcc_tag}  Lap={st.sharpness:.0f}\n"
                f"显示比例: {scale_tag}\n"
                f"逻辑HID:  {self.mc.hid_w}x{self.mc.hid_h}\n"
                f"采集/显示:{st.capture_fps:5.1f} / {disp_fps:4.1f} fps\n"
                f"冻帧/重连:{int(st.frozen)} / {st.reconnects}  读耗:{st.last_read_ms:.1f}ms"
            )
        if var_lat is not None:
            var_lat.set(
                f"采集延迟: {float(self.latency_cfg.get('capture_latency_ms', 0.0)):6.2f} ms\n"
                f"盒子按键: {float(self.latency_cfg.get('hid_key_latency_ms', 0.0)):6.2f} ms\n"
                f"盒子鼠标: {float(self.latency_cfg.get('hid_mouse_latency_ms', 0.0)):6.2f} ms\n"
                f"端到端:   {float(self.latency_cfg.get('e2e_latency_ms', 0.0)):6.2f} ms\n"
                f"实时派发: {self.mc.last_hid_dispatch_ms:6.2f} ms (K{self.mc.stats['keys']}/M{self.mc.stats['moves']})"
            )
        for k, v in self._module_slots.items():
            if k in var_slots:
                var_slots[k].set(f"{k}: {v}")
        if self._var_vr_title is not None:
            self._var_vr_title.set(self._map_vr_title_text)

        if self._map_vr_canvas is not None and self._map_vr_img_id is not None:
            with self._overlay_lock:
                vr_img = self._bg_map_vr_img
                vr_seq = self._bg_map_vr_seq
            if vr_img is not None and vr_seq != self._last_pasted_vr_seq:
                from PIL import Image, ImageTk

                self._last_pasted_vr_seq = vr_seq
                vh, vw = vr_img.shape[:2]
                contig = np.ascontiguousarray(vr_img)
                if self._map_vr_photo is None or self._map_vr_photo_size != (vw, vh):
                    self._map_vr_photo = ImageTk.PhotoImage(Image.new("RGB", (vw, vh)))
                    self._map_vr_photo_size = (vw, vh)
                    self._map_vr_canvas.itemconfig(self._map_vr_img_id, image=self._map_vr_photo)
                self._map_vr_photo.paste(Image.frombuffer("RGB", (vw, vh), contig, "raw", "BGR", 0, 1))
