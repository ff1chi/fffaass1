"""纯视觉标题栏定位与易键鼠盒子平滑拖拽归位模块。

严格遵守双机隔离规范：
    1. 仅基于采集卡原始桌面帧（1920x1080）做像素分析，零本地 Win32 抓窗或窗口句柄调用；
    2. 仅通过 HidBackend（易键鼠双头盒子 USB-HID）下发绝对坐标与左键拖拽；
    3. 拖拽终点避开屏幕边缘（end_x >= 12, end_y >= 8），防止触发 Windows Aero Snap；
    4. 拖拽循环采用随机抖动间隔，外层 try...finally 必松左键并调用 release_all()。
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from hid.hid_box import HidBackend


@dataclass(frozen=True)
class WindowTitlebarHit:
    """标题栏视觉定位结果。"""

    bar_left: int
    bar_top: int
    bar_width: int
    bar_height: int
    grab_x: int
    grab_y: int
    method: str = "click_scan"


def _row_matches(
    frame_f32: np.ndarray,
    y: int,
    x: int,
    ref_bgr: np.ndarray,
    color_tol: float,
) -> bool:
    diff = np.abs(frame_f32[y, x] - ref_bgr)
    return float(np.max(diff)) <= color_tol


def _scan_titlebar_at(
    frame_f32: np.ndarray,
    click_x: int,
    click_y: int,
    color_tol: float,
    max_bar_h: int,
    max_gap_x: int,
) -> tuple[int, int, int, int]:
    h, w = frame_f32.shape[:2]
    patch = frame_f32[
        max(0, click_y - 1) : min(h, click_y + 2),
        max(0, click_x - 1) : min(w, click_x + 2),
    ]
    ref_bgr = np.median(patch.reshape(-1, 3), axis=0).astype(np.float32)

    # 1. 沿点击列向上/向下扫描确定标题栏上下边界（允许跨过 1px 细边）
    bar_top = click_y
    gap = 0
    for y in range(click_y - 1, max(-1, click_y - max_bar_h - 1), -1):
        if _row_matches(frame_f32, y, click_x, ref_bgr, color_tol):
            bar_top = y
            gap = 0
        else:
            gap += 1
            if gap > 1:
                break

    bar_bottom = click_y
    gap = 0
    for y in range(click_y + 1, min(h, click_y + max_bar_h + 1)):
        if _row_matches(frame_f32, y, click_x, ref_bgr, color_tol):
            bar_bottom = y
            gap = 0
        else:
            gap += 1
            if gap > 1:
                break

    # 2. 多行联合水平扫描，穿过标题文字/图标/右上角按钮，跨出窗口进入壁纸即停
    probe_ys = sorted(
        {
            bar_top,
            min(bar_bottom, bar_top + 1),
            click_y,
            max(bar_top, bar_bottom - 1),
            bar_bottom,
        }
    )

    def _col_matches(cx: int) -> bool:
        for py in probe_ys:
            if _row_matches(frame_f32, py, cx, ref_bgr, color_tol):
                return True
        return False

    bar_left = click_x
    gap = 0
    for x in range(click_x - 1, -1, -1):
        if _col_matches(x):
            bar_left = x
            gap = 0
        else:
            gap += 1
            if gap > max_gap_x:
                break

    bar_right = click_x
    gap = 0
    for x in range(click_x + 1, w):
        if _col_matches(x):
            bar_right = x
            gap = 0
        else:
            gap += 1
            if gap > max_gap_x:
                break

    return bar_left, bar_top, bar_right - bar_left + 1, bar_bottom - bar_top + 1


def detect_titlebar_from_click(
    raw_frame: np.ndarray,
    click_x: int,
    click_y: int,
    color_tol: float = 28.0,
    max_bar_h: int = 44,
    max_gap_x: int = 16,
) -> WindowTitlebarHit:
    """根据用户在全桌面画面中的点击坐标，纯视觉定位所属窗口标题栏区域与安全抓取点。"""
    if raw_frame is None or raw_frame.ndim != 3 or raw_frame.shape[2] < 3:
        raise ValueError("raw_frame 必须为 3 通道 BGR 图像")
    h, w = raw_frame.shape[:2]
    cx = max(0, min(w - 1, int(click_x)))
    cy = max(0, min(h - 1, int(click_y)))
    frame_f32 = raw_frame[:, :, :3].astype(np.float32)

    best = _scan_titlebar_at(frame_f32, cx, cy, color_tol, max_bar_h, max_gap_x)
    method = "click_scan"
    if best[2] < 60:
        for dy in (-4, 4):
            ny = max(0, min(h - 1, cy + dy))
            cand = _scan_titlebar_at(frame_f32, cx, ny, color_tol, max_bar_h, max_gap_x)
            if cand[2] > best[2]:
                best = cand

    bar_left, bar_top, bar_width, bar_height = best
    if bar_width < 60:
        bar_left = max(0, cx - 24)
        bar_top = max(0, cy - 8)
        bar_width = min(w - bar_left, 1366)
        bar_height = 30
        method = "click_fallback"

    min_gx = bar_left + (24 if bar_width >= 80 else max(4, bar_width // 4))
    max_gx = (
        (bar_left + bar_width - 140)
        if bar_width > 220
        else (bar_left + max(bar_width - 8, 0))
    )
    if max_gx < min_gx:
        grab_x = bar_left + bar_width // 2
    else:
        grab_x = max(min_gx, min(cx, max_gx))

    if bar_height >= 16:
        grab_y = max(bar_top + 8, min(cy, bar_top + bar_height - 4))
    else:
        grab_y = bar_top + max(bar_height // 2, 0)

    return WindowTitlebarHit(
        bar_left=int(bar_left),
        bar_top=int(bar_top),
        bar_width=int(bar_width),
        bar_height=int(bar_height),
        grab_x=int(grab_x),
        grab_y=int(grab_y),
        method=method,
    )


def _bounded_bright_span(
    row: np.ndarray,
    seg_l: int,
    seg_r: int,
    max_gap: int = 56,
    max_span: int = 1398,
) -> tuple[int, int]:
    """从已知标题栏亮区主段 [seg_l, seg_r] 向两侧受控扩展，仅跳过图标/标题文字等窄缺口。

    严禁跨越宽暗区无条件连接外部亮色窗口或浅色壁纸。
    """
    w = int(row.shape[0])
    x_left = int(seg_l)
    gap = 0
    for x in range(int(seg_l) - 1, -1, -1):
        if bool(row[x]):
            if (int(seg_r) - x + 1) > max_span:
                break
            x_left = x
            gap = 0
        else:
            gap += 1
            if gap > max_gap:
                break

    x_right = int(seg_r)
    gap = 0
    for x in range(int(seg_r) + 1, w):
        if bool(row[x]):
            if (x - x_left + 1) > max_span:
                break
            x_right = x
            gap = 0
        else:
            gap += 1
            if gap > max_gap:
                break

    return x_left, x_right


def _locate_client_left_border(
    gray: np.ndarray,
    bar_x0: int,
    span_w: int,
    origin_y: int,
    game_w: int,
    game_h: int,
) -> int:
    """结合标题栏总宽与垂直边缘梯度，剥离 7px DWM 透明外框与 1px 实体边框，定位客户区左原点。"""
    h, w = gray.shape[:2]
    cy0 = min(h - 1, origin_y + 20)
    cy1 = min(h, origin_y + min(game_h - 20, 260))
    if cy1 <= cy0:
        return bar_x0

    # 窗口比客户区宽 >= 8px 时（含左右 7px DWM 透明外框 + 1px 实体边框），在右侧偏移带检索实体左边框
    extra_w = int(span_w) - int(game_w)
    if extra_w >= 8:
        cand_lo = max(0, bar_x0 + 4)
        cand_hi = min(w - 2, bar_x0 + min(14, extra_w))
        best_bx = -1
        best_grad = 0.0
        for bx in range(cand_lo, cand_hi + 1):
            col_b = gray[cy0:cy1, bx]
            col_in = gray[cy0:cy1, bx + 1]
            diff_val = float(np.mean(np.abs(col_in - col_b)))
            if float(np.std(col_b)) < 22.0 and diff_val > best_grad:
                best_grad = diff_val
                best_bx = bx
        if best_bx >= 0 and best_grad >= 12.0:
            return best_bx + 1
        return bar_x0 + max(1, extra_w // 2)

    # 1px 实体边框（深色或浅灰）检测：边框列垂直方差低且与右侧客户区首列存在明显灰度跃变
    if (bar_x0 + 1) < w:
        col0 = gray[cy0:cy1, bar_x0]
        col1 = gray[cy0:cy1, bar_x0 + 1]
        mean0 = float(np.mean(col0))
        mean1 = float(np.mean(col1))
        std0 = float(np.std(col0))
        if std0 < 16.0 and abs(mean1 - mean0) >= 18.0:
            if extra_w >= 1 or mean0 < 45.0 or (100.0 <= mean0 <= 215.0 and abs(mean1 - mean0) >= 22.0):
                return bar_x0 + 1

    return bar_x0


def detect_client_origin_from_raw(
    raw_bgr: np.ndarray,
    game_w: int = 1366,
    game_h: int = 768,
) -> tuple[int, int] | None:
    """基于全桌面 BGR 图像自动检测 1366x768 游戏客户区左上角原点 `(origin_x, origin_y)`。

    通过全宽亮白标题栏特征（避开左侧图标/文字与右侧窗口按钮的中段无字区），
    并精确定位标题栏底部分隔线与左实体边框，消除 1~2px 标题栏/边框残留与 7px DWM 外框偏移。
    """
    if raw_bgr is None or raw_bgr.ndim != 3 or raw_bgr.shape[2] < 3:
        return None
    h, w = raw_bgr.shape[:2]
    gw = int(game_w)
    gh = int(game_h)
    if gw <= 0 or gh <= 0 or w < gw or h < gh:
        return None

    bgr = raw_bgr[:, :, :3].astype(np.int16)
    min_c = np.min(bgr, axis=2)
    max_c = np.max(bgr, axis=2)
    bright = (min_c >= 200) & ((max_c - min_c) <= 28)

    gray = (
        0.114 * bgr[:, :, 0].astype(np.float32)
        + 0.587 * bgr[:, :, 1].astype(np.float32)
        + 0.299 * bgr[:, :, 2].astype(np.float32)
    )

    scan_y_limit = min(h, max(1, min(h - gh + 44, 360)))
    min_seg_len = max(60, int(gw * 0.35))
    min_total_bright = max(120, int(gw * 0.72))
    max_span_w = gw + 32

    bar_rows: list[int] = []
    bar_lefts: list[int] = []
    bar_rights: list[int] = []
    started = False
    miss_streak = 0

    for y in range(scan_y_limit):
        row = bright[y]
        matched_span: tuple[int, int] | None = None
        if int(np.count_nonzero(row)) >= min_total_bright:
            padded = np.concatenate(([False], row, [False]))
            diffs = np.diff(padded.astype(np.int8))
            starts = np.where(diffs == 1)[0]
            ends = np.where(diffs == -1)[0] - 1
            if len(starts) > 0:
                lengths = ends - starts + 1
                best_idx = int(np.argmax(lengths))
                if int(lengths[best_idx]) >= min_seg_len:
                    seg_l = int(starts[best_idx])
                    seg_r = int(ends[best_idx])
                    x_left, x_right = _bounded_bright_span(
                        row,
                        seg_l,
                        seg_r,
                        max_gap=56,
                        max_span=max_span_w,
                    )
                    span_w = x_right - x_left + 1
                    if (gw - 20) <= span_w <= max_span_w:
                        total_b = int(np.count_nonzero(row[x_left : x_right + 1]))
                        mid_l = x_left + int(gw * 0.20)
                        mid_r = min(w, x_left + int(gw * 0.80))
                        mid_len = max(1, mid_r - mid_l)
                        mid_ratio = float(np.count_nonzero(row[mid_l:mid_r])) / float(mid_len)
                        if total_b >= min_total_bright and mid_ratio >= 0.90:
                            matched_span = (x_left, x_right)

        if matched_span is not None:
            started = True
            miss_streak = 0
            bar_rows.append(y)
            bar_lefts.append(matched_span[0])
            bar_rights.append(matched_span[1])
        elif started:
            miss_streak += 1
            if miss_streak >= 2:
                break

    if len(bar_rows) > 0:
        y_top = bar_rows[0]
        bar_x0 = int(round(float(np.median(np.array(bar_lefts, dtype=np.float32)))))
        bar_x1 = int(round(float(np.median(np.array(bar_rights, dtype=np.float32)))))
        span_w = bar_x1 - bar_x0 + 1

        mid_l = max(0, bar_x0 + gw // 4)
        mid_r = min(w, bar_x0 + (3 * gw) // 4)
        mid_len = max(1, mid_r - mid_l)
        y_bot = bar_rows[-1]
        for yy in range(y_top + 1, min(h, y_top + 44)):
            if float(np.count_nonzero(bright[yy, mid_l:mid_r])) / float(mid_len) >= 0.85:
                y_bot = yy
            elif yy > y_bot:
                break
        origin_y = y_bot + 1

        # 跳过标题栏底部 1~2px 浅灰过渡行/分隔线（灰度 100~205 或深色分隔线 < 45），锁定分隔线之下首行客户区
        sep_l = max(0, bar_x0 + int(gw * 0.20))
        sep_r = min(w, bar_x0 + int(gw * 0.80))
        if sep_r > sep_l:
            for _step in range(2):
                if origin_y + 1 >= h:
                    break
                cur_row = gray[origin_y, sep_l:sep_r]
                nxt_row = gray[origin_y + 1, sep_l:sep_r]
                cur_mean = float(np.mean(cur_row))
                cur_std = float(np.std(cur_row))
                nxt_mean = float(np.mean(nxt_row))
                edge_jump = float(np.mean(np.abs(nxt_row - cur_row)))
                is_dark_sep = cur_mean < 45.0 and cur_std <= 12.0 and nxt_mean >= 45.0
                is_light_gray_sep = (
                    100.0 <= cur_mean <= 205.0
                    and cur_std <= 14.0
                    and edge_jump >= 14.0
                    and abs(nxt_mean - cur_mean) >= 12.0
                )
                if is_dark_sep or is_light_gray_sep:
                    origin_y += 1
                else:
                    break

        origin_x = _locate_client_left_border(
            gray=gray,
            bar_x0=bar_x0,
            span_w=span_w,
            origin_y=origin_y,
            game_w=gw,
            game_h=gh,
        )

        origin_x = max(0, min(w - gw, int(origin_x)))
        origin_y = max(0, min(h - gh, int(origin_y)))
        return (origin_x, origin_y)

    # 未检测到宽亮白标题栏：仅当顶部无白边且 [0:gh, 0:gw] 为有效非纯暗画面时返回 (0/1, 0)
    top_mid_l = int(gw * 0.20)
    top_mid_r = min(w, int(gw * 0.80))
    top_mid_ratio = float(np.count_nonzero(bright[0, top_mid_l:top_mid_r])) / float(
        max(1, top_mid_r - top_mid_l)
    )
    if top_mid_ratio >= 0.85:
        return None

    top_strip = gray[: min(5, h), :gw]
    if float(np.mean(top_strip)) >= 25.0:
        origin_x = _locate_client_left_border(
            gray=gray,
            bar_x0=0,
            span_w=gw,
            origin_y=0,
            game_w=gw,
            game_h=gh,
        )
        return (origin_x, 0)

    return None


def detect_game_window_titlebar(
    raw_frame: np.ndarray,
    expected_w: int = 1366,
    expected_h: int = 768,
) -> WindowTitlebarHit | None:
    """自动扫描全桌面帧中宽度匹配 expected_w 的亮色窗口标题栏（可选辅助定位）。"""
    if raw_frame is None or raw_frame.ndim != 3 or raw_frame.shape[2] < 3:
        return None
    h, w = raw_frame.shape[:2]
    bgr = raw_frame[:, :, :3].astype(np.int16)
    min_c = np.min(bgr, axis=2)
    max_c = np.max(bgr, axis=2)
    bright_mask = (min_c >= 200) & ((max_c - min_c) <= 28)

    y_limit = min(h, max(1, h - expected_h + 48))
    min_w = max(80, int(expected_w) - 16)
    max_w = int(expected_w) + 32

    for y in range(y_limit):
        if y + expected_h > h + 40:
            break
        row = bright_mask[y]
        if int(np.count_nonzero(row)) < min_w:
            continue
        padded = np.concatenate(([False], row, [False]))
        diffs = np.diff(padded.astype(np.int8))
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0] - 1
        for x0, x1 in zip(starts, ends):
            seg_w = int(x1 - x0 + 1)
            if not (min_w <= seg_w <= max_w):
                continue
            mid_x = int((x0 + x1) // 2)
            mid_l = int(x0 + seg_w // 4)
            mid_r = max(mid_l + 1, int(x0 + (3 * seg_w) // 4))
            bh = 1
            for dy in range(1, min(44, h - y)):
                ratio = float(np.count_nonzero(bright_mask[y + dy, mid_l:mid_r])) / float(
                    mid_r - mid_l
                )
                if ratio >= 0.85:
                    bh += 1
                else:
                    break
            grab_y = y + (max(8, bh // 2) if bh >= 16 else bh // 2)
            return WindowTitlebarHit(
                bar_left=int(x0),
                bar_top=int(y),
                bar_width=seg_w,
                bar_height=bh,
                grab_x=mid_x,
                grab_y=int(grab_y),
                method="auto_bright_bar",
            )
    return None


def detect_window_titlebar_containing_point(
    raw_frame: np.ndarray,
    click_x: int,
    click_y: int,
    expected_w: int = 1366,
    expected_h: int = 768,
) -> WindowTitlebarHit | None:
    """当用户点击窗口任意区域时，上溯检测是否落在某个可见亮色窗口（含标题栏）内部。"""
    hit = detect_game_window_titlebar(
        raw_frame,
        expected_w=expected_w,
        expected_h=expected_h,
    )
    if hit is None:
        return None
    cx = int(click_x)
    cy = int(click_y)
    if (
        hit.bar_left <= cx <= hit.bar_left + hit.bar_width
        and hit.bar_top <= cy <= hit.bar_top + hit.bar_height + int(expected_h) + 16
    ):
        return hit
    return None


def compute_drag_plan(
    hit: WindowTitlebarHit,
    target_x: int = 0,
    target_y: int = 0,
    desktop_w: int = 1920,
    desktop_h: int = 1080,
    snap_tol_px: int = 2,
) -> tuple[tuple[int, int], tuple[int, int], bool]:
    """计算从标题栏抓取点拖拽至目标左上角 (0, 0) 的安全起止坐标（严禁拖向 y < 0 触发 Aero Snap 弹回）。"""
    safe_tx = max(0, int(target_x))
    safe_ty = max(0, int(target_y))
    if abs(hit.bar_left - safe_tx) <= snap_tol_px and abs(hit.bar_top - safe_ty) <= snap_tol_px:
        return (hit.grab_x, hit.grab_y), (hit.grab_x, hit.grab_y), True

    dx = safe_tx - int(hit.bar_left)
    dy = safe_ty - int(hit.bar_top)
    sx, sy = int(hit.grab_x), int(hit.grab_y)
    ex, ey = sx + dx, sy + dy

    if ex < 12:
        shift_x = 12 - ex
        max_sx = int(hit.bar_left) + int(hit.bar_width) - 12
        if sx + shift_x <= max_sx:
            sx += shift_x
            ex += shift_x

    if ey < 8:
        shift_y = 8 - ey
        max_sy = int(hit.bar_top) + max(int(hit.bar_height) - 2, 0)
        if sy + shift_y <= max_sy:
            sy += shift_y
            ey += shift_y

    # 钳位终点同时保证窗口新左上角 bar_left + (ex - sx) >= 0 且 bar_top + (ey - sy) >= 0
    ex = max(12, max(sx - int(hit.bar_left), min(int(desktop_w) - 12, ex)))
    ey = max(8, max(sy - int(hit.bar_top), min(int(desktop_h) - 12, ey)))
    sx = max(0, min(int(desktop_w) - 1, sx))
    sy = max(0, min(int(desktop_h) - 1, sy))
    return (sx, sy), (ex, ey), False


def drag_window_to_top_left(
    hid: HidBackend,
    start_xy: tuple[int, int],
    end_xy: tuple[int, int],
    desktop_w: int = 1920,
    desktop_h: int = 1080,
    steps: int = 14,
    rng: random.Random | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bool:
    """通过易键鼠双头盒子执行缓出平滑左键拖拽，结束必松左键并 release_all()。"""
    if hid is None or not hid.opened:
        return False

    r = rng or random.Random()
    hid.set_resolution(int(desktop_w), int(desktop_h))
    sx, sy = int(start_xy[0]), int(start_xy[1])
    ex, ey = int(end_xy[0]), int(end_xy[1])
    n_steps = max(2, int(steps))
    left_down = False

    try:
        if not hid.move_abs(sx, sy):
            return False
        sleep_fn(r.uniform(0.025, 0.045))
        if not hid.mouse_button("left", True):
            return False
        left_down = True
        sleep_fn(r.uniform(0.030, 0.055))

        for i in range(1, n_steps + 1):
            t = float(i) / float(n_steps)
            eased = 1.0 - (1.0 - t) ** 2
            px = int(round(sx + (ex - sx) * eased))
            py = int(round(sy + (ey - sy) * eased))
            hid.move_abs(px, py)
            sleep_fn(r.uniform(0.008, 0.018))

        sleep_fn(r.uniform(0.025, 0.045))
        ok_up = hid.mouse_button("left", False)
        left_down = False
        return bool(ok_up)
    finally:
        if left_down:
            try:
                hid.mouse_button("left", False)
            except Exception:  # noqa: BLE001
                pass
        try:
            hid.release_all()
        except Exception:  # noqa: BLE001
            pass


def rescue_window_via_taskbar(
    hid: HidBackend,
    icon_x: int,
    icon_y: int,
    desktop_w: int = 1920,
    desktop_h: int = 1080,
    target_xy: tuple[int, int] | None = None,
    steps: int = 12,
    rng: random.Random | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bool:
    """点击任务栏图标，通过 Shift+右键 -> 移动(M) -> ↓ 将出屏窗口拉回屏幕中央。"""
    if hid is None or not hid.opened:
        return False

    r = rng or random.Random()
    hid.set_resolution(int(desktop_w), int(desktop_h))
    ix = max(0, min(int(desktop_w) - 1, int(icon_x)))
    iy = max(0, min(int(desktop_h) - 1, int(icon_y)))
    tx, ty = (
        target_xy
        if target_xy is not None
        else (int(desktop_w) // 2, int(desktop_h) // 2)
    )
    tx = max(0, min(int(desktop_w) - 1, int(tx)))
    ty = max(0, min(int(desktop_h) - 1, int(ty)))
    n_steps = max(2, int(steps))

    try:
        if not hid.move_abs(ix, iy):
            return False
        sleep_fn(r.uniform(0.035, 0.060))

        # Shift + 右键打开任务栏经典窗口菜单
        hid.press("0x10")
        sleep_fn(r.uniform(0.025, 0.045))
        hid.mouse_button("right", True)
        sleep_fn(r.uniform(0.025, 0.045))
        hid.mouse_button("right", False)
        sleep_fn(r.uniform(0.030, 0.050))
        hid.release("0x10")
        sleep_fn(r.uniform(0.140, 0.210))

        # 单次按 M(0x4D) 选中“移动(M)”
        hid.press("0x4D")
        sleep_fn(r.uniform(0.025, 0.045))
        hid.release("0x4D")
        sleep_fn(r.uniform(0.070, 0.110))

        # 单次按 ↓(0x28) 让窗口吸附到鼠标光标
        hid.press("0x28")
        sleep_fn(r.uniform(0.025, 0.045))
        hid.release("0x28")
        sleep_fn(r.uniform(0.060, 0.095))

        for i in range(1, n_steps + 1):
            t = float(i) / float(n_steps)
            eased = 1.0 - (1.0 - t) ** 2
            px = int(round(ix + (tx - ix) * eased))
            py = int(round(iy + (ty - iy) * eased))
            hid.move_abs(px, py)
            sleep_fn(r.uniform(0.008, 0.018))

        sleep_fn(r.uniform(0.035, 0.060))
        hid.mouse_button("left", True)
        sleep_fn(r.uniform(0.025, 0.045))
        return bool(hid.mouse_button("left", False))
    finally:
        try:
            hid.release_all()
        except Exception:  # noqa: BLE001
            pass


def align_window_via_taskbar_to_top_left(
    hid: HidBackend,
    icon_x: int,
    icon_y: int,
    game_w: int = 1366,
    desktop_w: int = 1920,
    desktop_h: int = 1080,
    target_x: int = 0,
    target_y: int = 0,
    steps: int = 14,
    rng: random.Random | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bool:
    """点击底部任务栏图标，通过 Shift+右键 -> M -> ↓ 一步直接将窗口归位至左上角 (0, 0)。"""
    if hid is None or not hid.opened:
        return False

    r = rng or random.Random()
    dw = int(desktop_w)
    dh = int(desktop_h)
    safe_tx = max(0, int(target_x))
    safe_ty = max(0, int(target_y))
    hid.set_resolution(dw, dh)
    ix = max(0, min(dw - 1, int(icon_x)))
    iy = max(0, min(dh - 1, int(icon_y)))
    end_x = max(12, min(dw - 12, safe_tx + int(game_w) // 2))
    end_y = max(16, min(dh - 12, safe_ty + 16))
    n_steps = max(2, int(steps))

    try:
        if not hid.move_abs(ix, iy):
            return False
        sleep_fn(r.uniform(0.120, 0.180))

        # Shift + 右键打开任务栏经典窗口菜单
        hid.press("0x10")
        sleep_fn(r.uniform(0.080, 0.120))
        hid.mouse_button("right", True)
        sleep_fn(r.uniform(0.035, 0.055))
        hid.mouse_button("right", False)
        sleep_fn(r.uniform(0.060, 0.090))
        hid.release("0x10")
        sleep_fn(r.uniform(0.280, 0.380))

        # 单次按 M(0x4D) 进入窗口移动模式
        hid.press("0x4D")
        sleep_fn(r.uniform(0.025, 0.045))
        hid.release("0x4D")
        sleep_fn(r.uniform(0.100, 0.150))

        # 单次按 ↓(0x28) 让窗口吸附到光标（Windows 自动将光标锁在标题栏正中）
        hid.press("0x28")
        sleep_fn(r.uniform(0.025, 0.045))
        hid.release("0x28")
        sleep_fn(r.uniform(0.090, 0.140))

        # 从目标正下方偏上的安全起点滑向 (end_x, end_y)，避免从底部任务栏拖拽触底或漂移
        glide_start_x = end_x
        glide_start_y = min(dh - 200, max(end_y + 80, end_y + 120))
        if not hid.move_abs(glide_start_x, glide_start_y):
            return False
        sleep_fn(r.uniform(0.025, 0.045))

        for i in range(1, n_steps + 1):
            t = float(i) / float(n_steps)
            eased = 1.0 - (1.0 - t) ** 2
            px = int(round(glide_start_x + (end_x - glide_start_x) * eased))
            py = int(round(glide_start_y + (end_y - glide_start_y) * eased))
            if i == n_steps:
                px, py = end_x, end_y
            hid.move_abs(px, py)
            sleep_fn(r.uniform(0.008, 0.018))

        sleep_fn(r.uniform(0.050, 0.080))
        hid.mouse_button("left", True)
        sleep_fn(r.uniform(0.025, 0.045))
        return bool(hid.mouse_button("left", False))
    finally:
        try:
            hid.release_all()
        except Exception:  # noqa: BLE001
            pass


def align_window_via_sysmenu_to_top_left(
    hid: HidBackend,
    click_x: int,
    click_y: int,
    game_w: int = 1366,
    desktop_w: int = 1920,
    desktop_h: int = 1080,
    target_x: int = 0,
    target_y: int = 0,
    steps: int = 14,
    rng: random.Random | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bool:
    """点击窗口内容区激活焦点后，通过 Alt+Space -> M -> ↓ 免点标题栏直接归位至左上角。"""
    if hid is None or not hid.opened:
        return False

    r = rng or random.Random()
    dw = int(desktop_w)
    dh = int(desktop_h)
    safe_tx = max(0, int(target_x))
    safe_ty = max(0, int(target_y))
    hid.set_resolution(dw, dh)
    cx = max(0, min(dw - 1, int(click_x)))
    cy = max(0, min(dh - 1, int(click_y)))
    end_x = max(12, min(dw - 12, safe_tx + int(game_w) // 2))
    end_y = max(16, min(dh - 12, safe_ty + 16))
    n_steps = max(2, int(steps))

    try:
        # 1. 点击窗口任意位置激活该窗口焦点
        if not hid.move_abs(cx, cy):
            return False
        sleep_fn(r.uniform(0.030, 0.055))
        if not hid.mouse_button("left", True):
            return False
        sleep_fn(r.uniform(0.025, 0.045))
        if not hid.mouse_button("left", False):
            return False
        sleep_fn(r.uniform(0.090, 0.140))

        # 2. Alt(0x12) + Space(0x20) 弹出当前活动窗口系统菜单
        hid.press("0x12")
        sleep_fn(r.uniform(0.045, 0.075))
        hid.press("0x20")
        sleep_fn(r.uniform(0.025, 0.045))
        hid.release("0x20")
        sleep_fn(r.uniform(0.025, 0.045))
        hid.release("0x12")
        sleep_fn(r.uniform(0.240, 0.340))

        # 3. 单次按 M(0x4D) 进入移动模式 -> 单次按 ↓(0x28) 让窗口吸附到光标
        hid.press("0x4D")
        sleep_fn(r.uniform(0.025, 0.045))
        hid.release("0x4D")
        sleep_fn(r.uniform(0.100, 0.150))

        hid.press("0x28")
        sleep_fn(r.uniform(0.025, 0.045))
        hid.release("0x28")
        sleep_fn(r.uniform(0.090, 0.140))

        # 4. 从安全中上起点缓出平滑移至 (end_x, end_y) 后左键单击放下
        glide_start_x = end_x
        glide_start_y = min(dh - 200, max(end_y + 80, end_y + 120))
        if not hid.move_abs(glide_start_x, glide_start_y):
            return False
        sleep_fn(r.uniform(0.025, 0.045))

        for i in range(1, n_steps + 1):
            t = float(i) / float(n_steps)
            eased = 1.0 - (1.0 - t) ** 2
            px = int(round(glide_start_x + (end_x - glide_start_x) * eased))
            py = int(round(glide_start_y + (end_y - glide_start_y) * eased))
            if i == n_steps:
                px, py = end_x, end_y
            hid.move_abs(px, py)
            sleep_fn(r.uniform(0.008, 0.018))

        sleep_fn(r.uniform(0.050, 0.080))
        hid.mouse_button("left", True)
        sleep_fn(r.uniform(0.025, 0.045))
        return bool(hid.mouse_button("left", False))
    finally:
        try:
            hid.release_all()
        except Exception:  # noqa: BLE001
            pass

