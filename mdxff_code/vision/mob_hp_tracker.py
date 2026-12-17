"""怪物头顶血条 CV 检测与残血目标追踪模块。

核心职责：
    1. 调用 `cv2.setNumThreads(1)`；
    2. 优先使用空血条模板（`assets/ui/hpbar_empty.png`）的外框掩码（屏蔽内部填充区）
       在受限局部 ROI 内执行 `TM_CCOEFF_NORMED` 边框模板匹配，精准定位怪物头顶血条框；
       绿色仅用于定位框内部区域的 HSV 血量分析（实测核心绿条 H∈[50,61], S∈[97,255], V∈[61,255]），
       仅当内部检测到有效绿血时才判定为残血活怪并计算 `hp_ratio`，纯空血条判定为已死亡不锁定；
    3. 严禁全图盲搜：仅在最近 1.5s 内 YOLO 检出过 `live_mobs` 的上方/周围（`radius <= 90px`）
       或当前主角色框 `player` 周围（左右 `320px`、上下 `150px`）搜索，并显式排除底部 HUD
       与左上/右上角小地图/任务栏区域；
    4. 当检测到有效头顶血条且附近 YOLO 本帧未检出 `live_mobs` 时，生成/维持
       `hp_bar_locked=True` 的虚拟追踪框；若附近已有 YOLO 活怪框，则标注
       `hp_bar_locked=True` 并记录目标尺寸先验，防止受击动画或技能特效遮挡导致丢框。
"""
from __future__ import annotations

from functools import lru_cache
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

from vision.yolo_detector import Detection

cv2.setNumThreads(1)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HPBAR_TEMPLATE_RELPATH = "assets/ui/hpbar_empty.png"

# 由真实绿血参考图提取的怪物血条绿色 HSV 范围
# 实测内部核心绿像素（V>=60）：H∈[50,61], S∈[97,255], V∈[61,255]；留适度采集卡色偏余量
GREEN_HP_HSV_LOWER: tuple[int, int, int] = (44, 90, 60)
GREEN_HP_HSV_UPPER: tuple[int, int, int] = (72, 255, 255)


@dataclass(frozen=True)
class EmptyHpBarTemplate:
    """空血条边框匹配模板（仅外框参与匹配，内部填充区由 mask=0 屏蔽）。"""

    gray: np.ndarray
    border_mask: np.ndarray
    inner_rect: tuple[int, int, int, int]  # (ix0, iy0, ix1, iy1) relative to trimmed template

    @property
    def width(self) -> int:
        return int(self.gray.shape[1])

    @property
    def height(self) -> int:
        return int(self.gray.shape[0])


def _resolve_template_path(template_path: str | Path | None) -> Path | None:
    if not template_path:
        return None
    p = Path(template_path)
    if p.is_file():
        return p
    if not p.is_absolute():
        cand = _PROJECT_ROOT / p
        if cand.is_file():
            return cand
    return None


@lru_cache(maxsize=8)
def _load_empty_hpbar_template_cached(resolved_path: str) -> EmptyHpBarTemplate | None:
    try:
        raw = np.fromfile(resolved_path, dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except OSError:
        return None
    if img is None or img.size == 0 or img.ndim != 3:
        return None

    gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    fh, fw = gray_full.shape[:2]
    if fh < 6 or fw < 16:
        return None

    row_means = gray_full.mean(axis=1)
    col_means = gray_full.mean(axis=0)
    bright_rows = np.where(row_means > 120.0)[0]
    bright_cols = np.where(col_means > 120.0)[0]

    top_bright = [int(r) for r in bright_rows if r < fh // 2]
    bot_bright = [int(r) for r in bright_rows if r >= fh // 2]
    left_bright = [int(c) for c in bright_cols if c < fw // 2]
    right_bright = [int(c) for c in bright_cols if c >= fw // 2]

    if top_bright and bot_bright and left_bright and right_bright:
        y_start = max(0, top_bright[0] - 1)
        y_end = min(fh, bot_bright[-1] + 2)
        x_start = max(0, left_bright[0] - 1)
        x_end = min(fw, right_bright[-1] + 2)
        tpl_gray = np.ascontiguousarray(gray_full[y_start:y_end, x_start:x_end])
        iy0 = max(1, max(top_bright) + 1 - y_start)
        iy1 = min(tpl_gray.shape[0] - 1, min(bot_bright) - y_start)
        ix0 = max(1, max(left_bright) + 1 - x_start)
        ix1 = min(tpl_gray.shape[1] - 1, min(right_bright) - x_start)
    else:
        tpl_gray = np.ascontiguousarray(gray_full)
        iy0, iy1 = max(1, fh // 4), max(2, fh - fh // 4)
        ix0, ix1 = max(1, fw // 12), max(2, fw - fw // 12)

    if ix1 <= ix0 or iy1 <= iy0:
        return None

    border_mask = np.full(tpl_gray.shape, 255, dtype=np.uint8)
    border_mask[iy0:iy1, ix0:ix1] = 0
    return EmptyHpBarTemplate(
        gray=tpl_gray,
        border_mask=border_mask,
        inner_rect=(ix0, iy0, ix1, iy1),
    )


def load_empty_hpbar_template(
    template_path: str | Path | None = DEFAULT_HPBAR_TEMPLATE_RELPATH,
) -> EmptyHpBarTemplate | None:
    """加载并缓存空血条边框模板（默认相对路径 `assets/ui/hpbar_empty.png`）。"""
    resolved = _resolve_template_path(template_path)
    if resolved is None:
        return None
    return _load_empty_hpbar_template_cached(str(resolved))


def analyze_hp_bar_green(
    inner_bgr: np.ndarray,
    *,
    hsv_lower: tuple[int, int, int] = GREEN_HP_HSV_LOWER,
    hsv_upper: tuple[int, int, int] = GREEN_HP_HSV_UPPER,
    min_green_pixels: int = 4,
    min_col_pixels: int = 2,
) -> tuple[bool, float, int]:
    """仅在已定位血条框的内部区域分析绿色血量，返回 `(has_green_hp, hp_ratio, green_pixels)`。"""
    if inner_bgr is None or inner_bgr.size == 0 or inner_bgr.ndim != 3 or inner_bgr.shape[2] < 3:
        return False, 0.0, 0
    ih, iw = inner_bgr.shape[:2]
    if ih <= 0 or iw <= 0:
        return False, 0.0, 0

    hsv = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2HSV)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    b_i = inner_bgr[:, :, 0].astype(np.int16)
    g_i = inner_bgr[:, :, 1].astype(np.int16)
    r_i = inner_bgr[:, :, 2].astype(np.int16)

    green_mask = (
        (h_ch >= int(hsv_lower[0]))
        & (h_ch <= int(hsv_upper[0]))
        & (s_ch >= int(hsv_lower[1]))
        & (s_ch <= int(hsv_upper[1]))
        & (v_ch >= int(hsv_lower[2]))
        & (v_ch <= int(hsv_upper[2]))
        & ((g_i - r_i) >= 15)
        & ((g_i - b_i) >= 15)
    )
    green_pixels = int(np.count_nonzero(green_mask))
    if green_pixels < int(min_green_pixels):
        return False, 0.0, green_pixels

    col_thresh = max(1, min(int(min_col_pixels), ih))
    green_cols = int(np.count_nonzero(green_mask.sum(axis=0) >= col_thresh))
    if green_cols <= 0:
        return False, 0.0, green_pixels

    hp_ratio = max(0.0, min(1.0, float(green_cols) / float(iw)))
    return True, hp_ratio, green_pixels


def _detect_template_bars_in_roi(
    frame_bgr: np.ndarray,
    gray_full: np.ndarray,
    roi: tuple[int, int, int, int],
    template: EmptyHpBarTemplate,
    *,
    template_threshold: float = 0.72,
    hsv_lower: tuple[int, int, int] = GREEN_HP_HSV_LOWER,
    hsv_upper: tuple[int, int, int] = GREEN_HP_HSV_UPPER,
    min_green_pixels: int = 4,
    max_candidates: int = 16,
) -> tuple[list[MobHpBar], list[tuple[int, int, int, int]]]:
    """用空血条外框模板定位血条框，再仅对框内区域做绿色 HSV 血量判定。

    返回 `(live_bars, all_matched_frame_rects)`：
    - `live_bars` 仅包含内部检测到绿血的活怪血条（纯空血条不返回、不锁定）；
    - `all_matched_frame_rects` 包含所有命中的空框/活框，用于抑制 fallback 重复误检。
    """
    fh, fw = frame_bgr.shape[:2]
    tw, th = template.width, template.height
    rx, ry, rw, rh = roi
    x0 = max(0, int(rx))
    y0 = max(0, int(ry))
    x1 = min(fw, int(rx + rw))
    y1 = min(fh, int(ry + rh))
    if (x1 - x0) < tw or (y1 - y0) < th:
        return [], []

    sub_gray = gray_full[y0:y1, x0:x1]
    res = cv2.matchTemplate(
        sub_gray,
        template.gray,
        cv2.TM_CCOEFF_NORMED,
        mask=template.border_mask,
    )
    finite_mask = np.isfinite(res)
    if not np.all(finite_mask):
        res = np.where(finite_mask, res, -1.0)

    cand_pts = np.argwhere(res >= float(template_threshold))
    if cand_pts.size == 0:
        return [], []

    scores = res[cand_pts[:, 0], cand_pts[:, 1]]
    order = np.argsort(scores)[::-1]

    ix0, iy0, ix1, iy1 = template.inner_rect
    nms_dx = max(12.0, tw * 0.5)
    nms_dy = max(6.0, th * 0.6)

    picked: list[tuple[int, int, float]] = []
    for idx in order:
        cy = int(cand_pts[idx, 0])
        cx = int(cand_pts[idx, 1])
        sc = float(scores[idx])
        if any(abs(cx - px) < nms_dx and abs(cy - py) < nms_dy for px, py, _ in picked):
            continue
        picked.append((cx, cy, sc))
        if len(picked) >= int(max_candidates):
            break

    bars: list[MobHpBar] = []
    matched_rects: list[tuple[int, int, int, int]] = []
    for cx, cy, sc in picked:
        gx = x0 + cx
        gy = y0 + cy
        matched_rects.append((gx, gy, tw, th))
        inner_bgr = frame_bgr[gy + iy0 : gy + iy1, gx + ix0 : gx + ix1]
        has_green, hp_ratio, _green_px = analyze_hp_bar_green(
            inner_bgr,
            hsv_lower=hsv_lower,
            hsv_upper=hsv_upper,
            min_green_pixels=min_green_pixels,
        )
        if not has_green:
            # 纯空血条（已死亡）：绝不锁定，不生成追踪框
            continue
        bars.append(
            MobHpBar(
                x=float(gx),
                y=float(gy),
                w=float(tw),
                h=float(th),
                fill_ratio=hp_ratio,
                color="green",
                score=max(0.65, min(0.99, sc)),
            )
        )
    return bars, matched_rects


@dataclass(frozen=True)
class MobHpBar:
    """CV 检出的单个怪物头顶血条。"""

    x: float
    y: float
    w: float
    h: float
    fill_ratio: float
    color: str  # "green" | "red"
    score: float = 0.85

    @property
    def cx(self) -> float:
        return self.x + self.w * 0.5

    @property
    def cy(self) -> float:
        return self.y + self.h * 0.5

    @property
    def bottom(self) -> float:
        return self.y + self.h


@dataclass
class _MobMemory:
    """近期观测到的活怪尺寸与血条相对位置记忆，用于丢框时精准重建虚拟框。"""

    x: float
    y: float
    w: float
    h: float
    cls: int
    name: str
    bar_y_offset: float
    last_seen_t: float
    last_yolo_t: float | None = None
    had_hp_bar: bool = False

    @property
    def cx(self) -> float:
        return self.x + self.w * 0.5


def default_hud_exclude_rects(fw: int, fh: int) -> list[tuple[int, int, int, int]]:
    """返回默认排除的 HUD 区域：底部状态栏（y >= fh * 0.86）、左上角与右上角小地图/任务栏。"""
    if fw <= 0 or fh <= 0:
        return []
    hud_y = int(fh * 0.86)
    tl_w = int(fw * 0.22)
    tl_h = int(fh * 0.24)
    tr_x = int(fw * 0.76)
    tr_h = int(fh * 0.30)
    return [
        (0, hud_y, fw, max(1, fh - hud_y)),
        (0, 0, max(1, tl_w), max(1, tl_h)),
        (tr_x, 0, max(1, fw - tr_x), max(1, tr_h)),
    ]


def _point_in_rects(
    cx: float,
    cy: float,
    rects: Sequence[tuple[int, int, int, int]] | None,
) -> bool:
    if not rects:
        return False
    for rx, ry, rw, rh in rects:
        if rw > 0 and rh > 0 and rx <= cx <= (rx + rw) and ry <= cy <= (ry + rh):
            return True
    return False


def _border_dark_ratio(strip: np.ndarray, dark_thresh: int) -> float:
    if strip.size == 0:
        return 0.0
    return float(np.count_nonzero(strip <= dark_thresh)) / float(strip.size)


def _detect_bars_in_roi(
    frame_bgr: np.ndarray,
    gray_full: np.ndarray,
    roi: tuple[int, int, int, int],
    *,
    min_fill_w: int = 5,
    min_bar_w: int = 26,
    max_bar_w: int = 120,
    min_bar_h: int = 4,
    max_bar_h: int = 12,
    min_aspect_ratio: float = 3.0,
    min_fill_ratio: float = 0.08,
    dark_thresh: int = 85,
) -> list[MobHpBar]:
    fh, fw = frame_bgr.shape[:2]
    min_fill_h = max(2, int(min_bar_h) - 2)
    max_fill_h = max(min_fill_h, int(max_bar_h) - 2)
    rx, ry, rw, rh = roi
    x0 = max(0, int(rx))
    y0 = max(0, int(ry))
    x1 = min(fw, int(rx + rw))
    y1 = min(fh, int(ry + rh))
    if (x1 - x0) < (min_fill_w + 2) or (y1 - y0) < (min_fill_h + 2):
        return []

    sub_bgr = frame_bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2HSV)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    b_i = sub_bgr[:, :, 0].astype(np.int16)
    g_i = sub_bgr[:, :, 1].astype(np.int16)
    r_i = sub_bgr[:, :, 2].astype(np.int16)

    # 绿色血条（客户端 MobHP 绿条典型 BGR=[0,195,42], HSV_H≈42..60）
    green_mask = (
        (h_ch >= 35)
        & (h_ch <= 88)
        & (s_ch >= 100)
        & (v_ch >= 85)
        & (g_i >= 95)
        & ((g_i - r_i) >= 25)
        & ((g_i - b_i) >= 25)
    ).astype(np.uint8)

    # 红色血条（客户端 MobHP 红条典型 BGR=[0,34,204]/[0,0,221], HSV_H≈0..10 或 170..179）
    red_mask = (
        ((h_ch <= 12) | (h_ch >= 168))
        & (s_ch >= 110)
        & (v_ch >= 95)
        & (r_i >= 110)
        & ((r_i - g_i) >= 40)
        & ((r_i - b_i) >= 40)
    ).astype(np.uint8)

    bars: list[MobHpBar] = []
    for color_name, mask in (("green", green_mask), ("red", red_mask)):
        num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for idx in range(1, num_labels):
            lx = int(stats[idx, cv2.CC_STAT_LEFT])
            ly = int(stats[idx, cv2.CC_STAT_TOP])
            lw = int(stats[idx, cv2.CC_STAT_WIDTH])
            lh = int(stats[idx, cv2.CC_STAT_HEIGHT])
            area = int(stats[idx, cv2.CC_STAT_AREA])

            if lw < min_fill_w or lw > max_bar_w or lh < min_fill_h or lh > max_fill_h:
                continue
            if float(area) / float(lw * lh) < 0.70:
                continue
            if float(lw) / float(lh) < 1.2:
                continue

            gx = x0 + lx
            gy = y0 + ly
            if gx < 1 or gy < 1 or (gx + lw) >= fw or (gy + lh) >= fh:
                continue

            # 验证四边黑边矩形框特征（兼容 1~2px 抗锯齿黑边）
            top_r = _border_dark_ratio(gray_full[gy - 1, gx : gx + lw], dark_thresh)
            if gy >= 2:
                top_r = max(top_r, _border_dark_ratio(gray_full[gy - 2, gx : gx + lw], dark_thresh))
            if top_r < 0.72:
                continue

            bot_r = _border_dark_ratio(gray_full[gy + lh, gx : gx + lw], dark_thresh)
            if (gy + lh + 1) < fh:
                bot_r = max(bot_r, _border_dark_ratio(gray_full[gy + lh + 1, gx : gx + lw], dark_thresh))
            if bot_r < 0.72:
                continue

            left_r = _border_dark_ratio(gray_full[gy : gy + lh, gx - 1], dark_thresh)
            if gx >= 2:
                left_r = max(left_r, _border_dark_ratio(gray_full[gy : gy + lh, gx - 2], dark_thresh))
            if left_r < 0.65:
                continue

            right_r = _border_dark_ratio(gray_full[gy : gy + lh, gx + lw], dark_thresh)
            if (gx + lw + 1) < fw:
                right_r = max(right_r, _border_dark_ratio(gray_full[gy : gy + lh, gx + lw + 1], dark_thresh))
            if right_r < 0.65:
                continue

            # 若血条右侧存在深灰/黑底未填充段（残血），向右追踪完整血条右边界
            inner_right = gx + lw
            scan_limit = min(fw - 1, gx + max_bar_w)
            cx = inner_right
            while cx < scan_limit:
                top_dark = int(gray_full[gy - 1, cx]) <= dark_thresh
                bot_dark = int(gray_full[gy + lh, cx]) <= dark_thresh
                if not (top_dark and bot_dark):
                    break
                col_gray = gray_full[gy : gy + lh, cx]
                mean_g = float(np.mean(col_gray))
                if mean_g > 105.0:
                    break
                # 区分真实空槽与纯黑背景：空槽内部灰暗且与外侧背景存在反差，或灰阶在 [12, 95]
                outer_contrast = (
                    (gy >= 2 and int(gray_full[gy - 2, cx]) > dark_thresh)
                    or ((gy + lh + 1) < fh and int(gray_full[gy + lh + 1, cx]) > dark_thresh)
                )
                if (12.0 <= mean_g <= 95.0) or outer_contrast:
                    inner_right = cx + 1
                    cx += 1
                else:
                    break

            total_fill_span = max(lw, inner_right - gx)
            fill_ratio = float(lw) / float(total_fill_span)
            if fill_ratio < float(min_fill_ratio) or fill_ratio > 1.0:
                continue
            bar_x = float(max(0, gx - 1))
            bar_y = float(max(0, gy - 1))
            bar_w = float(min(fw - bar_x, total_fill_span + 2))
            bar_h = float(min(fh - bar_y, lh + 2))
            if bar_w < float(min_bar_w) or bar_w > float(max_bar_w):
                continue
            if bar_h < float(min_bar_h) or bar_h > float(max_bar_h):
                continue
            if bar_h <= 0.0 or (bar_w / bar_h) < float(min_aspect_ratio):
                continue
            border_conf = 0.25 * (top_r + bot_r + left_r + right_r)
            score = max(0.65, min(0.98, 0.55 + 0.40 * border_conf))
            bars.append(
                MobHpBar(
                    x=bar_x,
                    y=bar_y,
                    w=bar_w,
                    h=bar_h,
                    fill_ratio=fill_ratio,
                    color=color_name,
                    score=score,
                )
            )
    return bars


def detect_mob_hp_bars(
    frame: np.ndarray | None,
    exclude_rects: Sequence[tuple[int, int, int, int]] | None = None,
    search_rois: Iterable[tuple[int, int, int, int]] | None = None,
    *,
    min_fill_w: int = 5,
    min_bar_w: int = 26,
    max_bar_w: int = 120,
    min_bar_h: int = 4,
    max_bar_h: int = 12,
    min_aspect_ratio: float = 3.0,
    min_fill_ratio: float = 0.08,
    dark_thresh: int = 85,
    include_default_hud_exclusions: bool = True,
    template_path: str | Path | None = DEFAULT_HPBAR_TEMPLATE_RELPATH,
    template_threshold: float = 0.72,
    enable_color_fallback: bool = True,
) -> list[MobHpBar]:
    """在指定 ROI 列表内优先使用空血条外框模板定位并分析框内绿血，必要时兼容旧式合成血条。"""
    if frame is None or getattr(frame, "size", 0) == 0 or frame.ndim != 3 or frame.shape[2] < 3:
        return []
    fh, fw = frame.shape[:2]
    gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    rois = list(search_rois) if search_rois is not None else [(0, 0, fw, fh)]
    if not rois:
        return []

    merged_excludes: list[tuple[int, int, int, int]] = []
    if include_default_hud_exclusions:
        merged_excludes.extend(default_hud_exclude_rects(fw, fh))
    if exclude_rects:
        merged_excludes.extend(exclude_rects)

    template = load_empty_hpbar_template(template_path)
    raw_bars: list[MobHpBar] = []
    matched_frame_rects: list[tuple[int, int, int, int]] = []

    if template is not None:
        for roi in rois:
            tpl_bars, tpl_rects = _detect_template_bars_in_roi(
                frame,
                gray_full,
                roi,
                template,
                template_threshold=template_threshold,
            )
            raw_bars.extend(tpl_bars)
            matched_frame_rects.extend(tpl_rects)

    if enable_color_fallback:
        padded_tpl_rects = [
            (rx - 2, ry - 2, rw + 4, rh + 4) for rx, ry, rw, rh in matched_frame_rects
        ]
        for roi in rois:
            fb_bars = _detect_bars_in_roi(
                frame,
                gray_full,
                roi,
                min_fill_w=min_fill_w,
                min_bar_w=min_bar_w,
                max_bar_w=max_bar_w,
                min_bar_h=min_bar_h,
                max_bar_h=max_bar_h,
                min_aspect_ratio=min_aspect_ratio,
                min_fill_ratio=min_fill_ratio,
                dark_thresh=dark_thresh,
            )
            for bar in fb_bars:
                if _point_in_rects(bar.cx, bar.cy, padded_tpl_rects):
                    continue
                raw_bars.append(bar)

    # 过滤排除区域并按中心近邻去重
    raw_bars.sort(key=lambda b: (b.score, b.w * b.h), reverse=True)
    hud_y_cutoff = float(fh) * 0.86
    kept: list[MobHpBar] = []
    for bar in raw_bars:
        if include_default_hud_exclusions and (bar.y >= hud_y_cutoff or bar.cy >= hud_y_cutoff):
            continue
        if _point_in_rects(bar.cx, bar.cy, merged_excludes):
            continue
        dup = False
        for prev in kept:
            if abs(bar.cx - prev.cx) <= 16.0 and abs(bar.cy - prev.cy) <= 10.0:
                dup = True
                break
        if not dup:
            kept.append(bar)
    return kept


class MobHpTracker:
    """结合 CV 头顶血条检测与历史尺寸记忆，在 YOLO 丢框时维持残血活怪虚拟框。"""

    def __init__(
        self,
        default_mob_size: tuple[float, float] = (48.0, 52.0),
        bar_gap_px: float = 6.0,
        memory_ttl_s: float = 1.5,
        match_dx: float = 65.0,
        match_dy: float = 75.0,
        mob_roi_radius: float = 90.0,
        player_roi_dx: float = 320.0,
        player_roi_dy: float = 150.0,
        template_path: str | Path | None = DEFAULT_HPBAR_TEMPLATE_RELPATH,
        template_threshold: float = 0.72,
        enable_color_fallback: bool = True,
    ) -> None:
        self.default_mob_size = (
            max(20.0, float(default_mob_size[0])),
            max(24.0, float(default_mob_size[1])),
        )
        self.bar_gap_px = max(0.0, float(bar_gap_px))
        self.memory_ttl_s = max(0.2, float(memory_ttl_s))
        self.match_dx = max(16.0, float(match_dx))
        self.match_dy = max(20.0, float(match_dy))
        self.mob_roi_radius = max(20.0, min(90.0, float(mob_roi_radius)))
        self.player_roi_dx = max(40.0, float(player_roi_dx))
        self.player_roi_dy = max(40.0, float(player_roi_dy))
        self.template_path = template_path
        self.template_threshold = float(template_threshold)
        self.enable_color_fallback = bool(enable_color_fallback)
        self._memories: list[_MobMemory] = []

    def reset(self) -> None:
        self._memories.clear()

    def _shift_and_prune(self, now: float, camera_dx: float, camera_dy: float) -> None:
        kept: list[_MobMemory] = []
        for mem in self._memories:
            if (now - mem.last_seen_t) > self.memory_ttl_s:
                continue
            mem.x -= float(camera_dx)
            mem.y -= float(camera_dy)
            kept.append(mem)
        self._memories = kept

    def _upsert_memory(
        self,
        det: Detection,
        now: float,
        bar_y_offset: float | None = None,
        had_hp_bar: bool = False,
        from_yolo: bool = True,
    ) -> None:
        best_mem: _MobMemory | None = None
        best_d = 55.0
        for mem in self._memories:
            d = math.hypot(mem.cx - det.cx, (mem.y + mem.h * 0.5) - det.cy)
            if d < best_d:
                best_d = d
                best_mem = mem
        if best_mem is not None:
            best_mem.x = float(det.x)
            best_mem.y = float(det.y)
            best_mem.w = float(det.w)
            best_mem.h = float(det.h)
            if det.cls >= 0:
                best_mem.cls = int(det.cls)
            if det.name:
                best_mem.name = str(det.name)
            if bar_y_offset is not None:
                best_mem.bar_y_offset = float(bar_y_offset)
            best_mem.last_seen_t = now
            if from_yolo:
                best_mem.last_yolo_t = now
            best_mem.had_hp_bar = bool(best_mem.had_hp_bar or had_hp_bar)
        else:
            self._memories.append(
                _MobMemory(
                    x=float(det.x),
                    y=float(det.y),
                    w=float(det.w),
                    h=float(det.h),
                    cls=int(det.cls),
                    name=str(det.name or "mob"),
                    bar_y_offset=float(bar_y_offset if bar_y_offset is not None else (self.bar_gap_px + 8.0)),
                    last_seen_t=now,
                    last_yolo_t=now if from_yolo else None,
                    had_hp_bar=bool(had_hp_bar),
                )
            )

    def _build_local_search_rois(
        self,
        fw: int,
        fh: int,
        now: float,
        player: Detection | None,
    ) -> list[tuple[int, int, int, int]]:
        """构建局部搜索 ROI：仅覆盖最近 1.5s YOLO 活怪周围（radius <= 90px）及主角色周围。"""
        rois: list[tuple[int, int, int, int]] = []
        hud_limit_y = max(1, int(fh * 0.86))
        r = self.mob_roi_radius

        for mem in self._memories:
            if mem.last_yolo_t is None or (now - mem.last_yolo_t) > self.memory_ttl_s:
                continue
            x0 = max(0, int(math.floor(mem.cx - r)))
            x1 = min(fw, int(math.ceil(mem.cx + r)))
            y0 = max(0, int(math.floor(mem.y - r)))
            y1 = min(hud_limit_y, int(math.ceil(mem.y + min(mem.h, r))))
            if x1 > x0 and y1 > y0:
                rois.append((x0, y0, x1 - x0, y1 - y0))

        if player is not None:
            x0 = max(0, int(math.floor(player.cx - self.player_roi_dx)))
            x1 = min(fw, int(math.ceil(player.cx + self.player_roi_dx)))
            y0 = max(0, int(math.floor(player.cy - self.player_roi_dy)))
            y1 = min(hud_limit_y, int(math.ceil(player.cy + self.player_roi_dy)))
            if x1 > x0 and y1 > y0:
                rois.append((x0, y0, x1 - x0, y1 - y0))

        return rois

    def _find_memory_for_bar(self, bar: MobHpBar) -> _MobMemory | None:
        best: _MobMemory | None = None
        best_score = float("inf")
        for mem in self._memories:
            dx = abs(mem.cx - bar.cx)
            dy = mem.y - bar.bottom
            if dx > self.match_dx or dy < -35.0 or dy > self.match_dy:
                continue
            # 优先匹配此前带血条的目标
            bias = 0.0 if mem.had_hp_bar else 18.0
            score = math.hypot(dx, dy * 0.8) + bias
            if score < best_score:
                best_score = score
                best = mem
        return best

    def update(
        self,
        frame: np.ndarray | None,
        live_mobs: Sequence[Detection],
        dying_mobs: Sequence[Detection] | None = None,
        now: float = 0.0,
        camera_dx: float = 0.0,
        camera_dy: float = 0.0,
        exclude_rects: Sequence[tuple[int, int, int, int]] | None = None,
        search_rois: Iterable[tuple[int, int, int, int]] | None = None,
        player: Detection | None = None,
    ) -> tuple[list[Detection], list[MobHpBar]]:
        """在局部 ROI 内检测头顶血条，标注现有活怪并在 YOLO 丢框位置生成虚拟追踪框。"""
        _ = dying_mobs
        ts = float(now)
        self._shift_and_prune(ts, camera_dx, camera_dy)

        out_mobs: list[Detection] = list(live_mobs)
        for det in out_mobs:
            self._upsert_memory(
                det,
                ts,
                had_hp_bar=bool(det.hp_bar_locked),
                from_yolo=(int(det.cls) >= 0),
            )

        if frame is None or getattr(frame, "size", 0) == 0:
            return out_mobs, []

        fh, fw = frame.shape[:2]
        if search_rois is not None:
            rois = list(search_rois)
        else:
            rois = self._build_local_search_rois(fw=fw, fh=fh, now=ts, player=player)
        if not rois:
            return out_mobs, []

        hp_bars = detect_mob_hp_bars(
            frame,
            exclude_rects=exclude_rects,
            search_rois=rois,
            include_default_hud_exclusions=True,
            template_path=self.template_path,
            template_threshold=self.template_threshold,
            enable_color_fallback=self.enable_color_fallback,
        )
        if not hp_bars:
            return out_mobs, []

        for bar in hp_bars:
            # 查找血条下方对应的现有 YOLO/CV 活怪框
            matched_idx: int | None = None
            best_dist = float("inf")
            for idx, mob in enumerate(out_mobs):
                dx = abs(mob.cx - bar.cx)
                max_dx = max(self.match_dx, mob.w * 0.9)
                if dx > max_dx:
                    continue
                # 血条通常在怪物框上方或顶部附近
                if bar.y > (mob.bottom + 8.0) or (mob.y - bar.bottom) > self.match_dy:
                    continue
                dist = math.hypot(dx, max(0.0, mob.y - bar.bottom))
                if dist < best_dist:
                    best_dist = dist
                    matched_idx = idx

            if matched_idx is not None:
                mob = out_mobs[matched_idx]
                mob.hp_bar_locked = True
                mob.hp_ratio = bar.fill_ratio
                self._upsert_memory(
                    mob,
                    ts,
                    bar_y_offset=mob.y - bar.y,
                    had_hp_bar=True,
                    from_yolo=(int(mob.cls) >= 0),
                )
                continue

            # YOLO 本帧未检出该处活怪：结合历史尺寸先验生成/维持虚拟追踪框
            mem = self._find_memory_for_bar(bar)
            if mem is not None:
                mw = max(20.0, mem.w)
                mh = max(24.0, mem.h)
                my = bar.y + max(bar.h + 1.0, mem.bar_y_offset)
                cls_id = mem.cls
                mob_name = mem.name or "mob_hp"
            else:
                mw = max(self.default_mob_size[0], bar.w * 1.1)
                mh = self.default_mob_size[1]
                my = bar.bottom + self.bar_gap_px
                cls_id = -2
                mob_name = "mob_hp"

            mx = max(0.0, min(float(fw) - mw, bar.cx - mw * 0.5))
            my = max(0.0, min(float(fh) - mh, my))
            virt = Detection(
                cls=cls_id,
                score=bar.score,
                x=mx,
                y=my,
                w=mw,
                h=mh,
                name=mob_name,
                group="live_mobs",
                hp_bar_locked=True,
                hp_ratio=bar.fill_ratio,
            )
            out_mobs.append(virt)
            self._upsert_memory(
                virt,
                ts,
                bar_y_offset=virt.y - bar.y,
                had_hp_bar=True,
                from_yolo=False,
            )

        return out_mobs, hp_bars
