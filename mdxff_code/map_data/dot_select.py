"""黄点候选择优、背景差分裁剪与视口掩模裁剪工具。"""
from __future__ import annotations

import numpy as np

from common.coord import MinimapPt


def crop_background(
    canvas_bgr: np.ndarray | None,
    ox: int,
    oy: int,
    w: int,
    h: int,
) -> np.ndarray | None:
    """按卷轴偏移从静态地图缩略图裁出与当前视口同尺寸的背景，越界补黑。"""
    if canvas_bgr is None or getattr(canvas_bgr, "size", 0) == 0:
        return None
    if w <= 0 or h <= 0:
        return None
    ch, cw = canvas_bgr.shape[:2]
    x0, y0 = max(0, int(ox)), max(0, int(oy))
    x1, y1 = min(cw, int(ox) + w), min(ch, int(oy) + h)
    if x1 <= x0 or y1 <= y0:
        return None
    out = np.zeros((h, w, 3), np.uint8)
    out[y0 - int(oy) : y1 - int(oy), x0 - int(ox) : x1 - int(ox)] = canvas_bgr[y0:y1, x0:x1]
    return out


def axis_scrolls(offset: int, canvas_len: int, view_len: int, tol: int = 1) -> bool:
    """判断该轴镜头是否正在滚动（未贴边）。"""
    if canvas_len <= 0 or view_len <= 0:
        return False
    if canvas_len <= view_len:
        return False
    max_off = canvas_len - view_len
    return tol < offset < max_off - tol


def crop_mask(
    canvas_mask: np.ndarray | None,
    ox: int,
    oy: int,
    w: int,
    h: int,
) -> np.ndarray | None:
    """按卷轴偏移从画布 alpha 掩模裁出当前视口掩模（二值 0/1），几乎全透明时返回 None。"""
    if canvas_mask is None or getattr(canvas_mask, "size", 0) == 0:
        return None
    if w <= 0 or h <= 0:
        return None
    ch, cw = canvas_mask.shape[:2]
    out = np.zeros((h, w), np.uint8)
    x0, y0 = max(0, int(ox)), max(0, int(oy))
    x1, y1 = min(cw, int(ox) + w), min(ch, int(oy) + h)
    if x1 <= x0 or y1 <= y0:
        return None
    out[y0 - int(oy) : y1 - int(oy), x0 - int(ox) : x1 - int(ox)] = (
        canvas_mask[y0:y1, x0:x1] > 0
    ).astype(np.uint8)
    if int(out.sum()) < 16:
        return None
    return out


def camera_clamped(offset_x: int, canvas_w: int, view_w: int, tol: int = 1) -> bool:
    """判断镜头是否贴在地图左右边界（或整图比视口更窄）。"""
    if canvas_w <= 0 or view_w <= 0:
        return True
    if canvas_w <= view_w:
        return True
    max_off = canvas_w - view_w
    return offset_x <= tol or offset_x >= max_off - tol


def build_dot_ref(
    vw: float,
    vh: float,
    offset_x: int,
    offset_y: int,
    canvas_w: int,
    canvas_h: int,
    prev: MinimapPt | None = None,
) -> tuple[MinimapPt, bool, bool]:
    """按各轴镜头滚动/贴边状态组装黄点参考点。

    规则：
        - 某轴正在滚动 -> 角色恒在视口中心 -> 取该轴中心；
        - 某轴贴边卡住 -> 角色可在视口移动 -> 取上一帧该轴坐标；
        - 无上一帧历史 -> 回退视口中心。
    """
    sx = axis_scrolls(offset_x, canvas_w, int(vw))
    sy = axis_scrolls(offset_y, canvas_h, int(vh))
    rx = vw / 2.0 if (sx or prev is None) else float(prev.x)
    ry = vh / 2.0 if (sy or prev is None) else float(prev.y)
    return MinimapPt(rx, ry), sx, sy
