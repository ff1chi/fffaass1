"""四套强类型坐标隔离与缩放数学模块。

规则：
    不同坐标系的点不共享类型；任何跨坐标系换算必须走本文件显式函数。
    Y 轴向下为正，带符号运算。

四个坐标系：
    ViewportPt  主视口 PX：客户区左上角为原点
    MinimapPt   小地图内画布 PX：画布裁剪框左上角为原点
    CanvasPt    小地图完整 Canvas PX：整张缩略图左上角为原点
    WorldPt     物理世界 PX：Foothold / Portal 坐标系

取整铁律：
    必须使用 `round_half_away_from_zero` / `lround_int`（.5 远离 0），
    严禁使用 Python 内建银行家舍入 `round()`，避免系统性半像素偏移。
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def round_half_away_from_zero(x: float) -> float:
    """等价 C++ std::round：.5 一律远离 0 取整，非银行家舍入。"""
    if x >= 0.0:
        return float(math.floor(x + 0.5))
    return float(math.ceil(x - 0.5))


def lround_int(x: float) -> int:
    """等价 C++ std::lround：返回 int。"""
    return int(round_half_away_from_zero(x))


@dataclass(frozen=True)
class _Pt:
    x: float = 0.0
    y: float = 0.0

    def as_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)


class ViewportPt(_Pt):
    """主视口 PX。"""


class MinimapPt(_Pt):
    """小地图内画布 PX。"""


class CanvasPt(_Pt):
    """小地图完整 Canvas PX。"""


class WorldPt(_Pt):
    """物理世界 PX。"""


@dataclass
class Box:
    """屏幕/图像上的整数矩形 (x, y, w, h)。"""

    x: int = 0
    y: int = 0
    w: int = 0
    h: int = 0

    def valid(self) -> bool:
        return self.w > 0 and self.h > 0

    def as_rect(self) -> tuple[int, int, int, int]:
        """返回 (x, y, w, h) 元组供 OpenCV 使用。"""
        return (self.x, self.y, self.w, self.h)

    @staticmethod
    def from_rect(x: int, y: int, w: int, h: int) -> "Box":
        return Box(int(x), int(y), int(w), int(h))

    def __repr__(self) -> str:
        return f"({self.x},{self.y} {self.w}x{self.h})"


@dataclass
class MapScale:
    """地图元数据尺度（World / Center / Canvas / mag）。"""

    world_w: float = 0.0
    world_h: float = 0.0
    center_x: float = 0.0
    center_y: float = 0.0
    canvas_w: int = 0
    canvas_h: int = 0
    magnification: int | None = None

    def valid(self) -> bool:
        return (
            self.world_w > 0.0
            and self.world_h > 0.0
            and self.canvas_w > 0
            and self.canvas_h > 0
        )

    def scale_xy(self) -> tuple[float, float]:
        """小地图缩放因子：优先使用精确值 `2^mag`，缺失时回退 `world / canvas`。"""
        if self.magnification is not None:
            k = float(2 ** int(self.magnification))
            if k > 0.0:
                return k, k
        return (
            self.world_w / float(self.canvas_w),
            self.world_h / float(self.canvas_h),
        )


def minimap_norm_to_canvas(
    norm_x: float,
    norm_y: float,
    visible_w: float,
    visible_h: float,
    offset_x: int,
    offset_y: int,
) -> CanvasPt:
    """小地图内归一化坐标 (0..1) + 卷轴偏移 -> Canvas PX。"""
    return CanvasPt(
        float(offset_x) + float(norm_x) * float(visible_w),
        float(offset_y) + float(norm_y) * float(visible_h),
    )


# X 轴单次半格居中开关（((dx_native + 0.5) * scale - center_x)），Y 轴由 feet_offset 单独校准
HALF_CELL_ON_X = True


def canvas_to_world(
    c: CanvasPt, s: MapScale, half_cell_x: bool | None = None
) -> WorldPt:
    """Canvas PX -> World PX（X 轴单次 +0.5 半格居中，结果用 lround_int 取整）。"""
    sx, sy = s.scale_xy()
    use_half = HALF_CELL_ON_X if half_cell_x is None else bool(half_cell_x)
    cx = c.x + 0.5 if use_half else c.x
    return WorldPt(
        round_half_away_from_zero(cx * sx - s.center_x),
        round_half_away_from_zero(c.y * sy - s.center_y),
    )


def world_to_canvas(
    wx: float, wy: float, s: MapScale, half_cell_x: bool | None = None
) -> CanvasPt:
    """World PX -> Canvas PX（与 canvas_to_world 严格对称，X 轴减回 0.5）。"""
    sx, sy = s.scale_xy()
    use_half = HALF_CELL_ON_X if half_cell_x is None else bool(half_cell_x)
    cx = (float(wx) + s.center_x) / sx
    if use_half:
        cx -= 0.5
    return CanvasPt(cx, (float(wy) + s.center_y) / sy)


def measurement_step_px(s: MapScale, visible_canvas_w: int | None = None) -> float:
    """小地图单个像素对应的世界步长（等于 2^mag）。"""
    sx, _ = s.scale_xy()
    return sx


def world_to_viewport(
    w: WorldPt,
    camera: WorldPt,
    scale: float = 1.0,
    screen_anchor_x: float = 0.0,
    screen_anchor_y: float = 0.0,
) -> ViewportPt:
    """世界坐标 -> 主视口 PX 投影。"""
    return ViewportPt(
        (w.x - camera.x) * scale + screen_anchor_x,
        (w.y - camera.y) * scale + screen_anchor_y,
    )
