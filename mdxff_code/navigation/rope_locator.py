"""绳索与梯子定位器：几何位置判别 + 2 帧防抖与 `ladder_id` 稳定判别。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


@dataclass
class RopeHit:
    """命中的绳索或梯子描述。"""

    index: int                    # 1-based 序号
    x: float
    y1: float
    y2: float
    is_ladder: bool
    pos: str                      # "顶端" / "中段" / "底端"
    ratio: float                  # 0.0=顶端 -> 1.0=底端
    ladder_id: int | str = 0      # WZ 原始 id 或回退 index

    def label(self) -> str:
        prefix = "梯" if self.is_ladder else "绳"
        return f"{prefix}#{self.index}{self.pos}"


def _get(r: Any, key: str, default: Any = 0.0) -> Any:
    if isinstance(r, dict):
        return r.get(key, default)
    return getattr(r, key, default)


def find_rope(
    ropes: Sequence[Any] | None,
    world_x: float,
    feet_y: float,
    dx_tol: float = 14.0,
    y_pad: float = 6.0,
    platform_y: float | None = None,
    platform_tol: float = 6.0,
) -> RopeHit | None:
    """基于几何区间判断角色是否处于某根绳索/梯子上。

    若 `platform_y` 与 `feet_y` 相差在 `platform_tol` 内，判定为站在平台上而非爬绳。
    """
    if not ropes:
        return None
    if platform_y is not None and abs(float(feet_y) - float(platform_y)) <= platform_tol:
        return None

    best: RopeHit | None = None
    best_dx = float("inf")
    for i, r in enumerate(ropes, start=1):
        rx = float(_get(r, "x", 0.0))
        y1 = float(_get(r, "y1", 0.0))
        y2 = float(_get(r, "y2", 0.0))
        dx = abs(rx - float(world_x))
        if dx > dx_tol:
            continue
        lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
        if not (lo - y_pad <= float(feet_y) <= hi + y_pad):
            continue
        span = max(1.0, hi - lo)
        ratio = min(1.0, max(0.0, (float(feet_y) - lo) / span))
        if ratio <= 0.15:
            pos = "顶端"
        elif ratio >= 0.85:
            pos = "底端"
        else:
            pos = "中段"

        raw_id = _get(r, "ladder_id", None)
        if raw_id is None:
            raw_id = _get(r, "id", None)
        lid: int | str = raw_id if raw_id is not None else i
        is_ladder = int(float(_get(r, "l", 1))) == 1

        hit = RopeHit(
            index=i,
            x=rx,
            y1=y1,
            y2=y2,
            is_ladder=is_ladder,
            pos=pos,
            ratio=ratio,
            ladder_id=lid,
        )
        if dx < best_dx:
            best = hit
            best_dx = dx
    return best


class RopeStabilizer:
    """连续 `need` 帧命中同一 `ladder_id`/绳索序号才判为稳定，消除单帧抖动。"""

    def __init__(self, need: int = 2) -> None:
        self.need = max(1, int(need))
        self.index: int | str | None = None
        self.count = 0

    @property
    def stable(self) -> bool:
        return self.index is not None and self.count >= self.need

    @property
    def stable_id(self) -> int | str | None:
        return self.index if self.stable else None

    def update(self, ladder_or_hit: Any) -> bool:
        """喂入 `RopeHit`、`ladder_id`/`index` 或 `None`，返回是否已稳定。"""
        if ladder_or_hit is None:
            self.index = None
            self.count = 0
            return False

        if isinstance(ladder_or_hit, RopeHit):
            key: int | str = ladder_or_hit.ladder_id if ladder_or_hit.ladder_id else ladder_or_hit.index
        else:
            key = ladder_or_hit

        if key == self.index:
            self.count += 1
        else:
            self.index = key
            self.count = 1
        return self.count >= self.need

    def reset(self) -> None:
        self.index = None
        self.count = 0
