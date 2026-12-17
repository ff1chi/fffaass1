"""平台判定状态机：脚底偏移 + 软硬双档窗口 + 时序滞后 + 空中冻结与超时。

设计要点：
    1. 支持斜坡线性 `y_at(x)` 插值与并查集连通平台链（`chain`）；
    2. 软窗 `window`（`min(min_gap / 2, window_cap)`，下限 `window_min`）防止密集多层平台来回抖动；
    3. 硬窗 `window_hard` 判定脱离平台（跳跃/下落空中态）；
    4. `in_air=True` 或连续超出硬窗时冻结上一帧平台，超过 `max_hold` 帧后丢弃旧平台避免陈旧误导；
    5. 动作门控：`ACT_DOWN_JUMP` 仅匹配更低层，`ACT_CLIMB` 优先维持同链。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ACT_NONE = "none"
ACT_JUMP = "jump"
ACT_DOWN_JUMP = "down_jump"
ACT_CLIMB = "climb"


@dataclass
class Seg:
    """单条 foothold 线段（保留斜坡两端点）。"""

    index: int
    x1: float
    y1: float
    x2: float
    y2: float
    chain: int = -1

    @property
    def min_x(self) -> float:
        return self.x1 if self.x1 <= self.x2 else self.x2

    @property
    def max_x(self) -> float:
        return self.x2 if self.x1 <= self.x2 else self.x1

    def y_at(self, x: float) -> float | None:
        """在水平区间 `[min_x - 0.5, max_x + 0.5]` 内按线性斜坡插值返回世界 Y。"""
        lo, hi = self.min_x, self.max_x
        if x < lo - 0.5 or x > hi + 0.5:
            return None
        if abs(self.x2 - self.x1) < 1e-6:
            return float(self.y1)
        t = (x - self.x1) / (self.x2 - self.x1)
        return self.y1 + (self.y2 - self.y1) * t


@dataclass
class Hit:
    seg: Seg
    y_at_x: float
    distance: float = 0.0


@dataclass
class LocateResult:
    raw_y: float = 0.0             # 观测脚底 Y = dot_world_y + offset
    snapped_y: float | None = None # 匹配到的平台面 Y
    platform: Hit | None = None
    candidates: list[Hit] = field(default_factory=list)
    offset: float = 0.0
    window: float = 0.0
    frozen: bool = False
    ok: bool = False
    note: str = ""


class PlatformLocator:
    """软硬双档窗口平台定位器。"""

    def __init__(
        self,
        map_data: Any,
        window_cap: float = 24.0,
        window_min: float = 12.0,
        window_hard: float = 32.0,
        max_hold: int = 20,
    ) -> None:
        self.segs: list[Seg] = [
            Seg(i, float(s[0]), float(s[1]), float(s[2]), float(s[3]))
            for i, s in enumerate(getattr(map_data, "foothold", []) or [])
            if len(s) >= 4 and abs(float(s[2]) - float(s[0])) >= 1e-6
        ]
        self._build_chains()
        self.min_gap = self._min_gap()
        self.window = (
            max(window_min, min(self.min_gap / 2.0, window_cap))
            if self.min_gap
            else window_cap
        )
        self.window_hard = max(window_hard, self.window)
        self.current: Hit | None = None
        self.hold_frames = 0
        self.max_hold = max(1, int(max_hold))

    def reset(self) -> None:
        """清空当前锁定平台与冻结计数。"""
        self.current = None
        self.hold_frames = 0

    def _build_chains(self) -> None:
        parent = list(range(len(self.segs)))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        eps = 2.0
        for i, si in enumerate(self.segs):
            for j in range(i + 1, len(self.segs)):
                sj = self.segs[j]
                for ax, ay in ((si.x1, si.y1), (si.x2, si.y2)):
                    for bx, by in ((sj.x1, sj.y1), (sj.x2, sj.y2)):
                        if abs(ax - bx) <= eps and abs(ay - by) <= eps:
                            ra, rb = find(i), find(j)
                            if ra != rb:
                                parent[rb] = ra
        for i, s in enumerate(self.segs):
            s.chain = find(i)

    def _min_gap(self) -> float | None:
        """统计不同平台链在同一 X 处的最小层间距以自适应软窗。"""
        if not self.segs:
            return None
        xs = [s.x1 for s in self.segs] + [s.x2 for s in self.segs]
        best = None
        for x in range(int(min(xs)), int(max(xs)) + 1, 4):
            hits = sorted(
                (y, s.chain)
                for s in self.segs
                if (y := s.y_at(float(x))) is not None
            )
            for (y1, c1), (y2, c2) in zip(hits, hits[1:]):
                if c1 == c2:
                    continue
                g = y2 - y1
                if g > 0.5 and (best is None or g < best):
                    best = g
        return best

    def candidates(self, world_x: float, raw_y: float) -> list[Hit]:
        out = [
            Hit(s, y, abs(y - raw_y))
            for s in self.segs
            if (y := s.y_at(world_x)) is not None
        ]
        out.sort(key=lambda h: h.distance)
        return out

    def update(
        self,
        world_x: float,
        dot_world_y: float,
        offset: float,
        action: str = ACT_NONE,
        in_air: bool = False,
    ) -> LocateResult:
        """执行单帧平台匹配与状态更新。"""
        r = LocateResult(raw_y=float(dot_world_y) + float(offset), offset=float(offset), window=self.window)

        if in_air:
            r.frozen = True
            r.platform = self.current
            r.snapped_y = self.current.y_at_x if self.current else None
            r.ok = self.current is not None
            r.note = "in_air(frozen)"
            return r

        cands = self.candidates(float(world_x), r.raw_y)
        r.candidates = cands

        pool = cands
        if action == ACT_DOWN_JUMP and self.current is not None:
            below = [c for c in pool if c.y_at_x > self.current.y_at_x]
            if below:
                pool = below
        if action == ACT_CLIMB and self.current is not None:
            same = [c for c in pool if c.seg.chain == self.current.seg.chain]
            if same:
                pool = same

        picked = None
        if self.current is not None and action == ACT_NONE:
            same = next((c for c in pool if c.seg.chain == self.current.seg.chain), None)
            if same is not None and same.distance <= self.window_hard:
                picked = same
                nearest = pool[0] if pool else None
                if (
                    nearest is not None
                    and nearest.seg.chain != same.seg.chain
                    and nearest.distance + self.window < same.distance
                ):
                    picked = nearest

        if picked is None:
            for c in pool:
                if c.distance <= self.window_hard:
                    picked = c
                    break

        if picked is None and self.current is not None and self.hold_frames < self.max_hold:
            self.hold_frames += 1
            r.frozen = True
            r.platform = self.current
            r.snapped_y = self.current.y_at_x
            r.ok = False
            r.note = "hold last (airborne?)"
            return r

        if picked is None and self.current is not None:
            self.current = None
            self.hold_frames = 0

        r.platform = picked
        if picked is None:
            r.ok = False
            r.note = "no platform within window"
            return r

        r.snapped_y = picked.y_at_x
        r.ok = True
        self.current = picked
        self.hold_frames = 0
        return r
