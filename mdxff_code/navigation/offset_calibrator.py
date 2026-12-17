"""Portal-only 脚底偏移标定器（唯一权威来源：WZ 传送门 Y 坐标）。

设计原则：
    1. 角色进/出传送门时必站在地面传送门坐标处，故 `offset_sample = portal.y - dot_world_y`；
    2. 严格只使用传送门（排除 `sp` 出生点标记），按整数坐标去重，并支持换图待定锚定；
    3. `seed`、`sanity_min`、`sanity_max`、`transition_dx` 支持从 `config/bot_config.json`
       的 `navigation` 段读取，以适配 `cw` 服务器实测；
    4. 所有整型坐标与最终偏移取整一律使用 `common.coord.lround_int()`，
       绝不使用 Python 内建银行家舍入 `round()`。
"""
from __future__ import annotations

from statistics import median
from typing import Any

from common.coord import lround_int

DEFAULT_SEED = 104.0
SANITY_MIN = 80.0
SANITY_MAX = 130.0
MAX_SAMPLES = 7
LOCK_SAMPLES = 3
TRANSITION_DX = 24.0


def _portal_xy_pn(p: Any) -> tuple[float, float, str]:
    if isinstance(p, dict):
        px = float(p.get("x", 0.0))
        py = float(p.get("y", 0.0))
        pn = str(p.get("pn", ""))
    else:
        px = float(getattr(p, "x", 0.0))
        py = float(getattr(p, "y", 0.0))
        pn = str(getattr(p, "pn", ""))
    return px, py, pn


class OffsetCalibrator:
    """`offset = lround_int(median(传送门采样))`；无采样时沿用旧值或返回 `seed`。"""

    def __init__(
        self,
        seed: float = DEFAULT_SEED,
        dx_tol: float = TRANSITION_DX,
        dy_tol: float = 32.0,
        sanity_min: float = SANITY_MIN,
        sanity_max: float = SANITY_MAX,
        transition_dx: float | None = None,
    ) -> None:
        self.seed = float(seed)
        self.dx_tol = float(dx_tol)
        self.dy_tol = float(dy_tol)
        self.sanity_min = float(sanity_min)
        self.sanity_max = float(sanity_max)
        if self.sanity_min > self.sanity_max:
            self.sanity_min, self.sanity_max = self.sanity_max, self.sanity_min
        self.transition_dx = float(dx_tol if transition_dx is None else transition_dx)

        self.samples: list[float] = []
        self.used_anchors: set[tuple[int, int]] = set()
        self.sources: list[str] = []
        self.accepted = 0
        self.rejected = 0
        self.locked_value: float | None = None
        self.pending_map: list[Any] | None = None
        self.last_reason = ""
        self._old_offset: float | None = None

    @classmethod
    def from_config(cls, config: dict[str, Any] | None = None) -> "OffsetCalibrator":
        """从 `bot_config['navigation']` 构建适配 `cw` 的标定器。"""
        nav = dict((config or {}).get("navigation") or {})
        seed = float(nav.get("offset_seed", DEFAULT_SEED))
        s_min = float(nav.get("offset_sanity_min", SANITY_MIN))
        s_max = float(nav.get("offset_sanity_max", SANITY_MAX))
        t_dx = float(nav.get("transition_dx", nav.get("dx_tol", TRANSITION_DX)))
        dx_tol = float(nav.get("dx_tol", t_dx))
        dy_tol = float(nav.get("dy_tol", 32.0))
        return cls(
            seed=seed,
            dx_tol=dx_tol,
            dy_tol=dy_tol,
            sanity_min=s_min,
            sanity_max=s_max,
            transition_dx=t_dx,
        )

    # ---------------------------------------------------------------- 换图锚定

    def on_map_change(self, portals: list[Any] | None) -> None:
        """识别到新地图时挂起待锚定传送门；保留旧 offset 兜底而不回退 seed。"""
        self._old_offset = self.offset
        self.pending_map = list(portals or [])
        self.used_anchors.clear()
        self.samples.clear()
        self.sources.clear()
        self.locked_value = None
        self.last_reason = ""

    def _resolve_transition(self, dot_world: Any) -> bool | None:
        if self.pending_map is None:
            return None
        ports = self.pending_map
        if not ports:
            self.pending_map = None
            return False

        usable = [p for p in ports if _portal_xy_pn(p)[2].lower() != "sp"]
        if not usable:
            self.pending_map = None
            return False

        wx = float(dot_world.x)
        wy = float(dot_world.y)
        best = min(usable, key=lambda p: abs(_portal_xy_pn(p)[0] - wx))
        bx, by, pn = _portal_xy_pn(best)
        dx = abs(bx - wx)
        s = by - wy
        if dx <= self.transition_dx and self.sanity_min <= s <= self.sanity_max:
            val = float(lround_int(s))
            self.locked_value = val
            self.samples = [s]
            self.sources = ["transition"]
            self.used_anchors.add((lround_int(bx), lround_int(by)))
            self.accepted += 1
            self.last_reason = f"换图锚定 {pn} (dx={dx:.0f}) -> {lround_int(s)}"
            self.pending_map = None
            return True
        return False

    # ---------------------------------------------------------------- 采样

    def observe(self, dot_world: Any, portals: list[Any] | None) -> bool:
        """角色站在传送门附近时尝试采样；成功采集返回 True。"""
        if dot_world is None:
            return False
        got = self._resolve_transition(dot_world)
        if got is not None:
            return got
        if not portals or self.locked_value is not None:
            return False

        wx = float(dot_world.x)
        wy = float(dot_world.y)
        for p in portals:
            px, py, pn = _portal_xy_pn(p)
            if pn.lower() == "sp":
                self.rejected += 1
                continue
            if abs(px - wx) > self.dx_tol:
                continue
            s = py - wy
            if self.sanity_min <= s <= self.sanity_max:
                anchor = (lround_int(px), lround_int(py))
                return self._accept(s, anchor, "portal")
            self.rejected += 1
        return False

    def _accept(self, sample: float, anchor: tuple[int, int], src: str = "portal") -> bool:
        if anchor in self.used_anchors:
            return False
        self.used_anchors.add(anchor)
        self.sources.append(src)
        del self.sources[:-MAX_SAMPLES]
        self.samples.append(float(sample))
        del self.samples[:-MAX_SAMPLES]
        self.accepted += 1
        if len(self.samples) >= LOCK_SAMPLES:
            self.locked_value = float(lround_int(median(self.samples)))
        return True

    @property
    def offset(self) -> float:
        if self.locked_value is not None:
            return self.locked_value
        if self.samples:
            return float(lround_int(median(self.samples)))
        if self._old_offset is not None:
            return self._old_offset
        return self.seed

    @property
    def calibrated(self) -> bool:
        return bool(self.samples)

    @property
    def locked(self) -> bool:
        return self.locked_value is not None

    def reset(self) -> None:
        self.pending_map = None
        self._old_offset = None
        self.last_reason = ""
        self.samples.clear()
        self.used_anchors.clear()
        self.sources.clear()
        self.accepted = 0
        self.rejected = 0
        self.locked_value = None
