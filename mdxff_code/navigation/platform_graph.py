"""平台无关的有向导航图构建器（支持斜坡拼接、跳上/横跳/下跳/走落/爬绳/跨绳/瞬移/图内传送门）。

设计原则：
    1. 所有边均基于通用几何与 `PhysicsModel` 物理可达性生成，**严禁硬编码任何平台 ID**；
    2. 合并相邻 foothold 线段为连通平台链 `Platform`，完整保留斜坡分段线性 `y_at(x)`；
    3. 边类型覆盖：`WALK`、`JUMP_UP`、`JUMP_SIDE`、`JUMP_DROP`、`WALK_DROP`、
       `CLIMB`、`ROPE_TRANSFER`、`TELEPORT_UP`/`TELEPORT_DOWN`/`TELEPORT_SIDE`、`PORTAL`。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from navigation.physics import PhysicsModel
from navigation.platform_locator import LocateResult, Seg

EDGE_WALK = "WALK"
EDGE_JUMP_UP = "JUMP_UP"
EDGE_JUMP_SIDE = "JUMP_SIDE"
EDGE_JUMP_DROP = "JUMP_DROP"
EDGE_WALK_DROP = "WALK_DROP"
EDGE_CLIMB = "CLIMB"
EDGE_ROPE_TRANSFER = "ROPE_TRANSFER"
EDGE_TELEPORT_UP = "TELEPORT_UP"
EDGE_TELEPORT_DOWN = "TELEPORT_DOWN"
EDGE_TELEPORT_SIDE = "TELEPORT_SIDE"
EDGE_PORTAL = "PORTAL"


@dataclass
class Platform:
    """由连通 foothold 线段合并而成的逻辑平台（保留各段斜坡）。"""

    id: int
    chain: int
    segments: list[Seg] = field(default_factory=list)
    x_min: float = 0.0
    x_max: float = 0.0
    y_min: float = 0.0
    y_max: float = 0.0
    is_narrow: bool = False

    @property
    def width(self) -> float:
        return max(0.0, self.x_max - self.x_min)

    @property
    def mid_x(self) -> float:
        return 0.5 * (self.x_min + self.x_max)

    def y_at(self, x: float) -> float | None:
        """返回平台在 `x` 处的斜坡线性插值高度；不覆盖 `x` 时返回 `None`。"""
        best_y: float | None = None
        for seg in self.segments:
            y = seg.y_at(x)
            if y is not None:
                best_y = y
                break
        return best_y

    def y_near(self, x: float) -> float:
        """返回 `x`（钳位至平台范围）处的平台高度。"""
        cx = min(max(float(x), self.x_min), self.x_max)
        y = self.y_at(cx)
        if y is not None:
            return y
        nearest = min(
            self.segments,
            key=lambda s: min(abs(cx - s.min_x), abs(cx - s.max_x)),
        )
        return float(nearest.y1 if abs(cx - nearest.x1) <= abs(cx - nearest.x2) else nearest.y2)

    def clamp_x(self, x: float, margin: float = 0.0) -> float:
        lo = self.x_min + margin
        hi = self.x_max - margin
        if lo > hi:
            return self.mid_x
        return min(max(float(x), lo), hi)


@dataclass(frozen=True)
class NavEdge:
    """平台图中的单条有向动作边。"""

    edge_id: int
    src_plat: int
    dst_plat: int
    kind: str
    takeoff_x: float
    takeoff_x_min: float
    takeoff_x_max: float
    land_x: float
    land_y: float
    direction: int                  # -1 左 / 0 原地垂直 / +1 右
    cost: float
    src_narrow: bool = False
    dst_narrow: bool = False
    rope_index: int | None = None
    rope_x: float | None = None
    rope_y1: float | None = None
    rope_y2: float | None = None
    jump_grab: bool = False
    portal_pn: str = ""
    portal_tn: str = ""


def _build_platforms_from_footholds(
    footholds: list[Any],
    narrow_width_px: float = 80.0,
) -> tuple[list[Platform], dict[int, int]]:
    segs: list[Seg] = [
        Seg(i, float(s[0]), float(s[1]), float(s[2]), float(s[3]))
        for i, s in enumerate(footholds or [])
        if len(s) >= 4 and abs(float(s[2]) - float(s[0])) >= 1e-6
    ]
    if not segs:
        return [], {}

    parent = list(range(len(segs)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    eps = 2.0
    for i, si in enumerate(segs):
        for j in range(i + 1, len(segs)):
            sj = segs[j]
            for ax, ay in ((si.x1, si.y1), (si.x2, si.y2)):
                for bx, by in ((sj.x1, sj.y1), (sj.x2, sj.y2)):
                    if abs(ax - bx) <= eps and abs(ay - by) <= eps:
                        ra, rb = find(i), find(j)
                        if ra != rb:
                            parent[rb] = ra

    groups: dict[int, list[Seg]] = {}
    for i, s in enumerate(segs):
        c = find(i)
        s.chain = c
        groups.setdefault(c, []).append(s)

    # 按位置从上到下、从左到右排序保证稳定编号（无任何平台硬编码）
    ordered_chains = sorted(
        groups.items(),
        key=lambda kv: (
            min(min(s.y1, s.y2) for s in kv[1]),
            min(s.min_x for s in kv[1]),
        ),
    )

    platforms: list[Platform] = []
    chain_to_id: dict[int, int] = {}
    for pid, (chain, p_segs) in enumerate(ordered_chains):
        p_segs.sort(key=lambda s: (s.min_x, s.max_x))
        x_min = min(s.min_x for s in p_segs)
        x_max = max(s.max_x for s in p_segs)
        y_min = min(min(s.y1, s.y2) for s in p_segs)
        y_max = max(max(s.y1, s.y2) for s in p_segs)
        width = max(0.0, x_max - x_min)
        plat = Platform(
            id=pid,
            chain=chain,
            segments=p_segs,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            is_narrow=(width <= float(narrow_width_px)),
        )
        platforms.append(plat)
        chain_to_id[chain] = pid

    return platforms, chain_to_id


class PlatformGraph:
    """全地图平台与绳索/传送门有向连接图。"""

    def __init__(
        self,
        platforms: list[Platform],
        edges: list[NavEdge],
        chain_to_plat: dict[int, int],
        map_id: str = "",
        physics: PhysicsModel | None = None,
        walls: list[tuple[float, float, float]] | None = None,
    ) -> None:
        self.platforms = platforms
        self.edges = edges
        self.chain_to_plat = chain_to_plat
        self.map_id = map_id
        self.physics = physics or PhysicsModel()
        self.walls: list[tuple[float, float, float]] = list(walls or [])
        self._adj: dict[int, list[NavEdge]] = {p.id: [] for p in platforms}
        for e in edges:
            self._adj.setdefault(e.src_plat, []).append(e)

    def has_blocking_wall(
        self,
        x_start: float,
        x_end: float,
        y_top: float,
        y_bot: float,
    ) -> bool:
        """判断水平区间 `[x_start, x_end]` 与竖直区间 `[y_top, y_bot]` 是否存在竖墙阻挡。"""
        x_lo = min(float(x_start), float(x_end)) - 2.0
        x_hi = max(float(x_start), float(x_end)) + 2.0
        yt = min(float(y_top), float(y_bot))
        yb = max(float(y_top), float(y_bot))
        for wx, wy1, wy2 in self.walls:
            if x_lo <= wx <= x_hi and min(wy1, wy2) <= yb and max(wy1, wy2) >= yt:
                return True
        return False

    def outgoing(self, plat_id: int) -> list[NavEdge]:
        return self._adj.get(int(plat_id), [])

    def get_platform(self, plat_id: int) -> Platform | None:
        if 0 <= plat_id < len(self.platforms):
            return self.platforms[plat_id]
        return None

    def platform_for_hit(self, plat_res: LocateResult | None) -> Platform | None:
        if plat_res is None or plat_res.platform is None:
            return None
        pid = self.chain_to_plat.get(plat_res.platform.seg.chain)
        return self.get_platform(pid) if pid is not None else None

    def find_platform(self, world_x: float, feet_y: float, max_dy: float = 40.0) -> Platform | None:
        """按几何位置查找脚底正下方的最近平台。"""
        best: Platform | None = None
        best_dist = float("inf")
        for p in self.platforms:
            y = p.y_at(float(world_x))
            if y is None:
                continue
            dy = abs(y - float(feet_y))
            if dy <= max_dy and dy < best_dist:
                best = p
                best_dist = dy
        return best

    @classmethod
    def build(
        cls,
        map_data: Any,
        physics: PhysicsModel | None = None,
        narrow_width_px: float = 80.0,
        cliff_margin_px: float = 10.0,
        enable_intra_portals: bool = True,
        max_drop_y: float = 480.0,
    ) -> "PlatformGraph":
        """根据 `MapData` 与 `PhysicsModel` 自动构建平台无关有向边图。"""
        phys = physics or PhysicsModel()
        footholds = getattr(map_data, "foothold", []) or []
        ropes = getattr(map_data, "ladder_rope", []) or []
        portals = getattr(map_data, "portal", []) or []
        map_id = str(getattr(map_data, "map_id", "") or "")

        platforms, chain_to_id = _build_platforms_from_footholds(
            footholds, narrow_width_px=narrow_width_px
        )
        walls: list[tuple[float, float, float]] = []
        for s in footholds:
            if len(s) >= 4:
                sx1, sy1, sx2, sy2 = float(s[0]), float(s[1]), float(s[2]), float(s[3])
                if abs(sx2 - sx1) < 1e-3:
                    walls.append((0.5 * (sx1 + sx2), min(sy1, sy2), max(sy1, sy2)))
        edges: list[NavEdge] = []
        next_eid = 0

        def add_edge(
            src: Platform,
            dst: Platform,
            kind: str,
            takeoff_x: float,
            land_x: float,
            land_y: float,
            direction: int,
            cost: float,
            takeoff_lo: float | None = None,
            takeoff_hi: float | None = None,
            rope_index: int | None = None,
            rope_x: float | None = None,
            rope_y1: float | None = None,
            rope_y2: float | None = None,
            jump_grab: bool = False,
            portal_pn: str = "",
            portal_tn: str = "",
        ) -> None:
            nonlocal next_eid
            lo = src.clamp_x(takeoff_x if takeoff_lo is None else takeoff_lo)
            hi = src.clamp_x(takeoff_x if takeoff_hi is None else takeoff_hi)
            if lo > hi:
                lo, hi = hi, lo
            edges.append(
                NavEdge(
                    edge_id=next_eid,
                    src_plat=src.id,
                    dst_plat=dst.id,
                    kind=kind,
                    takeoff_x=src.clamp_x(takeoff_x),
                    takeoff_x_min=lo,
                    takeoff_x_max=hi,
                    land_x=dst.clamp_x(land_x),
                    land_y=float(land_y),
                    direction=int(direction),
                    cost=max(0.05, float(cost)),
                    src_narrow=src.is_narrow,
                    dst_narrow=dst.is_narrow,
                    rope_index=rope_index,
                    rope_x=rope_x,
                    rope_y1=rope_y1,
                    rope_y2=rope_y2,
                    jump_grab=jump_grab,
                    portal_pn=portal_pn,
                    portal_tn=portal_tn,
                )
            )
            next_eid += 1

        vmax = max(1.0, phys.walk_speed)
        max_jh = phys.jump_height()

        rope_geoms: list[tuple[float, float, float]] = []
        for r in ropes:
            rx = float(r.get("x", 0.0) if isinstance(r, dict) else getattr(r, "x", 0.0))
            ry1 = float(r.get("y1", 0.0) if isinstance(r, dict) else getattr(r, "y1", 0.0))
            ry2 = float(r.get("y2", 0.0) if isinstance(r, dict) else getattr(r, "y2", 0.0))
            rope_geoms.append((rx, min(ry1, ry2), max(ry1, ry2)))

        # 1. 平台间几何边：WALK / JUMP_UP / JUMP_SIDE / JUMP_DROP / WALK_DROP / TELEPORT_*
        for u in platforms:
            for v in platforms:
                if u.id == v.id:
                    continue

                # 1a. 相邻台阶 WALK（小水平间隙 & 小高度差可直接走过）
                if abs(u.x_max - v.x_min) <= 10.0 and abs(u.y_near(u.x_max) - v.y_near(v.x_min)) <= 12.0:
                    add_edge(
                        u,
                        v,
                        EDGE_WALK,
                        u.x_max,
                        v.x_min + 2.0,
                        v.y_near(v.x_min),
                        direction=1,
                        cost=0.15,
                    )
                if abs(u.x_min - v.x_max) <= 10.0 and abs(u.y_near(u.x_min) - v.y_near(v.x_max)) <= 12.0:
                    add_edge(
                        u,
                        v,
                        EDGE_WALK,
                        u.x_min,
                        v.x_max - 2.0,
                        v.y_near(v.x_max),
                        direction=-1,
                        cost=0.15,
                    )

                # 1b. 水平重叠区：JUMP_UP、JUMP_DROP、TELEPORT_UP、TELEPORT_DOWN
                ov_lo = max(u.x_min, v.x_min)
                ov_hi = min(u.x_max, v.x_max)
                if ov_hi >= ov_lo + 4.0:
                    tx = 0.5 * (ov_lo + ov_hi)
                    yu = u.y_near(tx)
                    yv = v.y_near(tx)
                    dy_up = yu - yv
                    if 4.0 < dy_up <= max_jh - 2.0:
                        t_air = phys.jump_air_time(-dy_up) or 0.45
                        add_edge(
                            u,
                            v,
                            EDGE_JUMP_UP,
                            tx,
                            tx,
                            yv,
                            direction=0,
                            cost=t_air + 0.15,
                            takeoff_lo=ov_lo + min(cliff_margin_px, 0.25 * (ov_hi - ov_lo)),
                            takeoff_hi=ov_hi - min(cliff_margin_px, 0.25 * (ov_hi - ov_lo)),
                        )
                    if 8.0 < (yv - yu) <= max_drop_y:
                        margin = min(cliff_margin_px, 0.25 * (ov_hi - ov_lo))
                        drop_lo = ov_lo + margin
                        drop_hi = ov_hi - margin
                        safe_intervals: list[tuple[float, float]] = [(drop_lo, drop_hi)]
                        for rx, r_top, r_bot in rope_geoms:
                            if r_top <= yu + 24.0 and r_bot > yu + 8.0:
                                f_lo, f_hi = rx - 24.0, rx + 24.0
                                next_intervals: list[tuple[float, float]] = []
                                for a, b in safe_intervals:
                                    if f_hi <= a or f_lo >= b:
                                        next_intervals.append((a, b))
                                    else:
                                        if a < f_lo:
                                            next_intervals.append((a, f_lo))
                                        if f_hi < b:
                                            next_intervals.append((f_hi, b))
                                safe_intervals = next_intervals
                                if not safe_intervals:
                                    break

                        drop_candidates = (
                            [(0.5 * (s_lo + s_hi), s_lo, s_hi) for s_lo, s_hi in safe_intervals if s_hi >= s_lo]
                            if safe_intervals
                            else [(tx, drop_lo, drop_hi)]
                        )
                        for stx, s_lo, s_hi in drop_candidates:
                            # 确保正下方第一层才添加 JUMP_DROP（没有中间平台遮挡）
                            syu = u.y_near(stx)
                            syv = v.y_near(stx)
                            blocked = False
                            for w in platforms:
                                if w.id in (u.id, v.id):
                                    continue
                                wy = w.y_at(stx)
                                if wy is not None and syu + 4.0 < wy < syv - 4.0:
                                    blocked = True
                                    break
                            if not blocked:
                                drop_t = math.sqrt(2.0 * max(1.0, syv - syu) / max(1.0, phys.gravity))
                                add_edge(
                                    u,
                                    v,
                                    EDGE_JUMP_DROP,
                                    stx,
                                    stx,
                                    syv,
                                    direction=0,
                                    cost=drop_t + 0.2,
                                    takeoff_lo=s_lo,
                                    takeoff_hi=s_hi,
                                )

                    if phys.teleport_dist_y is not None:
                        if 4.0 < dy_up <= phys.teleport_dist_y:
                            add_edge(
                                u,
                                v,
                                EDGE_TELEPORT_UP,
                                tx,
                                tx,
                                yv,
                                direction=0,
                                cost=0.25,
                                takeoff_lo=ov_lo,
                                takeoff_hi=ov_hi,
                            )
                        if 8.0 < (yv - yu) <= phys.teleport_dist_y:
                            add_edge(
                                u,
                                v,
                                EDGE_TELEPORT_DOWN,
                                tx,
                                tx,
                                yv,
                                direction=0,
                                cost=0.25,
                                takeoff_lo=ov_lo,
                                takeoff_hi=ov_hi,
                            )

                # 1c. 非重叠横向跳（JUMP_UP / JUMP_SIDE）与瞬移（TELEPORT_SIDE）
                for d_sign in (1, -1):
                    if d_sign == 1 and v.x_min > u.x_max - 4.0:
                        u_edge = u.x_max
                        v_edge = v.x_min
                        margin_u = min(cliff_margin_px, max(2.0, u.width * 0.2))
                        margin_v = min(12.0, max(2.0, v.width * 0.25))
                        tx = u_edge - margin_u
                        lx = v_edge + margin_v
                    elif d_sign == -1 and v.x_max < u.x_min + 4.0:
                        u_edge = u.x_min
                        v_edge = v.x_max
                        margin_u = min(cliff_margin_px, max(2.0, u.width * 0.2))
                        margin_v = min(12.0, max(2.0, v.width * 0.25))
                        tx = u_edge + margin_u
                        lx = v_edge - margin_v
                    else:
                        continue

                    yu = u.y_near(tx)
                    yv = v.y_near(lx)
                    dx = abs(lx - tx)
                    dy_down = yv - yu

                    if dx > 2.0 and phys.can_jump_across(dx, dy_down):
                        t_air = phys.jump_air_time(dy_down) or (dx / vmax)
                        kind = EDGE_JUMP_UP if (yu - yv) > 8.0 else EDGE_JUMP_SIDE
                        if kind == EDGE_JUMP_UP:
                            v0 = float(phys.jump_speed)
                            g = max(1.0, float(phys.gravity))
                            yu_edge = u.y_near(u_edge)
                            yv_edge = v.y_near(v_edge)
                            dy_up = yu_edge - yv_edge
                            if 8.0 < dy_up <= max_jh - 2.0:
                                disc = max(0.0, v0 * v0 - 2.0 * g * dy_up)
                                t_up = (v0 - math.sqrt(disc)) / g
                                t_land = (v0 + math.sqrt(disc)) / g
                                dx_land = vmax * t_land
                                dx_clear_min = vmax * t_up + 6.0
                                land_inset = min(18.0, max(4.0, v.width * 0.25))
                                dx_clear_max = max(dx_clear_min, dx_land - land_inset)
                                dx_before_wall = 0.5 * (dx_clear_min + dx_clear_max)
                                cand_tx = u.clamp_x(
                                    v_edge - d_sign * dx_before_wall,
                                    margin=min(4.0, max(1.0, u.width * 0.15)),
                                )
                                # 斜坡防超限保护：向下倾斜导致起跳高度超限时向崖边线性回退
                                if (u.y_near(cand_tx) - yv_edge) > max_jh - 2.0:
                                    fallback_tx = u_edge - d_sign * margin_u
                                    for step in range(1, 17):
                                        alpha = step / 16.0
                                        probe_tx = cand_tx + (fallback_tx - cand_tx) * alpha
                                        if (u.y_near(probe_tx) - yv_edge) <= max_jh - 3.0:
                                            cand_tx = probe_tx
                                            break
                                    else:
                                        cand_tx = fallback_tx
                                tx = cand_tx
                                lx = v.clamp_x(
                                    tx + d_sign * dx_land,
                                    margin=min(6.0, max(1.0, v.width * 0.2)),
                                )
                                yu = u.y_near(tx)
                                yv = v.y_near(lx)
                                dx = abs(lx - tx)
                                dy_down = yv - yu
                                t_air = phys.jump_air_time(dy_down) or t_land
                        add_edge(
                            u,
                            v,
                            kind,
                            tx,
                            lx,
                            yv,
                            direction=d_sign,
                            cost=max(t_air, dx / vmax) + 0.15,
                        )

                    if (
                        phys.teleport_dist_x is not None
                        and abs(yv - yu) <= 24.0
                        and 4.0 < dx <= phys.teleport_dist_x
                    ):
                        add_edge(
                            u,
                            v,
                            EDGE_TELEPORT_SIDE,
                            u_edge - d_sign * 4.0,
                            lx,
                            yv,
                            direction=d_sign,
                            cost=0.22,
                        )

                # 1d. 悬崖走落（WALK_DROP）：从左/右崖边走出并下落接到 v
                for d_sign, edge_x in ((1, u.x_max), (-1, u.x_min)):
                    fall_x = edge_x + d_sign * 14.0
                    yu = u.y_near(edge_x)
                    yv = v.y_at(fall_x)
                    if yv is None:
                        continue
                    dy = yv - yu
                    if 8.0 < dy <= max_drop_y:
                        # 仅当 fall_x 处落到最近的下方平台（没有中间遮挡）
                        blocked = False
                        for w in platforms:
                            if w.id in (u.id, v.id):
                                continue
                            wy = w.y_at(fall_x)
                            if wy is not None and yu + 4.0 < wy < yv - 4.0:
                                blocked = True
                                break
                        if not blocked:
                            t_fall = math.sqrt(2.0 * dy / max(1.0, phys.gravity))
                            add_edge(
                                u,
                                v,
                                EDGE_WALK_DROP,
                                edge_x - d_sign * min(cliff_margin_px, max(2.0, u.width * 0.2)),
                                fall_x,
                                yv,
                                direction=d_sign,
                                cost=t_fall + 0.2,
                            )

        # 2. 绳索/梯子边：CLIMB 与 ROPE_TRANSFER
        rope_entries: list[tuple[int, float, float, float, list[tuple[Platform, bool]]]] = []
        for idx, r in enumerate(ropes, start=1):
            rx = float(r.get("x", 0.0) if isinstance(r, dict) else getattr(r, "x", 0.0))
            ry1 = float(r.get("y1", 0.0) if isinstance(r, dict) else getattr(r, "y1", 0.0))
            ry2 = float(r.get("y2", 0.0) if isinstance(r, dict) else getattr(r, "y2", 0.0))
            y_top, y_bot = (ry1, ry2) if ry1 <= ry2 else (ry2, ry1)

            attached: list[tuple[Platform, bool]] = []  # (platform, requires_jump_grab)
            for p in platforms:
                y_p = p.y_at(rx)
                if y_p is not None and (y_top - 12.0) <= y_p <= (y_bot + 14.0):
                    # 站在平台上可直接上下抓绳，或从底端起跳抓绳
                    need_jump = y_p > y_bot + 2.0
                    attached.append((p, need_jump))
                    continue
                # 允许从下方平台起跳横向抓绳或原地垂直起跳抓绳
                if p.y_min >= y_top - 8.0 and p.y_min <= y_bot + max_jh + 8.0:
                    tx = p.clamp_x(rx)
                    y_launch = p.y_near(tx)
                    dx_to_rope = abs(rx - tx)
                    if dx_to_rope <= 4.0:
                        # 原地垂直起跳：最高点 y_launch - max_jh 能摸到 [y_top, y_bot] 即抓得到
                        if (y_launch - max_jh) <= (y_bot + 1e-6) and y_launch >= (y_top - 8.0):
                            attached.append((p, True))
                    else:
                        chk = phys.grab_check(y_launch, dx_to_rope, y_top, y_bot)
                        if chk["ok"]:
                            attached.append((p, True))

            rope_entries.append((idx, rx, y_top, y_bot, attached))

            for u, jump_grab in attached:
                yu = u.y_near(u.clamp_x(rx))
                for v, _ in attached:
                    if u.id == v.id:
                        continue
                    yv = v.y_at(rx)
                    if yv is None:
                        continue
                    climb_dist = abs(yv - yu)
                    climb_speed = 95.0
                    add_edge(
                        u,
                        v,
                        EDGE_CLIMB,
                        u.clamp_x(rx),
                        rx,
                        yv,
                        direction=0,
                        cost=climb_dist / climb_speed + (0.35 if jump_grab else 0.18),
                        rope_index=idx,
                        rope_x=rx,
                        rope_y1=y_top,
                        rope_y2=y_bot,
                        jump_grab=jump_grab,
                    )

        # 2b. 相邻绳索间跨绳（ROPE_TRANSFER）
        for i in range(len(rope_entries)):
            idx1, rx1, top1, bot1, att1 = rope_entries[i]
            for j in range(len(rope_entries)):
                if i == j:
                    continue
                idx2, rx2, top2, bot2, att2 = rope_entries[j]
                dx = rx2 - rx1
                if abs(dx) < 4.0:
                    continue
                # 两条绳竖直区间有接近/重叠且跳距可达
                y_ov_lo = max(top1, top2 - max_jh)
                y_ov_hi = min(bot1, bot2 + 40.0)
                if y_ov_lo <= y_ov_hi and phys.can_jump_across(abs(dx), 0.0):
                    d_sign = 1 if dx > 0 else -1
                    for u, _ in att1:
                        for v, _ in att2:
                            if u.id == v.id:
                                continue
                            yv = v.y_at(rx2)
                            if yv is None:
                                continue
                            add_edge(
                                u,
                                v,
                                EDGE_ROPE_TRANSFER,
                                u.clamp_x(rx1),
                                rx2,
                                yv,
                                direction=d_sign,
                                cost=abs(dx) / vmax + 0.55,
                                rope_index=idx2,
                                rope_x=rx2,
                                rope_y1=top2,
                                rope_y2=bot2,
                                jump_grab=True,
                            )

        # 3. 图内传送门快捷边（PORTAL）
        if enable_intra_portals and portals:
            by_pn: dict[str, dict[str, Any]] = {}
            for p in portals:
                if isinstance(p, dict):
                    pn = str(p.get("pn") or "")
                    if pn:
                        by_pn[pn] = p
            for p_src in portals:
                if not isinstance(p_src, dict):
                    continue
                pn = str(p_src.get("pn") or "")
                tn = str(p_src.get("tn") or "")
                tm = str(p_src.get("tm") or "")
                if not tn or tn not in by_pn:
                    continue
                # 仅当 tm 为空、999999999 或等于本地图 ID 时视为图内传送门
                if tm and tm not in ("999999999", map_id):
                    continue
                p_dst = by_pn[tn]
                sx, sy = float(p_src.get("x", 0.0)), float(p_src.get("y", 0.0))
                dx, dy = float(p_dst.get("x", 0.0)), float(p_dst.get("y", 0.0))
                u = _nearest_plat_at(platforms, sx, sy)
                v = _nearest_plat_at(platforms, dx, dy)
                if u is not None and v is not None and u.id != v.id:
                    add_edge(
                        u,
                        v,
                        EDGE_PORTAL,
                        sx,
                        dx,
                        dy,
                        direction=0,
                        cost=0.25,
                        takeoff_lo=sx - 8.0,
                        takeoff_hi=sx + 8.0,
                        portal_pn=pn,
                        portal_tn=tn,
                    )

        return cls(
            platforms=platforms,
            edges=edges,
            chain_to_plat=chain_to_id,
            map_id=map_id,
            physics=phys,
            walls=walls,
        )


def _nearest_plat_at(platforms: list[Platform], x: float, y: float, max_dy: float = 40.0) -> Platform | None:
    best: Platform | None = None
    best_d = float("inf")
    for p in platforms:
        py = p.y_at(x)
        if py is None:
            continue
        d = abs(py - y)
        if d <= max_dy and d < best_d:
            best = p
            best_d = d
    return best
