"""跨图传送门有向图与多途经点/循环巡回路由。

职责：
    1. 从多张 `MapData`（或 `maps_dir` 磁盘 JSON）提取跨图传送门 `tm` 构建有向图；
    2. 自动过滤无效目标标记 `999999999` 与本地图自环，支持 9 位补零与原始 ID 匹配；
    3. 提供 Dijkstra 最短路 `shortest_path()` 与多途经点/循环巡回规划 `plan_tour()`。
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from map_data.map_loader import MapData, load_map_json_file


@dataclass(frozen=True)
class WorldEdge:
    """跨图传送门有向边。"""

    src_map_id: str
    dst_map_id: str
    portal_pn: str
    portal_x: float
    portal_y: float
    target_tn: str = ""
    cost: float = 1.0


@dataclass
class WorldRoute:
    """两张地图之间的跨图路由结果。"""

    src_map_id: str
    dst_map_id: str
    edges: list[WorldEdge] = field(default_factory=list)
    total_cost: float = 0.0
    valid: bool = False
    reason: str = ""


def _resolve_target_map_id(raw_tm: Any, known_ids: set[str]) -> str | None:
    s = str(raw_tm or "").strip()
    if not s or s == "999999999":
        return None
    if s in known_ids:
        return s
    if s.isdigit():
        padded = s.zfill(9)
        if padded in known_ids:
            return padded
        stripped = str(int(s))
        if stripped in known_ids:
            return stripped
    return s


class WorldGraph:
    """跨图传送门全局有向图。"""

    def __init__(self, maps: dict[str, MapData] | None = None) -> None:
        self.maps: dict[str, MapData] = dict(maps or {})
        self._adj: dict[str, list[WorldEdge]] = {}
        self.rebuild()

    @classmethod
    def from_maps(cls, maps: dict[str, MapData] | Iterable[MapData]) -> "WorldGraph":
        if isinstance(maps, dict):
            mapping = {str(k): v for k, v in maps.items()}
        else:
            mapping = {str(m.map_id): m for m in maps if getattr(m, "map_id", "")}
        return cls(mapping)

    @classmethod
    def from_dir(cls, maps_dir: str | Path) -> "WorldGraph":
        d = Path(maps_dir)
        mapping: dict[str, MapData] = {}
        if d.is_dir():
            for p in sorted(d.glob("*.json")):
                md = load_map_json_file(p)
                if md is not None and md.map_id:
                    mapping[md.map_id] = md
        return cls(mapping)

    def add_map(self, md: MapData, rebuild_now: bool = True) -> None:
        if md.map_id:
            self.maps[str(md.map_id)] = md
            if rebuild_now:
                self.rebuild()

    def rebuild(self) -> None:
        self._adj = {mid: [] for mid in self.maps}
        known_ids = set(self.maps)
        for src_id, md in self.maps.items():
            for p in getattr(md, "portal", []) or []:
                if not isinstance(p, dict):
                    continue
                tm = _resolve_target_map_id(p.get("tm"), known_ids)
                if not tm or tm == src_id:
                    continue
                pn = str(p.get("pn") or "")
                tn = str(p.get("tn") or "")
                px = float(p.get("x", 0.0))
                py = float(p.get("y", 0.0))
                edge = WorldEdge(
                    src_map_id=src_id,
                    dst_map_id=tm,
                    portal_pn=pn,
                    portal_x=px,
                    portal_y=py,
                    target_tn=tn,
                    cost=1.0,
                )
                self._adj.setdefault(src_id, []).append(edge)

    def outgoing(self, map_id: str) -> list[WorldEdge]:
        return self._adj.get(str(map_id), [])

    def shortest_path(self, src_map_id: str, dst_map_id: str) -> WorldRoute:
        """Dijkstra 求解两图间最少跨图跳转路径。"""
        src = str(src_map_id)
        dst = str(dst_map_id)
        if src == dst:
            return WorldRoute(src_map_id=src, dst_map_id=dst, edges=[], total_cost=0.0, valid=True, reason="已在目标地图")

        dist: dict[str, float] = {src: 0.0}
        prev: dict[str, tuple[str, WorldEdge]] = {}
        pq: list[tuple[float, str]] = [(0.0, src)]

        while pq:
            cur_cost, u = heapq.heappop(pq)
            if cur_cost > dist.get(u, float("inf")) + 1e-9:
                continue
            if u == dst:
                break
            for edge in self._adj.get(u, []):
                nc = cur_cost + edge.cost
                v = edge.dst_map_id
                if nc < dist.get(v, float("inf")) - 1e-9:
                    dist[v] = nc
                    prev[v] = (u, edge)
                    heapq.heappush(pq, (nc, v))

        if dst not in prev:
            return WorldRoute(src_map_id=src, dst_map_id=dst, valid=False, reason=f"无跨图路径 {src} -> {dst}")

        rev: list[WorldEdge] = []
        cur = dst
        while cur != src:
            pu, e = prev[cur]
            rev.append(e)
            cur = pu
        rev.reverse()
        return WorldRoute(
            src_map_id=src,
            dst_map_id=dst,
            edges=rev,
            total_cost=dist[dst],
            valid=True,
            reason="OK",
        )

    def plan_tour(
        self,
        start_map_id: str,
        waypoints: list[str],
        loop: bool = False,
    ) -> list[WorldRoute] | None:
        """规划多途经点跨图序列；`loop=True` 时追加回到首个途经点形成循环巡回。"""
        clean_wps = [str(w) for w in (waypoints or []) if str(w).strip()]
        if not clean_wps:
            return []

        legs: list[WorldRoute] = []
        cur = str(start_map_id)
        targets = list(clean_wps)
        if loop and len(targets) >= 1 and targets[-1] != targets[0]:
            targets.append(targets[0])

        for wp in targets:
            if wp == cur:
                legs.append(WorldRoute(src_map_id=cur, dst_map_id=wp, edges=[], total_cost=0.0, valid=True, reason="原地途经点"))
                continue
            route = self.shortest_path(cur, wp)
            if not route.valid:
                return None
            legs.append(route)
            cur = wp

        if loop and cur != targets[0]:
            back = self.shortest_path(cur, targets[0])
            if not back.valid:
                return None
            legs.append(back)
        return legs
