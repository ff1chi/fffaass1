"""位置感知 Dijkstra 路径规划器。

特点：
    - 状态为 `(platform_id)` 但显式计入当前所在 `x` 到下一条边 `takeoff_x` 的行走耗时，
      以及到达终点平台后从 `land_x` 走到 `goal_x` 的耗时；
    - 支持跳过图内传送门、禁用瞬移、排除失败边（卡住重规划）；
    - 完全平台无关，适用于任意 `PlatformGraph`。
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

from navigation.platform_graph import EDGE_PORTAL, NavEdge, PlatformGraph


@dataclass
class PlannedPath:
    """规划出的图内路径。"""

    valid: bool = False
    edges: list[NavEdge] = field(default_factory=list)
    total_cost: float = float("inf")
    start_plat: int = -1
    goal_plat: int = -1
    goal_x: float = 0.0
    reason: str = ""


class PathPlanner:
    """位置感知平台图最短路规划器。"""

    def __init__(self, graph: PlatformGraph) -> None:
        self.graph = graph

    def plan(
        self,
        start_plat: int,
        start_x: float,
        goal_plat: int,
        goal_x: float,
        allow_portals: bool = True,
        allow_teleport: bool = True,
        avoid_edge_ids: set[int] | None = None,
    ) -> PlannedPath:
        """规划从 `(start_plat, start_x)` 到 `(goal_plat, goal_x)` 的最小总耗时路径。"""
        p_start = self.graph.get_platform(start_plat)
        p_goal = self.graph.get_platform(goal_plat)
        if p_start is None or p_goal is None:
            return PlannedPath(
                valid=False,
                start_plat=start_plat,
                goal_plat=goal_plat,
                goal_x=float(goal_x),
                reason="起点或终点平台不存在",
            )

        walk_speed = max(1.0, self.graph.physics.walk_speed)
        gx = p_goal.clamp_x(goal_x)
        sx = p_start.clamp_x(start_x)

        if start_plat == goal_plat:
            return PlannedPath(
                valid=True,
                edges=[],
                total_cost=abs(gx - sx) / walk_speed,
                start_plat=start_plat,
                goal_plat=goal_plat,
                goal_x=gx,
                reason="同平台直走",
            )

        avoid = avoid_edge_ids or set()
        # dist[plat_id] = best_cost, prev_map[plat_id] = (prev_plat, edge)
        dist: dict[int, float] = {start_plat: 0.0}
        prev_map: dict[int, tuple[int, NavEdge]] = {}
        pq: list[tuple[float, int, float]] = [(0.0, start_plat, sx)]

        # 允许最终通过从起点走到目标的附加边评估终点代价
        best_goal_cost = float("inf")
        best_goal_prev: tuple[int, NavEdge] | None = None

        while pq:
            cur_cost, u, cur_x = heapq.heappop(pq)
            if cur_cost > dist.get(u, float("inf")) + 1e-9:
                continue
            if cur_cost >= best_goal_cost:
                break

            for edge in self.graph.outgoing(u):
                if edge.edge_id in avoid:
                    continue
                if not allow_portals and edge.kind == EDGE_PORTAL:
                    continue
                if not allow_teleport and edge.kind.startswith("TELEPORT_"):
                    continue

                walk_to_takeoff = abs(edge.takeoff_x - cur_x) / walk_speed
                new_cost = cur_cost + walk_to_takeoff + edge.cost
                v = edge.dst_plat

                if v == goal_plat:
                    total_to_goal = new_cost + abs(gx - edge.land_x) / walk_speed
                    if total_to_goal < best_goal_cost:
                        best_goal_cost = total_to_goal
                        best_goal_prev = (u, edge)
                    continue

                if new_cost < dist.get(v, float("inf")) - 1e-9:
                    dist[v] = new_cost
                    prev_map[v] = (u, edge)
                    heapq.heappush(pq, (new_cost, v, edge.land_x))

        if best_goal_prev is None:
            return PlannedPath(
                valid=False,
                start_plat=start_plat,
                goal_plat=goal_plat,
                goal_x=gx,
                reason="平台间无可达路径",
            )

        # 回溯边序列
        rev_edges: list[NavEdge] = []
        u_prev, last_edge = best_goal_prev
        rev_edges.append(last_edge)
        cur = u_prev
        while cur != start_plat:
            p_u, e = prev_map[cur]
            rev_edges.append(e)
            cur = p_u
        rev_edges.reverse()

        return PlannedPath(
            valid=True,
            edges=rev_edges,
            total_cost=best_goal_cost,
            start_plat=start_plat,
            goal_plat=goal_plat,
            goal_x=gx,
            reason="OK",
        )
