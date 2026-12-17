"""跨图非阻塞导航状态机（WorldNavigator）。

职责：
    1. 基于 `WorldGraph` 规划单目的地或循环巡回（`loop=True`）跨图路线；
    2. 在跨图赶路过程中，按配置（`navigation.enable_intra_portals`）启用当前图的图内传送门快捷边；
    3. 复用 `PlatformGraph` + `PlatformNavigator` 走至跨图传送门 `(portal_x, portal_y)`；
    4. 到达传送门时按 `up` 进门，并请求快速 OCR 换图确认（`trigger_fast_ocr=True` + 回调）；
    5. 换图成功时自动重建图内 `PlatformGraph`/`PlatformNavigator` 并推进下一途经点；
    6. 提供 `reset_transient_on_resume(now)` 清理状态锁与重入残留。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

from hid.actions import CharacterActions
from map_data.map_loader import MapData
from map_data.minimap_tracker import LocalizationSnapshot
from navigation.navigator import PlatformNavigator
from navigation.physics import PhysicsModel
from navigation.platform_graph import PlatformGraph
from navigation.platform_locator import LocateResult
from navigation.rope_locator import RopeHit
from navigation.world_graph import WorldEdge, WorldGraph, WorldRoute

WORLD_IDLE = "IDLE"
WORLD_TRANSIT = "TRANSIT"
WORLD_ENTERING_PORTAL = "ENTERING_PORTAL"
WORLD_ARRIVED = "ARRIVED"
WORLD_BLOCKED = "BLOCKED"
WORLD_FAILED = "FAILED"


@dataclass(frozen=True)
class WorldNavStatus:
    """跨图导航单步状态快照。"""

    state: str = WORLD_IDLE
    arrived: bool = False
    current_map_id: str = ""
    target_map_id: str = ""
    current_edge: WorldEdge | None = None
    waypoint_index: int = 0
    total_waypoints: int = 0
    loop: bool = False
    trigger_fast_ocr: bool = False
    intra_portals_enabled: bool = True
    nav_state: str = ""
    reason: str = ""


class WorldNavigator:
    """跨图多途经点与循环巡回非阻塞导航器。"""

    def __init__(
        self,
        world_graph: WorldGraph,
        actions: CharacterActions,
        physics: PhysicsModel | None = None,
        config: dict[str, Any] | None = None,
        enable_intra_portals: bool | None = None,
        portal_tol_x: float = 18.0,
        portal_tol_y: float = 32.0,
        portal_retry_s: float = 0.6,
        on_request_fast_ocr: Callable[[], None] | None = None,
    ) -> None:
        self.world_graph = world_graph
        self.actions = actions
        self.physics = physics or PhysicsModel()
        nav_cfg = dict((config or {}).get("navigation") or {})
        if enable_intra_portals is None:
            self.enable_intra_portals = bool(nav_cfg.get("enable_intra_portals", True))
        else:
            self.enable_intra_portals = bool(enable_intra_portals)
        self.portal_tol_x = float(portal_tol_x)
        self.portal_tol_y = float(portal_tol_y)
        self.portal_retry_s = max(0.15, float(portal_retry_s))
        self.on_request_fast_ocr = on_request_fast_ocr

        self._state: str = WORLD_IDLE
        self._waypoints: list[str] = []
        self._loop: bool = False
        self._routes: list[WorldRoute] = []
        self._wp_idx: int = 0
        self._edge_idx: int = 0
        self._active_map_id: str = ""
        self._plat_graph: PlatformGraph | None = None
        self._plat_nav: PlatformNavigator | None = None
        self._last_portal_tap_t: float = -1.0
        self._reason: str = ""

    @property
    def state(self) -> str:
        return self._state

    @property
    def platform_navigator(self) -> PlatformNavigator | None:
        return self._plat_nav

    def _build_map_nav(self, map_id: str) -> bool:
        md: MapData | None = self.world_graph.maps.get(str(map_id))
        if md is None:
            return False
        pg = PlatformGraph.build(
            md,
            physics=self.physics,
            enable_intra_portals=self.enable_intra_portals,
        )
        self._plat_graph = pg
        if self._plat_nav is None:
            self._plat_nav = PlatformNavigator(
                graph=pg,
                actions=self.actions,
                physics=self.physics,
                allow_portals=self.enable_intra_portals,
            )
        else:
            self._plat_nav.allow_portals = self.enable_intra_portals
            self._plat_nav.set_graph(pg)
        self._active_map_id = str(map_id)
        return True

    def set_destination(
        self,
        start_map_id: str,
        dst_map_id: str,
        now: float | None = None,
    ) -> bool:
        """规划并启动到单目标地图的跨图导航。"""
        return self.set_tour(start_map_id, [dst_map_id], loop=False, now=now)

    def set_tour(
        self,
        start_map_id: str,
        waypoints: list[str],
        loop: bool = False,
        now: float | None = None,
    ) -> bool:
        """规划多途经点或 `loop=True` 循环巡回跨图路线。"""
        self.reset_transient_on_resume(now=now)
        clean_wps = [str(w) for w in (waypoints or []) if str(w).strip()]
        if not clean_wps:
            self._state = WORLD_IDLE
            return False

        routes = self.world_graph.plan_tour(start_map_id, clean_wps, loop=loop)
        if routes is None:
            self._state = WORLD_FAILED
            self._reason = "跨图巡回无连通路径"
            return False

        self._waypoints = clean_wps
        self._loop = bool(loop)
        self._routes = routes
        self._wp_idx = 0
        self._edge_idx = 0
        self._build_map_nav(str(start_map_id))
        self._advance_empty_legs(str(start_map_id))
        return self._state != WORLD_FAILED

    def _current_edge(self) -> WorldEdge | None:
        if 0 <= self._wp_idx < len(self._routes):
            route = self._routes[self._wp_idx]
            if 0 <= self._edge_idx < len(route.edges):
                return route.edges[self._edge_idx]
        return None

    def _advance_empty_legs(self, current_map_id: str) -> None:
        """跳过已抵达的空路径段；若启用 `loop=True` 则循环回起点。"""
        while self._wp_idx < len(self._routes):
            route = self._routes[self._wp_idx]
            if self._edge_idx < len(route.edges):
                self._state = WORLD_TRANSIT
                return
            if current_map_id == route.dst_map_id or not route.edges:
                self._wp_idx += 1
                self._edge_idx = 0
            else:
                break

        if self._loop and self._waypoints:
            # 重新从当前地图规划下一轮循环巡回
            next_routes = self.world_graph.plan_tour(
                current_map_id,
                self._waypoints,
                loop=True,
            )
            if next_routes:
                self._routes = next_routes
                self._wp_idx = 0
                self._edge_idx = 0
                for r in self._routes:
                    if r.edges:
                        self._state = WORLD_TRANSIT
                        return
            self._state = WORLD_ARRIVED
            return

        self._state = WORLD_ARRIVED
        self._reason = "跨图巡回已完成"

    def _goal_for_edge(self, edge: WorldEdge) -> tuple[int, float] | None:
        if self._plat_graph is None:
            return None
        p = self._plat_graph.find_platform(edge.portal_x, edge.portal_y, max_dy=60.0)
        if p is None and self._plat_graph.platforms:
            # 退化选 X 距离最近的平台
            p = min(
                self._plat_graph.platforms,
                key=lambda pl: min(abs(pl.x_min - edge.portal_x), abs(pl.x_max - edge.portal_x)),
            )
        if p is None:
            return None
        return p.id, edge.portal_x

    def reset_transient_on_resume(self, now: float | None = None) -> None:
        """恢复运行时清空图内导航器瞬态与传送门重试时间戳。"""
        self._last_portal_tap_t = -1.0
        self._reason = ""
        if self._plat_nav is not None:
            self._plat_nav.reset_transient_on_resume(now=now)
        else:
            self.actions.release_all(bypass_override=True)
        if self._state == WORLD_ENTERING_PORTAL:
            self._state = WORLD_TRANSIT

    def _status(
        self,
        cur_map: str,
        trigger_fast_ocr: bool = False,
        nav_state: str = "",
        reason: str = "",
    ) -> WorldNavStatus:
        edge = self._current_edge()
        tgt = self._routes[self._wp_idx].dst_map_id if 0 <= self._wp_idx < len(self._routes) else ""
        return WorldNavStatus(
            state=self._state,
            arrived=(self._state == WORLD_ARRIVED),
            current_map_id=cur_map,
            target_map_id=tgt,
            current_edge=edge,
            waypoint_index=self._wp_idx,
            total_waypoints=len(self._routes),
            loop=self._loop,
            trigger_fast_ocr=trigger_fast_ocr,
            intra_portals_enabled=self.enable_intra_portals,
            nav_state=nav_state,
            reason=reason or self._reason,
        )

    def tick(
        self,
        loc: LocalizationSnapshot,
        feet_y: float,
        plat_res: LocateResult | None = None,
        rope_hit: RopeHit | None = None,
        now: float | None = None,
    ) -> WorldNavStatus:
        """执行单步非阻塞跨图导航。"""
        t_now = time.monotonic() if now is None else float(now)
        cur_map = str(loc.map_id or self._active_map_id)

        if self._state in (WORLD_IDLE, WORLD_ARRIVED, WORLD_FAILED):
            return self._status(cur_map)

        if not loc.can_act or loc.frozen_frame:
            self.actions.release_all()
            if self._plat_nav is not None:
                self._plat_nav._release_nav_keys()
            return WorldNavStatus(
                state=WORLD_BLOCKED,
                arrived=False,
                current_map_id=cur_map,
                target_map_id=self._routes[self._wp_idx].dst_map_id if 0 <= self._wp_idx < len(self._routes) else "",
                current_edge=self._current_edge(),
                waypoint_index=self._wp_idx,
                total_waypoints=len(self._routes),
                loop=self._loop,
                trigger_fast_ocr=False,
                intra_portals_enabled=self.enable_intra_portals,
                reason=loc.reason or "定位不可用，暂停跨图导航",
            )

        # 检测是否已完成换图
        edge = self._current_edge()
        if edge is not None and cur_map == edge.dst_map_id:
            self.actions.release_all()
            self._edge_idx += 1
            self._last_portal_tap_t = -1.0
            self._build_map_nav(cur_map)
            self._advance_empty_legs(cur_map)
            return self._status(cur_map, trigger_fast_ocr=False, reason=f"已进入地图 {cur_map}")

        # 若当前地图与本地图导航图不一致，则重规划从当前地图出发
        if cur_map and cur_map != self._active_map_id:
            if not self._build_map_nav(cur_map):
                self._state = WORLD_FAILED
                self._reason = f"未知地图 {cur_map}"
                return self._status(cur_map)
            self.set_tour(cur_map, self._waypoints[self._wp_idx :] or self._waypoints, loop=self._loop, now=t_now)
            edge = self._current_edge()

        if self._state == WORLD_ARRIVED or edge is None:
            return self._status(cur_map)

        if self._plat_nav is None or self._plat_graph is None:
            if not self._build_map_nav(cur_map):
                self._state = WORLD_FAILED
                self._reason = f"缺少地图 {cur_map} 几何数据"
                return self._status(cur_map)

        # 确保 PlatformNavigator 的目标指向当前跨图传送门
        assert self._plat_nav is not None
        assert self._plat_graph is not None
        goal_pair = self._goal_for_edge(edge)
        if goal_pair is None:
            self._state = WORLD_FAILED
            self._reason = f"地图 {cur_map} 传送门 {edge.portal_pn} 下方无有效平台"
            return self._status(cur_map)
        g_plat, g_x = goal_pair

        if self._plat_nav._goal_plat != g_plat or abs(self._plat_nav._goal_x - g_x) > 1.0:
            start_p = self._plat_graph.platform_for_hit(plat_res) or self._plat_graph.find_platform(loc.world_x, feet_y)
            self._plat_nav.set_goal(
                g_plat,
                g_x,
                start_plat=start_p.id if start_p is not None else None,
                start_x=loc.world_x,
                now=t_now,
            )

        nav_st = self._plat_nav.tick(loc, feet_y, plat_res=plat_res, rope_hit=rope_hit, now=t_now)

        # 到达跨图传送门：按 up 进门并触发快速 OCR 换图确认
        near_portal = (
            abs(float(loc.world_x) - edge.portal_x) <= self.portal_tol_x
            and abs(float(feet_y) - edge.portal_y) <= self.portal_tol_y
        )
        if nav_st.arrived or near_portal:
            self._plat_nav._release_nav_keys()
            self._state = WORLD_ENTERING_PORTAL
            fast_ocr = False
            if self._last_portal_tap_t < 0.0 or (t_now - self._last_portal_tap_t) >= self.portal_retry_s:
                self.actions.tap("up", hold_ms=40.0)
                self._last_portal_tap_t = t_now
                fast_ocr = True
                if self.on_request_fast_ocr is not None:
                    self.on_request_fast_ocr()
            return self._status(
                cur_map,
                trigger_fast_ocr=fast_ocr,
                nav_state=nav_st.state,
                reason=f"已到达传送门 {edge.portal_pn}，触发进图与快速OCR",
            )

        self._state = WORLD_TRANSIT
        return self._status(
            cur_map,
            trigger_fast_ocr=False,
            nav_state=nav_st.state,
            reason=nav_st.reason,
        )
