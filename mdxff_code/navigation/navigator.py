"""非阻塞平台导航状态机（PlatformNavigator）。

核心约束（严格对齐 SPEC §4.2.4 与 SKILL Phase 3）：
    1. 非阻塞单 tick 接口：`tick(loc, feet_y, plat_res, rope_hit, now) -> NavStatus`；
    2. 所有按键动作统一通过 `CharacterActions` 下发；
    3. 窄沿微 `tap` 仅用于 **窄到窄（narrow-to-narrow）** 转换（`tap` + ~80ms 沉降），
       **窄到宽（narrow-to-wide）** 或宽平台直接起跳，跳过微调；
    4. 悬崖安全边距（默认 `10.0 px`）防止走过头坠落；
    5. `obs_lag_sec` 前瞻位置：`_eff_wx = loc.world_x + loc.vx * obs_lag_sec`；
    6. **150ms 起跳后抓绳锁定保护**：起跳后 150ms 内禁止过早触发低绳抓绳；
    7. 卡住超时自动排除问题边并重规划；
    8. `reset_transient_on_resume(now)` 清空路径、状态锁、沉降与起跳时间戳。
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from hid.actions import CharacterActions
from map_data.minimap_tracker import LocalizationSnapshot
from navigation.path_planner import PathPlanner, PlannedPath
from navigation.physics import PhysicsModel
from navigation.platform_graph import (
    EDGE_CLIMB,
    EDGE_JUMP_DROP,
    EDGE_JUMP_SIDE,
    EDGE_JUMP_UP,
    EDGE_PORTAL,
    EDGE_ROPE_TRANSFER,
    EDGE_WALK,
    EDGE_WALK_DROP,
    NavEdge,
    Platform,
    PlatformGraph,
)
from navigation.platform_locator import LocateResult
from navigation.rope_locator import RopeHit

STATE_IDLE = "IDLE"
STATE_APPROACH = "APPROACH"
STATE_SETTLE = "SETTLE"
STATE_EXEC_JUMP = "EXEC_JUMP"
STATE_EXEC_CLIMB = "EXEC_CLIMB"
STATE_EXEC_TELEPORT = "EXEC_TELEPORT"
STATE_EXEC_PORTAL = "EXEC_PORTAL"
STATE_ARRIVED = "ARRIVED"
STATE_BLOCKED = "BLOCKED"
STATE_FAILED = "FAILED"

CLIMB_TOP_DWELL_S = 0.20
CLIMB_JUMP_OFF_DELAY_S = 0.10
INPLACE_JUMP_SETTLE_S = 0.10
YOLO_ROPE_EXTRA_CAP_S = 0.35


@dataclass(frozen=True)
class NavStatus:
    """导航单步状态快照。"""

    state: str = STATE_IDLE
    arrived: bool = False
    current_edge: NavEdge | None = None
    step_index: int = 0
    total_steps: int = 0
    eff_wx: float = 0.0
    rope_lockout_active: bool = False
    exec_climb: bool = False
    micro_taps: int = 0
    replans: int = 0
    reason: str = ""


class PlatformNavigator:
    """非阻塞单步平台导航 FSM。"""

    ROPE_LOCKOUT_S = 0.150
    SETTLE_AFTER_TAP_S = 0.080
    SETTLE_AFTER_TP_S = 0.160
    CLIMB_TOP_DWELL_S = CLIMB_TOP_DWELL_S
    CLIMB_JUMP_OFF_DELAY_S = CLIMB_JUMP_OFF_DELAY_S
    INPLACE_JUMP_SETTLE_S = INPLACE_JUMP_SETTLE_S
    YOLO_ROPE_EXTRA_CAP_S = YOLO_ROPE_EXTRA_CAP_S

    def __init__(
        self,
        graph: PlatformGraph,
        actions: CharacterActions,
        physics: PhysicsModel | None = None,
        cliff_margin_px: float = 10.0,
        narrow_tap_zone_px: float = 18.0,
        narrow_align_tol_px: float = 3.0,
        narrow_tap_ms: float = 28.0,
        wide_takeoff_tol_px: float = 12.0,
        arrival_tol_px: float = 8.0,
        stuck_timeout_s: float = 2.5,
        max_replans: int = 4,
        allow_portals: bool = True,
        allow_teleport: bool = True,
        climb_top_dwell_s: float = CLIMB_TOP_DWELL_S,
        always_jump_grab: bool = True,
        rope_run_jump_x: float = 24.0,
        climb_jump_off_delay_s: float = CLIMB_JUMP_OFF_DELAY_S,
        inplace_jump_settle_s: float = INPLACE_JUMP_SETTLE_S,
    ) -> None:
        self.graph = graph
        self.planner = PathPlanner(graph)
        self.actions = actions
        self.physics = physics or graph.physics
        self.cliff_margin_px = float(cliff_margin_px)
        self.narrow_tap_zone_px = float(narrow_tap_zone_px)
        self.narrow_align_tol_px = float(narrow_align_tol_px)
        self.narrow_tap_ms = float(narrow_tap_ms)
        self.wide_takeoff_tol_px = float(wide_takeoff_tol_px)
        self.arrival_tol_px = float(arrival_tol_px)
        self.stuck_timeout_s = max(0.3, float(stuck_timeout_s))
        self.max_replans = max(0, int(max_replans))
        self.allow_portals = bool(allow_portals)
        self.allow_teleport = bool(allow_teleport)
        self.climb_top_dwell_s = max(0.0, float(climb_top_dwell_s))
        self.climb_jump_off_delay_s = max(0.0, float(climb_jump_off_delay_s))
        self.inplace_jump_settle_s = max(0.0, float(inplace_jump_settle_s))
        self.always_jump_grab = bool(always_jump_grab)
        self.rope_run_jump_x = max(0.0, float(rope_run_jump_x))

        self._state: str = STATE_IDLE
        self._goal_plat: int | None = None
        self._goal_x: float = 0.0
        self._plan: PlannedPath | None = None
        self._step_idx: int = 0
        self._avoid_edges: set[int] = set()

        self._jump_started_at: float = -1.0
        self._jump_start_feet_y: float | None = None
        self._settle_until: float = 0.0
        self._after_settle_state: str = STATE_APPROACH
        self._last_progress_t: float = 0.0
        self._last_progress_x: float = 0.0
        self._last_progress_y: float = 0.0
        self._last_rope_dismount_t: float = 0.0
        self._climb_top_ready_since: float | None = None
        self._climb_jump_ready_since: float | None = None
        self._climb_jumped_off: bool = False
        self._climb_approach_mode: str = ""
        self._climb_jump_grabbing: bool = False
        self._inplace_settle_since: float | None = None
        self._inplace_nudge_until: float = 0.0
        self._last_plat_id: int | None = None
        self._held_move_dir: int = 0
        self._held_climb_key: str = ""
        self._micro_taps: int = 0
        self._replans: int = 0
        self._reason: str = ""

    @property
    def state(self) -> str:
        return self._state

    @property
    def micro_taps(self) -> int:
        return self._micro_taps

    @property
    def replans(self) -> int:
        return self._replans

    def set_graph(self, graph: PlatformGraph) -> None:
        """切换地图平台图并重置瞬态路径状态。"""
        self.graph = graph
        self.planner = PathPlanner(graph)
        self.reset_transient_on_resume()

    def set_goal(
        self,
        goal_plat: int,
        goal_x: float,
        start_plat: int | None = None,
        start_x: float | None = None,
        now: float | None = None,
    ) -> bool:
        """设定目标平台与世界 X；若提供当前起点则立刻规划。"""
        t_now = time.monotonic() if now is None else float(now)
        self._release_nav_keys()
        self._goal_plat = int(goal_plat)
        self._goal_x = float(goal_x)
        self._avoid_edges.clear()
        self._replans = 0
        self._plan = None
        self._step_idx = 0
        self._jump_started_at = -1.0
        self._jump_start_feet_y = None
        self._settle_until = 0.0
        self._last_progress_t = t_now
        self._last_progress_y = 0.0
        self._last_rope_dismount_t = 0.0
        self._climb_top_ready_since = None
        self._climb_jump_ready_since = None
        self._climb_jumped_off = False
        self._climb_approach_mode = ""
        self._climb_jump_grabbing = False
        self._inplace_settle_since = None
        self._inplace_nudge_until = 0.0
        self._reason = ""

        if start_plat is not None and start_x is not None:
            self._plan = self.planner.plan(
                start_plat=int(start_plat),
                start_x=float(start_x),
                goal_plat=self._goal_plat,
                goal_x=self._goal_x,
                allow_portals=self.allow_portals,
                allow_teleport=self.allow_teleport,
            )
            if not self._plan.valid:
                self._state = STATE_FAILED
                self._reason = self._plan.reason
                return False
            self._state = STATE_APPROACH
            self._last_plat_id = int(start_plat)
            self._last_progress_x = float(start_x)
            return True

        self._state = STATE_APPROACH
        return True

    def reset_transient_on_resume(self, now: float | None = None) -> None:
        """从人工暂停或高优接管恢复时清空路径、状态锁、起跳时间戳与残留按键。"""
        self._release_nav_keys()
        self.actions.release_all(bypass_override=True)
        self._state = STATE_IDLE
        self._goal_plat = None
        self._plan = None
        self._step_idx = 0
        self._avoid_edges.clear()
        self._replans = 0
        self._jump_started_at = -1.0
        self._jump_start_feet_y = None
        self._settle_until = 0.0
        self._after_settle_state = STATE_APPROACH
        self._last_progress_t = time.monotonic() if now is None else float(now)
        self._last_progress_y = 0.0
        self._last_rope_dismount_t = 0.0
        self._climb_top_ready_since = None
        self._climb_jump_ready_since = None
        self._climb_jumped_off = False
        self._climb_approach_mode = ""
        self._climb_jump_grabbing = False
        self._inplace_settle_since = None
        self._inplace_nudge_until = 0.0
        self._last_plat_id = None
        self._reason = "resume_reset"

    def _release_nav_keys(self) -> None:
        to_release: list[str] = []
        if self._held_move_dir < 0:
            to_release.append("left")
        elif self._held_move_dir > 0:
            to_release.append("right")
        if self._held_climb_key:
            to_release.append(self._held_climb_key)
        if to_release:
            self.actions.release(*to_release)
        self._held_move_dir = 0
        self._held_climb_key = ""

    def _hold_dir(self, d: int) -> None:
        d = 1 if d > 0 else (-1 if d < 0 else 0)
        if d == self._held_move_dir:
            if d == 0:
                return
            key = "right" if d > 0 else "left"
            held_keys = getattr(self.actions, "held_keys", None)
            keymap = getattr(self.actions, "keymap", None)
            mapped = keymap.get(key, key) if isinstance(keymap, dict) else key
            phys_held = (
                getattr(self.actions, "dir_held", d) == d
                and (held_keys is None or mapped in held_keys or key in held_keys)
            )
            if phys_held:
                return
            self._held_move_dir = 0
        if self._held_move_dir < 0:
            self.actions.release("left")
        elif self._held_move_dir > 0:
            self.actions.release("right")
        self._held_move_dir = 0
        if d < 0:
            if self.actions.hold("left"):
                self._held_move_dir = -1
        elif d > 0:
            if self.actions.hold("right"):
                self._held_move_dir = 1

    def _hold_climb(self, key: str | None) -> None:
        key = key or ""
        if key == self._held_climb_key:
            if not key:
                return
            held_keys = getattr(self.actions, "held_keys", None)
            keymap = getattr(self.actions, "keymap", None)
            mapped = keymap.get(key, key) if isinstance(keymap, dict) else key
            if held_keys is None or mapped in held_keys or key in held_keys:
                return
            self._held_climb_key = ""
        if self._held_climb_key:
            self.actions.release(self._held_climb_key)
        self._held_climb_key = ""
        if key and self.actions.hold(key):
            self._held_climb_key = key

    def _current_edge(self) -> NavEdge | None:
        if self._plan is None or not self._plan.valid:
            return None
        if 0 <= self._step_idx < len(self._plan.edges):
            return self._plan.edges[self._step_idx]
        return None

    def _next_target_x_on_dst(self, edge: NavEdge, dst_p: Platform | None) -> float | None:
        if (
            self._plan is not None
            and self._plan.valid
            and 0 <= self._step_idx + 1 < len(self._plan.edges)
        ):
            next_edge = self._plan.edges[self._step_idx + 1]
            return float(next_edge.takeoff_x)
        if self._goal_plat == edge.dst_plat and dst_p is not None:
            return float(dst_p.clamp_x(self._goal_x))
        return None

    def _rope_lockout_active(self, now: float) -> bool:
        return self._jump_started_at >= 0.0 and (now - self._jump_started_at) < self.ROPE_LOCKOUT_S

    def _make_status(
        self,
        eff_wx: float,
        now: float,
        reason: str = "",
    ) -> NavStatus:
        edges = self._plan.edges if self._plan is not None else []
        return NavStatus(
            state=self._state,
            arrived=(self._state == STATE_ARRIVED),
            current_edge=self._current_edge(),
            step_index=self._step_idx,
            total_steps=len(edges),
            eff_wx=eff_wx,
            rope_lockout_active=self._rope_lockout_active(now),
            exec_climb=(self._state == STATE_EXEC_CLIMB),
            micro_taps=self._micro_taps,
            replans=self._replans,
            reason=reason or self._reason,
        )

    def _resolve_cur_plat_id(
        self,
        loc: LocalizationSnapshot,
        feet_y: float,
        plat_res: LocateResult | None,
    ) -> int | None:
        p = self.graph.platform_for_hit(plat_res)
        if p is not None:
            return p.id
        p2 = self.graph.find_platform(loc.world_x, feet_y)
        return p2.id if p2 is not None else None

    def _ensure_plan(self, cur_plat_id: int | None, cur_x: float) -> bool:
        if self._goal_plat is None:
            return False
        if self._plan is not None and self._plan.valid:
            return True
        if cur_plat_id is None:
            return False
        self._plan = self.planner.plan(
            start_plat=cur_plat_id,
            start_x=cur_x,
            goal_plat=self._goal_plat,
            goal_x=self._goal_x,
            allow_portals=self.allow_portals,
            allow_teleport=self.allow_teleport,
            avoid_edge_ids=self._avoid_edges,
        )
        self._step_idx = 0
        if not self._plan.valid:
            self._state = STATE_FAILED
            self._reason = self._plan.reason
            return False
        return True

    def _replan(self, cur_plat_id: int | None, cur_x: float, now: float, bad_edge: NavEdge | None) -> bool:
        self._release_nav_keys()
        if self._replans >= self.max_replans or cur_plat_id is None or self._goal_plat is None:
            self._state = STATE_FAILED
            self._reason = "重规划次数耗尽或当前平台未知"
            return False
        if bad_edge is not None:
            self._avoid_edges.add(bad_edge.edge_id)
        self._replans += 1
        self._plan = self.planner.plan(
            start_plat=cur_plat_id,
            start_x=cur_x,
            goal_plat=self._goal_plat,
            goal_x=self._goal_x,
            allow_portals=self.allow_portals,
            allow_teleport=self.allow_teleport,
            avoid_edge_ids=self._avoid_edges,
        )
        self._step_idx = 0
        self._last_progress_t = now
        self._last_progress_x = cur_x
        self._climb_top_ready_since = None
        self._climb_jump_ready_since = None
        self._climb_jumped_off = False
        self._climb_approach_mode = ""
        self._climb_jump_grabbing = False
        self._inplace_settle_since = None
        self._inplace_nudge_until = 0.0
        self._jump_start_feet_y = None
        if not self._plan.valid:
            self._state = STATE_FAILED
            self._reason = f"重规划失败: {self._plan.reason}"
            return False
        self._state = STATE_APPROACH
        self._reason = f"重规划 #{self._replans}"
        return True

    def _commit_edge(self, edge: NavEdge, eff_wx: float, now: float) -> None:
        """进入当前边执行阶段。"""
        self._last_progress_t = now
        self._last_progress_x = eff_wx
        self._last_progress_y = 0.0
        self._last_rope_dismount_t = 0.0
        self._climb_top_ready_since = None
        self._climb_jump_ready_since = None
        self._climb_jumped_off = False
        self._climb_approach_mode = ""
        self._climb_jump_grabbing = False
        self._inplace_settle_since = None
        self._inplace_nudge_until = 0.0
        self._jump_start_feet_y = None

        if edge.kind in (EDGE_JUMP_UP, EDGE_JUMP_SIDE, EDGE_ROPE_TRANSFER):
            self._hold_dir(edge.direction)
            self._jump_started_at = now
            self.actions.tap("jump", hold_ms=32.0)
            self._state = STATE_EXEC_JUMP
            return

        if edge.kind == EDGE_JUMP_DROP:
            self._hold_dir(0)
            self._jump_started_at = now
            dj_hold_ms = float(self.physics.down_jump_hold_ms or 45.0)
            if hasattr(self.actions, "down_jump"):
                dj_lead_ms = (
                    float(self.physics.profile.down_jump_press_ms or 90.0)
                    if self.physics.profile
                    else 90.0
                )
                self.actions.down_jump(lead_ms=dj_lead_ms, hold_ms=dj_hold_ms)
            else:
                self.actions.combo("down", "jump", hold_ms=dj_hold_ms)
            self._state = STATE_EXEC_JUMP
            return

        if edge.kind == EDGE_WALK_DROP:
            self._jump_started_at = now
            self._hold_dir(edge.direction)
            self._state = STATE_EXEC_JUMP
            return

        if edge.kind == EDGE_WALK:
            self._hold_dir(edge.direction)
            self._state = STATE_EXEC_JUMP
            return

        if edge.kind == EDGE_CLIMB:
            if edge.jump_grab:
                d_to_rope = 0
                if edge.rope_x is not None and abs(edge.rope_x - eff_wx) > 4.0:
                    d_to_rope = 1 if edge.rope_x > eff_wx else -1
                self._hold_dir(d_to_rope)
                self._jump_started_at = now
                self.actions.tap("jump", hold_ms=32.0)
                self._hold_climb("up")
                self._state = STATE_EXEC_JUMP
            else:
                self._hold_dir(0)
                climb_key = "up" if edge.land_y <= (edge.rope_y2 or edge.land_y) else "down"
                self._hold_climb(climb_key)
                self._state = STATE_EXEC_CLIMB
            return

        if edge.kind.startswith("TELEPORT_"):
            self._hold_dir(0)
            if edge.kind == "TELEPORT_UP":
                dir_key = "up"
            elif edge.kind == "TELEPORT_DOWN":
                dir_key = "down"
            else:
                dir_key = "right" if edge.direction >= 0 else "left"
            self.actions.combo(dir_key, "teleport", hold_ms=40.0)
            self._settle_until = now + self.SETTLE_AFTER_TP_S
            self._after_settle_state = STATE_APPROACH
            self._state = STATE_EXEC_TELEPORT
            return

        if edge.kind == EDGE_PORTAL:
            self._hold_dir(0)
            self.actions.tap("up", hold_ms=40.0)
            self._settle_until = now + self.SETTLE_AFTER_TP_S
            self._state = STATE_EXEC_PORTAL
            return

    def _dismount_rope(
        self,
        rope_hit: RopeHit,
        feet_y: float,
        ref_y: float,
        target_x: float,
        eff_wx: float,
        now: float,
    ) -> NavStatus:
        """水平移动前先处理挂绳恢复：顶端上爬、底端下爬、否则朝目标跳离绳索。"""
        fy = float(feet_y)
        ry = float(ref_y)
        if fy > ry + 6.0 and rope_hit.pos == "顶端":
            self._hold_dir(0)
            self._hold_climb("up")
            return self._make_status(eff_wx, now, "挂绳顶端，向上爬离绳索")
        if fy < ry - 6.0 and rope_hit.pos == "底端":
            self._hold_dir(0)
            self._hold_climb("down")
            return self._make_status(eff_wx, now, "挂绳底端，向下爬离绳索")
        self._hold_climb("")
        self._hold_dir(1 if target_x >= eff_wx else -1)
        if self._last_rope_dismount_t <= 0.0 or (now - self._last_rope_dismount_t) >= 0.35:
            self._last_rope_dismount_t = now
            self.actions.tap("jump", hold_ms=32.0)
        return self._make_status(eff_wx, now, "挂绳恢复，跳离绳索")

    def tick(
        self,
        loc: LocalizationSnapshot,
        feet_y: float,
        plat_res: LocateResult | None = None,
        rope_hit: RopeHit | None = None,
        now: float | None = None,
        player_pose: str | None = None,
    ) -> NavStatus:
        """执行单步非阻塞导航控制并返回 `NavStatus`。"""
        t_now = time.monotonic() if now is None else float(now)
        lag_s = self.physics.lag_sec
        _eff_wx = float(loc.world_x) + float(loc.vx) * lag_s

        if self._state == STATE_IDLE or self._goal_plat is None:
            return self._make_status(_eff_wx, t_now, "空闲")

        if self._state == STATE_ARRIVED:
            return self._make_status(_eff_wx, t_now, "已到达目标")

        if self._state == STATE_FAILED:
            return self._make_status(_eff_wx, t_now, self._reason or "导航失败")

        # 门控保护：定位不可信、冻帧或人工/接管暂停时不发动作并松键
        if not loc.can_act or loc.frozen_frame:
            self._release_nav_keys()
            return NavStatus(
                state=STATE_BLOCKED,
                arrived=False,
                current_edge=self._current_edge(),
                step_index=self._step_idx,
                total_steps=len(self._plan.edges) if self._plan else 0,
                eff_wx=_eff_wx,
                rope_lockout_active=self._rope_lockout_active(t_now),
                exec_climb=False,
                micro_taps=self._micro_taps,
                replans=self._replans,
                reason=loc.reason or "定位不可用，暂停导航输出",
            )

        cur_plat_id = self._resolve_cur_plat_id(loc, feet_y, plat_res)
        if not self._ensure_plan(cur_plat_id, loc.world_x):
            if self._state == STATE_FAILED:
                return self._make_status(_eff_wx, t_now)
            return self._make_status(_eff_wx, t_now, "等待初始平台定位")

        # 进度监控与卡住重规划
        if (
            abs(loc.world_x - self._last_progress_x) >= 6.0
            or abs(float(feet_y) - self._last_progress_y) >= 6.0
            or cur_plat_id != self._last_plat_id
        ):
            self._last_progress_t = t_now
            self._last_progress_x = float(loc.world_x)
            self._last_progress_y = float(feet_y)
            self._last_plat_id = cur_plat_id
        elif (t_now - self._last_progress_t) >= self.stuck_timeout_s:
            bad = self._current_edge()
            if not self._replan(cur_plat_id, loc.world_x, t_now, bad):
                return self._make_status(_eff_wx, t_now)

        # 沉降等待期（如窄沿微 tap 后 80ms 沉降）
        if self._state == STATE_SETTLE:
            self._hold_dir(0)
            if t_now < self._settle_until:
                return self._make_status(_eff_wx, t_now, "窄沿微调沉降中")
            self._state = self._after_settle_state

        edge = self._current_edge()

        # 情况 A：当前边已走完 -> 在终点平台走到 goal_x
        if edge is None:
            p_goal = self.graph.get_platform(self._goal_plat)
            if p_goal is not None and cur_plat_id == self._goal_plat:
                target_x = p_goal.clamp_x(self._goal_x)
                if rope_hit is not None:
                    ref_y = p_goal.y_near(loc.world_x)
                    return self._dismount_rope(rope_hit, feet_y, ref_y, target_x, _eff_wx, t_now)
                err = target_x - _eff_wx
                if abs(err) <= self.arrival_tol_px:
                    self._release_nav_keys()
                    self._state = STATE_ARRIVED
                    return self._make_status(_eff_wx, t_now, "已到达目标")
                self._hold_climb("")
                self._hold_dir(1 if err > 0 else -1)
                return self._make_status(_eff_wx, t_now, "接近目标点")
            if rope_hit is not None:
                ref_y = p_goal.y_near(loc.world_x) if p_goal is not None else float(rope_hit.y1)
                target_x = p_goal.clamp_x(self._goal_x) if p_goal is not None else self._goal_x
                return self._dismount_rope(rope_hit, feet_y, ref_y, target_x, _eff_wx, t_now)
            # 意外不在目标平台上 -> 重规划
            if cur_plat_id is not None:
                self._replan(cur_plat_id, loc.world_x, t_now, None)
            return self._make_status(_eff_wx, t_now)

        # 情况 B：正在执行瞬移 / 图内传送门
        if self._state in (STATE_EXEC_TELEPORT, STATE_EXEC_PORTAL):
            if cur_plat_id == edge.dst_plat:
                self._release_nav_keys()
                self._step_idx += 1
                self._climb_jump_ready_since = None
                self._climb_approach_mode = ""
                self._climb_jump_grabbing = False
                self._inplace_settle_since = None
                self._state = STATE_APPROACH
                self._last_progress_t = t_now
                return self._make_status(_eff_wx, t_now, "跨层完成")
            if t_now >= self._settle_until:
                self._replan(cur_plat_id, loc.world_x, t_now, edge)
            return self._make_status(_eff_wx, t_now, "瞬移/传送门切换中")

        # 情况 C：正在爬绳
        if self._state == STATE_EXEC_CLIMB:
            dst_p = self.graph.get_platform(edge.dst_plat)
            target_y = dst_p.y_near(edge.land_x) if dst_p is not None else edge.land_y
            climbing_up = edge.rope_y2 is None or float(target_y) < float(edge.rope_y2)

            # 策略 a：宽平台且目标方向安全跑道足够且无竖墙阻挡 -> 到平台后多爬 0.10s 蓄高再 up + dir + jump 抛物线跳离
            next_tx = self._next_target_x_on_dst(edge, dst_p)
            actual_rx = float(rope_hit.x) if rope_hit is not None else float(loc.world_x)
            dx_next = (next_tx - actual_rx) if next_tx is not None else 0.0
            next_dir = (1 if dx_next > 0 else -1) if abs(dx_next) > 12.0 else 0
            if dst_p is not None and next_dir > 0:
                runway = dst_p.x_max - actual_rx
            elif dst_p is not None and next_dir < 0:
                runway = actual_rx - dst_p.x_min
            else:
                runway = 0.0
            min_runway = max(95.0, self.physics.walk_speed * 0.75)
            blocked_by_wall = bool(
                next_dir != 0
                and self.graph.has_blocking_wall(
                    actual_rx,
                    actual_rx + next_dir * min_runway,
                    float(target_y) - self.physics.jump_height(),
                    float(target_y) + 12.0,
                )
            )
            can_jump_off = bool(
                climbing_up
                and dst_p is not None
                and not dst_p.is_narrow
                and next_dir != 0
                and runway >= min_runway
                and not blocked_by_wall
                and not self._climb_jumped_off
            )
            jump_clear_band = min(42.0, self.physics.jump_height() * 0.55)
            if (
                can_jump_off
                and 0.0 < (float(feet_y) - float(target_y)) <= jump_clear_band
                and cur_plat_id == edge.dst_plat
            ):
                if self._climb_jump_ready_since is None:
                    self._climb_jump_ready_since = t_now
                self._hold_climb("up")
                if (t_now - self._climb_jump_ready_since) < self.climb_jump_off_delay_s:
                    self._hold_dir(0)
                    return self._make_status(_eff_wx, t_now, "爬绳顶蓄高(0.1s)中")
                self._hold_dir(next_dir)
                self.actions.tap("jump", hold_ms=35.0)
                self._hold_climb("")
                self._climb_jumped_off = True
                self._climb_jump_ready_since = None
                self._climb_top_ready_since = None
                self._jump_started_at = t_now
                self._state = STATE_EXEC_JUMP
                return self._make_status(_eff_wx, t_now, "爬绳顶跳离上台")
            self._climb_jump_ready_since = None

            # 策略 b：窄平台 / 边缘跑道不足 / 竖墙阻挡 / 无水平方向 / 向下爬 -> 顶层稳定脱绳 dwell（融合 YOLO player_C）
            at_top = (
                cur_plat_id == edge.dst_plat
                and (plat_res is None or not plat_res.frozen)
                and rope_hit is None
                and abs(float(feet_y) - float(target_y)) <= 12.0
            )
            if at_top:
                if self._climb_top_ready_since is None:
                    self._climb_top_ready_since = t_now
                dwell_elapsed = t_now - self._climb_top_ready_since
                yolo_still_climbing = (
                    player_pose == "C"
                    and dwell_elapsed < (self.climb_top_dwell_s + self.YOLO_ROPE_EXTRA_CAP_S)
                )
                if dwell_elapsed >= self.climb_top_dwell_s and not yolo_still_climbing:
                    self._release_nav_keys()
                    self._step_idx += 1
                    self._climb_jump_ready_since = None
                    self._climb_approach_mode = ""
                    self._climb_jump_grabbing = False
                    self._inplace_settle_since = None
                    self._state = STATE_APPROACH
                    self._last_progress_t = t_now
                    self._last_progress_y = float(feet_y)
                    self._climb_top_ready_since = None
                    return self._make_status(_eff_wx, t_now, "爬绳到达目标层")
                self._hold_climb("up" if climbing_up else "down")
                return self._make_status(_eff_wx, t_now, "爬绳顶稳定脱绳中")

            self._climb_top_ready_since = None

            # 保持水平向绳轴对齐并按目标高度上下爬（未抓到绳时边按爬绳边向绳轴微调，防止滑行错过）
            if rope_hit is not None or player_pose == "C":
                self._hold_dir(0)
            elif edge.rope_x is not None:
                dx_rope = float(edge.rope_x) - float(loc.world_x)
                if abs(dx_rope) > 8.0:
                    self._hold_dir(1 if dx_rope > 0 else -1)
                else:
                    self._hold_dir(0)
            climb_key = "up" if float(feet_y) > target_y else "down"
            self._hold_climb(climb_key)
            return self._make_status(_eff_wx, t_now, f"爬绳({climb_key})")

        # 情况 D：正在跳跃 / 下落 / 跳起抓绳
        if self._state == STATE_EXEC_JUMP:
            is_air = bool(plat_res.frozen) if plat_res is not None else False
            # 跳起抓绳：起跳后立即持续按住 up，确保滞空任意高度碰到绳索/梯子都能立即吸附
            if edge.kind == EDGE_CLIMB and self._climb_jump_grabbing and not self._climb_jumped_off:
                self._hold_climb("up")
                rx = float(edge.rope_x if edge.rope_x is not None else edge.takeoff_x)
                if edge.rope_x is not None and abs(rx - _eff_wx) <= 8.0:
                    self._hold_dir(0)
                feet_lifted = (
                    self._jump_start_feet_y is not None
                    and (self._jump_start_feet_y - float(feet_y)) > 10.0
                )
                yolo_grabbed = player_pose == "C" and (
                    abs(rx - float(loc.world_x)) <= 22.0 or feet_lifted
                )
                if not self._rope_lockout_active(t_now):
                    if rope_hit is not None or yolo_grabbed:
                        self._hold_dir(0)
                        self._climb_jump_grabbing = False
                        self._state = STATE_EXEC_CLIMB
                        return self._make_status(
                            _eff_wx,
                            t_now,
                            "滞空抓绳成功(YOLO C)" if (rope_hit is None and yolo_grabbed) else "滞空抓绳成功",
                        )
                if (
                    (t_now - self._jump_started_at) >= 0.55
                    and rope_hit is None
                    and not yolo_grabbed
                    and not is_air
                ):
                    self._release_nav_keys()
                    self._climb_jump_grabbing = False
                    self._climb_approach_mode = "inplace_jump"
                    self._inplace_settle_since = None
                    self._inplace_nudge_until = 0.0
                    self._state = STATE_APPROACH
                    return self._make_status(_eff_wx, t_now, "跳抓未命中，退回原地对齐重跳")
            elif edge.kind == EDGE_CLIMB and edge.jump_grab and not self._climb_jumped_off:
                self._hold_climb("up")
                if not self._rope_lockout_active(t_now):
                    # 前瞻 X 到达绳索附近且几何命中绳索 -> 转入 EXEC_CLIMB
                    near_rope_x = (
                        edge.rope_x is not None and abs(edge.rope_x - _eff_wx) <= 10.0
                    )
                    if rope_hit is not None or near_rope_x:
                        self._hold_dir(0)
                        self._hold_climb("up")
                        self._state = STATE_EXEC_CLIMB
                        return self._make_status(_eff_wx, t_now, "滞空抓绳成功")

            # 落地检查（仅当非跳起初始瞬态且已落到目标平台）
            if edge.kind == EDGE_CLIMB and self._climb_jumped_off:
                dst_p = self.graph.get_platform(edge.dst_plat)
                target_y = dst_p.y_near(edge.land_x) if dst_p is not None else edge.land_y
                if dst_p is not None and self._held_move_dir != 0:
                    next_tx = self._next_target_x_on_dst(edge, dst_p)
                    if self._held_move_dir > 0:
                        near_edge = (dst_p.x_max - _eff_wx) <= 35.0
                        past_tx = next_tx is not None and _eff_wx >= next_tx
                    else:
                        near_edge = (_eff_wx - dst_p.x_min) <= 35.0
                        past_tx = next_tx is not None and _eff_wx <= next_tx
                    if near_edge or past_tx:
                        self._hold_dir(0)
                if (
                    not is_air
                    and cur_plat_id == edge.dst_plat
                    and rope_hit is None
                    and abs(float(feet_y) - float(target_y)) <= 12.0
                    and (t_now - self._jump_started_at) >= 0.15
                ):
                    self._release_nav_keys()
                    self._step_idx += 1
                    self._climb_jump_ready_since = None
                    self._climb_approach_mode = ""
                    self._climb_jump_grabbing = False
                    self._inplace_settle_since = None
                    self._state = STATE_APPROACH
                    self._last_progress_t = t_now
                    self._climb_jumped_off = False
                    return self._make_status(_eff_wx, t_now, "落地到达下一层")
            elif (
                not is_air
                and cur_plat_id == edge.dst_plat
                and (t_now - self._jump_started_at) >= 0.06
            ):
                # 离开 EXEC_JUMP 时干净释放方向键
                self._release_nav_keys()
                self._step_idx += 1
                self._climb_jump_ready_since = None
                self._climb_approach_mode = ""
                self._climb_jump_grabbing = False
                self._inplace_settle_since = None
                self._state = STATE_APPROACH
                self._last_progress_t = t_now
                return self._make_status(_eff_wx, t_now, "落地到达下一层")

            return self._make_status(_eff_wx, t_now, f"执行 {edge.kind}")

        # 情况 E：APPROACH —— 走到当前边的起跳点 / 入口点
        if cur_plat_id is not None and cur_plat_id == edge.dst_plat:
            # 已提前落入目标平台（例如顺带掉落/滑落）
            self._release_nav_keys()
            self._step_idx += 1
            self._climb_jump_ready_since = None
            self._climb_approach_mode = ""
            self._climb_jump_grabbing = False
            self._inplace_settle_since = None
            return self._make_status(_eff_wx, t_now, "已处于目标边终点层")

        if (
            cur_plat_id is not None
            and cur_plat_id != edge.src_plat
            and (plat_res is None or not plat_res.frozen)
        ):
            # 意外掉落到其他平台：立即从当前所在平台重规划
            self._replan(cur_plat_id, loc.world_x, t_now, None)
            return self._make_status(_eff_wx, t_now)

        src_p = self.graph.get_platform(edge.src_plat)
        tx = edge.takeoff_x
        if src_p is not None and edge.kind in (EDGE_JUMP_SIDE, EDGE_JUMP_UP, EDGE_WALK_DROP):
            # 悬崖安全边距：防止走到最边缘坠落
            tx = src_p.clamp_x(tx, margin=min(self.cliff_margin_px, max(1.0, src_p.width * 0.15)))

        if rope_hit is not None and edge.kind != EDGE_CLIMB:
            ref_y = src_p.y_near(loc.world_x) if src_p is not None else float(rope_hit.y1)
            return self._dismount_rope(rope_hit, feet_y, ref_y, tx, _eff_wx, t_now)
        self._hold_climb("")

        # 向上爬绳统一走跳抓绳（移动跳抓 vs 对齐原地跳抓）
        climbing_up = edge.rope_y2 is None or float(edge.land_y) < float(edge.rope_y2)
        if edge.kind == EDGE_CLIMB and climbing_up and self.always_jump_grab:
            rx = float(edge.rope_x if edge.rope_x is not None else edge.takeoff_x)
            if not self._climb_approach_mode:
                if abs(rx - float(loc.world_x)) > self.rope_run_jump_x:
                    self._climb_approach_mode = "move_jump"
                else:
                    self._climb_approach_mode = "inplace_jump"

            dx_to_rope = rx - _eff_wx
            dx_abs = abs(dx_to_rope)
            dir_to_rope = 1 if dx_to_rope > 0 else -1

            if self._climb_approach_mode == "move_jump":
                jump_v0 = abs(float(getattr(self.physics, "jump_vy0", self.physics.jump_speed)))
                t_apex = jump_v0 / max(1.0, self.physics.gravity)
                launch_dx = min(34.0, max(22.0, self.physics.walk_speed * (t_apex * 0.75)))
                if dx_abs > launch_dx + 6.0:
                    self._hold_dir(dir_to_rope)
                    return self._make_status(_eff_wx, t_now, "跑向绳索准备移动跳抓")
                if dx_abs >= 16.0:
                    self._hold_dir(dir_to_rope)
                    self.actions.tap("jump", hold_ms=32.0)
                    self._hold_climb("up")
                    self._jump_started_at = t_now
                    self._jump_start_feet_y = float(feet_y)
                    self._last_progress_t = t_now
                    self._last_progress_x = _eff_wx
                    self._last_progress_y = float(feet_y)
                    self._climb_top_ready_since = None
                    self._climb_jumped_off = False
                    self._climb_jump_grabbing = True
                    self._inplace_settle_since = None
                    self._state = STATE_EXEC_JUMP
                    return self._make_status(_eff_wx, t_now, "触发移动跳抓绳")
                self._climb_approach_mode = "inplace_jump"
                self._inplace_settle_since = None

            # inplace_jump：结合 step_px 放宽对齐容差至 10.0~12.0px，静止 0.10s 后先按住 up 再原地起跳
            step_px = float(getattr(loc, "step_px", 0.0) or 0.0)
            align_tol = min(12.0, max(10.0, step_px if step_px > 0.0 else 11.0))
            dx_raw = rx - float(loc.world_x)
            if abs(dx_raw) <= align_tol:
                self._hold_dir(0)
                if self._inplace_settle_since is None:
                    self._inplace_settle_since = t_now
                if (t_now - self._inplace_settle_since) < self.inplace_jump_settle_s:
                    return self._make_status(_eff_wx, t_now, "绳轴对齐静止(0.1s)中")
                self._hold_climb("up")
                self.actions.tap("jump", hold_ms=32.0)
                self._jump_started_at = t_now
                self._jump_start_feet_y = float(feet_y)
                self._last_progress_t = t_now
                self._last_progress_x = _eff_wx
                self._last_progress_y = float(feet_y)
                self._climb_top_ready_since = None
                self._climb_jumped_off = False
                self._climb_jump_grabbing = True
                self._inplace_settle_since = None
                self._inplace_nudge_until = 0.0
                self._state = STATE_EXEC_JUMP
                return self._make_status(_eff_wx, t_now, "触发原地跳抓绳")
            self._inplace_settle_since = None
            if abs(dx_raw) <= 24.0:
                self._hold_dir(0)
                if t_now >= self._inplace_nudge_until:
                    tap_dir = "right" if dx_raw > 0 else "left"
                    self.actions.tap(tap_dir, hold_ms=self.narrow_tap_ms)
                    self._inplace_nudge_until = t_now + self.SETTLE_AFTER_TAP_S
                return self._make_status(_eff_wx, t_now, "短脉冲微调对齐绳轴")
            self._hold_dir(1 if dx_raw > 0 else -1)
            return self._make_status(_eff_wx, t_now, "对齐绳轴准备原地跳抓")

        err = tx - _eff_wx
        narrow_to_narrow = bool(edge.src_narrow and edge.dst_narrow)

        if narrow_to_narrow:
            # 窄到窄转换：接近起跳点时切换为原子微 tap + 80ms 沉降
            if abs(err) <= self.narrow_align_tol_px:
                self._hold_dir(0)
                self._commit_edge(edge, _eff_wx, t_now)
                return self._make_status(_eff_wx, t_now, "窄沿对准完成，起跳")
            if abs(err) <= self.narrow_tap_zone_px:
                self._hold_dir(0)
                tap_dir = "right" if err > 0 else "left"
                self.actions.tap(tap_dir, hold_ms=self.narrow_tap_ms)
                self._micro_taps += 1
                self._settle_until = t_now + self.SETTLE_AFTER_TAP_S
                self._after_settle_state = STATE_APPROACH
                self._state = STATE_SETTLE
                return self._make_status(_eff_wx, t_now, "窄沿微调 tap")
            self._hold_dir(1 if err > 0 else -1)
            return self._make_status(_eff_wx, t_now, "接近窄沿起跳点")

        # 非窄到窄（含窄到宽直跳）：跳过微调 tap，进入起跳容差即直跳
        if edge.kind == EDGE_CLIMB and not edge.jump_grab:
            takeoff_tol = min(10.0, self.arrival_tol_px)
        elif edge.kind in (EDGE_PORTAL, EDGE_CLIMB):
            takeoff_tol = self.arrival_tol_px
        else:
            takeoff_tol = self.wide_takeoff_tol_px
        if abs(err) <= takeoff_tol:
            self._hold_dir(0)
            self._commit_edge(edge, _eff_wx, t_now)
            return self._make_status(_eff_wx, t_now, f"直跳触发 {edge.kind}")

        self._hold_dir(1 if err > 0 else -1)
        return self._make_status(_eff_wx, t_now, f"接近 {edge.kind} 起跳点")
