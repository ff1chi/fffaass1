"""物理参数与运动学模块（修复 D6 `horizontal_at` 同向减速符号 + 支持 PhysicsProfile 注入）。

设计要点：
    1. 保留 `KWALK_FORCE`、`KWALK_SPEED`、`KWALK_DRAG`、`KGRAVITY_ACC`、
       `KJUMP_SPEED`、`KFALL_SPEED` 等基准常量与无状态函数（供 Kalman 与导航共享）；
    2. **修复 D6**：`horizontal_at()` 使用 `s = 1.0 if target_v >= v0 else -1.0`，
       保证同向减速（例如 `v0=100 -> target_v=50` 或 `v0=-100 -> target_v=-50`）
       正确朝目标速度减速而非继续加速；
    3. `PhysicsModel` 支持 `PhysicsProfile` 实例注入、`character_speed_pct`（50..200）
       与 `teleport_distance` 缩放，以及 `obs_lag_sec` 融合 `config.latency`。
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from common.physics_profile import PhysicsProfile, resolve_obs_lag_sec

# ---------------------------------------------------------------- 基准实测常量

KWALK_FORCE = 140000.0   # px/s^2 无 mass 字段，直接作为水平加速度
KWALK_SPEED = 125.0      # px/s 100% 移速基准顶速
KWALK_DRAG = 80000.0     # px/s^2 水平阻力减速度
KGRAVITY_ACC = 2000.0    # px/s^2 重力加速度
KJUMP_SPEED = 555.0      # px/s 起跳初速（正值大小，向上）
KFALL_SPEED = 670.0      # px/s 最大下落速度

# 卡尔曼与执行层共用噪声常量
K_PROCESS_ACCEL_NOISE = 520.0     # px/s^2
K_MEASUREMENT_NOISE_FLOOR = 4.0   # px^2

SPEED_PCT_MIN = 50.0
SPEED_PCT_MAX = 200.0
JUMP_PCT_MIN = 50.0
JUMP_PCT_MAX = 200.0


def clamp_speed_percent(speed_percent: float, lo: float = SPEED_PCT_MIN, hi: float = SPEED_PCT_MAX) -> float:
    """将角色移动速度百分比限制在 [lo, hi]（默认 50..200）。"""
    return min(max(float(speed_percent), float(lo)), float(hi))


def clamp_jump_percent(jump_percent: float, lo: float = JUMP_PCT_MIN, hi: float = JUMP_PCT_MAX) -> float:
    """将角色跳跃力百分比限制在 [lo, hi]（默认 50..200）。"""
    return min(max(float(jump_percent), float(lo)), float(hi))


def v_max(speed_percent: float = 100.0, walk_speed: float = KWALK_SPEED) -> float:
    """按角色移速百分比计算最大水平行走速度（px/s）。"""
    pct = clamp_speed_percent(speed_percent)
    return float(walk_speed) * (pct / 100.0)


def stop_distance(v: float, drag: float = KWALK_DRAG) -> float:
    """平走到目标时的预计滑行停距：`v*0.025 + sign(v)*v^2/(2*drag)`。"""
    if drag <= 0.0:
        return 0.0
    v = float(v)
    s = 1.0 if v >= 0.0 else -1.0
    return v * 0.025 + s * (v * v) / (2.0 * float(drag))


def jump_height(v0: float = KJUMP_SPEED, g: float = KGRAVITY_ACC) -> float:
    """最大跳高 `H = v0^2 / (2g)`（默认 555^2 / 4000 ≈ 77.0 px）。"""
    if g <= 0.0:
        return 0.0
    v0 = float(v0)
    return (v0 * v0) / (2.0 * float(g))


class VerticalTrace:
    """竖直运动轨迹。`y` 为相对起跳点的位移（Y 轴向下为正，故向上为负）。"""

    __slots__ = ("y", "vy", "t")

    def __init__(self, y: float, vy: float, t: float) -> None:
        self.y = float(y)
        self.vy = float(vy)
        self.t = float(t)

    def __repr__(self) -> str:
        return f"VerticalTrace(y={self.y:.2f}, vy={self.vy:.2f}, t={self.t:.3f})"


def vertical_at(
    t: float,
    v0: float = KJUMP_SPEED,
    g: float = KGRAVITY_ACC,
    fall_cap: float = KFALL_SPEED,
) -> VerticalTrace:
    """起跳后 `t` 秒的相对高度与竖直速度（受 `fall_cap` 终速限制）。"""
    t = max(0.0, float(t))
    v0 = float(v0)
    g = float(g)
    fall_cap = float(fall_cap)
    vy = -v0 + g * t
    y = -v0 * t + 0.5 * g * t * t
    if g > 0.0 and fall_cap > 0.0 and vy > fall_cap:
        t_cap = (fall_cap + v0) / g
        vy = fall_cap
        y = -v0 * t_cap + 0.5 * g * t_cap * t_cap + fall_cap * (t - t_cap)
    return VerticalTrace(y, vy, t)


class HorizontalTrace:
    """水平位移轨迹：分段（匀加速/减速段 -> 匀速段）。"""

    __slots__ = ("x", "vx", "t")

    def __init__(self, x: float, vx: float, t: float) -> None:
        self.x = float(x)
        self.vx = float(vx)
        self.t = float(t)

    def __repr__(self) -> str:
        return f"HorizontalTrace(x={self.x:.2f}, vx={self.vx:.2f}, t={self.t:.3f})"


def horizontal_at(
    t: float,
    v0: float,
    target_v: float,
    accel: float = KWALK_FORCE,
) -> HorizontalTrace:
    """计算水平运动 `t` 秒后的位移与速度。

    D6 修复：加速度方向严格使用 `s = 1.0 if target_v >= v0 else -1.0`，
    确保同向减速（如 `v0=100, target_v=50` 或 `v0=-100, target_v=-50`）朝目标速度收敛。
    """
    t = max(0.0, float(t))
    v0 = float(v0)
    target_v = float(target_v)
    accel = float(accel)

    dv = abs(target_v - v0)
    if accel <= 0.0 or dv <= 1e-12:
        return HorizontalTrace(v0 * t, v0, t)

    s = 1.0 if target_v >= v0 else -1.0
    t_acc = dv / accel
    if t <= t_acc:
        v = v0 + s * accel * t
        return HorizontalTrace(v0 * t + 0.5 * s * accel * t * t, v, t)
    x_acc = v0 * t_acc + 0.5 * s * accel * t_acc * t_acc
    v_at = target_v
    return HorizontalTrace(x_acc + v_at * (t - t_acc), v_at, t)


def time_to_reach(
    dx: float,
    v0: float = 0.0,
    vmax: float = KWALK_SPEED,
    accel: float = KWALK_FORCE,
) -> float | None:
    """水平移动 `|dx|` 所需时间（秒）；`vmax <= 0` 且不可达时返回 `None`。"""
    dx = abs(float(dx))
    v0 = max(0.0, float(v0))
    vmax = float(vmax)
    accel = float(accel)
    if dx <= 0.0:
        return 0.0
    if vmax <= 0.0:
        return None
    if accel <= 0.0:
        return dx / vmax

    t_acc = (vmax - v0) / accel if vmax > v0 else 0.0
    if t_acc > 0.0:
        x_acc = v0 * t_acc + 0.5 * accel * t_acc * t_acc
    else:
        t_acc = 0.0
        x_acc = 0.0
    if dx <= x_acc:
        a, b, c = 0.5 * accel, v0, -dx
        disc = b * b - 4.0 * a * c
        if disc < 0.0 or a == 0.0:
            return None
        return (-b + math.sqrt(disc)) / (2.0 * a)
    return t_acc + (dx - x_acc) / vmax


def grab_check(
    y_launch: float,
    dx: float,
    y_top: float,
    y_bot: float,
    v0: float = KJUMP_SPEED,
    vmax: float = KWALK_SPEED,
    accel: float = KWALK_FORCE,
    g: float = KGRAVITY_ACC,
    fall_cap: float = KFALL_SPEED,
) -> dict[str, Any]:
    """跳起抓绳可达性判定：求水平到达绳轴时刻 `t*` 的高度是否落入 `[y_top, y_bot]`。"""
    t = time_to_reach(dx, 0.0, vmax, accel)
    if t is None:
        return {"ok": False, "t": None, "y": None, "reason": "水平不可达"}
    tr = vertical_at(t, v0, g, fall_cap=fall_cap)
    y_catch = float(y_launch) + tr.y
    lo, hi = min(float(y_top), float(y_bot)), max(float(y_top), float(y_bot))
    ok = (lo - 1e-6) <= y_catch <= (hi + 1e-6)
    reason = "命中抓绳窗" if ok else ("跳过头" if y_catch < lo else "够不着")
    return {"ok": ok, "t": t, "y": y_catch, "reason": reason}


class PhysicsModel:
    """可注入 `PhysicsProfile`、角色移速百分比与瞬移距离缩放的运动学模型。"""

    def __init__(
        self,
        profile: PhysicsProfile | None = None,
        character_speed_pct: float | None = None,
        jump_power_pct: float | None = None,
        teleport_distance: float | None = None,
        teleport_scale: float = 1.0,
        obs_lag_sec: float | None = None,
        bot_config: dict[str, Any] | None = None,
        config_path: str | Path | None = None,
    ) -> None:
        self.profile = profile
        if profile is not None:
            self.gravity = float(profile.gravity)
            self.base_jump_speed = float(profile.jump_speed)
            self.max_fall_speed = float(profile.max_fall_speed)
            self.base_walk_speed = float(profile.walk_speed)
            self.walk_force = float(profile.walk_force)
            self.walk_drag = float(profile.walk_drag)
            self.feet_offset = profile.feet_offset
            self.speed_lo = float(profile.speed_percent_lo)
            self.speed_hi = float(profile.speed_percent_hi)
            raw_move_pct = profile.move_speed_pct
            raw_jump_pct = profile.jump_power_pct
            raw_tp_x = profile.teleport_dist_x
            raw_tp_y = profile.teleport_dist_y
            self.down_jump_key = profile.down_jump_key or "down+jump"
            self.down_jump_press_ms = profile.down_jump_press_ms
            self.down_jump_hold_ms = profile.down_jump_hold_ms
        else:
            self.gravity = KGRAVITY_ACC
            self.base_jump_speed = KJUMP_SPEED
            self.max_fall_speed = KFALL_SPEED
            self.base_walk_speed = KWALK_SPEED
            self.walk_force = KWALK_FORCE
            self.walk_drag = KWALK_DRAG
            self.feet_offset = None
            self.speed_lo = SPEED_PCT_MIN
            self.speed_hi = SPEED_PCT_MAX
            raw_move_pct = 100.0
            raw_jump_pct = 100.0
            raw_tp_x = None
            raw_tp_y = None
            self.down_jump_key = "down+jump"
            self.down_jump_press_ms = None
            self.down_jump_hold_ms = None

        eff_speed_pct = raw_move_pct if character_speed_pct is None else character_speed_pct
        eff_jump_pct = raw_jump_pct if jump_power_pct is None else jump_power_pct
        self.character_speed_pct = clamp_speed_percent(
            eff_speed_pct, lo=self.speed_lo, hi=self.speed_hi
        )
        self.jump_power_pct = clamp_jump_percent(
            eff_jump_pct, lo=JUMP_PCT_MIN, hi=JUMP_PCT_MAX
        )
        self.teleport_scale = max(0.0, float(teleport_scale))

        if teleport_distance is not None:
            tp_override = max(0.0, float(teleport_distance))
            self.teleport_dist_x: float | None = tp_override * self.teleport_scale
            self.teleport_dist_y: float | None = tp_override * self.teleport_scale
        else:
            self.teleport_dist_x = (
                float(raw_tp_x) * self.teleport_scale if raw_tp_x is not None else None
            )
            self.teleport_dist_y = (
                float(raw_tp_y) * self.teleport_scale if raw_tp_y is not None else None
            )

        if obs_lag_sec is not None:
            self.obs_lag_sec: float | None = max(0.0, float(obs_lag_sec))
        else:
            self.obs_lag_sec = resolve_obs_lag_sec(
                profile=profile,
                bot_config=bot_config,
                config_path=config_path,
            )

    @classmethod
    def from_profile(
        cls,
        profile: PhysicsProfile | None = None,
        character_speed_pct: float | None = None,
        jump_power_pct: float | None = None,
        teleport_distance: float | None = None,
        teleport_scale: float = 1.0,
        obs_lag_sec: float | None = None,
        bot_config: dict[str, Any] | None = None,
        config_path: str | Path | None = None,
    ) -> "PhysicsModel":
        return cls(
            profile=profile,
            character_speed_pct=character_speed_pct,
            jump_power_pct=jump_power_pct,
            teleport_distance=teleport_distance,
            teleport_scale=teleport_scale,
            obs_lag_sec=obs_lag_sec,
            bot_config=bot_config,
            config_path=config_path,
        )

    @property
    def move_speed_pct(self) -> float:
        return self.character_speed_pct

    @property
    def walk_speed(self) -> float:
        return self.base_walk_speed * (self.character_speed_pct / 100.0)

    @property
    def jump_speed(self) -> float:
        return self.base_jump_speed * (self.jump_power_pct / 100.0)

    @property
    def jump_v0(self) -> float:
        """按跳跃力百分比缩放后的起跳初速度（正值大小，px/s）。"""
        return self.jump_speed

    @property
    def jump_vy0(self) -> float:
        """按跳跃力百分比缩放后的起跳初速度（向上为负约定，px/s）。"""
        return -self.jump_speed

    @property
    def lag_sec(self) -> float:
        """用于坐标前瞻的安全非空延迟值（未知时退化为 0.0）。"""
        return max(0.0, float(self.obs_lag_sec or 0.0))

    def set_speed_percent(self, pct: float) -> float:
        self.character_speed_pct = clamp_speed_percent(pct, lo=self.speed_lo, hi=self.speed_hi)
        return self.character_speed_pct

    def set_jump_power_percent(self, pct: float) -> float:
        self.jump_power_pct = clamp_jump_percent(pct, lo=JUMP_PCT_MIN, hi=JUMP_PCT_MAX)
        return self.jump_power_pct

    def v_max(self, speed_percent: float | None = None) -> float:
        pct = (
            self.character_speed_pct
            if speed_percent is None
            else clamp_speed_percent(speed_percent, lo=self.speed_lo, hi=self.speed_hi)
        )
        return self.base_walk_speed * (pct / 100.0)

    def stop_distance(self, v: float) -> float:
        return stop_distance(v, drag=self.walk_drag)

    def jump_height(self) -> float:
        return jump_height(v0=self.jump_speed, g=self.gravity)

    def vertical_at(self, t: float) -> VerticalTrace:
        return vertical_at(
            t,
            v0=self.jump_speed,
            g=self.gravity,
            fall_cap=self.max_fall_speed,
        )

    def horizontal_at(self, t: float, v0: float, target_v: float) -> HorizontalTrace:
        return horizontal_at(t, v0=v0, target_v=target_v, accel=self.walk_force)

    def time_to_reach(self, dx: float, v0: float = 0.0) -> float | None:
        return time_to_reach(dx, v0=v0, vmax=self.walk_speed, accel=self.walk_force)

    def grab_check(self, y_launch: float, dx: float, y_top: float, y_bot: float) -> dict[str, Any]:
        return grab_check(
            y_launch=y_launch,
            dx=dx,
            y_top=y_top,
            y_bot=y_bot,
            v0=self.jump_speed,
            vmax=self.walk_speed,
            accel=self.walk_force,
            g=self.gravity,
            fall_cap=self.max_fall_speed,
        )

    def jump_air_time(self, dy_down: float = 0.0) -> float | None:
        """从平台起跳后落到相对高度 `dy_down`（向下为正，向上为负）的总滞空时间。"""
        dy_down = float(dy_down)
        max_h = self.jump_height()
        if dy_down < -max_h + 1e-6:
            return None
        disc = max(0.0, self.jump_speed * self.jump_speed + 2.0 * self.gravity * dy_down)
        t_uncapped = (self.jump_speed + math.sqrt(disc)) / self.gravity
        t_cap = (self.max_fall_speed + self.jump_speed) / self.gravity
        if t_uncapped <= t_cap:
            return t_uncapped
        y_at_cap = -self.jump_speed * t_cap + 0.5 * self.gravity * t_cap * t_cap
        remain = max(0.0, dy_down - y_at_cap)
        return t_cap + remain / self.max_fall_speed

    def can_jump_across(self, dx: float, dy_down: float = 0.0, safety_factor: float = 0.92) -> bool:
        """判断水平间距 `|dx|` 与相对落差 `dy_down` 是否可通过单次跳跃跨过。"""
        t_air = self.jump_air_time(dy_down)
        if t_air is None:
            return False
        return abs(float(dx)) <= self.walk_speed * t_air * safety_factor

    def can_teleport(self, dx: float, dy: float) -> bool:
        """判断当前是否已配置瞬移距离且 `(dx, dy)` 在可瞬移范围内。"""
        if self.teleport_dist_x is None and self.teleport_dist_y is None:
            return False
        dx = abs(float(dx))
        dy = abs(float(dy))
        if dy <= 24.0 and self.teleport_dist_x is not None:
            return dx <= self.teleport_dist_x
        if dx <= 24.0 and self.teleport_dist_y is not None:
            return dy <= self.teleport_dist_y
        return False
