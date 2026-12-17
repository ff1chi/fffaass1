"""1D 输入感知区间卡尔曼滤波器。

设计原理：
    - 状态向量 `[x, vx]`，观测为小地图量化区间 `raw ± step/2`；
    - 预测落入区间内时不强拉回格心（保持 60Hz 移动平滑无锯齿）；
    - 仅在越过区间边界时使用最近边界校正并投影回区间；
    - 站定且观测稳定持续 `settle_converge_s` 后限速消除半格静差；
    - 支持 `apply_tap_impulse()` 注入 HID 短按位移脉冲与 `anchor_to_rope()` / `anchor_if_near()` 绳索中轴锚定。
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from common.coord import lround_int

# 默认物理常数（与 M3 navigation.physics 对齐；M3 存在时优先同步）
_DEFAULT_WALK_FORCE = 140000.0
_DEFAULT_WALK_SPEED = 125.0
_DEFAULT_WALK_DRAG = 80000.0
_DEFAULT_PROCESS_ACCEL_NOISE = 520.0
_DEFAULT_MEASUREMENT_NOISE_FLOOR = 4.0

try:
    from navigation import physics as _nav_physics  # type: ignore[import-not-found]
except ImportError:
    _nav_physics = None


def _v_max(speed_percent: float) -> float:
    if _nav_physics is not None and hasattr(_nav_physics, "v_max"):
        return float(_nav_physics.v_max(speed_percent))
    return _DEFAULT_WALK_SPEED * (float(speed_percent) / 100.0)


@dataclass
class KalmanConfig:
    """一维水平卡尔曼参数配置。"""

    speed_percent: float = 100.0
    measurement_step_px: float = 16.0
    accel: float = getattr(_nav_physics, "KWALK_FORCE", _DEFAULT_WALK_FORCE)
    drag: float = getattr(_nav_physics, "KWALK_DRAG", _DEFAULT_WALK_DRAG)
    process_accel_noise: float = getattr(
        _nav_physics, "K_PROCESS_ACCEL_NOISE", _DEFAULT_PROCESS_ACCEL_NOISE
    )
    measurement_noise: float = getattr(
        _nav_physics, "K_MEASUREMENT_NOISE_FLOOR", _DEFAULT_MEASUREMENT_NOISE_FLOOR
    )
    settle_vx_zero_s: float = 0.15
    max_dt: float = 0.25
    settle_converge_s: float = 0.25
    converge_px_per_frame: float = 0.5
    reanchor_abs_min: float = 60.0
    reanchor_step_k: float = 2.25


class InputAwareHorizontalKalman:
    """输入感知一维水平位置/速度区间卡尔曼滤波器。"""

    def __init__(self, cfg: KalmanConfig | None = None) -> None:
        self.cfg = cfg or KalmanConfig()
        self._x = 0.0
        self._v = 0.0
        self._p00, self._p01, self._p10, self._p11 = 100.0, 0.0, 0.0, 1e4
        self._dir = 0
        self._reanchored_last = False
        self._have_obs = False
        self._last_raw = 0.0
        self._settle_s = 0.0
        self._raw_stable_s = 0.0
        self._last_obs_t = 0.0
        self._rope_anchored = False

    def reset(self, x_world: float = 0.0) -> None:
        """重置滤波器状态（换图或重定位时调用）。"""
        self._x = float(x_world)
        self._v = 0.0
        self._p00, self._p01, self._p10, self._p11 = 100.0, 0.0, 0.0, 1e4
        self._dir = 0
        self._reanchored_last = False
        self._have_obs = False
        self._last_raw = float(x_world)
        self._settle_s = 0.0
        self._raw_stable_s = 0.0
        self._last_obs_t = 0.0
        self._rope_anchored = False

    @property
    def have_obs(self) -> bool:
        return self._have_obs

    @property
    def x(self) -> float:
        return self._x

    @property
    def vx(self) -> float:
        return self._v

    @property
    def direction(self) -> int:
        return self._dir

    @property
    def reanchored_last(self) -> bool:
        return self._reanchored_last

    @property
    def settle_ms(self) -> int:
        return lround_int(self._settle_s * 1000.0)

    @property
    def rope_anchored(self) -> bool:
        return self._rope_anchored

    def v_max(self) -> float:
        return _v_max(self.cfg.speed_percent)

    def set_measurement_step(self, step: float) -> None:
        if step > 0.0:
            self.cfg.measurement_step_px = float(step)

    def set_speed_percent(self, pct: float) -> None:
        self.cfg.speed_percent = max(1.0, float(pct))

    def set_direction(self, d: int) -> None:
        """注入当前水平指令：-1 左 / 0 松键 / +1 右。"""
        self._dir = 1 if d > 0 else (-1 if d < 0 else 0)
        if self._dir != 0:
            self._settle_s = 0.0
            self._rope_anchored = False

    def predict(self, dt: float) -> None:
        """按物理推力/阻力推进时间步。"""
        dt = min(max(float(dt), 0.0), self.cfg.max_dt)
        if dt <= 0.0:
            return

        vm = self.v_max()
        if self._dir != 0:
            self._v += float(self._dir) * self.cfg.accel * dt
            self._v = min(max(self._v, -vm), vm)
            self._settle_s = 0.0
        else:
            if self._v != 0.0:
                s = 1.0 if self._v > 0.0 else -1.0
                nv = self._v - s * self.cfg.drag * dt
                if (s > 0.0 and nv <= 0.0) or (s < 0.0 and nv >= 0.0):
                    self._v = 0.0
                else:
                    self._v = nv
            if self._have_obs:
                half = self.cfg.measurement_step_px * 0.5
                inside = (self._last_raw - half) <= self._x <= (self._last_raw + half)
                if inside:
                    self._settle_s += dt
                    if self._settle_s >= self.cfg.settle_vx_zero_s:
                        self._v = 0.0
                else:
                    self._settle_s = 0.0
            else:
                self._settle_s += dt

        self._x += self._v * dt

        sa = self.cfg.process_accel_noise
        dt2 = dt * dt
        q00 = 0.25 * dt2 * dt2 * sa * sa
        q01 = 0.5 * dt2 * dt * sa * sa
        q11 = dt2 * sa * sa
        self._p00 += q00
        self._p01 += q01
        self._p10 += q01
        self._p11 += q11

    def _kalman_update(self, z: float) -> None:
        r = max(1e-6, self.cfg.measurement_noise)
        s = self._p00 + r
        if s <= 0.0:
            return
        k0 = self._p00 / s
        k1 = self._p10 / s
        y = z - self._x
        self._x += k0 * y
        self._v += k1 * y

        n00 = (1.0 - k0) * self._p00
        n01 = (1.0 - k0) * self._p01
        n10 = self._p10 - k1 * self._p00
        n11 = self._p11 - k1 * self._p01
        self._p00, self._p01, self._p10, self._p11 = n00, n01, n10, n11

    def observe(self, raw_wx: float, now: float | None = None) -> bool:
        """喂入小地图原始世界 X 观测；返回 True 表示本帧发生大跳变重锚。"""
        raw_wx = float(raw_wx)
        self._reanchored_last = False
        self._rope_anchored = False

        step = max(0.0, self.cfg.measurement_step_px)
        half = step * 0.5
        lo = raw_wx - half
        hi = raw_wx + half

        innov = self._x - raw_wx
        thr = max(self.cfg.reanchor_abs_min, step * self.cfg.reanchor_step_k)

        if abs(innov) > thr:
            self._x = raw_wx
            self._v = 0.0
            self._p00, self._p01, self._p10, self._p11 = 100.0, 0.0, 0.0, 1e4
            self._have_obs = True
            self._last_raw = raw_wx
            self._settle_s = 0.0
            self._raw_stable_s = 0.0
            self._reanchored_last = True
            return True

        obs_t = time.monotonic() if now is None else float(now)
        if lo <= self._x <= hi:
            self._have_obs = True
            if self._last_obs_t > 0.0 and abs(raw_wx - self._last_raw) <= 1e-9:
                self._raw_stable_s += max(0.0, min(obs_t - self._last_obs_t, self.cfg.max_dt))
            else:
                self._raw_stable_s = 0.0
            self._last_obs_t = obs_t
            if abs(raw_wx - self._last_raw) > 1e-9:
                self._settle_s = 0.0
            self._last_raw = raw_wx
            self._maybe_converge(raw_wx)
            return False

        z = lo if self._x < lo else hi
        self._kalman_update(z)
        self._x = min(max(self._x, lo), hi)
        self._have_obs = True
        self._last_raw = raw_wx
        self._last_obs_t = obs_t
        self._raw_stable_s = 0.0
        self._settle_s = 0.0
        return False

    def _maybe_converge(self, raw_wx: float) -> None:
        cfg = self.cfg
        if cfg.converge_px_per_frame <= 0.0 or self._dir != 0:
            self._raw_stable_s = 0.0
            return
        if self._raw_stable_s < cfg.settle_converge_s:
            return
        d = float(raw_wx) - self._x
        if abs(d) <= 1e-9:
            return
        step = min(abs(d), cfg.converge_px_per_frame)
        self._x += step if d > 0.0 else -step

    def apply_tap_impulse(self, impulse) -> float:
        """把已完成的一次水平点按脉冲注入状态（返回位移增量）。"""
        d = int(getattr(impulse, "direction", 0) or 0)
        hold = float(getattr(impulse, "hold_s", 0.0) or 0.0)
        if d == 0 or hold <= 0.0:
            return 0.0
        speed = self.v_max()
        hold = min(hold, self.cfg.max_dt)
        dx = float(d) * speed * hold
        self._x += dx
        self._v = float(d) * speed
        self._dir = 1 if d > 0 else -1
        self._p00 += (abs(dx) * 0.5) ** 2
        self._settle_s = 0.0
        self._rope_anchored = False
        return dx

    def anchor_to_rope(self, rope_x: float) -> None:
        """爬绳时直接将 X 锁定到绳索中轴并清零水平速度。"""
        self._x = float(rope_x)
        self._v = 0.0
        self._settle_s = 0.0
        self._rope_anchored = True

    def anchor_if_near(
        self,
        rope_x: float,
        raw_wx: float,
        tolerance: float | None = None,
    ) -> bool:
        """若当前观测接近绳索中轴则锚定，返回是否锚定成功。"""
        tol = self.cfg.measurement_step_px if tolerance is None else float(tolerance)
        if abs(float(rope_x) - float(raw_wx)) <= tol:
            self.anchor_to_rope(rope_x)
            return True
        return False

    def __repr__(self) -> str:
        return (
            f"Kalman(x={self._x:.2f}, vx={self._v:.2f}, dir={self._dir}, "
            f"settle={self.settle_ms}ms, rope={self._rope_anchored})"
        )
