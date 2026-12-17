"""画面延迟模型 —— 把帧内测量坐标外推到当前执行时刻。

延迟由两段构成：
    frame_age_s   当前帧从采集完成到此刻经历的时间（排队 + 视觉/定位耗时）
    pipeline_s    链路固定传输与采集延迟（来自 physics_profile.obs_lag_sec）
总延迟 total_s = max(0, frame_age_s) + max(0, pipeline_s)。
"""
from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Latency:
    """单帧延迟快照（单位：秒）。"""

    frame_age_s: float = 0.0
    pipeline_s: float = 0.0

    @property
    def total_s(self) -> float:
        return max(0.0, self.frame_age_s) + max(0.0, self.pipeline_s)

    @property
    def total_ms(self) -> float:
        return self.total_s * 1000.0

    def ahead_x(self, x_world: float, vx_world: float) -> float:
        """按水平速度外推到当前时刻的 X 坐标。"""
        return float(x_world) + float(vx_world) * self.total_s

    def ahead_y(self, y_world: float, vy_world: float) -> float:
        """按垂直速度外推到当前时刻的 Y 坐标。"""
        return float(y_world) + float(vy_world) * self.total_s

    def label(self) -> str:
        return "%d+%d=%dms" % (
            round(max(0.0, self.frame_age_s) * 1000),
            round(max(0.0, self.pipeline_s) * 1000),
            round(self.total_ms),
        )


def measure(t_cap: float, pipeline_s: float, now: float | None = None) -> Latency:
    """根据帧采集时间戳与链路固定延迟构建 Latency 对象。"""
    if now is None:
        now = time.monotonic()
    age = now - float(t_cap) if t_cap else 0.0
    if age < 0.0:
        age = 0.0
    return Latency(frame_age_s=age, pipeline_s=max(0.0, float(pipeline_s or 0.0)))
