"""黄点短暂闪烁保持器（连续保持上限 <= 8 帧）。

小地图上的玩家黄点会因特效遮挡或闪烁短暂消失 1~4 帧；
在 `hold_max`（硬上限 8 帧）内沿用上一帧位置防止坐标跳变，超时则清空避免陈旧值误用。
"""
from __future__ import annotations

from typing import Any

MAX_HOLD_FRAMES = 8


class DotHolder:
    """黄点短暂丢失缓冲器（上限严格钳位 `<= 8` 帧）。"""

    def __init__(self, hold_max: int = MAX_HOLD_FRAMES) -> None:
        self.hold_max = min(MAX_HOLD_FRAMES, max(0, int(hold_max)))
        self.last: Any = None
        self.age: int = 0

    def update(self, dot: Any) -> tuple[Any, bool, int]:
        """更新一帧检测结果，返回 `(dot, held, age)`。"""
        if dot is not None:
            self.last = dot
            self.age = 0
            return dot, False, 0
        if self.last is None:
            return None, False, 0
        self.age += 1
        if self.age <= self.hold_max:
            return self.last, True, self.age
        self.last = None
        return None, False, self.age

    def reset(self) -> None:
        """换图或恢复时清空缓冲。"""
        self.last = None
        self.age = 0
