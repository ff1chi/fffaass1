"""重复帧判定 —— 「重复帧不重复证据」。

采集卡断信号或画面卡死时会重复输出最后一帧。
通过将图像缩至 32x32 灰度签名并计算帧间平均绝对差，连续相同则判为重复帧，
防止定位与卡尔曼滤波对同一静态帧重复计入观测证据。
"""
from __future__ import annotations

import cv2
import numpy as np


class FrameDeduper:
    """判定当前帧是否为上一帧的重复帧（冻帧）。

    dup_streak: 连续重复帧计数；>= dup_after 时 is_duplicate() 返回 True。
    """

    SIG = 32           # 签名边长
    DIFF_EPS = 0.005   # 实机 MS2131 YUY2 静止画面 32x32 帧差中位数约 0.04，收紧至 0.005 仅捕获真正逐像素冻帧 (diff == 0.0)

    def __init__(self, dup_after: int = 2) -> None:
        self.dup_after = int(dup_after)
        self.dup_streak = 0
        self._sig: np.ndarray | None = None
        self.last_diff = 0.0

    def _signature(self, frame: np.ndarray) -> np.ndarray:
        g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, (self.SIG, self.SIG), interpolation=cv2.INTER_AREA)

    def is_duplicate(self, frame: np.ndarray | None) -> bool:
        """输入一帧，返回是否已达到连续重复帧阈值。"""
        if frame is None:
            return True
        sig = self._signature(frame)
        if self._sig is None:
            self._sig = sig
            self.dup_streak = 0
            self.last_diff = 0.0
            return False
        diff = float(np.abs(sig.astype(np.int16) - self._sig.astype(np.int16)).mean())
        self.last_diff = diff
        if diff < self.DIFF_EPS:
            self.dup_streak += 1
        else:
            self.dup_streak = 0
            self._sig = sig
        return self.dup_streak >= self.dup_after

    def reset(self) -> None:
        """重置内部状态。"""
        self._sig = None
        self.dup_streak = 0
        self.last_diff = 0.0
