"""归一化层 —— 确保任意来源在交到下游之前均为目标工作网格尺寸（默认 1366x768）。

规则：
    · 支持可选裁顶（crop_top）与裁右（crop_right），先裁剪后校验缩放；
    · 源（已扣除裁剪后的有效区域）必须大于等于目标尺寸（不放大）；
    · 宽高比相对误差超过 aspect_tol 则拒绝打开（避免画面拉伸变形）；
    · 尺寸大于目标时使用 cv2.INTER_AREA 降采样，相等则 1:1 透传不重采样。
"""
from __future__ import annotations

import logging

import numpy as np

from capture.grabber import FrameSource

log = logging.getLogger("bot.norm")

GAME_W = 1366
GAME_H = 768


class Normalizer(FrameSource):
    """封装任意 FrameSource，先执行可选裁剪再归一到指定 game_width x game_height。"""

    def __init__(
        self,
        inner: FrameSource,
        game_width: int = GAME_W,
        game_height: int = GAME_H,
        crop_top: int = 0,
        crop_right: int = 0,
        aspect_tol: float = 0.015,
        crop_left: int = 0,
        crop_bottom: int = 0,
    ) -> None:
        super().__init__()
        self._inner = inner
        self.game_width = int(game_width)
        self.game_height = int(game_height)
        self.crop_left = max(0, int(crop_left))
        self.crop_top = max(0, int(crop_top))
        self.crop_right = max(0, int(crop_right))
        self.crop_bottom = max(0, int(crop_bottom))
        self.aspect_tol = float(aspect_tol)
        self._src = (0, 0)
        self._fail = 0
        self.last_error = ""

    @property
    def inner(self) -> FrameSource:
        return self._inner

    @property
    def source_size(self) -> tuple[int, int]:
        return self._src

    @property
    def game_size(self) -> tuple[int, int]:
        return self.game_width, self.game_height

    def _check(self, w: int, h: int) -> str:
        if w <= 0 or h <= 0:
            return f"源 game 区为空 {w}x{h}"
        if self.game_width <= 0 or self.game_height <= 0:
            return f"目标尺寸非法 {self.game_width}x{self.game_height}"
        if self.crop_top + self.crop_bottom >= h:
            return f"crop_top+crop_bottom={self.crop_top + self.crop_bottom} 不小于源高 {h}"
        if self.crop_left + self.crop_right >= w:
            return f"crop_left+crop_right={self.crop_left + self.crop_right} 不小于源宽 {w}"

        ew = w - self.crop_left - self.crop_right
        eh = h - self.crop_top - self.crop_bottom
        if ew < self.game_width or eh < self.game_height:
            return (
                f"源 {w}x{h} 裁(top={self.crop_top}, right={self.crop_right}) -> "
                f"{ew}x{eh} 比目标 {self.game_width}x{self.game_height} 小，放大没有信息"
            )
        src_ar = ew / eh
        dst_ar = self.game_width / self.game_height
        if abs(src_ar - dst_ar) / dst_ar > self.aspect_tol:
            return (
                f"宽高比不符：源 {src_ar:.4f} 对目标 {dst_ar:.4f}，"
                f"偏差超过 {self.aspect_tol:.1%}，会拉伸"
            )
        return ""

    def open(self) -> bool:
        if not self._inner.open():
            self.last_error = f"内层帧源打不开：{self._inner.last_error}"
            log.error(self.last_error)
            return False
        w, h = self._inner.game_size
        err = self._check(w, h)
        if err:
            self.last_error = err
            log.error("归一化拒绝：%s", err)
            self._inner.close()
            return False
        self._src = (w, h)
        self._opened = True
        ew = w - self.crop_left - self.crop_right
        eh = h - self.crop_top - self.crop_bottom
        if (ew, eh) == (self.game_width, self.game_height):
            log.info(
                "归一化：源 %dx%d 裁(top=%d,right=%d) 后正好 %dx%d，1:1 透传不缩放",
                w,
                h,
                self.crop_top,
                self.crop_right,
                self.game_width,
                self.game_height,
            )
        else:
            log.info(
                "归一化：源 %dx%d 裁(top=%d,right=%d) -> %dx%d（INTER_AREA）",
                w,
                h,
                self.crop_top,
                self.crop_right,
                self.game_width,
                self.game_height,
            )
        return True

    def _close_raw(self) -> None:
        self._inner.close()
        self._src = (0, 0)

    def set_paused(self, paused: bool) -> None:
        self._inner.set_paused(paused)
        super().set_paused(paused)

    def cancel(self) -> None:
        self._inner.cancel()
        super().cancel()

    def _read_raw(self) -> np.ndarray | None:
        if not self._opened:
            return None
        arr = self._inner.read()
        if arr is None:
            self._fail += 1
            self.last_error = self._inner.last_error or "内层帧源未返回帧"
            return None
        sw, sh = self._src
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] != sh or arr.shape[1] != sw:
            self._fail += 1
            self.last_error = f"内层给帧尺寸不符：{arr.shape}，期望 {sh}x{sw}x3"
            return None

        if self.crop_left > 0 or self.crop_top > 0 or self.crop_right > 0 or self.crop_bottom > 0:
            end_x = sw - self.crop_right if self.crop_right > 0 else sw
            end_y = sh - self.crop_bottom if self.crop_bottom > 0 else sh
            arr = arr[self.crop_top : end_y, self.crop_left : end_x, :]

        if arr.shape[1] == self.game_width and arr.shape[0] == self.game_height:
            self._fail = 0
            return np.ascontiguousarray(arr)

        import cv2

        out = cv2.resize(
            arr,
            (self.game_width, self.game_height),
            interpolation=cv2.INTER_AREA,
        )
        if out.shape[0] != self.game_height or out.shape[1] != self.game_width:
            self._fail += 1
            self.last_error = f"缩放后尺寸不符 {out.shape}"
            return None
        self._fail = 0
        return np.ascontiguousarray(out)

    @property
    def opened(self) -> bool:
        return self._opened and self._inner.opened

    @property
    def stalled(self) -> bool:
        return self._inner.stalled

    @property
    def frozen(self) -> bool:
        return self._inner.frozen

    @property
    def reconnects(self) -> int:
        return self._inner.reconnects

    @property
    def negotiated_fourcc(self) -> str:
        return str(getattr(self._inner, "negotiated_fourcc", "-"))

    @property
    def last_raw_frame(self) -> np.ndarray | None:
        return getattr(self._inner, "last_raw_frame", None)

    @property
    def capture_fps(self) -> float:
        return self._inner.capture_fps

    @property
    def info(self) -> dict:
        inner_info = getattr(self._inner, "info", {})
        return {
            "normalizer": (
                f"{self._src[0]}x{self._src[1]} (crop_top={self.crop_top}, "
                f"crop_right={self.crop_right}) -> {self.game_width}x{self.game_height}"
            ),
            "fails": self._fail,
            "last_error": self.last_error,
            "inner": inner_info,
        }
