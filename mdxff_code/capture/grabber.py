"""帧源抽象与工厂 —— 仅支持 MS2131 硬件采集卡与离线文件测试源。

严格双机隔离边界：本模块彻底不包含任何本地窗口抓取（BitBlt/PrintWindow/WGC）
或共享内存采集分支，全部视频输入均来自外部 HDMI 采集卡或离线测试夹具。
"""
from __future__ import annotations

import logging
import os
import threading
import time
from abc import ABC, abstractmethod

import numpy as np

log = logging.getLogger("bot.capture")


class FrameSource(ABC):
    """帧源统一抽象基类。"""

    def __init__(self) -> None:
        self._paused = threading.Event()
        self._cancel = threading.Event()
        self._lock = threading.Lock()
        self._frames = 0
        self._t_first = 0.0
        self._t_last = 0.0
        self._opened = False
        self.last_error = ""

    # ---- 暂停 / 恢复 / 中止 ----

    def set_paused(self, paused: bool) -> None:
        """暂停时停止轮询与解码，但不关闭设备句柄。"""
        if paused:
            self._paused.set()
        else:
            self._paused.clear()

    def is_paused(self) -> bool:
        return self._paused.is_set()

    def cancel(self) -> None:
        """发出中止信号（用于采集线程安全退出）。"""
        self._cancel.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    # ---- 可观测状态 ----

    @property
    def capture_fps(self) -> float:
        if self.is_paused() or self._frames < 2:
            return 0.0
        dt = self._t_last - self._t_first
        if dt <= 0:
            return 0.0
        return (self._frames - 1) / dt

    @property
    def opened(self) -> bool:
        return self._opened

    @property
    def stalled(self) -> bool:
        """暂停期间不计入 stalled。"""
        return (not self._opened) and (not self.is_paused())

    @property
    def frozen(self) -> bool:
        return False

    @property
    def reconnects(self) -> int:
        return 0

    @property
    def game_size(self) -> tuple[int, int]:
        return (0, 0)

    @property
    def source_size(self) -> tuple[int, int]:
        return self.game_size

    @property
    def negotiated_fourcc(self) -> str:
        return "-"

    @property
    def last_raw_frame(self) -> np.ndarray | None:
        return None

    # ---- 生命周期 ----

    @abstractmethod
    def open(self) -> bool:
        ...

    @abstractmethod
    def _read_raw(self) -> np.ndarray | None:
        ...

    @abstractmethod
    def _close_raw(self) -> None:
        ...

    def read(self) -> np.ndarray | None:
        """读取一帧 BGR 图像。暂停或取消时直接返回 None，不触碰采集驱动。"""
        if self._cancel.is_set() or self._paused.is_set():
            return None
        with self._lock:
            frame = self._read_raw()
        if frame is None or frame.size == 0:
            return None
        now = time.monotonic()
        if self._frames == 0:
            self._t_first = now
        self._t_last = now
        self._frames += 1
        return frame

    def close(self) -> None:
        with self._lock:
            if self._opened:
                try:
                    self._close_raw()
                finally:
                    self._opened = False


def __getattr__(name: str):
    if name == "CameraSource":
        from capture.camera_source import CameraSource as _camera_source

        return _camera_source
    if name == "FrameHub":
        from capture.frame_hub import FrameHub as _frame_hub

        return _frame_hub
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class FileSource(FrameSource):
    """离线图片/视频帧源，用于无硬件单元测试与回归验证。"""

    def __init__(
        self,
        path: str,
        loop: bool = True,
        fps: float = 60.0,
        crop_top: int = 0,
        crop_right: int = 0,
        crop_left: int = 0,
        crop_bottom: int = 0,
    ) -> None:
        super().__init__()
        self.path = path
        self.loop = bool(loop)
        self.period = 1.0 / fps if fps > 0 else 0.0
        self.crop_left = max(0, int(crop_left))
        self.crop_top = max(0, int(crop_top))
        self.crop_right = max(0, int(crop_right))
        self.crop_bottom = max(0, int(crop_bottom))
        self._last_emit = 0.0
        self._cap = None
        self._still: np.ndarray | None = None
        self._last_raw_frame: np.ndarray | None = None
        self._w = 0
        self._h = 0

    @property
    def source_size(self) -> tuple[int, int]:
        return (self._w, self._h)

    @property
    def game_size(self) -> tuple[int, int]:
        return (
            max(0, self._w - self.crop_left - self.crop_right),
            max(0, self._h - self.crop_top - self.crop_bottom),
        )

    def open(self) -> bool:
        import cv2

        cv2.setNumThreads(1)
        if not self.path or not os.path.isfile(self.path):
            self.last_error = f"离线文件不存在: {self.path}"
            log.error(self.last_error)
            return False

        ext = os.path.splitext(self.path)[1].lower()
        if ext in (".png", ".jpg", ".jpeg", ".bmp"):
            buf = np.fromfile(self.path, dtype=np.uint8)
            if buf.size == 0:
                self.last_error = f"帧文件为空: {self.path}"
                log.error(self.last_error)
                return False
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is None:
                self.last_error = f"帧文件解码失败: {self.path}"
                log.error(self.last_error)
                return False
            self._still = np.ascontiguousarray(img)
            self._h, self._w = self._still.shape[:2]
        else:
            cap = cv2.VideoCapture(self.path)
            if not cap.isOpened():
                cap.release()
                self.last_error = f"视频文件打不开: {self.path}"
                log.error(self.last_error)
                return False
            self._cap = cap
            self._w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
            self._h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

        if self.crop_top + self.crop_bottom >= self._h:
            self.last_error = f"crop_top+crop_bottom={self.crop_top + self.crop_bottom} 不小于源高 {self._h}"
            self._close_raw()
            return False
        if self.crop_left + self.crop_right >= self._w:
            self.last_error = f"crop_left+crop_right={self.crop_left + self.crop_right} 不小于源宽 {self._w}"
            self._close_raw()
            return False

        self._opened = True
        log.info("离线文件源已打开: %s (%dx%d)", self.path, self._w, self._h)
        return True

    def _read_raw(self) -> np.ndarray | None:
        if self._still is not None:
            if self.period > 0:
                now = time.monotonic()
                wait = self.period - (now - self._last_emit)
                if wait > 0:
                    time.sleep(wait)
                self._last_emit = time.monotonic()
            arr = self._still
        elif self._cap is not None:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                if self.loop:
                    self._cap.set(0, 0)
                    ok, frame = self._cap.read()
                if not ok or frame is None:
                    return None
            arr = frame
        else:
            return None

        self._last_raw_frame = np.ascontiguousarray(arr)
        if self.crop_left > 0 or self.crop_top > 0 or self.crop_right > 0 or self.crop_bottom > 0:
            end_x = self._w - self.crop_right if self.crop_right > 0 else self._w
            end_y = self._h - self.crop_bottom if self.crop_bottom > 0 else self._h
            arr = arr[self.crop_top : end_y, self.crop_left : end_x, :]
        return np.ascontiguousarray(arr)

    def _close_raw(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._still = None
        self._last_raw_frame = None
        self._w = 0
        self._h = 0

    @property
    def last_raw_frame(self) -> np.ndarray | None:
        return self._last_raw_frame


class _NullSource(FrameSource):
    def open(self) -> bool:
        self.last_error = "未配置有效帧源"
        return False

    def _read_raw(self) -> np.ndarray | None:
        return None

    def _close_raw(self) -> None:
        pass


def open_source(cfg: dict) -> FrameSource:
    """按配置构建并打开帧源（仅允许 camera 与 file）。"""
    kind = str(cfg.get("type", "none")).lower()
    normalize = bool(cfg.get("normalize", True))
    src_w = int(cfg.get("src_width", 0) or 1920)
    src_h = int(cfg.get("src_height", 0) or 1080)
    game_w = int(cfg.get("game_width", 0) or 1366)
    game_h = int(cfg.get("game_height", 0) or 768)
    crop_left = int(cfg.get("crop_left", 0) or 0)
    crop_top = int(cfg.get("crop_top", 0) or 0)
    crop_right = int(cfg.get("crop_right", 0) or 0)
    crop_bottom = int(cfg.get("crop_bottom", 0) or 0)

    if kind == "camera":
        from capture.camera_source import CameraSource

        backend_opt = cfg.get("backend", cfg.get("api", "dshow"))
        src = CameraSource(
            index=cfg.get("index", 0),
            src_width=src_w,
            src_height=src_h,
            fps=float(cfg.get("fps", 0) or 60.0),
            auto_index=bool(cfg.get("auto_index", True)),
            grab_drain=int(cfg.get("grab_drain", 0) or 0),
            backend=str(backend_opt),
            fourcc=str(cfg.get("fourcc", "AUTO")),
            game_width=game_w,
            game_height=game_h,
            crop_left=crop_left,
            crop_top=crop_top,
            crop_right=crop_right,
            crop_bottom=crop_bottom,
            reconnect_after=int(cfg.get("reconnect_after", 15)),
            card_backend=cfg.get("_backend"),
        )
    elif kind == "file":
        src = FileSource(
            path=str(cfg.get("path", "")),
            loop=bool(cfg.get("loop", True)),
            fps=float(cfg.get("fps", 60.0) or 60.0),
            crop_left=crop_left,
            crop_top=crop_top,
            crop_right=crop_right,
            crop_bottom=crop_bottom,
        )
        if normalize:
            from capture.normalizer import Normalizer

            src = Normalizer(src, game_width=game_w, game_height=game_h)
    else:
        log.warning("不支持的帧源类型 %r，返回空帧源", kind)
        return _NullSource()

    if not src.open():
        log.error("帧源打开失败: %s", getattr(src, "last_error", cfg))
    return src
