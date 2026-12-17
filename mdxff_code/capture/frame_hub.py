"""常驻画面共享中枢（FrameHub）。

职责：
    - 持有单一 `FrameSource`（如 MS2131 `CameraSource` 输出的工作帧，默认 `1366x768`），
      以独立后台线程连续抓取最新帧并刷新共享快照；
    - 桌面主 UI 与 M2~M5（小地图定位、视觉推理、状态栏识别、战斗循环）均通过
      `get_latest()` / `wait_next()` / `subscribe()` 消费同一路共享画面，严禁重复打开采集卡；
    - 零队列积压（始终只保存最新 1 帧），并同步发布 `FrameStatus` 状态。
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import numpy as np

from capture.grabber import FrameSource

log = logging.getLogger("bot.hub")


@dataclass(frozen=True)
class FrameStatus:
    """共享帧中枢的实时状态快照。"""

    seq: int = 0
    timestamp: float = 0.0
    capture_fps: float = 0.0
    frozen: bool = False
    opened: bool = False
    stalled: bool = True
    paused: bool = False
    reconnects: int = 0
    last_error: str = ""
    last_read_ms: float = 0.0
    source_size: tuple[int, int] = (0, 0)
    game_size: tuple[int, int] = (0, 0)
    fourcc: str = "-"
    sharpness: float = 0.0


class FrameSubscription:
    """面向单个消费方的轻量订阅句柄，按 seq 增量等待下一帧。"""

    def __init__(self, hub: FrameHub) -> None:
        self._hub = hub
        self._last_seq = 0

    @property
    def last_seq(self) -> int:
        return self._last_seq

    def latest(self, copy: bool = False) -> tuple[np.ndarray | None, FrameStatus]:
        frame, st = self._hub.get_latest(copy=copy)
        if st.seq > self._last_seq:
            self._last_seq = st.seq
        return frame, st

    def read(
        self, timeout_s: float = 0.2, copy: bool = False
    ) -> tuple[np.ndarray | None, FrameStatus]:
        frame, st = self._hub.wait_next(self._last_seq, timeout_s=timeout_s, copy=copy)
        if st.seq > self._last_seq:
            self._last_seq = st.seq
        return frame, st


class FrameHub:
    """线程安全的单源常驻最新帧共享中枢。"""

    def __init__(self, source: FrameSource, idle_sleep_s: float = 0.002) -> None:
        self._source = source
        self._idle_sleep_s = max(0.0005, float(idle_sleep_s))
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_frame: np.ndarray | None = None
        self._latest_raw_frame: np.ndarray | None = None
        self._last_sharpness: float = 0.0
        self._status = FrameStatus(
            opened=bool(source.opened),
            stalled=bool(source.stalled),
            paused=bool(source.is_paused()),
            source_size=getattr(source, "source_size", source.game_size),
            game_size=source.game_size,
        )

    @property
    def source(self) -> FrameSource:
        return self._source

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop.is_set()

    def start(self) -> bool:
        """启动常驻采集线程（若源未打开则先打开，幂等）。"""
        if self.running:
            return True
        if not self._source.opened:
            if not self._source.open():
                with self._cond:
                    self._status = self._snapshot_status(
                        seq=self._status.seq,
                        timestamp=self._status.timestamp,
                        last_read_ms=0.0,
                    )
                return False
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name="frame-hub",
            daemon=True,
        )
        self._thread.start()
        log.info("FrameHub 常驻采集已启动 game_size=%s", self._source.game_size)
        return True

    def stop(self, close_source: bool = True) -> None:
        """停止后台线程并按需关闭底层帧源。"""
        self._stop.set()
        self._source.cancel()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if close_source:
            try:
                self._source.close()
            finally:
                with self._cond:
                    self._status = self._snapshot_status(
                        seq=self._status.seq,
                        timestamp=self._status.timestamp,
                        last_read_ms=self._status.last_read_ms,
                    )
                    self._cond.notify_all()

    def set_paused(self, paused: bool) -> None:
        """转发暂停状态至底层源，并同步刷新共享状态。"""
        self._source.set_paused(paused)
        with self._cond:
            self._status = self._snapshot_status(
                seq=self._status.seq,
                timestamp=self._status.timestamp,
                last_read_ms=self._status.last_read_ms,
            )
            self._cond.notify_all()

    def _snapshot_status(
        self, seq: int, timestamp: float, last_read_ms: float
    ) -> FrameStatus:
        return FrameStatus(
            seq=seq,
            timestamp=timestamp,
            capture_fps=float(self._source.capture_fps),
            frozen=bool(self._source.frozen),
            opened=bool(self._source.opened),
            stalled=bool(self._source.stalled),
            paused=bool(self._source.is_paused()),
            reconnects=int(getattr(self._source, "reconnects", 0)),
            last_error=str(getattr(self._source, "last_error", "")),
            last_read_ms=float(last_read_ms),
            source_size=getattr(self._source, "source_size", self._source.game_size),
            game_size=self._source.game_size,
            fourcc=str(getattr(self._source, "negotiated_fourcc", "-")),
            sharpness=round(float(self._last_sharpness), 1),
        )

    def _loop(self) -> None:
        while not self._stop.is_set() and not self._source.cancelled:
            if self._source.is_paused():
                time.sleep(0.01)
                continue
            t0 = time.monotonic()
            frame = self._source.read()
            t1 = time.monotonic()
            if frame is None:
                with self._cond:
                    self._status = self._snapshot_status(
                        seq=self._status.seq,
                        timestamp=self._status.timestamp,
                        last_read_ms=(t1 - t0) * 1000.0,
                    )
                time.sleep(self._idle_sleep_s)
                continue

            next_seq = self._status.seq + 1
            if next_seq == 1 or next_seq % 30 == 0:
                try:
                    import cv2

                    fh, fw = frame.shape[:2]
                    rw = min(320, fw)
                    rh = min(180, fh)
                    x0 = max(0, (fw - rw) // 2)
                    y0 = max(0, (fh - rh) // 2)
                    roi = frame[y0 : y0 + rh, x0 : x0 + rw]
                    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
                    self._last_sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                except Exception:  # noqa: BLE001
                    pass
            raw_frame = getattr(self._source, "last_raw_frame", None)
            if raw_frame is None:
                raw_frame = frame
            with self._cond:
                self._latest_frame = frame
                self._latest_raw_frame = raw_frame
                self._status = self._snapshot_status(
                    seq=next_seq,
                    timestamp=t1,
                    last_read_ms=(t1 - t0) * 1000.0,
                )
                self._cond.notify_all()

    def get_latest(self, copy: bool = False) -> tuple[np.ndarray | None, FrameStatus]:
        """获取最新帧与状态快照（线程安全，零队列延迟）。"""
        with self._cond:
            frame = self._latest_frame
            if copy and frame is not None:
                frame = frame.copy()
            return frame, self._status

    def get_latest_raw(self, copy: bool = False) -> tuple[np.ndarray | None, FrameStatus]:
        """获取最新未裁剪原始帧（如 1920x1080 全桌面）与状态快照。"""
        with self._cond:
            frame = self._latest_raw_frame
            if frame is None:
                frame = self._latest_frame
            if copy and frame is not None:
                frame = frame.copy()
            return frame, self._status

    def latest(self, copy: bool = False) -> tuple[np.ndarray | None, float, FrameStatus]:
        """返回 `(frame, timestamp, status)` 方便三元组拆包调用。"""
        with self._cond:
            frame = self._latest_frame
            if copy and frame is not None:
                frame = frame.copy()
            return frame, self._status.timestamp, self._status

    def wait_next(
        self,
        last_seq: int = 0,
        timeout_s: float = 0.2,
        copy: bool = False,
    ) -> tuple[np.ndarray | None, FrameStatus]:
        """阻塞等待直到 seq > last_seq 或超时，返回最新帧与状态。"""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            while (
                self._status.seq <= last_seq
                and not self._stop.is_set()
                and not self._source.cancelled
            ):
                remain = deadline - time.monotonic()
                if remain <= 0:
                    break
                self._cond.wait(timeout=remain)
            frame = self._latest_frame
            if copy and frame is not None:
                frame = frame.copy()
            return frame, self._status

    def subscribe(self) -> FrameSubscription:
        """创建独立订阅句柄。"""
        return FrameSubscription(self)

    def stats(self) -> dict:
        _, st = self.get_latest(copy=False)
        return {
            "seq": st.seq,
            "timestamp": st.timestamp,
            "capture_fps": round(st.capture_fps, 2),
            "frozen": st.frozen,
            "opened": st.opened,
            "stalled": st.stalled,
            "paused": st.paused,
            "reconnects": st.reconnects,
            "last_read_ms": round(st.last_read_ms, 2),
            "last_error": st.last_error,
            "source_size": st.source_size,
            "game_size": st.game_size,
            "fourcc": st.fourcc,
            "sharpness": st.sharpness,
        }
