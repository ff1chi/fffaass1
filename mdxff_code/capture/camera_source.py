"""MS2131 USB3 采集卡帧源。

职责：
    1. 支持 DirectShow (`dshow`) / MediaFoundation (`msmf`) 与可配置 FOURCC
       (`YUY2` / `MJPG` / `NV12` / `AUTO`)；
    2. 支持 `crop_left` / `crop_top` / `crop_right` / `crop_bottom` 四边裁剪
       （默认 `1920x1080` 采集并支持裁出 `1366x768` 游戏窗口，需要缩小时统一用 `cv2.INTER_AREA`）；
    3. `_probe_live()` 仅用于剔除无法出帧或纯单色黑屏的失效设备索引，绝不因正常
       静态登录画面误判死设备并切走索引；
    4. 连续读帧失败达到 `reconnect_after` 阈值时自动释放并重连采集卡，同时维护
       `frozen` 冻帧状态标志。
"""
from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod

import numpy as np

from capture.grabber import FrameSource

log = logging.getLogger("bot.camera")

DEFAULT_SRC_W = 1920
DEFAULT_SRC_H = 1080
DEFAULT_FPS = 60.0
DEFAULT_FOURCC = "YUY2"

GAME_W = 1366
GAME_H = 768


class CardBackend(ABC):
    """把 cv2.VideoCapture 封装成可替换后端，确保单元测试零真实硬件访问。"""

    @abstractmethod
    def open(
        self, index: int | str, width: int, height: int, fps: float
    ) -> tuple[int, int] | None:
        ...

    @abstractmethod
    def read(self) -> np.ndarray | None:
        ...

    def grab_only(self) -> bool:
        """从驱动队列抓走一帧但不解码，用于可选排空积压。"""
        return False

    @abstractmethod
    def release(self) -> None:
        ...


class DsCardBackend(CardBackend):
    """基于 OpenCV DirectShow / MSMF 的真实采集卡后端。"""

    def __init__(self, api: str = "dshow", fourcc: str = DEFAULT_FOURCC) -> None:
        self._cap = None
        self.api = (api or "dshow").lower()
        self.fourcc = (fourcc or DEFAULT_FOURCC).upper()
        self.negotiated_fourcc = "-"
        self.negotiated_fps = 0.0

    @staticmethod
    def _decode_fourcc(val: float) -> str:
        iv = int(val)
        txt = "".join(chr((iv >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00")
        return txt or "-"

    def open(
        self, index: int | str, width: int, height: int, fps: float
    ) -> tuple[int, int] | None:
        import cv2

        cv2.setNumThreads(1)
        backend_id = cv2.CAP_MSMF if self.api == "msmf" else cv2.CAP_DSHOW
        cap = cv2.VideoCapture(index, backend_id)
        if not cap.isOpened() and self.api == "msmf":
            log.warning("MSMF 打不开 index=%r，回退 DirectShow", index)
            cap.release()
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            return None

        if self.fourcc and self.fourcc != "AUTO" and len(self.fourcc) == 4:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        if width > 0 and height > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        if fps > 0:
            cap.set(cv2.CAP_PROP_FPS, float(fps))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._cap = cap
        aw = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        ah = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.negotiated_fourcc = self._decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))
        self.negotiated_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if (
            self.fourcc not in ("", "AUTO")
            and self.negotiated_fourcc != "-"
            and self.negotiated_fourcc.upper() != self.fourcc.upper()
        ):
            log.warning(
                "采集卡请求 FOURCC=%s，但驱动实际协商为 %s（若回退 MJPG 会导致画面压缩发糊）",
                self.fourcc,
                self.negotiated_fourcc,
            )
        return aw, ah

    def grab_only(self) -> bool:
        if self._cap is None:
            return False
        return bool(self._cap.grab())

    def read(self) -> np.ndarray | None:
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        return frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class CameraSource(FrameSource):
    """采集卡帧源：支持 crop_top/crop_right 裁剪、尺寸校验与 INTER_AREA 降采样。"""

    def __init__(
        self,
        index: int | str = 0,
        src_width: int = DEFAULT_SRC_W,
        src_height: int = DEFAULT_SRC_H,
        fps: float = DEFAULT_FPS,
        game_width: int = GAME_W,
        game_height: int = GAME_H,
        crop_top: int = 0,
        crop_right: int | None = None,
        crop_left: int = 0,
        crop_bottom: int = 0,
        aspect_tol: float = 0.015,
        auto_index: bool = True,
        frozen_after: int = 15,
        probe_frames: int = 5,
        probe_gap_s: float = 0.04,
        grab_drain: int = 0,
        backend: str | CardBackend = "dshow",
        api: str | None = None,
        fourcc: str = DEFAULT_FOURCC,
        reconnect_after: int = 15,
        card_backend: CardBackend | None = None,
    ) -> None:
        super().__init__()
        self.index = index
        self.src_width = int(src_width)
        self.src_height = int(src_height)
        self.fps_req = float(fps)
        self.game_width = int(game_width)
        self.game_height = int(game_height)
        self.crop_left = int(crop_left)
        self.crop_top = int(crop_top)
        self.crop_right = 0 if crop_right is None else int(crop_right)
        self.crop_bottom = int(crop_bottom)
        self.aspect_tol = float(aspect_tol)
        self.auto_index = bool(auto_index)
        self.probe_frames = int(probe_frames)
        self.probe_gap_s = float(probe_gap_s)
        self.grab_drain = max(0, int(grab_drain))
        self.reconnect_after = max(0, int(reconnect_after))
        self.fourcc = (fourcc or DEFAULT_FOURCC).upper()

        injected: CardBackend | None = card_backend
        api_name = api
        if isinstance(backend, CardBackend):
            injected = backend
        elif isinstance(backend, str) and api_name is None:
            api_name = backend
        self.api = (api_name or "dshow").lower()
        self._b: CardBackend = (
            injected if injected is not None else DsCardBackend(self.api, self.fourcc)
        )

        self._index_used: int | str = index
        self._sw = 0
        self._sh = 0
        self._fail = 0
        self._reconnects = 0
        self.last_error = ""
        self._last_sig: int | None = None
        self._same_run = 0
        self._frozen = False
        self._last_raw_frame: np.ndarray | None = None
        self.frozen_after = max(1, int(frozen_after))

    # ---- 尺寸与状态 ----

    @staticmethod
    def _aspect(w: int, h: int) -> float:
        return float(w) / float(h) if h > 0 else 0.0

    def _check_contract(self, w: int, h: int) -> str:
        if w <= 0 or h <= 0:
            return f"采集卡给出空尺寸 {w}x{h}"
        if self.game_width <= 0 or self.game_height <= 0:
            return f"game 尺寸非法 {self.game_width}x{self.game_height}"
        if self.src_width > 0 and w != self.src_width:
            return f"采集卡没有按请求出帧：宽期望 {self.src_width}，实际 {w}"
        if self.src_height > 0 and h != self.src_height:
            return f"采集卡没有按请求出帧：高期望 {self.src_height}，实际 {h}"
        if self.crop_left < 0:
            return f"crop_left 不能为负：{self.crop_left}"
        if self.crop_top < 0:
            return f"crop_top 不能为负：{self.crop_top}"
        if self.crop_right < 0:
            return f"crop_right 不能为负：{self.crop_right}"
        if self.crop_bottom < 0:
            return f"crop_bottom 不能为负：{self.crop_bottom}"
        if self.crop_top + self.crop_bottom >= h:
            return f"crop_top+crop_bottom={self.crop_top + self.crop_bottom} 不小于源高 {h}"
        if self.crop_left + self.crop_right >= w:
            return f"crop_left+crop_right={self.crop_left + self.crop_right} 不小于源宽 {w}"

        eff_w = w - self.crop_left - self.crop_right
        eff_h = h - self.crop_top - self.crop_bottom
        if eff_w < self.game_width or eff_h < self.game_height:
            return (
                f"源 {w}x{h} 裁(l={self.crop_left},t={self.crop_top},r={self.crop_right},b={self.crop_bottom}) -> "
                f"{eff_w}x{eff_h} 比 game {self.game_width}x{self.game_height} 还小，放大没有信息"
            )
        src_ar = self._aspect(eff_w, eff_h)
        dst_ar = self._aspect(self.game_width, self.game_height)
        if dst_ar <= 0 or abs(src_ar - dst_ar) / dst_ar > self.aspect_tol:
            return (
                f"宽高比不符：源 {src_ar:.4f} 对 game {dst_ar:.4f}，"
                f"偏差超过 {self.aspect_tol:.1%}，会拉伸"
            )
        return ""

    def set_crop(
        self,
        left: int | None = None,
        top: int | None = None,
        right: int | None = None,
        bottom: int | None = None,
    ) -> tuple[int, int, int, int]:
        """线程安全热更新四边裁剪像素（`is not None` 判空，0 值合法不丢失）。"""
        with self._lock:
            new_l = self.crop_left if left is None else max(0, int(left))
            new_t = self.crop_top if top is None else max(0, int(top))
            new_r = self.crop_right if right is None else max(0, int(right))
            new_b = self.crop_bottom if bottom is None else max(0, int(bottom))
            if self._sw > 0 and self._sh > 0:
                if new_l + new_r >= self._sw or new_t + new_b >= self._sh:
                    raise ValueError(
                        f"裁剪超出源尺寸 {self._sw}x{self._sh}: "
                        f"l={new_l}, t={new_t}, r={new_r}, b={new_b}"
                    )
            self.crop_left = new_l
            self.crop_top = new_t
            self.crop_right = new_r
            self.crop_bottom = new_b
            return (self.crop_left, self.crop_top, self.crop_right, self.crop_bottom)

    @property
    def game_size(self) -> tuple[int, int]:
        return self.game_width, self.game_height

    @property
    def source_size(self) -> tuple[int, int]:
        return self._sw, self._sh

    @property
    def frozen(self) -> bool:
        return self._frozen

    @property
    def reconnects(self) -> int:
        return self._reconnects

    # ---- 活帧与信号探测 ----

    def _probe_live(self) -> tuple[bool, bool]:
        """区分坏索引/无信号与有信号（含正常静态登录/桌面画面）。"""
        prev: int | None = None
        got_any = False
        textured = False
        for _ in range(max(1, self.probe_frames)):
            f = self._b.read()
            if f is None or getattr(f, "size", 0) == 0:
                if self.probe_gap_s > 0:
                    time.sleep(self.probe_gap_s)
                continue
            got_any = True
            sample = f[::8, ::8]
            sig = int(sample.astype(np.int32).sum())
            if float(sample.std()) > 1.5:
                textured = True
            if prev is not None and sig != prev:
                return True, True
            prev = sig
            if self.probe_gap_s > 0:
                time.sleep(self.probe_gap_s)
        return got_any, (got_any and textured)

    def _try_open(self, index: int | str):
        got = self._b.open(index, self.src_width, self.src_height, self.fps_req)
        if got is None:
            return None
        w, h = int(got[0]), int(got[1])
        err = self._check_contract(w, h)
        if err:
            self._b.release()
            return (err, w, h, False, False)
        has_frames, live = self._probe_live()
        if not has_frames:
            self._b.release()
            return ("采集卡能打开但读不出任何帧", w, h, False, False)
        return ("", w, h, has_frames, live)

    def open(self) -> bool:
        self._index_used = self.index
        self._frozen = False
        self._same_run = 0
        self._last_sig = None

        got = self._try_open(self.index)
        need_alt = got is None or bool(got[0]) or (not got[4])
        if need_alt and self.auto_index and isinstance(self.index, int):
            dead_fallback = got if (got is not None and not got[0] and got[3]) else None
            fallback_idx = self.index
            for alt in range(0, max(8, (self.index or 0) + 4)):
                if alt == self.index:
                    continue
                r = self._try_open(alt)
                if r is None or r[0]:
                    continue
                if not r[4]:
                    if dead_fallback is None:
                        dead_fallback = (r[0], r[1], r[2], r[3], r[4])
                        fallback_idx = alt
                    self._b.release()
                    continue
                log.warning(
                    "采集卡 index=%r 不可用，自动切换为 index=%d",
                    self.index,
                    alt,
                )
                self._index_used = alt
                got = r
                break
            else:
                if dead_fallback is not None:
                    if self._index_used != fallback_idx:
                        self._b.release()
                        reopen = self._try_open(fallback_idx)
                        if reopen is not None and not reopen[0]:
                            self._index_used = fallback_idx
                            got = reopen
                    self.last_error = (
                        "所有可用采集卡索引均无动态活帧（可能源画面为纯单色或断信号）"
                    )
                    log.warning(self.last_error)
                    if got is None or got[0]:
                        got = dead_fallback

        if got is None:
            self.last_error = f"采集卡打不开: index={self.index!r}"
            log.error(self.last_error)
            return False

        err, w, h, _has_frames, live = got
        if err:
            self.last_error = err
            log.error("采集卡 index=%r %s", self._index_used, err)
            self._b.release()
            return False

        self._sw, self._sh = w, h
        self._opened = True
        self._fail = 0
        if not live:
            self._frozen = True
            log.warning("采集卡打开但画面呈纯单色静止（可能无信号输入）")
        log.info(
            "采集卡已打开 index=%r api=%s fourcc=%s 源=%dx%d 裁(top=%d,right=%d) -> game=%dx%d",
            self._index_used,
            self.api,
            getattr(self._b, "negotiated_fourcc", self.fourcc),
            w,
            h,
            self.crop_top,
            self.crop_right,
            self.game_width,
            self.game_height,
        )
        return True

    def _reconnect(self) -> bool:
        """连续读帧失败后尝试释放并重连设备。"""
        log.warning(
            "采集卡连续失败 %d 次，尝试重连 index=%r",
            self._fail,
            self._index_used,
        )
        try:
            self._b.release()
        except Exception as exc:  # noqa: BLE001
            log.debug("重连释放旧句柄异常（忽略）: %s", exc)
        got = self._b.open(
            self._index_used, self.src_width, self.src_height, self.fps_req
        )
        if got is None:
            self.last_error = f"采集卡重连失败: index={self._index_used!r}"
            return False
        w, h = int(got[0]), int(got[1])
        err = self._check_contract(w, h)
        if err:
            self._b.release()
            self.last_error = f"采集卡重连尺寸校验失败: {err}"
            return False
        self._sw, self._sh = w, h
        self._fail = 0
        self._reconnects += 1
        self.last_error = ""
        log.info(
            "采集卡重连成功（累计 %d 次）index=%r %dx%d",
            self._reconnects,
            self._index_used,
            w,
            h,
        )
        return True

    def _close_raw(self) -> None:
        self._b.release()
        self._sw = 0
        self._sh = 0
        self._last_raw_frame = None

    @property
    def last_raw_frame(self) -> np.ndarray | None:
        return self._last_raw_frame

    # ---- 读帧 ----

    def _on_read_failure(self, msg: str) -> np.ndarray | None:
        self._fail += 1
        self.last_error = msg
        if self._fail % 30 == 1:
            log.warning("%s（第 %d 次）", msg, self._fail)
        if self.reconnect_after > 0 and self._fail >= self.reconnect_after:
            if self._reconnect():
                arr = self._b.read()
                if arr is not None and arr.ndim == 3 and arr.shape[2] == 3:
                    return self._process_frame(arr)
        return None

    def _process_frame(self, arr: np.ndarray) -> np.ndarray | None:
        if arr.shape[0] != self._sh or arr.shape[1] != self._sw:
            return self._on_read_failure(
                f"抓帧尺寸不符：拿到 {arr.shape[1]}x{arr.shape[0]}，期望 {self._sw}x{self._sh}"
            )

        import cv2

        self._last_raw_frame = np.ascontiguousarray(arr)
        if self.crop_left > 0 or self.crop_top > 0 or self.crop_right > 0 or self.crop_bottom > 0:
            end_x = self._sw - self.crop_right if self.crop_right > 0 else self._sw
            end_y = self._sh - self.crop_bottom if self.crop_bottom > 0 else self._sh
            arr = arr[self.crop_top : end_y, self.crop_left : end_x, :]

        if arr.shape[1] != self.game_width or arr.shape[0] != self.game_height:
            arr = cv2.resize(
                arr,
                (self.game_width, self.game_height),
                interpolation=cv2.INTER_AREA,
            )

        if arr.shape[0] != self.game_height or arr.shape[1] != self.game_width:
            self._fail += 1
            self.last_error = (
                f"缩放后尺寸不符：{arr.shape[1]}x{arr.shape[0]}，期望 {self.game_width}x{self.game_height}"
            )
            return None

        self._fail = 0
        self.last_error = ""
        self._update_freeze(arr)
        return np.ascontiguousarray(arr)

    def _read_raw(self) -> np.ndarray | None:
        if not self._opened:
            return None
        for _ in range(self.grab_drain):
            if not self._b.grab_only():
                break
        arr = self._b.read()
        if arr is None:
            return self._on_read_failure("采集卡读帧失败（拔线或设备被占用）")
        if arr.ndim != 3 or arr.shape[2] != 3:
            return self._on_read_failure(f"读到的不是 BGR 三通道：shape={arr.shape}")
        return self._process_frame(arr)

    def _update_freeze(self, arr: np.ndarray) -> None:
        """基于 32x32 缩略图签名监测冻帧。"""
        import cv2

        small = cv2.resize(arr, (32, 32), interpolation=cv2.INTER_AREA)
        sig = int(small.astype(np.int64).sum() * 2654435761 % (1 << 61))
        if sig == self._last_sig:
            self._same_run += 1
            if not self._frozen and self._same_run >= self.frozen_after:
                self._frozen = True
                log.warning(
                    "采集卡冻帧：连续 %d 帧完全相同（HDMI 断信号或源画面静止）",
                    self._same_run,
                )
        else:
            if self._frozen:
                log.info("采集卡画面恢复（连续相同 %d 帧后变化）", self._same_run)
            self._last_sig = sig
            self._same_run = 0
            self._frozen = False

    # ---- 诊断信息 ----

    @property
    def negotiated_fourcc(self) -> str:
        return str(getattr(self._b, "negotiated_fourcc", self.fourcc))

    @property
    def info(self) -> dict:
        return {
            "index": self._index_used,
            "auto_index": self.auto_index,
            "source": f"{self._sw}x{self._sh}",
            "game": f"{self.game_width}x{self.game_height}",
            "crop_left": self.crop_left,
            "crop_top": self.crop_top,
            "crop_right": self.crop_right,
            "crop_bottom": self.crop_bottom,
            "fps_requested": self.fps_req,
            "fps_measured": round(self.capture_fps, 1),
            "fails": self._fail,
            "reconnects": self._reconnects,
            "last_error": self.last_error,
            "api": self.api,
            "fourcc": self.negotiated_fourcc,
            "fourcc_requested": self.fourcc,
            "grab_drain": self.grab_drain,
            "frozen": self._frozen,
            "same_run": self._same_run,
            "opened": self._opened,
        }
