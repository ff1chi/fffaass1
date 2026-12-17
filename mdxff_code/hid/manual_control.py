"""手动透传控制 —— 将预览窗口中的鼠标与键盘事件直达被控机 HID 盒子。

要点：
    1. 支持窗口自适应缩放、letterbox 黑边反算与四边裁剪偏移映射
       （默认 `1366x768` 工作画面精确映射到 HID 逻辑屏网格）；
    2. 补全 `on_wheel(delta)` 滚轮透传与 `on_key_batch(changes)` 批量先松后按派发；
    3. `min_move_interval_s` 优化至 `0.004s`（~250 Hz），点击时强制先将待发 `move_abs` 落点；
    4. 提供独立高频键盘轮询器 `KeyboardPoller`（~200 Hz），与 UI 绘制解耦；
    5. 记录 `last_hid_dispatch_ms` 供主 UI 看板展示；退出接管一律 `release_all()`。
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Callable, Iterable

from hid.hid_box import HidBackend, InputEvent

log = logging.getLogger("bot.manual")

KEYSYMS: dict[str, int] = {
    "space": 0x20,
    "Return": 0x0D,
    "Escape": 0x1B,
    "Esc": 0x1B,
    "Tab": 0x09,
    "BackSpace": 0x08,
    "Left": 0x25,
    "Up": 0x26,
    "Right": 0x27,
    "Down": 0x28,
    "Shift_L": 0xA0,
    "Shift_R": 0xA1,
    "Control_L": 0xA2,
    "Control_R": 0xA3,
    "Alt_L": 0xA4,
    "Alt_R": 0xA5,
    "Menu": 0x5D,
    "Caps_Lock": 0x14,
    "Num_Lock": 0x90,
    "Scroll_Lock": 0x91,
    "Home": 0x24,
    "End": 0x23,
    "Prior": 0x21,
    "Page_Up": 0x21,
    "Next": 0x22,
    "Page_Down": 0x22,
    "Insert": 0x2D,
    "Delete": 0x2E,
    "Print": 0x2C,
    "Pause": 0x13,
    "minus": 0xBD,
    "equal": 0xBB,
    "bracketleft": 0xDB,
    "bracketright": 0xDD,
    "backslash": 0xDC,
    "semicolon": 0xBA,
    "apostrophe": 0xDE,
    "comma": 0xBC,
    "period": 0xBE,
    "slash": 0xBF,
    "grave": 0xC0,
    "KP_Enter": 0x0D,
    "KP_Multiply": 0x6A,
    "KP_Add": 0x6B,
    "KP_Subtract": 0x6D,
    "KP_Decimal": 0x6E,
    "KP_Divide": 0x6F,
}
for _i in range(10):
    KEYSYMS[str(_i)] = 0x30 + _i
    KEYSYMS[f"KP_{_i}"] = 0x60 + _i
for _c in range(ord("a"), ord("z") + 1):
    KEYSYMS[chr(_c)] = 0x41 + (_c - ord("a"))
for _f in range(1, 25):
    KEYSYMS[f"F{_f}"] = 0x70 + (_f - 1)


def vk_for(keysym: str) -> int | None:
    """将 keysym 名称翻译为 Windows 虚拟键码。"""
    if not keysym:
        return None
    if keysym in KEYSYMS:
        return KEYSYMS[keysym]
    low = keysym.lower()
    if len(low) == 1:
        return KEYSYMS.get(low)
    return KEYSYMS.get(keysym)


class ManualControl:
    """人工接管控制器：负责状态开关、裁剪偏移坐标反算与高速键鼠事件派发。"""

    def __init__(
        self,
        hid: HidBackend | None = None,
        game_w: int = 1366,
        game_h: int = 768,
        min_move_interval_s: float = 0.004,
        async_dispatch: bool = False,
        hid_w: int | None = None,
        hid_h: int | None = None,
        crop_left: int = 0,
        crop_top: int = 0,
        crop_right: int = 0,
    ) -> None:
        self.hid = hid
        self.async_dispatch = bool(async_dispatch)
        self._q: queue.Queue = queue.Queue(maxsize=256)
        self._pending: tuple[int, int] | None = None
        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self.game_w = int(game_w)
        self.game_h = int(game_h)
        self.crop_left = max(0, int(crop_left))
        self.crop_top = max(0, int(crop_top))
        self.crop_right = max(0, int(crop_right))
        self.hid_w = int(hid_w) if hid_w is not None else (self.game_w + self.crop_left + self.crop_right)
        self.hid_h = int(hid_h) if hid_h is not None else (self.game_h + self.crop_top)
        self.min_move_interval_s = float(min_move_interval_s)
        self.enabled = False
        self.last_pos: tuple[int, int] | None = None
        self.last_facing_dir: int | None = None
        self._t_last = 0.0
        self.stats = {
            "moves": 0,
            "clicks": 0,
            "wheels": 0,
            "keys": 0,
            "batches": 0,
            "dropped": 0,
            "unsupported": 0,
        }
        self.dispatch_ms = 0.0
        self.last_hid_dispatch_ms = 0.0
        self._d_sum = 0.0
        self._d_n = 0

    def set_game_size(
        self,
        game_w: int,
        game_h: int,
        hid_w: int | None = None,
        hid_h: int | None = None,
        crop_left: int | None = None,
        crop_top: int | None = None,
        crop_right: int | None = None,
    ) -> None:
        """动态同步工作画面尺寸与未裁剪逻辑坐标网格。"""
        gw = max(1, int(game_w))
        gh = max(1, int(game_h))
        if crop_left is not None:
            self.crop_left = max(0, int(crop_left))
        if crop_top is not None:
            self.crop_top = max(0, int(crop_top))
        if crop_right is not None:
            self.crop_right = max(0, int(crop_right))
        self.game_w = gw
        self.game_h = gh
        self.hid_w = (
            max(1, int(hid_w))
            if hid_w is not None
            else (self.game_w + self.crop_left + self.crop_right)
        )
        self.hid_h = max(1, int(hid_h)) if hid_h is not None else (self.game_h + self.crop_top)
        self.last_pos = None
        with self._lock:
            self._pending = None
        if self.hid is not None and hasattr(self.hid, "set_resolution"):
            try:
                self.hid.set_resolution(self.hid_w, self.hid_h)
            except Exception as exc:  # noqa: BLE001
                log.warning("同步 HID 分辨率 %dx%d 失败: %s", self.hid_w, self.hid_h, exc)

    # ---- 开关 ----

    def enable(self) -> bool:
        if self.hid is None or not getattr(self.hid, "opened", False):
            log.warning("接管打开失败：HID 未就绪")
            return False
        if hasattr(self.hid, "set_resolution"):
            try:
                self.hid.set_resolution(self.hid_w, self.hid_h)
            except Exception:  # noqa: BLE001
                pass
        self.enabled = True
        self.last_pos = None
        if self.async_dispatch and (self._worker is None or not self._worker.is_alive()):
            self._stop.clear()
            self._worker = threading.Thread(target=self._loop, name="manual-hid", daemon=True)
            self._worker.start()
        log.info(
            "进入手动接管（%s, frame=%dx%d, hid=%dx%d）",
            "异步发送" if self.async_dispatch else "同步发送",
            self.game_w,
            self.game_h,
            self.hid_w,
            self.hid_h,
        )
        return True

    def _exec_move_abs(self, x: int, y: int) -> bool:
        if self.hid is None:
            return False
        t0 = time.monotonic()
        ok = self.hid.move_abs(x, y)
        t1 = time.monotonic()
        self.last_hid_dispatch_ms = (t1 - t0) * 1000.0
        self._t_last = t1
        self.last_pos = (x, y)
        return ok

    def _loop(self) -> None:
        while not self._stop.is_set():
            timeout = 0.2
            with self._lock:
                has_pending = self._pending is not None
            if has_pending:
                gap = self.min_move_interval_s - (time.monotonic() - self._t_last)
                if gap > 0:
                    timeout = min(timeout, gap)
            self._wake.wait(max(0.001, timeout))
            self._wake.clear()

            with self._lock:
                pos, self._pending = self._pending, None

            items = []
            while True:
                try:
                    items.append(self._q.get_nowait())
                except queue.Empty:
                    break

            # 鼠标按下前强制先刷新最新落点，确保点击不落回旧坐标
            if pos is not None and self.hid is not None and any(it[0] == "button" for it in items):
                try:
                    self._exec_move_abs(pos[0], pos[1])
                except Exception as exc:  # noqa: BLE001
                    log.warning("异步鼠标点击前移位异常（忽略）: %s", exc)
                pos = None

            now = time.monotonic()
            for kind, a, b, t_post in items:
                self._d_sum += (now - t_post) * 1000.0
                self._d_n += 1
                if self._d_n >= 20:
                    self.dispatch_ms = self._d_sum / self._d_n
                    self._d_sum = 0.0
                    self._d_n = 0
                if self.hid is None:
                    continue
                t_call0 = time.monotonic()
                try:
                    if kind == "key":
                        self.hid.send([InputEvent("key", a, b)])
                    elif kind == "key_batch":
                        self.hid.send([InputEvent("key", code, down) for code, down in a])
                    elif kind == "button":
                        self.hid.mouse_button(a, b)
                    elif kind == "wheel":
                        self.hid.wheel(a)
                except Exception as exc:  # noqa: BLE001
                    log.warning("异步 HID 下发异常（已恢复）kind=%s: %s", kind, exc)
                self.last_hid_dispatch_ms = (time.monotonic() - t_call0) * 1000.0

            if pos is not None and self.hid is not None:
                gap = self.min_move_interval_s - (time.monotonic() - self._t_last)
                if gap > 0:
                    with self._lock:
                        if self._pending is None:
                            self._pending = pos
                else:
                    try:
                        self._exec_move_abs(pos[0], pos[1])
                    except Exception as exc:  # noqa: BLE001
                        log.warning("异步鼠标移位异常（忽略）: %s", exc)

    def _enqueue(self, kind: str, a, b) -> None:
        if self.enabled and self.async_dispatch and (self._worker is None or not self._worker.is_alive()):
            self._stop.clear()
            self._worker = threading.Thread(target=self._loop, name="manual-hid", daemon=True)
            self._worker.start()
        try:
            self._q.put_nowait((kind, a, b, time.monotonic()))
        except queue.Full:
            self.stats["dropped"] += 1
        self._wake.set()

    def disable(self) -> None:
        was_enabled = self.enabled
        self.enabled = False
        self.last_pos = None
        with self._lock:
            self._pending = None
        if self._worker is not None:
            deadline = time.monotonic() + 0.5
            while not self._q.empty() and time.monotonic() < deadline:
                time.sleep(0.005)
            self._stop.set()
            self._wake.set()
            self._worker.join(timeout=0.3)
            self._worker = None
        if self.hid is not None:
            try:
                self.hid.release_all()
            except Exception as exc:  # noqa: BLE001
                log.error("退出接管时松键失败（继续）: %s: %s", type(exc).__name__, exc)
        if was_enabled:
            log.info("退出手动接管")

    def toggle(self) -> bool:
        if self.enabled:
            self.disable()
            return False
        return self.enable()

    # ---- 坐标反算（支持 letterbox 与右侧裁剪偏移补偿） ----

    def to_game(
        self,
        px: float,
        py: float,
        scale: float = 1.0,
        content_rect: tuple[float, float, float, float] | None = None,
    ) -> tuple[int, int]:
        """将预览区域坐标反算到未裁剪的逻辑游戏坐标 `[0..hid_w-1] x [0..hid_h-1]`。"""
        if content_rect is not None:
            rx, ry, rw, rh = content_rect
            if rw > 0 and rh > 0:
                vx = int(round((float(px) - float(rx)) * self.game_w / float(rw)))
                vy = int(round((float(py) - float(ry)) * self.game_h / float(rh)))
            else:
                vx = int(round(float(px)))
                vy = int(round(float(py)))
        else:
            s = scale if scale > 0 else 1.0
            vx = int(round(float(px) / s))
            vy = int(round(float(py) / s))

        vx = min(max(vx, 0), self.game_w - 1)
        vy = min(max(vy, 0), self.game_h - 1)
        hx = min(max(vx + self.crop_left, 0), self.hid_w - 1)
        hy = min(max(vy + self.crop_top, 0), self.hid_h - 1)
        return (hx, hy)

    # ---- 事件下发 ----

    def on_motion(
        self,
        px: float,
        py: float,
        scale: float = 1.0,
        content_rect: tuple[float, float, float, float] | None = None,
    ) -> bool:
        if not self.enabled or self.hid is None:
            return False
        gx, gy = self.to_game(px, py, scale=scale, content_rect=content_rect)
        if self.async_dispatch:
            with self._lock:
                if self._pending == (gx, gy):
                    return False
                self._pending = (gx, gy)
            self._wake.set()
            self.stats["moves"] += 1
            return True
        now = time.monotonic()
        if now - self._t_last < self.min_move_interval_s:
            self.stats["dropped"] += 1
            return False
        if (gx, gy) == self.last_pos:
            return False
        ok = self._exec_move_abs(gx, gy)
        if ok:
            self.stats["moves"] += 1
        else:
            self.stats["unsupported"] += 1
        return ok

    def on_button(self, button: str, down: bool) -> bool:
        if not self.enabled or self.hid is None:
            return False
        if self.async_dispatch:
            self._enqueue("button", button, bool(down))
            if down:
                self.stats["clicks"] += 1
            return True
        t0 = time.monotonic()
        ok = self.hid.mouse_button(button, bool(down))
        self.last_hid_dispatch_ms = (time.monotonic() - t0) * 1000.0
        if ok and down:
            self.stats["clicks"] += 1
        elif not ok:
            self.stats["unsupported"] += 1
        return ok

    def on_wheel(self, delta: int) -> bool:
        """滚轮事件透传（delta > 0 向上，delta < 0 向下）。"""
        if not self.enabled or self.hid is None:
            return False
        step = int(delta)
        if step == 0:
            return False
        if self.async_dispatch:
            self._enqueue("wheel", step, None)
            self.stats["wheels"] += 1
            return True
        t0 = time.monotonic()
        ok = self.hid.wheel(step)
        self.last_hid_dispatch_ms = (time.monotonic() - t0) * 1000.0
        if ok:
            self.stats["wheels"] += 1
        else:
            self.stats["unsupported"] += 1
        return ok

    def _record_facing_from_vk(self, vk: int, down: bool) -> None:
        if not down:
            return
        code = int(vk)
        if code == 0x25:
            d = -1
        elif code == 0x27:
            d = 1
        else:
            return
        self.last_facing_dir = d
        if self.hid is not None and hasattr(self.hid, "record_facing_dir"):
            self.hid.record_facing_dir(d)

    def on_key_vk(self, vk: int, down: bool) -> bool:
        if not self.enabled or self.hid is None:
            return False
        self._record_facing_from_vk(vk, bool(down))
        code = "0x%02X" % int(vk)
        if self.async_dispatch:
            self._enqueue("key", code, bool(down))
            self.stats["keys"] += 1
            return True
        t0 = time.monotonic()
        ok = self.hid.send([InputEvent("key", code, bool(down))])
        self.last_hid_dispatch_ms = (time.monotonic() - t0) * 1000.0
        if ok:
            self.stats["keys"] += 1
        return ok

    def on_key_batch(self, changes: list[tuple[int, bool]]) -> bool:
        """批量按“先松后按”派发多键状态变化，避免换键瞬间 6KRO 冲突。"""
        if not self.enabled or self.hid is None or not changes:
            return False
        ordered = [c for c in changes if not c[1]] + [c for c in changes if c[1]]
        for vk, down in ordered:
            self._record_facing_from_vk(vk, bool(down))
        batch = [("0x%02X" % int(vk), bool(down)) for vk, down in ordered]
        if self.async_dispatch:
            self._enqueue("key_batch", batch, None)
            self.stats["keys"] += len(batch)
            self.stats["batches"] += 1
            return True
        t0 = time.monotonic()
        ok = self.hid.send([InputEvent("key", code, down) for code, down in batch])
        self.last_hid_dispatch_ms = (time.monotonic() - t0) * 1000.0
        if ok:
            self.stats["keys"] += len(batch)
            self.stats["batches"] += 1
        return ok

    def on_key(self, keysym: str, down: bool) -> bool:
        if not self.enabled or self.hid is None:
            return False
        vk = vk_for(keysym)
        if vk is None:
            self.stats["unsupported"] += 1
            return False
        self._record_facing_from_vk(vk, bool(down))
        code = "0x%02X" % vk
        if self.async_dispatch:
            self._enqueue("key", code, bool(down))
            self.stats["keys"] += 1
            return True
        t0 = time.monotonic()
        ok = self.hid.send([InputEvent("key", code, bool(down))])
        self.last_hid_dispatch_ms = (time.monotonic() - t0) * 1000.0
        if ok:
            self.stats["keys"] += 1
        return ok


class KeyboardPoller:
    """独立高频键盘轮询器（~200 Hz），与 UI 绘制帧率解耦并按先松后按批量提交。"""

    def __init__(
        self,
        mc: ManualControl,
        vks: Iterable[int],
        is_down_fn: Callable[[int], bool],
        should_poll_fn: Callable[[], bool] | None = None,
        poll_interval_s: float = 0.0045,
        on_tick_fn: Callable[[], None] | None = None,
    ) -> None:
        self._mc = mc
        self._vks = tuple(vks)
        self._is_down = is_down_fn
        self._should_poll = should_poll_fn
        self._interval = max(0.001, float(poll_interval_s))
        self._on_tick = on_tick_fn
        self._state_lock = threading.Lock()
        self._prev: dict[int, bool] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.ticks = 0

    def step(self) -> list[tuple[int, bool]]:
        """执行单次轮询并将变更按先松后按提交给 ManualControl。"""
        self.ticks += 1
        if self._on_tick is not None:
            try:
                self._on_tick()
            except Exception as exc:  # noqa: BLE001
                log.debug("键盘轮询前置回调异常（忽略）: %s", exc)

        active = self._mc.enabled and (
            self._should_poll() if self._should_poll is not None else True
        )
        if not active:
            self._prev.clear()
            return []

        changes: list[tuple[int, bool]] = []
        with self._state_lock:
            for vk in self._vks:
                down = bool(self._is_down(vk))
                was = self._prev.get(vk, False)
                if down != was:
                    self._prev[vk] = down
                    changes.append((vk, down))
        if changes:
            ordered = [c for c in changes if not c[1]] + [c for c in changes if c[1]]
            self._mc.on_key_batch(ordered)
            return ordered
        return []

    def sync_vk_state(self, vk: int, down: bool) -> None:
        """同步外部钩子已处理的按键状态，避免轮询器重复下发。"""
        with self._state_lock:
            self._prev[int(vk)] = bool(down)

    def _loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            self.step()
            interval = self._interval if self._mc.enabled else max(self._interval, 0.03)
            remain = interval - (time.monotonic() - t0)
            if remain > 0:
                self._stop.wait(remain)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="key-poller-200hz", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None
        self._prev.clear()
