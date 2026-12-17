"""HID 物理盒子后端与离线测试替身。

核心安全不变量：
    1. 所有写操作受可重入锁 `self._lock` 保护，防止多线程交错下发；
    2. 修饰键（0xA0..0xA5 / 0x10..0x12）与标准 6KRO 普通键槽位分离统计，
       避免按住组合修饰键时挤占 6 键上限；
    3. 同一批次事件强制按“先松后按”（key-up before key-down）重排，防止换键瞬间冲突；
    4. 批内部分事件失败时立即执行 `_rollback_down()` 补松已按下键并清空 `_held`；
    5. `release_all()` 幂等且不抛异常，在硬件侧执行 `M_ReleaseAllKey` 及左/中/右鼠标抬起兜底；
    6. 支持 `set_resolution(w, h)`（未裁剪逻辑分辨率）与 `reconnect()` 掉线重连。
"""
from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from hid.msdk import DEFAULT_PID, DEFAULT_VID, Msdk

log = logging.getLogger("bot.hid")

MODIFIER_VKS: frozenset[int] = frozenset(
    {0x10, 0x11, 0x12, 0x5B, 0x5C, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5}
)
MODIFIER_TO_GENERIC_VK: dict[int, int] = {
    0xA0: 0x10,
    0xA1: 0x10,
    0xA2: 0x11,
    0xA3: 0x11,
    0xA4: 0x12,
    0xA5: 0x12,
}
MODIFIER_SIBLING_VK: dict[int, int] = {
    0xA0: 0xA1,
    0xA1: 0xA0,
    0xA2: 0xA3,
    0xA3: 0xA2,
    0xA4: 0xA5,
    0xA5: 0xA4,
}
MODIFIER_NAMES: frozenset[str] = frozenset(
    {
        "shift",
        "shift_l",
        "shift_r",
        "ctrl",
        "control",
        "control_l",
        "control_r",
        "alt",
        "alt_l",
        "alt_r",
        "win",
        "win_l",
        "win_r",
        "super_l",
        "super_r",
    }
)


@dataclass(frozen=True)
class InputEvent:
    """单条 HID 输入事件。`kind` ∈ {"key", "mouse"}。"""

    kind: str
    code: str
    down: bool = True


@dataclass
class HidStats:
    sent_events: int = 0
    released: int = 0
    reconnects: int = 0
    partial_fail: int = 0
    rejected_over_limit: int = 0
    last_error: str = ""
    history: list = field(default_factory=list)


VK_TABLE: dict[str, int] = {
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "jump": 0x12,
    "teleport": 0x20,
    "attack": 0x11,
    "skill_1": 0x5A,
    "skill_2": 0x58,
    "pickup": 0x5A,
    "hp_pot": 0x31,
    "mp_pot": 0x32,
    "enter": 0x0D,
    "esc": 0x1B,
    "space": 0x20,
    "tab": 0x09,
    "shift": 0x10,
    "shift_l": 0xA0,
    "shift_r": 0xA1,
    "control_l": 0xA2,
    "control_r": 0xA3,
    "alt_l": 0xA4,
    "alt_r": 0xA5,
    "win": 0x5B,
    "win_l": 0x5B,
    "win_r": 0x5C,
    "super_l": 0x5B,
    "super_r": 0x5C,
    "apps": 0x5D,
    "menu": 0x5D,
    "capslock": 0x14,
    "caps_lock": 0x14,
    "numlock": 0x90,
    "num_lock": 0x90,
    "scrolllock": 0x91,
    "scroll_lock": 0x91,
    "pause": 0x13,
    "printscreen": 0x2C,
    "print_screen": 0x2C,
}


def _to_vk(name_or_code) -> int | None:
    if isinstance(name_or_code, int):
        return name_or_code
    s = str(name_or_code).strip()
    if not s:
        return None
    low = s.lower()
    if low in VK_TABLE:
        return VK_TABLE[low]
    try:
        return int(s, 16) if low.startswith("0x") else int(s, 10)
    except ValueError:
        return None


class HidBackend(ABC):
    """HID 后端统一抽象。"""

    MAX_SIMULTANEOUS_KEYS = 0

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._held: set[str] = set()
        self.stats = HidStats()
        self._opened = False
        self._last_facing_dir: int | None = None

    @abstractmethod
    def open(self) -> bool:
        ...

    @abstractmethod
    def _send(self, events: list[InputEvent]) -> bool:
        ...

    @abstractmethod
    def _close(self) -> None:
        ...

    def set_resolution(self, w: int, h: int) -> bool:
        """同步绝对鼠标分辨率（支持的子类覆盖）。"""
        return False

    def reconnect(self) -> bool:
        """断线重连（子类按需覆盖）。"""
        return self.opened

    def _resolve_vk(self, code: str) -> int | None:
        return _to_vk(code)

    def _is_modifier_key(self, code: str) -> bool:
        low = str(code).strip().lower()
        if low in MODIFIER_NAMES:
            return True
        vk = self._resolve_vk(code)
        return vk in MODIFIER_VKS if vk is not None else False

    def _normal_held_count(self, codes: set[str]) -> int:
        return sum(1 for c in codes if not self._is_modifier_key(c))

    def send(self, events: list[InputEvent]) -> bool:
        """加锁批量下发事件：同批按“先松后按”排序，修饰键分离计数 6KRO，失败回滚补松。"""
        if not events:
            return True
        # 稳定分区：所有松键事件排在按下事件之前，避免换键瞬间占满槽位
        ordered = [ev for ev in events if not ev.down] + [ev for ev in events if ev.down]
        with self._lock:
            would_hold = set(self._held)
            limit = self.MAX_SIMULTANEOUS_KEYS
            for ev in ordered:
                if ev.kind != "key":
                    continue
                if ev.down:
                    would_hold.add(ev.code)
                    if limit > 0 and self._normal_held_count(would_hold) > limit:
                        normal_keys = sorted(
                            c for c in would_hold if not self._is_modifier_key(c)
                        )
                        self.stats.last_error = (
                            f"普通按键超过 {limit} 键（6KRO 上限保护）: {normal_keys}"
                        )
                        self.stats.rejected_over_limit += 1
                        log.warning("拒绝下发：%s", self.stats.last_error)
                        return False
                else:
                    would_hold.discard(ev.code)
            try:
                ok = self._send(ordered)
            except Exception as exc:  # noqa: BLE001
                self.stats.last_error = f"{type(exc).__name__}: {exc}"
                log.error("HID 下发异常: %s", self.stats.last_error)
                self._rollback_down(ordered)
                return False
            if ok:
                for ev in ordered:
                    if ev.kind != "key":
                        continue
                    if ev.down:
                        self._held.add(ev.code)
                        vk = self._resolve_vk(ev.code)
                        if vk == 0x25:
                            self._last_facing_dir = -1
                        elif vk == 0x27:
                            self._last_facing_dir = 1
                    else:
                        self._held.discard(ev.code)
                self.stats.sent_events += len(ordered)
            else:
                self._rollback_down(ordered)
            return ok

    def _rollback_down(self, events: list[InputEvent]) -> None:
        """批次部分失败时补松本次按下过的键并清理 `_held`（调用方已持锁）。"""
        downs = [ev for ev in events if ev.kind == "key" and ev.down]
        if not downs:
            return
        self.stats.partial_fail += 1
        self.stats.last_error = self.stats.last_error or "partial send failure"
        try:
            self._send([InputEvent("key", ev.code, False) for ev in downs])
        except Exception as exc:  # noqa: BLE001
            log.error("回滚补松异常（继续清本地状态）: %s: %s", type(exc).__name__, exc)
        finally:
            for ev in downs:
                self._held.discard(ev.code)
            log.warning(
                "批次部分失败，已对 %d 个按下键补松: %s",
                len(downs),
                [ev.code for ev in downs],
            )

    def move_abs(self, x: int, y: int) -> bool:
        return False

    def mouse_button(self, button: str, down: bool) -> bool:
        return False

    def wheel(self, delta: int) -> bool:
        return False

    def press(self, code: str) -> bool:
        return self.send([InputEvent("key", code, True)])

    def release(self, code: str) -> bool:
        return self.send([InputEvent("key", code, False)])

    def tap(self, code: str, hold_ms: float = 30.0) -> bool:
        if not self.press(code):
            return False
        try:
            end = time.monotonic() + hold_ms / 1000.0
            while time.monotonic() < end:
                time.sleep(0.002)
        finally:
            if code in self.held:
                ok = self.release(code)
            else:
                ok = True
        return ok

    def release_all(self) -> None:
        """幂等释放所有已按住的键；绝不向外抛出异常。"""
        with self._lock:
            held = list(self._held)
            if not held:
                self._held.clear()
                return
            try:
                self._send([InputEvent("key", c, False) for c in held])
            except Exception as exc:  # noqa: BLE001
                self.stats.last_error = f"release_all: {type(exc).__name__}: {exc}"
                log.error("release_all 失败（继续清空本地状态）: %s", self.stats.last_error)
            finally:
                self._held.clear()
                self.stats.released += len(held)

    @property
    def opened(self) -> bool:
        with self._lock:
            return self._opened

    @property
    def held(self) -> set[str]:
        with self._lock:
            return set(self._held)

    @property
    def last_facing_dir(self) -> int | None:
        with self._lock:
            return self._last_facing_dir

    def record_facing_dir(self, direction: int | None) -> None:
        if direction not in (-1, 1):
            return
        with self._lock:
            self._last_facing_dir = int(direction)

    def close(self) -> None:
        self.release_all()
        with self._lock:
            if self._opened:
                try:
                    self._close()
                finally:
                    self._opened = False


class _DryMouseMixin:
    def move_abs(self, x: int, y: int) -> bool:
        self.mouse_log.append(("move", int(x), int(y)))
        return True

    def mouse_button(self, button: str, down: bool) -> bool:
        self.mouse_log.append(("button", button, bool(down)))
        return True

    def wheel(self, delta: int) -> bool:
        self.mouse_log.append(("wheel", int(delta)))
        return True


class DryRunHid(_DryMouseMixin, HidBackend):
    """空跑记录后端：记录键鼠事件但不触发真实硬件，用于离线测试。"""

    def __init__(self, echo: bool = False, game_w: int = 1360, game_h: int = 768) -> None:
        super().__init__()
        self.mouse_log: list[tuple] = []
        self.echo = echo
        self.game_w = int(game_w)
        self.game_h = int(game_h)

    def set_resolution(self, w: int, h: int) -> bool:
        self.game_w = int(w)
        self.game_h = int(h)
        return True

    def open(self) -> bool:
        self._opened = True
        log.info("DryRunHid 已就绪（不发送真实 USB HID）")
        return True

    def _send(self, events: list[InputEvent]) -> bool:
        stamp = time.monotonic()
        for ev in events:
            self.stats.history.append((stamp, ev.kind, ev.code, ev.down))
        if self.echo:
            log.info("DRYRUN send %s", [(e.kind, e.code, e.down) for e in events])
        return True

    def _close(self) -> None:
        pass


class NullHid(HidBackend):
    """影子模式：静默接收不发送真实硬件信号。"""

    def open(self) -> bool:
        self._opened = True
        log.warning("NullHid 影子模式：所有按键均不会真正下发")
        return True

    def _send(self, events: list[InputEvent]) -> bool:
        stamp = time.monotonic()
        for ev in events:
            self.stats.history.append((stamp, ev.kind, ev.code, ev.down))
        return True

    def _close(self) -> None:
        pass


class BoxHid(HidBackend):
    """易键鼠双头盒子真实 HID 后端（基于 msdk.dll）。"""

    MAX_SIMULTANEOUS_KEYS = 6
    OPEN_RETRIES = 3
    OPEN_RETRY_DELAY = 0.25

    def __init__(
        self,
        vid: str = DEFAULT_VID,
        pid: str = DEFAULT_PID,
        port: int = 1,
        dll_path: str = "",
        keymap: dict | None = None,
        scan_first: bool = True,
        dll_latency_zero: bool = True,
        game_w: int = 1360,
        game_h: int = 768,
        reconnect_after: int = 3,
        normalize_modifier_vk: bool = True,
    ) -> None:
        super().__init__()
        self.vid = vid
        self.pid = pid
        self.port = int(port)
        self.dll_path = dll_path
        self.keymap = dict(keymap or {})
        self.scan_first = bool(scan_first)
        self.dll_latency_zero = bool(dll_latency_zero)
        self.dll_latency_zeroed = False
        self.how = ""
        self._msdk: Msdk | None = None
        self.game_w = int(game_w)
        self.game_h = int(game_h)
        self._res_set = False
        self._mouse_buttons_held: set[str] = set()
        self._consec_fail = 0
        self.reconnect_after = max(0, int(reconnect_after))
        self.normalize_modifier_vk = bool(normalize_modifier_vk)
        self.report_gap_s = 0.004

    def _resolve_vk(self, code: str) -> int | None:
        return self._vk(code)

    def _open_once(self) -> tuple[bool, str]:
        try:
            msdk = Msdk(self.dll_path)
        except Exception as exc:  # noqa: BLE001
            return False, f"{type(exc).__name__}: {exc}"
        ok, how = msdk.open(
            vid=self.vid,
            pid=self.pid,
            scan_first=self.scan_first,
            port=self.port,
        )
        if not ok:
            try:
                msdk.close()
            finally:
                return False, how
        self._msdk = msdk
        self.how = how
        self._opened = True
        self._res_set = False
        self._consec_fail = 0
        if self.dll_latency_zero:
            self.dll_latency_zeroed = msdk.zero_internal_latency()
        else:
            self.dll_latency_zeroed = False
        if self.game_w > 0 and self.game_h > 0:
            self._res_set = msdk.set_resolution(self.game_w, self.game_h)
        return True, how

    def open(self) -> bool:
        last = ""
        for attempt in range(1, self.OPEN_RETRIES + 1):
            ok, msg = self._open_once()
            if ok:
                log.info(
                    "盒子已打开: %s（第 %d 次尝试）逻辑分辨率=%dx%d latency_zero=%s",
                    msg,
                    attempt,
                    self.game_w,
                    self.game_h,
                    self.dll_latency_zeroed,
                )
                return True
            last = msg
            if attempt < self.OPEN_RETRIES:
                log.warning(
                    "盒子打开失败（第 %d 次）: %s，%.2fs 后重试",
                    attempt,
                    msg,
                    self.OPEN_RETRY_DELAY,
                )
                time.sleep(self.OPEN_RETRY_DELAY)
        log.error("盒子打开失败: %s", last)
        self.stats.last_error = last
        return False

    def reconnect(self) -> bool:
        """关闭失效句柄并重新连接盒子，同时重置本地按键状态。"""
        with self._lock:
            log.warning("尝试重连盒子（VID=%s PID=%s）", self.vid, self.pid)
            if self._msdk is not None:
                try:
                    self._msdk.close()
                except Exception:  # noqa: BLE001
                    pass
                self._msdk = None
            self._opened = False
            self._held.clear()
            self._mouse_buttons_held.clear()
            self._res_set = False
            ok, msg = self._open_once()
            if ok:
                self.stats.reconnects += 1
                self.stats.last_error = ""
                log.info("盒子重连成功（累计 %d 次）: %s", self.stats.reconnects, msg)
                return True
            self.stats.last_error = f"重连失败: {msg}"
            log.error(self.stats.last_error)
            return False

    def set_resolution(self, w: int, h: int) -> bool:
        """动态同步绝对移动目标坐标系（默认未裁剪 1360x768）。"""
        with self._lock:
            self.game_w = int(w)
            self.game_h = int(h)
            self._res_set = False
            if self._msdk is not None and self._msdk.opened and self.game_w > 0 and self.game_h > 0:
                self._res_set = self._msdk.set_resolution(self.game_w, self.game_h)
                return self._res_set
            return True

    def _record_hw_result(self, ok: bool) -> None:
        if ok:
            self._consec_fail = 0
            return
        self._consec_fail += 1
        if self.reconnect_after > 0 and self._consec_fail >= self.reconnect_after:
            self.reconnect()

    def move_abs(self, x: int, y: int) -> bool:
        with self._lock:
            if self._msdk is None or not self._msdk.opened:
                return False
            if not self._res_set:
                self._res_set = self._msdk.set_resolution(self.game_w, self.game_h)
                if not self._res_set:
                    log.warning(
                        "M_ResolutionUsed(%d, %d) 失败，鼠标绝对移动暂不可用",
                        self.game_w,
                        self.game_h,
                    )
                    return False
            ok = self._msdk.move_to(int(x), int(y), absolute=True) == 0
            self._record_hw_result(ok)
            return ok

    def wheel(self, delta: int) -> bool:
        with self._lock:
            if self._msdk is None or not self._msdk.opened:
                return False
            ok = self._msdk.wheel(int(delta)) == 0
            self._record_hw_result(ok)
            return ok

    def mouse_button(self, button: str, down: bool) -> bool:
        if button not in ("left", "right", "middle"):
            return False
        with self._lock:
            if self._msdk is None or not self._msdk.opened:
                return False
            rc = self._msdk.mouse_down(button) if down else self._msdk.mouse_up(button)
            ok = rc == 0
            if ok:
                if down:
                    self._mouse_buttons_held.add(button)
                else:
                    self._mouse_buttons_held.discard(button)
            self._record_hw_result(ok)
            return ok

    def _vk(self, code: str) -> int | None:
        mapped = self.keymap.get(code, code)
        return _to_vk(mapped)

    def _wire_vk(self, vk: int) -> int:
        if self.normalize_modifier_vk and vk in MODIFIER_TO_GENERIC_VK:
            return MODIFIER_TO_GENERIC_VK[vk]
        return vk

    def _send(self, events: list[InputEvent]) -> bool:
        if self._msdk is None or not self._msdk.opened:
            return False
        ok_all = True
        keys = [ev for ev in events if ev.kind == "key"]
        releasing_vks = {self._vk(ev.code) for ev in keys if not ev.down}
        held_vks = {self._vk(c) for c in self._held}
        for i, ev in enumerate(keys):
            vk = self._vk(ev.code)
            if vk is None:
                log.error("未知键名/键码: %r", ev.code)
                ok_all = False
                continue
            wire_vk = self._wire_vk(vk)
            if not ev.down and self.normalize_modifier_vk and vk in MODIFIER_SIBLING_VK:
                sib = MODIFIER_SIBLING_VK[vk]
                if sib in held_vks and sib not in releasing_vks:
                    continue
            rc = self._msdk.key_down(wire_vk) if ev.down else self._msdk.key_up(wire_vk)
            if rc != 0:
                log.warning(
                    "盒子 %s vk=0x%02X 返回 %d（未落入 HID 队列）",
                    "down" if ev.down else "up",
                    vk,
                    rc,
                )
                ok_all = False
            if i < len(keys) - 1:
                nxt = keys[i + 1]
                if (
                    nxt.code == ev.code
                    and nxt.down == ev.down
                    and self.report_gap_s > 0.0
                ):
                    time.sleep(self.report_gap_s)
        self._record_hw_result(ok_all)
        return ok_all

    def release_all(self) -> None:
        """硬件全抬键盘并显式抬起鼠标左/中/右三键，确保零卡键。"""
        with self._lock:
            try:
                if self._msdk is not None and self._msdk.opened:
                    rc = self._msdk.release_all()
                    if rc != 0:
                        log.warning("M_ReleaseAllKey 返回 %d", rc)
                    for btn in ("left", "right", "middle"):
                        try:
                            self._msdk.mouse_up(btn)
                        except Exception:  # noqa: BLE001
                            pass
            except Exception as exc:  # noqa: BLE001
                self.stats.last_error = f"release_all: {type(exc).__name__}: {exc}"
                log.error("盒子 release_all 异常（仍清空本地状态）: %s", self.stats.last_error)
            finally:
                self._held.clear()
                self._mouse_buttons_held.clear()
                self.stats.released += 1

    def _close(self) -> None:
        if self._msdk is not None:
            self._msdk.close()
            self._msdk = None


def open_hid(cfg: dict) -> HidBackend:
    """按 config 构造并打开 HID 后端，完整透传 dll_latency_zero 与未裁剪逻辑分辨率。"""
    kind = str(cfg.get("type", "null")).lower()
    game_w = int(cfg.get("game_width", 1360) or 1360)
    game_h = int(cfg.get("game_height", 768) or 768)

    if kind == "box":
        be: HidBackend = BoxHid(
            vid=str(cfg.get("vid", DEFAULT_VID)),
            pid=str(cfg.get("pid", DEFAULT_PID)),
            port=int(cfg.get("port", 1) or 1),
            dll_path=str(cfg.get("dll_path", "")),
            keymap=cfg.get("keymap") or {},
            scan_first=bool(cfg.get("scan_first", True)),
            dll_latency_zero=bool(cfg.get("dll_latency_zero", True)),
            game_w=game_w,
            game_h=game_h,
        )
    elif kind == "dryrun":
        be = DryRunHid(
            echo=bool(cfg.get("echo", False)),
            game_w=game_w,
            game_h=game_h,
        )
    else:
        be = NullHid()

    be.open()
    return be
