"""角色动作层 —— 自动化侧唯一按键/组合动作入口。

职责：
    1. 暴露共享 `hid_lock`（RLock），以及 `override_active`、`human_paused`、
       `override_pause_event`、`override_resume_event`、`wait_interruptible` 门控接口；
    2. 所有正常写入动作受网关守卫控制，仅应急/收尾 `release_all(bypass_override=True)` 可绕过；
    3. `hold(*names)` 任意多键组合中包含 `"left"`/`"right"` 时均同步记录 `_dir_held`；
    4. 提供原子组合短按 `combo(*names, hold_ms=...)` 与 `reset_transient_state_on_resume()`；
    5. 记录水平点按脉冲 `TapImpulse`，供 60Hz 小地图卡尔曼滤波器消费。
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

from hid.hid_box import HidBackend, InputEvent

log = logging.getLogger("bot.actions")


@dataclass
class TapImpulse:
    """一次水平点按脉冲记录（-1 左 / +1 右）。"""

    direction: int = 0
    hold_s: float = 0.0
    stamp: float = 0.0


@dataclass
class ActionStats:
    blocked_override: int = 0
    blocked_human: int = 0
    taps: int = 0
    holds: int = 0
    combos: int = 0


class CharacterActions:
    """角色动作抽象：全链路唯一 bot 侧 HID 写入入口。"""

    def __init__(
        self,
        hid: HidBackend,
        keymap: dict[str, str] | None = None,
        hid_lock: threading.RLock | None = None,
    ) -> None:
        self.hid_lock = hid_lock if hid_lock is not None else threading.RLock()
        self._hid = hid
        self.keymap = keymap or {
            "left": "left",
            "right": "right",
            "up": "up",
            "down": "down",
            "jump": "jump",
            "teleport": "teleport",
            "attack": "attack",
            "skill_1": "skill_1",
            "skill_2": "skill_2",
            "pickup": "pickup",
            "hp_pot": "hp_pot",
            "mp_pot": "mp_pot",
            "sit": "sit",
        }
        self.override_active = False
        self.override_pause_event = threading.Event()
        self.override_resume_event = threading.Event()
        self.override_resume_event.set()
        self.human_paused = False
        self.stats = ActionStats()
        self._impulse_lock = threading.Lock()
        self._impulses: list[TapImpulse] = []
        self._dir_held = 0
        self._last_facing_dir: int | None = None

    def _gate_open(self, bypass_override: bool) -> bool:
        if self.override_active and not bypass_override:
            self.stats.blocked_override += 1
            return False
        if self.human_paused and not bypass_override:
            self.stats.blocked_human += 1
            return False
        return True

    def set_human_active(self, active: bool) -> None:
        """人工介入时立即松键让位；恢复时清空瞬态。"""
        was = self.human_paused
        self.human_paused = bool(active)
        if active and not was:
            log.info("检测到人手接管，bot 立即松键让位")
            self.release_all(bypass_override=True)
        elif not active and was:
            self.reset_transient_state_on_resume()

    def set_human_paused(self, paused: bool) -> None:
        """手动接管暂停别名（等价于 set_human_active）。"""
        self.set_human_active(paused)

    def enter_override(self) -> None:
        """高优接管开始：置中断标志并全松键。"""
        self.override_active = True
        self.override_resume_event.clear()
        self.override_pause_event.set()
        self.release_all(bypass_override=True)
        log.info("override 接管开始")

    def exit_override(self) -> None:
        """高优接管结束：清理瞬态并恢复调度。"""
        self.override_active = False
        self.override_pause_event.clear()
        self.reset_transient_state_on_resume()
        self.override_resume_event.set()
        log.info("override 接管结束，bot 恢复")

    def reset_transient_state_on_resume(self) -> None:
        """恢复运行前清理残留按键、方向状态与陈旧点按脉冲。"""
        self.release_all(bypass_override=True)
        with self._impulse_lock:
            self._impulses.clear()

    def wait_interruptible(self, duration_s: float) -> bool:
        """可被 override 打断的等待；正常睡完返回 True，被打断返回 False。"""
        if duration_s <= 0:
            return True
        end = time.monotonic() + duration_s
        while True:
            remain = end - time.monotonic()
            if remain <= 0:
                return True
            if self.override_pause_event.is_set():
                return False
            time.sleep(min(remain, 0.01))

    def _map(self, name: str) -> str:
        return self.keymap.get(name, name)

    def update_keymap(self, keymap: dict[str, str]) -> None:
        """热更新按键映射表：在 hid_lock 内先全松键再替换 keymap。"""
        with self.hid_lock:
            self.release_all(bypass_override=True)
            self.keymap = dict(keymap)

    def _update_dir_from_hold(self, names: tuple[str, ...]) -> None:
        for n in names:
            if n == "left":
                self._dir_held = -1
                self._last_facing_dir = -1
            elif n == "right":
                self._dir_held = 1
                self._last_facing_dir = 1

    def hold(self, *names: str, bypass_override: bool = False) -> bool:
        """按住一个或多个键（批内原子加锁下发）。"""
        if not names:
            return True
        with self.hid_lock:
            if not self._gate_open(bypass_override):
                return False
            evs = [InputEvent("key", self._map(n), True) for n in names]
            ok = self._hid.send(evs)
            if ok:
                self.stats.holds += 1
                self._update_dir_from_hold(names)
            return ok

    def release(self, *names: str, bypass_override: bool = False) -> bool:
        """松开指定键。"""
        if not names:
            return True
        with self.hid_lock:
            if not self._gate_open(bypass_override):
                return False
            evs = [InputEvent("key", self._map(n), False) for n in names]
            ok = self._hid.send(evs)
            if ok and any(n in ("left", "right") for n in names):
                self._dir_held = 0
            return ok

    def tap(self, name: str, hold_ms: float = 30.0, bypass_override: bool = False) -> bool:
        """固定时长点按；finally 内必定松键。"""
        with self.hid_lock:
            if not self._gate_open(bypass_override):
                return False
            code = self._map(name)
            if not self._hid.press(code):
                return False
            if name == "left":
                self._last_facing_dir = -1
            elif name == "right":
                self._last_facing_dir = 1
            t0 = time.monotonic()
            ok = False
            try:
                end = t0 + hold_ms / 1000.0
                while time.monotonic() < end:
                    time.sleep(0.002)
            finally:
                if code in self._hid.held:
                    ok = self._hid.release(code)
                else:
                    ok = True
            t1 = time.monotonic()
            if ok:
                self.stats.taps += 1
                if name in ("left", "right"):
                    self._push_impulse(-1 if name == "left" else 1, t1 - t0)
            return ok

    def combo(
        self,
        *names: str,
        hold_ms: float = 30.0,
        bypass_override: bool = False,
    ) -> bool:
        """原子组合短按（如 down+jump、right+teleport），finally 内必定成组释放。"""
        if not names:
            return True
        with self.hid_lock:
            if not self._gate_open(bypass_override):
                return False
            codes = [self._map(n) for n in names]
            if not self._hid.send([InputEvent("key", c, True) for c in codes]):
                return False
            self._update_dir_from_hold(names)
            t0 = time.monotonic()
            ok = False
            try:
                end = t0 + hold_ms / 1000.0
                while time.monotonic() < end:
                    time.sleep(0.002)
            finally:
                held_now = self._hid.held
                to_release = [c for c in codes if c in held_now]
                if to_release:
                    ok = self._hid.send([InputEvent("key", c, False) for c in to_release])
                else:
                    ok = True
                if any(n in ("left", "right") for n in names):
                    self._dir_held = 0
            if ok:
                self.stats.combos += 1
            return ok

    def down_jump(
        self,
        lead_ms: float = 90.0,
        hold_ms: float = 45.0,
        bypass_override: bool = False,
    ) -> bool:
        """顺序下跳：先按住 down 进入下蹲，再按 jump 触发下跳，finally 成组安全释放。"""
        with self.hid_lock:
            if not self._gate_open(bypass_override):
                return False
            down_code = self._map("down")
            jump_code = self._map("jump")
            if not self._hid.press(down_code):
                return False
            ok = False
            try:
                t_down_end = time.monotonic() + max(0.0, float(lead_ms)) / 1000.0
                while time.monotonic() < t_down_end:
                    time.sleep(0.002)
                if not self._hid.press(jump_code):
                    return False
                t_hold_end = time.monotonic() + max(0.0, float(hold_ms)) / 1000.0
                while time.monotonic() < t_hold_end:
                    time.sleep(0.002)
            finally:
                held_now = self._hid.held
                to_release = [c for c in (jump_code, down_code) if c in held_now]
                if to_release:
                    ok = self._hid.send([InputEvent("key", c, False) for c in to_release])
                else:
                    ok = True
            if ok:
                self.stats.combos += 1
            return ok

    def release_all(self, bypass_override: bool = True) -> None:
        """应急与收尾全抬键，默认绕过 override/human 门控；幂等不抛。"""
        with self.hid_lock:
            if not bypass_override and not self._gate_open(False):
                return
            self._dir_held = 0
            self._hid.release_all()

    def close(self) -> None:
        self.release_all(bypass_override=True)
        self._hid.close()

    def _push_impulse(self, direction: int, hold_s: float) -> None:
        with self._impulse_lock:
            self._impulses.append(TapImpulse(direction, hold_s, time.monotonic()))
            if len(self._impulses) > 64:
                del self._impulses[: len(self._impulses) - 64]

    def consume_tap_impulse(self) -> list[TapImpulse]:
        with self._impulse_lock:
            out = self._impulses
            self._impulses = []
        return out

    @property
    def dir_held(self) -> int:
        return self._dir_held

    @property
    def last_facing_dir(self) -> int | None:
        hid_dir = getattr(self._hid, "last_facing_dir", None)
        if hid_dir in (-1, 1):
            return int(hid_dir)
        return self._last_facing_dir

    def record_facing_dir(self, direction: int | None) -> None:
        if direction not in (-1, 1):
            return
        d = int(direction)
        self._last_facing_dir = d
        if self._hid is not None and hasattr(self._hid, "record_facing_dir"):
            self._hid.record_facing_dir(d)

    @property
    def held_keys(self) -> frozenset[str]:
        return frozenset(self._hid.held)
