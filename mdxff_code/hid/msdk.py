"""易键鼠双头盒子 msdk.dll 的 ctypes 绑定。

特性：
    - 校验 PE 架构与进程位数一致（x64 Python 加载 x64 msdk.dll）；
    - 校验导出表完整（含 M_SetParam 在内的全部键盘/鼠标/绝对移动接口）；
    - 默认支持 VID_C201&PID_0004 及多组兼容号对回退；
    - 零硬编码外来盘符路径，仅按传入 dll_path、环境变量与工作区 vendor/msdk 解析。
"""
from __future__ import annotations

import ctypes
import logging
import os
from ctypes import c_int, c_void_p

log = logging.getLogger("bot.msdk")

DEFAULT_VID = "C201"
DEFAULT_PID = "0004"
FALLBACK_PAIRS = (
    ("C201", "0004"),
    ("C216", "0102"),
    ("C201", "0002"),
    ("C201", "0003"),
    ("C212", "0209"),
)

_EXPORTS = (
    "M_Open_VidPid",
    "M_Open",
    "M_ScanAndOpen",
    "M_Close",
    "M_KeyPress2",
    "M_KeyDown2",
    "M_KeyUp2",
    "M_ReleaseAllKey",
    "M_LeftClick",
    "M_LeftDown",
    "M_LeftUp",
    "M_RightClick",
    "M_RightDown",
    "M_RightUp",
    "M_MiddleClick",
    "M_MiddleDown",
    "M_MiddleUp",
    "M_MouseWheel",
    "M_MoveTo",
    "M_ResolutionUsed",
    "M_MoveTo3_D",
    "M_SetParam",
)

# 标准 USB-HID Usage ID (Keyboard/Keypad Page 0x07) 映射表，供 M_KeyDown / M_KeyUp 兜底使用
VK_TO_HID: dict[int, int] = {
    0x08: 42,   # Backspace
    0x09: 43,   # Tab
    0x0D: 40,   # Enter
    0x10: 225,  # Shift (Left Shift)
    0x11: 224,  # Control (Left Control)
    0x12: 226,  # Alt (Left Alt)
    0x13: 72,   # Pause
    0x14: 57,   # CapsLock
    0x1B: 41,   # Escape
    0x20: 44,   # Space
    0x21: 75,   # PageUp
    0x22: 78,   # PageDown
    0x23: 77,   # End
    0x24: 74,   # Home
    0x25: 80,   # Left
    0x26: 82,   # Up
    0x27: 79,   # Right
    0x28: 81,   # Down
    0x2C: 70,   # PrintScreen
    0x2D: 73,   # Insert
    0x2E: 76,   # Delete
    0x30: 39,   # 0
    0x5B: 227,  # Left Win (Left GUI)
    0x5C: 231,  # Right Win (Right GUI)
    0x5D: 101,  # Apps / Menu
    0x60: 98,   # Numpad 0
    0x6A: 85,   # Numpad *
    0x6B: 87,   # Numpad +
    0x6D: 86,   # Numpad -
    0x6E: 99,   # Numpad .
    0x6F: 84,   # Numpad /
    0x90: 83,   # NumLock
    0x91: 71,   # ScrollLock
    0xA0: 225,  # Left Shift
    0xA1: 229,  # Right Shift
    0xA2: 224,  # Left Control
    0xA3: 228,  # Right Control
    0xA4: 226,  # Left Alt
    0xA5: 230,  # Right Alt
    0xBA: 51,   # ;:
    0xBB: 46,   # =+
    0xBC: 54,   # ,<
    0xBD: 45,   # -_
    0xBE: 55,   # .>
    0xBF: 56,   # /?
    0xC0: 53,   # `~
    0xDB: 47,   # [{
    0xDC: 49,   # \|
    0xDD: 48,   # ]}
    0xDE: 52,   # '"
}
for _i in range(9):
    VK_TO_HID[0x31 + _i] = 30 + _i  # 1..9 -> 30..38
    VK_TO_HID[0x61 + _i] = 89 + _i  # Numpad 1..9 -> 89..97
for _i in range(26):
    VK_TO_HID[0x41 + _i] = 4 + _i   # A..Z -> 4..29
for _i in range(12):
    VK_TO_HID[0x70 + _i] = 58 + _i  # F1..F12 -> 58..69
for _i in range(12):
    VK_TO_HID[0x7C + _i] = 104 + _i  # F13..F24 -> 104..115

# M_KeyDown2 / M_KeyUp2 易忽略或系统拦截的键，优先走 M_KeyDown / M_KeyUp (USB-HID Usage ID)
DIRECT_HID_VKS: frozenset[int] = frozenset(
    {
        0x13,  # Pause
        0x14,  # CapsLock
        0x2C,  # PrintScreen
        0x5B,  # Left Win
        0x5C,  # Right Win
        0x5D,  # Apps / Menu
        0x90,  # NumLock
        0x91,  # ScrollLock
    }
)


def pe_arch(path: str) -> str:
    """读取 PE 文件头判断 DLL 位数（'x64' / 'x86' / '?'）。"""
    try:
        with open(path, "rb") as f:
            f.seek(0x3C)
            pe = int.from_bytes(f.read(4), "little")
            f.seek(pe + 4)
            m = int.from_bytes(f.read(2), "little")
    except OSError:
        return "?"
    return {0x8664: "x64", 0x14C: "x86"}.get(m, "?")


def parse_vidpid(s: str) -> int | None:
    """解析十六进制或十进制 VID/PID 字符串。"""
    t = (s or "").strip()
    if not t:
        return None
    body = t[2:] if t.lower().startswith("0x") else t
    try:
        return int(body, 16)
    except ValueError:
        pass
    try:
        return int(body, 10)
    except ValueError:
        return None


def valid_handle(h) -> bool:
    """校验驱动句柄有效（非空、非 0、非 -1）。"""
    if h is None:
        return False
    v = ctypes.cast(h, ctypes.c_void_p).value if not isinstance(h, int) else h
    if not v:
        return False
    return v != 0 and v != (1 << 64) - 1 and v != -1


def find_dll(exe_dir: str = "") -> str:
    """按环境变量 -> exe_dir -> 工作区 vendor/msdk/msdk.dll 顺序查找驱动。"""
    for env_key in ("MSDK_DLL", "PAZI_MSDK"):
        env = os.environ.get(env_key, "").strip()
        if env and os.path.isfile(env):
            return env
    if exe_dir:
        p = os.path.join(exe_dir, "msdk.dll")
        if os.path.isfile(p):
            return p
    local_copy = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "vendor",
        "msdk",
        "msdk.dll",
    )
    if os.path.isfile(local_copy):
        return local_copy
    return ""


class Msdk:
    """msdk.dll 的轻量封装。构造成功即代表全部必需导出函数校验通过。"""

    LATENCY_PARAM_TYPES = (0, 2, 8, 10)

    def __init__(self, dll_path: str = "") -> None:
        resolved = dll_path.strip() if dll_path else ""
        if resolved and not os.path.isabs(resolved):
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            cand = os.path.join(root, resolved)
            if os.path.isfile(cand):
                resolved = cand
        self.path = resolved if (resolved and os.path.isfile(resolved)) else find_dll()
        if not self.path:
            raise FileNotFoundError(
                "找不到 msdk.dll（请配置 hid.dll_path、设置 MSDK_DLL 或放置到 vendor/msdk/msdk.dll）"
            )

        want = "x64" if ctypes.sizeof(c_void_p) == 8 else "x86"
        got = pe_arch(self.path)
        if got != "?" and got != want:
            raise OSError(f"msdk.dll 位数不匹配：进程是 {want}，DLL 是 {got}（{self.path}）")

        d = os.path.dirname(os.path.abspath(self.path))
        if d and hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(d)
            except OSError:
                pass

        self.dll = ctypes.WinDLL(self.path)
        missing = [name for name in _EXPORTS if not hasattr(self.dll, name)]
        if missing:
            raise AttributeError("msdk.dll 缺少导出函数: " + "/".join(missing))

        self.dll.M_Open_VidPid.restype = c_void_p
        self.dll.M_Open_VidPid.argtypes = [c_int, c_int]
        self.dll.M_Open.restype = c_void_p
        self.dll.M_Open.argtypes = [c_int]
        self.dll.M_ScanAndOpen.restype = c_void_p
        self.dll.M_ScanAndOpen.argtypes = []
        self.dll.M_Close.restype = c_int
        self.dll.M_Close.argtypes = [c_void_p]
        self.dll.M_KeyPress2.restype = c_int
        self.dll.M_KeyPress2.argtypes = [c_void_p, c_int, c_int]
        self.dll.M_KeyDown2.restype = c_int
        self.dll.M_KeyDown2.argtypes = [c_void_p, c_int]
        self.dll.M_KeyUp2.restype = c_int
        self.dll.M_KeyUp2.argtypes = [c_void_p, c_int]
        for nm, argtypes in (
            ("M_KeyPress", [c_void_p, c_int, c_int]),
            ("M_KeyDown", [c_void_p, c_int]),
            ("M_KeyUp", [c_void_p, c_int]),
        ):
            if hasattr(self.dll, nm):
                fn = getattr(self.dll, nm)
                fn.restype = c_int
                fn.argtypes = argtypes
        self.dll.M_ReleaseAllKey.restype = c_int
        self.dll.M_ReleaseAllKey.argtypes = [c_void_p]
        for nm in ("M_LeftClick", "M_RightClick", "M_MiddleClick"):
            fn = getattr(self.dll, nm)
            fn.restype = c_int
            fn.argtypes = [c_void_p, c_int]
        self.dll.M_MouseWheel.restype = c_int
        self.dll.M_MouseWheel.argtypes = [c_void_p, c_int]
        for nm in (
            "M_LeftDown",
            "M_LeftUp",
            "M_RightDown",
            "M_RightUp",
            "M_MiddleDown",
            "M_MiddleUp",
        ):
            fn = getattr(self.dll, nm)
            fn.restype = c_int
            fn.argtypes = [c_void_p]
        self.dll.M_MoveTo.restype = c_int
        self.dll.M_MoveTo.argtypes = [c_void_p, c_int, c_int]
        for nm in ("M_GetCurrMousePosX", "M_GetCurrMousePosY"):
            if hasattr(self.dll, nm):
                fn = getattr(self.dll, nm)
                fn.restype = c_int
                fn.argtypes = [c_void_p]
        if hasattr(self.dll, "M_ResetMousePos"):
            self.dll.M_ResetMousePos.restype = c_int
            self.dll.M_ResetMousePos.argtypes = [c_void_p]
        self.dll.M_ResolutionUsed.restype = c_int
        self.dll.M_ResolutionUsed.argtypes = [c_void_p, c_int, c_int]
        self.dll.M_MoveTo3_D.restype = c_int
        self.dll.M_MoveTo3_D.argtypes = [c_void_p, c_int, c_int]
        self.dll.M_SetParam.restype = c_int
        self.dll.M_SetParam.argtypes = [c_void_p, c_int, c_int, c_int]

        log.info("msdk.dll 已加载: %s", self.path)
        self._h = None

    def open(
        self,
        vid: str = "",
        pid: str = "",
        scan_first: bool = True,
        port: int = 1,
    ) -> tuple[bool, str]:
        """打开盒子，优先按显式 VID/PID，否则依次尝试扫描与候补号对。"""
        if valid_handle(self._h):
            return True, "已打开"

        if vid.strip() and pid.strip():
            v = parse_vidpid(vid)
            p = parse_vidpid(pid)
            if v is None or p is None:
                return False, f"VID/PID 解析失败: {vid}/{pid}"
            h = self.dll.M_Open_VidPid(v, p)
            if valid_handle(h):
                self._h = h
                return True, f"按指定 VID/PID {vid}:{pid}"
            return False, f"指定盒子打不开（{vid}:{pid}）"

        if scan_first:
            h = self.dll.M_ScanAndOpen()
            if valid_handle(h):
                self._h = h
                return True, "HID 扫描"

        for fv, fp in FALLBACK_PAIRS:
            v = parse_vidpid(fv)
            p = parse_vidpid(fp)
            if v is None or p is None:
                continue
            h = self.dll.M_Open_VidPid(v, p)
            if valid_handle(h):
                self._h = h
                return True, f"按候补 VID/PID {fv}:{fp}"

        h = self.dll.M_Open(int(port))
        if valid_handle(h):
            self._h = h
            return True, f"按端口 {port}"

        return False, "盒子打不开（未插入、HID 服务未就绪或 VID/PID 不匹配）"

    def zero_internal_latency(self) -> bool:
        """将 DLL 内部拟人延时参数归零（ParamType 0/2/8/10）。"""
        if not valid_handle(self._h):
            return False
        ok = False
        for ptype in self.LATENCY_PARAM_TYPES:
            try:
                rc = int(self.dll.M_SetParam(self._h, int(ptype), 0, 0))
            except Exception:  # noqa: BLE001
                continue
            if rc == 0:
                ok = True
        return ok

    # ---- 键盘 ----

    def key_down(self, vk: int) -> int:
        if not valid_handle(self._h):
            return -1
        code = int(vk)
        hid_code = VK_TO_HID.get(code)
        if code in DIRECT_HID_VKS and hid_code is not None and hasattr(self.dll, "M_KeyDown"):
            return int(self.dll.M_KeyDown(self._h, hid_code))
        rc = int(self.dll.M_KeyDown2(self._h, code))
        if rc != 0 and hid_code is not None and hasattr(self.dll, "M_KeyDown"):
            return int(self.dll.M_KeyDown(self._h, hid_code))
        return rc

    def key_up(self, vk: int) -> int:
        if not valid_handle(self._h):
            return -1
        code = int(vk)
        hid_code = VK_TO_HID.get(code)
        if code in DIRECT_HID_VKS and hid_code is not None and hasattr(self.dll, "M_KeyUp"):
            return int(self.dll.M_KeyUp(self._h, hid_code))
        rc = int(self.dll.M_KeyUp2(self._h, code))
        if rc != 0 and hid_code is not None and hasattr(self.dll, "M_KeyUp"):
            return int(self.dll.M_KeyUp(self._h, hid_code))
        return rc

    def release_all(self) -> int:
        if not valid_handle(self._h):
            return -1
        return int(self.dll.M_ReleaseAllKey(self._h))

    # ---- 鼠标 ----

    def wheel(self, n: int) -> int:
        if not valid_handle(self._h):
            return -1
        return int(self.dll.M_MouseWheel(self._h, int(n)))

    def mouse_down(self, button: str) -> int:
        fn = {
            "left": "M_LeftDown",
            "right": "M_RightDown",
            "middle": "M_MiddleDown",
        }.get(button)
        if fn is None or not valid_handle(self._h):
            return -1
        return int(getattr(self.dll, fn)(self._h))

    def mouse_up(self, button: str) -> int:
        fn = {
            "left": "M_LeftUp",
            "right": "M_RightUp",
            "middle": "M_MiddleUp",
        }.get(button)
        if fn is None or not valid_handle(self._h):
            return -1
        return int(getattr(self.dll, fn)(self._h))

    def set_resolution(self, w: int, h: int) -> bool:
        """设置绝对鼠标移动坐标网格（M_MoveTo3_D 必须先调用）。"""
        if not valid_handle(self._h):
            return False
        return int(self.dll.M_ResolutionUsed(self._h, int(w), int(h))) == 0

    def move_to(self, x: int, y: int, absolute: bool = True) -> int:
        if not valid_handle(self._h):
            return -1
        fn = self.dll.M_MoveTo3_D if absolute else self.dll.M_MoveTo
        return int(fn(self._h, int(x), int(y)))

    # ---- 关闭 ----

    def close(self) -> None:
        if valid_handle(self._h):
            try:
                self.release_all()
            finally:
                self.dll.M_Close(self._h)
                self._h = None

    @property
    def opened(self) -> bool:
        return valid_handle(self._h)
