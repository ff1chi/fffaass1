"""经过严格校验的配置基础设施；加载配置本身绝不打开任何硬件设备。

所有相对资源路径均相对于工作区根目录解析，而非进程当前工作目录。
M1B 阶段已一次性兼容读取可选配置段（latency / cw_server / map_data /
navigation / vision / combat / status_bar / dot），确保后续里程碑无需改动本文件。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = WORKSPACE_ROOT / "config" / "bot_config.json"

PATH_KEYS = {
    "map_dir",
    "map_index",
    "ui_template",
    "ui_corner_template",
    "weights",
    "model_meta",
}

REQUIRED_SECTIONS = {"schema_version", "mode", "capture", "hid", "paths", "rates"}
OPTIONAL_SECTIONS = {
    "dot",
    "latency",
    "cw_server",
    "map_data",
    "navigation",
    "vision",
    "combat",
    "status_bar",
}
ALLOWED_SECTIONS = REQUIRED_SECTIONS | OPTIONAL_SECTIONS

ALLOWED_CAPTURE_TYPES = {"camera", "file"}
ALLOWED_CAMERA_BACKENDS = {"dshow", "msmf"}
ALLOWED_FOURCCS = {"YUY2", "MJPG", "NV12", "AUTO"}
ALLOWED_HID_TYPES = {"box", "dryrun", "null"}

DEFAULT_HID_VID = "C201"
DEFAULT_HID_PID = "0004"
DEFAULT_HID_DLL = "vendor/msdk/msdk.dll"


def _require_keys(obj: Any, required: set[str], allowed: set[str], label: str) -> None:
    if not isinstance(obj, dict):
        raise ValueError(f"{label}: expected object")
    missing = required - set(obj)
    extra = set(obj) - allowed
    if missing or extra:
        raise ValueError(f"{label}: missing={sorted(missing)} extra={sorted(extra)}")


def _exact_object(obj: Any, keys: set[str], label: str) -> None:
    if not isinstance(obj, dict) or set(obj) != set(keys):
        raise ValueError(f"{label}: expected exactly {sorted(keys)}")


def _integer(value: Any, minimum: int, label: str) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label}: expected integer >= {minimum}")
    return value


def _bool(value: Any, label: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{label}: expected bool")
    return value


def _finite_number(
    value: Any,
    label: str,
    gt: float | None = None,
    ge: float | None = None,
    le: float | None = None,
) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise ValueError(f"{label}: expected finite number")
    num = float(value)
    if gt is not None and not (num > gt):
        raise ValueError(f"{label}: expected > {gt}")
    if ge is not None and not (num >= ge):
        raise ValueError(f"{label}: expected >= {ge}")
    if le is not None and not (num <= le):
        raise ValueError(f"{label}: expected <= {le}")
    return num


def _text(value: Any, label: str, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or "\x00" in value or (not allow_empty and not value.strip()):
        raise ValueError(f"{label}: invalid text")
    return value


def _validate_capture(cap: Any) -> None:
    if not isinstance(cap, dict) or "type" not in cap:
        raise ValueError("capture: expected object with a type")
    kind = cap["type"]
    if not isinstance(kind, str) or kind not in ALLOWED_CAPTURE_TYPES:
        raise ValueError("capture.type: expected 'camera' or 'file'")

    if kind == "camera":
        required = {
            "type",
            "index",
            "src_width",
            "src_height",
            "fps",
            "auto_index",
            "game_width",
            "game_height",
            "crop_top",
            "normalize",
        }
        allowed = required | {
            "backend",
            "api",
            "fourcc",
            "crop_left",
            "crop_right",
            "crop_bottom",
            "grab_drain",
            "reconnect_after",
        }
        _require_keys(cap, required, allowed, "capture")

        _integer(cap["index"], 0, "capture.index")
        _integer(cap["src_width"], 1, "capture.src_width")
        _integer(cap["src_height"], 1, "capture.src_height")
        _finite_number(cap["fps"], "capture.fps", gt=0.0, le=240.0)
        _bool(cap["auto_index"], "capture.auto_index")
        _integer(cap["game_width"], 1, "capture.game_width")
        _integer(cap["game_height"], 1, "capture.game_height")
        _integer(cap["crop_top"], 0, "capture.crop_top")
        if "crop_left" in cap:
            _integer(cap["crop_left"], 0, "capture.crop_left")
        if "crop_right" in cap:
            _integer(cap["crop_right"], 0, "capture.crop_right")
        if "crop_bottom" in cap:
            _integer(cap["crop_bottom"], 0, "capture.crop_bottom")
        _bool(cap["normalize"], "capture.normalize")

        backend_val = cap.get("backend", cap.get("api", "dshow"))
        if not isinstance(backend_val, str) or backend_val.lower() not in ALLOWED_CAMERA_BACKENDS:
            raise ValueError("capture.backend: expected 'dshow' or 'msmf'")
        fourcc_val = cap.get("fourcc", "AUTO")
        if not isinstance(fourcc_val, str) or fourcc_val.upper() not in ALLOWED_FOURCCS:
            raise ValueError("capture.fourcc: expected 'YUY2', 'MJPG', 'NV12' or 'AUTO'")
        if "grab_drain" in cap:
            _integer(cap["grab_drain"], 0, "capture.grab_drain")
        if "reconnect_after" in cap:
            _integer(cap["reconnect_after"], 0, "capture.reconnect_after")

    elif kind == "file":
        required = {"type", "path", "game_width", "game_height"}
        allowed = required | {"crop_left", "crop_top", "crop_right", "crop_bottom", "normalize", "fps", "loop"}
        _require_keys(cap, required, allowed, "capture")

        _text(cap["path"], "capture.path")
        _integer(cap["game_width"], 1, "capture.game_width")
        _integer(cap["game_height"], 1, "capture.game_height")
        if "crop_left" in cap:
            _integer(cap["crop_left"], 0, "capture.crop_left")
        if "crop_top" in cap:
            _integer(cap["crop_top"], 0, "capture.crop_top")
        if "crop_right" in cap:
            _integer(cap["crop_right"], 0, "capture.crop_right")
        if "crop_bottom" in cap:
            _integer(cap["crop_bottom"], 0, "capture.crop_bottom")
        if "normalize" in cap:
            _bool(cap["normalize"], "capture.normalize")
        if "fps" in cap:
            _finite_number(cap["fps"], "capture.fps", gt=0.0, le=240.0)
        if "loop" in cap:
            _bool(cap["loop"], "capture.loop")


def _validate_hid(hid: Any) -> None:
    required = {"type", "armed", "dll_path"}
    allowed = required | {
        "vid",
        "pid",
        "port",
        "scan_first",
        "dll_latency_zero",
        "game_width",
        "game_height",
        "keymap",
    }
    _require_keys(hid, required, allowed, "hid")

    if not isinstance(hid["type"], str) or hid["type"] not in ALLOWED_HID_TYPES:
        raise ValueError("hid.type: expected 'box', 'dryrun' or 'null'")
    _bool(hid["armed"], "hid.armed")
    _text(hid["dll_path"], "hid.dll_path", allow_empty=True)

    if hid["type"] == "box":
        if hid["armed"] and not hid["dll_path"].strip():
            raise ValueError("hid.box: armed box requires non-empty dll_path")
    elif hid["armed"]:
        raise ValueError("hid: only box can be armed")

    if "vid" in hid:
        _text(hid["vid"], "hid.vid", allow_empty=True)
    if "pid" in hid:
        _text(hid["pid"], "hid.pid", allow_empty=True)
    if "port" in hid:
        _integer(hid["port"], 0, "hid.port")
    if "scan_first" in hid:
        _bool(hid["scan_first"], "hid.scan_first")
    if "dll_latency_zero" in hid:
        _bool(hid["dll_latency_zero"], "hid.dll_latency_zero")
    if "game_width" in hid:
        _integer(hid["game_width"], 1, "hid.game_width")
    if "game_height" in hid:
        _integer(hid["game_height"], 1, "hid.game_height")
    if "keymap" in hid:
        km = hid["keymap"]
        if not isinstance(km, dict):
            raise ValueError("hid.keymap: expected object")
        for k, v in km.items():
            _text(k, "hid.keymap key")
            _text(v, "hid.keymap." + str(k))


def _validate_optional_sections(data: dict[str, Any]) -> None:
    if "dot" in data:
        dot = data["dot"]
        if not isinstance(dot, dict):
            raise ValueError("dot: expected object")
        known = {
            "h_lo",
            "h_hi",
            "s_lo",
            "s_hi",
            "v_lo",
            "v_hi",
            "area_min",
            "area_max",
            "density_min",
            "core_s_min",
            "dot_score_min",
            "bg_diff_min",
            "note",
        }
        unknown = set(dot) - known
        if unknown:
            raise ValueError(f"dot: unknown keys {sorted(unknown)}")
        for k, v in dot.items():
            if k == "note":
                _text(v, "dot.note", allow_empty=True)
            else:
                _finite_number(v, f"dot.{k}")

    if "latency" in data:
        lat = data["latency"]
        if not isinstance(lat, dict):
            raise ValueError("latency: expected object")
        for num_key in (
            "capture_latency_ms",
            "hid_key_latency_ms",
            "hid_mouse_latency_ms",
            "e2e_latency_ms",
        ):
            if num_key in lat:
                _finite_number(lat[num_key], f"latency.{num_key}", ge=0.0)
        for txt_key in ("measurement_method", "measured_at"):
            if txt_key in lat:
                _text(lat[txt_key], f"latency.{txt_key}", allow_empty=True)

    for sec in ("cw_server", "map_data", "navigation", "vision", "combat", "status_bar"):
        if sec in data and not isinstance(data[sec], dict):
            raise ValueError(f"{sec}: expected object")

    if "status_bar" in data and "roi_norm" in data["status_bar"]:
        roi = data["status_bar"]["roi_norm"]
        if (
            not isinstance(roi, list)
            or len(roi) != 4
            or any(type(v) not in (int, float) or not math.isfinite(float(v)) for v in roi)
        ):
            raise ValueError("status_bar.roi_norm: expected 4 finite numbers")


def validate_config(data: Any) -> dict[str, Any]:
    """校验配置字典结构与字段约束，合法时原样返回。"""
    if not isinstance(data, dict):
        raise ValueError("config: expected JSON object")
    missing = REQUIRED_SECTIONS - set(data)
    extra = set(data) - ALLOWED_SECTIONS
    if missing or extra:
        raise ValueError(f"config: missing={sorted(missing)} extra={sorted(extra)}")

    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("schema_version: unsupported version")
    if data["mode"] != "development":
        raise ValueError("mode: only the authorized development profile is implemented")

    _validate_capture(data["capture"])
    _validate_hid(data["hid"])

    _exact_object(data["paths"], PATH_KEYS, "paths")
    for key, value in data["paths"].items():
        _text(value, "paths." + key)

    _exact_object(data["rates"], {"capture_hz", "localization_hz", "main_hz"}, "rates")
    for key, value in data["rates"].items():
        _finite_number(value, "rates." + key, gt=0.0, le=240.0)

    _validate_optional_sections(data)
    return data


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """从磁盘读取并校验 JSON 配置（支持 UTF-8 BOM）。"""
    try:
        raw = Path(path).read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ValueError(f"无法读取配置文件 {path}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"配置文件 JSON 语法错误 {path}: {exc}") from exc
    return validate_config(data)


def capture_section(path: str | Path | None = None) -> dict[str, Any]:
    """提取校验后的 capture 配置段并补全默认键。"""
    cfg = load_config(DEFAULT_CONFIG if path is None or str(path) == "" else path)
    cap = dict(cfg["capture"])
    if cap["type"] == "camera":
        cap.setdefault("backend", cap.get("api", "dshow"))
        cap.setdefault("fourcc", "AUTO")
        cap.setdefault("crop_left", 0)
        cap.setdefault("crop_right", 0)
        cap.setdefault("crop_bottom", 0)
        cap.setdefault("grab_drain", 0)
        cap.setdefault("reconnect_after", 15)
    elif cap["type"] == "file":
        cap.setdefault("crop_left", 0)
        cap.setdefault("crop_top", 0)
        cap.setdefault("crop_right", 0)
        cap.setdefault("crop_bottom", 0)
    return cap


def hid_section(path: str | Path | None = None) -> dict[str, Any]:
    """提取校验后的 hid 配置段并填充默认 VID/PID/DLL、延时归零与未裁剪逻辑分辨率。"""
    cfg = load_config(DEFAULT_CONFIG if path is None or str(path) == "" else path)
    hid = dict(cfg["hid"])
    cap = cfg["capture"]
    hid.setdefault("vid", DEFAULT_HID_VID)
    hid.setdefault("pid", DEFAULT_HID_PID)
    hid.setdefault("port", 1)
    hid.setdefault("scan_first", True)
    if not str(hid.get("dll_path", "")).strip() and hid["type"] == "box":
        hid["dll_path"] = DEFAULT_HID_DLL
    hid.setdefault("dll_latency_zero", True)
    default_hid_w = int(
        cap.get("src_width")
        or (
            int(cap.get("game_width", 1360))
            + int(cap.get("crop_left", 0))
            + int(cap.get("crop_right", 0))
        )
    )
    default_hid_h = int(
        cap.get("src_height")
        or (
            int(cap.get("game_height", 768))
            + int(cap.get("crop_top", 0))
            + int(cap.get("crop_bottom", 0))
        )
    )
    hid.setdefault("game_width", default_hid_w)
    hid.setdefault("game_height", default_hid_h)
    return hid


def latency_section(path: str | Path | None = None) -> dict[str, Any]:
    """读取可选 latency 标定段并补全安全默认值。"""
    cfg = load_config(DEFAULT_CONFIG if path is None or str(path) == "" else path)
    lat = dict(cfg.get("latency") or {})
    lat.setdefault("capture_latency_ms", 0.0)
    lat.setdefault("hid_key_latency_ms", 0.0)
    lat.setdefault("hid_mouse_latency_ms", 0.0)
    lat.setdefault("e2e_latency_ms", 0.0)
    lat.setdefault("measurement_method", "pending_calibration")
    lat.setdefault("measured_at", "")
    return lat


def resolve_workspace_path(value: str | Path, root: str | Path = WORKSPACE_ROOT) -> Path:
    """相对于工作区根目录解析路径，不依赖 shell 当前工作目录。"""
    p = Path(value).expanduser()
    return p.resolve() if p.is_absolute() else (Path(root) / p).resolve()


def resolve_resource(config: dict[str, Any], key: str, root: str | Path = WORKSPACE_ROOT) -> Path:
    """解析 config['paths'] 中受控资源键的完整路径。"""
    if key not in PATH_KEYS:
        raise ValueError("Unknown resource key: " + str(key))
    value = config["paths"][key]
    _text(value, "paths." + key)
    return resolve_workspace_path(value, root=root)
