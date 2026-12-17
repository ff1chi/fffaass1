"""物理档案加载与严格校验模块（对应 `config/physics_profile.json`）。

设计约束：
    1. 严格校验 `gravity`、`jump_vy0`（< 0 约定）、`max_fall_speed`、`walk_speed`、
       `walk_force`、`walk_drag`、`feet_offset`、`obs_lag_sec`、`teleport_dist_x/y`、
       `down_jump`（按键与 press_ms/hold_ms）及 `speed_percent_range`；
    2. 未标定项在 `PhysicsProfile` 中严格保留 `None`，绝不在加载器内猜测默认值；
    3. 提供 `resolve_obs_lag_sec()` 支持在 `obs_lag_sec` 缺省时融合读取
       `common.config.latency_section()` 的 `e2e_latency_ms / 1000.0`。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from common.config import WORKSPACE_ROOT, latency_section, resolve_workspace_path

DEFAULT_PROFILE = WORKSPACE_ROOT / "config" / "physics_profile.json"

REQUIRED_TOP_KEYS = {
    "schema_version",
    "note",
    "units",
    "gravity",
    "jump_vy0",
    "max_fall_speed",
    "walk_speed",
    "walk_force",
    "walk_drag",
    "feet_offset",
    "obs_lag_sec",
    "teleport_dist_x",
    "teleport_dist_y",
    "down_jump",
    "speed_percent_range",
    "provenance",
}
OPTIONAL_TOP_KEYS = {
    "move_speed_pct",
    "jump_power_pct",
}
TOP_KEYS = REQUIRED_TOP_KEYS | OPTIONAL_TOP_KEYS
JUMP_POWER_PCT_LO = 50.0
JUMP_POWER_PCT_HI = 200.0
REQUIRED_NUMBERS = (
    "gravity",
    "jump_vy0",
    "max_fall_speed",
    "walk_speed",
    "walk_force",
    "walk_drag",
)
OPTIONAL_NUMBERS = (
    "feet_offset",
    "obs_lag_sec",
    "teleport_dist_x",
    "teleport_dist_y",
)


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}: 必须是数字，收到 {type(value).__name__}")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{label}: 不允许 NaN 或 Infinity")
    return v


def _optional_number(value: Any, label: str) -> float | None:
    if value is None:
        return None
    return _finite(value, label)


def _optional_text(value: Any, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or "\x00" in value or not value.strip():
        raise ValueError(f"{label}: 必须是非空字符串或 null")
    return value.strip()


@dataclass(frozen=True)
class PhysicsProfile:
    """不可变物理档案（未标定字段保留 None）。"""

    gravity: float
    jump_vy0: float                  # 约定：向上为负（< 0）
    max_fall_speed: float
    walk_speed: float
    walk_force: float
    walk_drag: float
    feet_offset: float | None = None
    obs_lag_sec: float | None = None
    teleport_dist_x: float | None = None
    teleport_dist_y: float | None = None
    down_jump_key: str | None = None
    down_jump_press_ms: float | None = None
    down_jump_hold_ms: float | None = None
    speed_percent_lo: float = 50.0
    speed_percent_hi: float = 200.0
    move_speed_pct: float = 100.0
    jump_power_pct: float = 100.0

    @property
    def jump_speed(self) -> float:
        """起跳初速度正数形式（-jump_vy0）。"""
        return -self.jump_vy0

    @property
    def feet_offset_known(self) -> bool:
        return self.feet_offset is not None

    @property
    def obs_lag_known(self) -> bool:
        return self.obs_lag_sec is not None

    def speed_percent(self, pct: float) -> float:
        """将角色移速百分比钳位到 [speed_percent_lo, speed_percent_hi]。"""
        return min(max(float(pct), self.speed_percent_lo), self.speed_percent_hi)

    def resolve_obs_lag_sec(
        self,
        bot_config: dict[str, Any] | None = None,
        config_path: str | Path | None = None,
    ) -> float | None:
        """优先返回实测 obs_lag_sec；若为 None 则尝试融合 latency.e2e_latency_ms / 1000.0。"""
        if self.obs_lag_sec is not None:
            return self.obs_lag_sec
        return _latency_e2e_sec(bot_config=bot_config, config_path=config_path)


def _latency_e2e_sec(
    bot_config: dict[str, Any] | None = None,
    config_path: str | Path | None = None,
) -> float | None:
    lat: dict[str, Any] | None = None
    if bot_config is not None and isinstance(bot_config.get("latency"), dict):
        lat = bot_config["latency"]
    else:
        try:
            lat = latency_section(config_path)
        except Exception:  # noqa: BLE001
            lat = None
    if not lat:
        return None
    e2e_ms = lat.get("e2e_latency_ms")
    if isinstance(e2e_ms, (int, float)) and not isinstance(e2e_ms, bool):
        val = float(e2e_ms)
        if math.isfinite(val) and val > 0.0:
            return val / 1000.0
    return None


def validate_profile(data: Any) -> PhysicsProfile:
    """严格校验物理档案 JSON 对象，保留所有 null 项为 None。"""
    if not isinstance(data, dict):
        raise ValueError("physics_profile: 顶层必须是 JSON 对象")

    got = set(data)
    missing = sorted(REQUIRED_TOP_KEYS - got)
    extra = sorted(got - TOP_KEYS)
    if missing or extra:
        raise ValueError(f"physics_profile: 键不符，缺 {missing}，多 {extra}")

    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("physics_profile: schema_version 必须是整数 1")

    nums = {k: _finite(data[k], k) for k in REQUIRED_NUMBERS}
    if nums["gravity"] <= 0.0:
        raise ValueError("gravity 必须 > 0")
    if nums["jump_vy0"] >= 0.0:
        raise ValueError("jump_vy0 必须 < 0（向上为负约定）")
    if nums["max_fall_speed"] <= 0.0:
        raise ValueError("max_fall_speed 必须 > 0")
    if nums["walk_speed"] <= 0.0:
        raise ValueError("walk_speed 必须 > 0")
    if nums["walk_force"] <= 0.0 or nums["walk_drag"] <= 0.0:
        raise ValueError("walk_force 与 walk_drag 必须 > 0")

    opts = {k: _optional_number(data[k], k) for k in OPTIONAL_NUMBERS}
    if opts["obs_lag_sec"] is not None and opts["obs_lag_sec"] < 0.0:
        raise ValueError("obs_lag_sec 不能为负")
    if opts["teleport_dist_x"] is not None and opts["teleport_dist_x"] <= 0.0:
        raise ValueError("teleport_dist_x 若已标定则必须 > 0")
    if opts["teleport_dist_y"] is not None and opts["teleport_dist_y"] <= 0.0:
        raise ValueError("teleport_dist_y 若已标定则必须 > 0")

    dj = data["down_jump"]
    if not isinstance(dj, dict):
        raise ValueError("down_jump 必须是对象")
    dj_keys = set(dj)
    if not ({"press_ms", "hold_ms"} <= dj_keys) or not (dj_keys <= {"key", "press_ms", "hold_ms"}):
        raise ValueError('down_jump 必须包含 "press_ms" 与 "hold_ms"（可选 "key"）')
    dj_key = _optional_text(dj.get("key"), "down_jump.key") if "key" in dj else None
    dj_press = _optional_number(dj["press_ms"], "down_jump.press_ms")
    dj_hold = _optional_number(dj["hold_ms"], "down_jump.hold_ms")
    if dj_press is not None and dj_press < 0.0:
        raise ValueError("down_jump.press_ms 不能为负")
    if dj_hold is not None and dj_hold < 0.0:
        raise ValueError("down_jump.hold_ms 不能为负")

    rng = data["speed_percent_range"]
    if not isinstance(rng, list) or len(rng) != 2:
        raise ValueError("speed_percent_range 必须是 [lo, hi]")
    lo = _finite(rng[0], "speed_percent_range[0]")
    hi = _finite(rng[1], "speed_percent_range[1]")
    if not (0.0 < lo < hi):
        raise ValueError("speed_percent_range 必须满足 0 < lo < hi")

    raw_move_pct = data.get("move_speed_pct", 100.0)
    move_speed_pct = _finite(100.0 if raw_move_pct is None else raw_move_pct, "move_speed_pct")
    if not (lo <= move_speed_pct <= hi):
        raise ValueError(f"move_speed_pct 必须在 [{lo}, {hi}] 之间，收到 {move_speed_pct}")

    raw_jump_pct = data.get("jump_power_pct", 100.0)
    jump_power_pct = _finite(100.0 if raw_jump_pct is None else raw_jump_pct, "jump_power_pct")
    if not (JUMP_POWER_PCT_LO <= jump_power_pct <= JUMP_POWER_PCT_HI):
        raise ValueError(
            f"jump_power_pct 必须在 [{JUMP_POWER_PCT_LO}, {JUMP_POWER_PCT_HI}] 之间，收到 {jump_power_pct}"
        )

    return PhysicsProfile(
        gravity=nums["gravity"],
        jump_vy0=nums["jump_vy0"],
        max_fall_speed=nums["max_fall_speed"],
        walk_speed=nums["walk_speed"],
        walk_force=nums["walk_force"],
        walk_drag=nums["walk_drag"],
        feet_offset=opts["feet_offset"],
        obs_lag_sec=opts["obs_lag_sec"],
        teleport_dist_x=opts["teleport_dist_x"],
        teleport_dist_y=opts["teleport_dist_y"],
        down_jump_key=dj_key,
        down_jump_press_ms=dj_press,
        down_jump_hold_ms=dj_hold,
        speed_percent_lo=lo,
        speed_percent_hi=hi,
        move_speed_pct=move_speed_pct,
        jump_power_pct=jump_power_pct,
    )


def load_physics_profile(path: str | Path | None = None) -> PhysicsProfile:
    """从磁盘加载并校验物理档案 JSON（相对路径基于工作区根目录解析）。"""
    p = DEFAULT_PROFILE if path is None or str(path).strip() == "" else resolve_workspace_path(path)
    try:
        raw = p.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ValueError(f"无法读取物理档案 {p}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"物理档案 JSON 语法错误 {p}: {exc}") from exc
    return validate_profile(data)


def resolve_obs_lag_sec(
    profile: PhysicsProfile | None = None,
    bot_config: dict[str, Any] | None = None,
    config_path: str | Path | None = None,
) -> float | None:
    """读取物理观测延迟（秒）：已标定优先，缺失时融合 bot_config.latency.e2e_latency_ms。"""
    if profile is not None and profile.obs_lag_sec is not None:
        return profile.obs_lag_sec
    return _latency_e2e_sec(bot_config=bot_config, config_path=config_path)
