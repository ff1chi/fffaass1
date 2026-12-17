"""cw 服务器技能档案模型、WZ 判定框解析与 1D 扫描线最优 AoE 站位求解器。

核心职责：
    1. 严格校验 `config/skills_profile.json`（单体技能、主/副 AoE 技能、血蓝药水策略）；
    2. 提供 `load_skills_profile(path=None)` 安全加载（外部文件缺失时安全降级为内置默认档案）；
    3. 提供 `extract_wz_hitbox()` 兼容 WZ/JSON 技能 `lt`/`rb`/`range` 矩形转前后左右攻击距离；
    4. 实现 1D 扫描线算法 `find_best_aoe_stand_x()`：在给定平台 `[x_min, x_max]` 内计算
       最大化命中活怪数量的站位 `stand_x`、朝向 `facing`（`+1` 右 / `-1` 左）与命中数。
"""
from __future__ import annotations

import json
import logging
import math
import os
import random
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from common.config import WORKSPACE_ROOT, resolve_workspace_path

log = logging.getLogger("bot.combat.skills")

DEFAULT_SKILLS_PROFILE = WORKSPACE_ROOT / "config" / "skills_profile.json"
ALLOWED_COMBAT_MODES = frozenset({"coexist", "single_only", "aoe_only"})
ALLOWED_DIRECTION_MODES = frozenset({"unidirectional", "bidirectional"})

_TOP_REQUIRED = {"schema_version", "single_skill", "aoe_skill", "potions"}
_TOP_ALLOWED = _TOP_REQUIRED | {
    "note",
    "default_mode",
    "secondary_aoe",
    "dual_attack_enabled",
    "sub_attack_prob",
    "sub_attack",
    "buffs",
}

_BUFF_REQUIRED = {"key"}
_BUFF_ALLOWED = {"name", "key", "enabled", "interval_s", "jitter_s", "cast_lock_ms"}

_SKILL_REQUIRED = {
    "key",
    "reach_x",
    "behind_x",
    "reach_y_up",
    "reach_y_down",
    "cooldown_s",
    "cast_lock_ms",
    "min_targets",
    "allow_while_moving",
}
_SKILL_ALLOWED = _SKILL_REQUIRED | {
    "name",
    "enabled",
    "hold_attack",
    "hold_ms",
    "direction_mode",
    "cast_lock_jitter_pct",
}

_POT_REQUIRED = {
    "hp_pot_key",
    "mp_pot_key",
    "hp_pot_threshold",
    "mp_pot_threshold",
    "hp_cooldown_s",
    "mp_cooldown_s",
}
_POT_ALLOWED = _POT_REQUIRED | {
    "jitter_min_s",
    "jitter_max_s",
    "sit_heal_enabled",
    "sit_heal_threshold",
    "sit_heal_target_pct",
}


def _finite(val: Any, label: str, ge: float | None = None, le: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{label}: 必须是数字，收到 {type(val).__name__}")
    num = float(val)
    if not math.isfinite(num):
        raise ValueError(f"{label}: 不允许 NaN 或 Infinity")
    if ge is not None and num < ge:
        raise ValueError(f"{label}: 必须 >= {ge}")
    if le is not None and num > le:
        raise ValueError(f"{label}: 必须 <= {le}")
    return num


def _int_ge(val: Any, minimum: int, label: str) -> int:
    if type(val) is not int or val < minimum:
        raise ValueError(f"{label}: 必须是 >= {minimum} 的整数")
    return val


def _bool_val(val: Any, label: str) -> bool:
    if type(val) is not bool:
        raise ValueError(f"{label}: 必须是布尔值")
    return val


def _text_val(val: Any, label: str, allow_empty: bool = False) -> str:
    if not isinstance(val, str) or "\x00" in val or (not allow_empty and not val.strip()):
        raise ValueError(f"{label}: 非法字符串")
    return val.strip()


@dataclass(frozen=True)
class SkillSpec:
    """单个攻击技能几何判定与冷却参数。"""

    name: str
    key: str
    reach_x: float
    behind_x: float = 0.0
    reach_y_up: float = 45.0
    reach_y_down: float = 25.0
    cooldown_s: float = 0.0
    cast_lock_ms: float = 220.0
    min_targets: int = 1
    allow_while_moving: bool = False
    enabled: bool = True
    hold_attack: bool = False
    hold_ms: float = 38.0
    direction_mode: str = "unidirectional"
    cast_lock_jitter_pct: float = 0.0

    @property
    def cast_lock_s(self) -> float:
        return max(0.0, float(self.cast_lock_ms) / 1000.0)

    def sample_cast_lock_s(self, rng: random.Random | None = None) -> float:
        """按基础后摇与随机增幅 `0 ~ cast_lock_jitter_pct%` 采样本次后摇秒数。"""
        base_s = self.cast_lock_s
        if base_s <= 0.0:
            return 0.0
        pct = max(0.0, float(self.cast_lock_jitter_pct))
        if pct <= 0.0:
            return base_s
        u = rng.random() if rng is not None else random.random()
        return base_s * (1.0 + u * (pct / 100.0))

    def horizontal_span(self, facing_dir: int, extra_behind_x: float = 0.0) -> tuple[float, float]:
        """返回角色朝向 `facing_dir`（+1 右 / -1 左）时相对角色原点的水平覆盖区间 `[dx_lo, dx_hi]`。"""
        if self.direction_mode == "bidirectional":
            return (-float(self.reach_x), float(self.reach_x))
        eff_behind = float(self.behind_x) + max(0.0, float(extra_behind_x))
        if facing_dir >= 0:
            return (-eff_behind, float(self.reach_x))
        return (-float(self.reach_x), eff_behind)

    def covers(
        self,
        player_x: float,
        player_y: float,
        facing_dir: int,
        mob_x: float,
        mob_y: float,
        extra_behind_x: float = 0.0,
    ) -> bool:
        """判断当前站位与朝向是否能命中 `(mob_x, mob_y)`。"""
        dx = float(mob_x) - float(player_x)
        dy = float(mob_y) - float(player_y)
        dx_lo, dx_hi = self.horizontal_span(facing_dir, extra_behind_x=extra_behind_x)
        if dx < dx_lo - 1e-6 or dx > dx_hi + 1e-6:
            return False
        # 游戏坐标系 Y 轴向下为正：上方 dy < 0 对应 reach_y_up，下方 dy > 0 对应 reach_y_down
        if dy < -float(self.reach_y_up) - 1e-6 or dy > float(self.reach_y_down) + 1e-6:
            return False
        return True


@dataclass(frozen=True)
class PotionPolicy:
    """自动补给血蓝药水阈值、冷却与防检测随机抖动参数。"""

    hp_pot_key: str = "hp_pot"
    mp_pot_key: str = "mp_pot"
    hp_pot_threshold: float = 55.0
    mp_pot_threshold: float = 30.0
    hp_cooldown_s: float = 1.1
    mp_cooldown_s: float = 1.4
    jitter_min_s: float = 0.08
    jitter_max_s: float = 0.35
    sit_heal_enabled: bool = False
    sit_heal_threshold: float = 40.0
    sit_heal_target_pct: float = 99.0


@dataclass(frozen=True)
class TimedBuffSpec:
    """定时随机抖动 Buff 技能规格。"""

    name: str
    key: str
    enabled: bool = False
    interval_s: float = 120.0
    jitter_s: float = 5.0
    cast_lock_ms: float = 250.0

    @property
    def cast_lock_s(self) -> float:
        return max(0.0, float(self.cast_lock_ms) / 1000.0)


@dataclass(frozen=True)
class SkillsProfile:
    """完整的 cw 技能与药水配置档案。"""

    single_skill: SkillSpec
    aoe_skill: SkillSpec
    potions: PotionPolicy = field(default_factory=PotionPolicy)
    secondary_aoe: SkillSpec | None = None
    default_mode: str = "coexist"
    dual_attack_enabled: bool = True
    sub_attack: SkillSpec | None = None
    buffs: tuple[TimedBuffSpec, ...] = ()
    sub_attack_prob: float = 0.35

    def active_aoe_skills(self) -> list[SkillSpec]:
        out: list[SkillSpec] = []
        if self.aoe_skill.enabled:
            out.append(self.aoe_skill)
        if self.secondary_aoe is not None and self.secondary_aoe.enabled:
            out.append(self.secondary_aoe)
        return out


def default_skills_profile() -> SkillsProfile:
    """构建安全内置默认技能档案（当磁盘 JSON 缺失时安全降级返回）。"""
    return SkillsProfile(
        single_skill=SkillSpec(
            name="primary_single",
            key="attack",
            reach_x=115.0,
            behind_x=18.0,
            reach_y_up=45.0,
            reach_y_down=28.0,
            cooldown_s=0.0,
            cast_lock_ms=220.0,
            min_targets=1,
            allow_while_moving=False,
            enabled=True,
            hold_attack=True,
            hold_ms=38.0,
        ),
        aoe_skill=SkillSpec(
            name="primary_aoe",
            key="skill_1",
            reach_x=230.0,
            behind_x=70.0,
            reach_y_up=85.0,
            reach_y_down=55.0,
            cooldown_s=1.2,
            cast_lock_ms=320.0,
            min_targets=2,
            allow_while_moving=False,
            enabled=True,
            hold_attack=False,
            hold_ms=42.0,
        ),
        potions=PotionPolicy(
            hp_pot_key="hp_pot",
            mp_pot_key="mp_pot",
            hp_pot_threshold=55.0,
            mp_pot_threshold=30.0,
            hp_cooldown_s=1.1,
            mp_cooldown_s=1.4,
            jitter_min_s=0.08,
            jitter_max_s=0.35,
        ),
        secondary_aoe=SkillSpec(
            name="secondary_aoe",
            key="skill_2",
            reach_x=280.0,
            behind_x=110.0,
            reach_y_up=110.0,
            reach_y_down=70.0,
            cooldown_s=6.0,
            cast_lock_ms=380.0,
            min_targets=3,
            allow_while_moving=False,
            enabled=False,
            hold_attack=False,
            hold_ms=45.0,
        ),
        default_mode="coexist",
        dual_attack_enabled=True,
        sub_attack=SkillSpec(
            name="sub_attack",
            key="skill_1",
            reach_x=115.0,
            behind_x=18.0,
            reach_y_up=45.0,
            reach_y_down=28.0,
            cooldown_s=0.0,
            cast_lock_ms=240.0,
            min_targets=1,
            allow_while_moving=False,
            enabled=True,
            hold_attack=False,
            hold_ms=38.0,
        ),
        buffs=(
            TimedBuffSpec(name="buff_1", key="0x33", enabled=False, interval_s=120.0, jitter_s=5.0, cast_lock_ms=250.0),
            TimedBuffSpec(name="buff_2", key="0x34", enabled=False, interval_s=120.0, jitter_s=5.0, cast_lock_ms=250.0),
            TimedBuffSpec(name="buff_3", key="0x35", enabled=False, interval_s=120.0, jitter_s=5.0, cast_lock_ms=250.0),
            TimedBuffSpec(name="buff_4", key="0x36", enabled=False, interval_s=120.0, jitter_s=5.0, cast_lock_ms=250.0),
        ),
    )


def _validate_skill_obj(raw: Any, label: str, default_name: str) -> SkillSpec:
    if not isinstance(raw, dict):
        raise ValueError(f"{label}: 必须是对象")
    missing = _SKILL_REQUIRED - set(raw)
    extra = set(raw) - _SKILL_ALLOWED
    if missing or extra:
        raise ValueError(f"{label}: missing={sorted(missing)} extra={sorted(extra)}")

    key = _text_val(raw["key"], f"{label}.key")
    name = _text_val(raw.get("name", default_name), f"{label}.name")
    reach_x = _finite(raw["reach_x"], f"{label}.reach_x", ge=1.0)
    behind_x = _finite(raw["behind_x"], f"{label}.behind_x", ge=0.0)
    reach_y_up = _finite(raw["reach_y_up"], f"{label}.reach_y_up", ge=0.0)
    reach_y_down = _finite(raw["reach_y_down"], f"{label}.reach_y_down", ge=0.0)
    cooldown_s = _finite(raw["cooldown_s"], f"{label}.cooldown_s", ge=0.0)
    cast_lock_ms = _finite(raw["cast_lock_ms"], f"{label}.cast_lock_ms", ge=0.0, le=10000.0)
    min_targets = _int_ge(raw["min_targets"], 1, f"{label}.min_targets")
    allow_while_moving = _bool_val(raw["allow_while_moving"], f"{label}.allow_while_moving")
    enabled = _bool_val(raw.get("enabled", True), f"{label}.enabled")
    hold_attack = _bool_val(raw.get("hold_attack", False), f"{label}.hold_attack")
    hold_ms = _finite(raw.get("hold_ms", 38.0), f"{label}.hold_ms", ge=5.0, le=2000.0)
    direction_mode = _text_val(raw.get("direction_mode", "unidirectional"), f"{label}.direction_mode")
    if direction_mode not in ALLOWED_DIRECTION_MODES:
        raise ValueError(f"{label}.direction_mode: 不支持的方向模式 {direction_mode!r}")
    cast_lock_jitter_pct = _finite(
        raw.get("cast_lock_jitter_pct", 0.0),
        f"{label}.cast_lock_jitter_pct",
        ge=0.0,
        le=200.0,
    )

    return SkillSpec(
        name=name,
        key=key,
        reach_x=reach_x,
        behind_x=behind_x,
        reach_y_up=reach_y_up,
        reach_y_down=reach_y_down,
        cooldown_s=cooldown_s,
        cast_lock_ms=cast_lock_ms,
        min_targets=min_targets,
        allow_while_moving=allow_while_moving,
        enabled=enabled,
        hold_attack=hold_attack,
        hold_ms=hold_ms,
        direction_mode=direction_mode,
        cast_lock_jitter_pct=cast_lock_jitter_pct,
    )


def _validate_potions(raw: Any) -> PotionPolicy:
    if not isinstance(raw, dict):
        raise ValueError("potions: 必须是对象")
    missing = _POT_REQUIRED - set(raw)
    extra = set(raw) - _POT_ALLOWED
    if missing or extra:
        raise ValueError(f"potions: missing={sorted(missing)} extra={sorted(extra)}")

    hp_key = _text_val(raw["hp_pot_key"], "potions.hp_pot_key")
    mp_key = _text_val(raw["mp_pot_key"], "potions.mp_pot_key")
    hp_thr = _finite(raw["hp_pot_threshold"], "potions.hp_pot_threshold", ge=0.0, le=99.0)
    mp_thr = _finite(raw["mp_pot_threshold"], "potions.mp_pot_threshold", ge=0.0, le=99.0)
    hp_cd = _finite(raw["hp_cooldown_s"], "potions.hp_cooldown_s", ge=0.05)
    mp_cd = _finite(raw["mp_cooldown_s"], "potions.mp_cooldown_s", ge=0.05)
    j_min = _finite(raw.get("jitter_min_s", 0.08), "potions.jitter_min_s", ge=0.0)
    j_max = _finite(raw.get("jitter_max_s", 0.35), "potions.jitter_max_s", ge=0.0)
    if j_max < j_min:
        raise ValueError("potions: jitter_max_s 必须 >= jitter_min_s")
    sit_en = _bool_val(raw.get("sit_heal_enabled", False), "potions.sit_heal_enabled")
    sit_thr = _finite(raw.get("sit_heal_threshold", 40.0), "potions.sit_heal_threshold", ge=0.0, le=99.0)
    sit_target = _finite(raw.get("sit_heal_target_pct", 99.0), "potions.sit_heal_target_pct", ge=1.0, le=100.0)
    if sit_target < sit_thr:
        raise ValueError("potions: sit_heal_target_pct 必须 >= sit_heal_threshold")

    return PotionPolicy(
        hp_pot_key=hp_key,
        mp_pot_key=mp_key,
        hp_pot_threshold=hp_thr,
        mp_pot_threshold=mp_thr,
        hp_cooldown_s=hp_cd,
        mp_cooldown_s=mp_cd,
        jitter_min_s=j_min,
        jitter_max_s=j_max,
        sit_heal_enabled=sit_en,
        sit_heal_threshold=sit_thr,
        sit_heal_target_pct=sit_target,
    )


def _validate_buff_obj(raw: Any, label: str, default_name: str) -> TimedBuffSpec:
    if not isinstance(raw, dict):
        raise ValueError(f"{label}: 必须是对象")
    missing = _BUFF_REQUIRED - set(raw)
    extra = set(raw) - _BUFF_ALLOWED
    if missing or extra:
        raise ValueError(f"{label}: missing={sorted(missing)} extra={sorted(extra)}")
    name = _text_val(raw.get("name", default_name), f"{label}.name")
    key = _text_val(raw["key"], f"{label}.key")
    enabled = _bool_val(raw.get("enabled", False), f"{label}.enabled")
    interval_s = _finite(raw.get("interval_s", 120.0), f"{label}.interval_s", ge=5.0, le=3600.0)
    jitter_s = _finite(raw.get("jitter_s", 5.0), f"{label}.jitter_s", ge=1.0, le=600.0)
    cast_lock_ms = _finite(raw.get("cast_lock_ms", 250.0), f"{label}.cast_lock_ms", ge=0.0, le=10000.0)
    return TimedBuffSpec(
        name=name,
        key=key,
        enabled=enabled,
        interval_s=interval_s,
        jitter_s=jitter_s,
        cast_lock_ms=cast_lock_ms,
    )


def validate_skills_profile(data: Any) -> SkillsProfile:
    """严格校验技能档案字典并返回不可变 `SkillsProfile`。"""
    if not isinstance(data, dict):
        raise ValueError("skills_profile: 顶层必须是 JSON 对象")
    missing = _TOP_REQUIRED - set(data)
    extra = set(data) - _TOP_ALLOWED
    if missing or extra:
        raise ValueError(f"skills_profile: missing={sorted(missing)} extra={sorted(extra)}")

    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("skills_profile.schema_version: 必须是整数 1")

    if "note" in data:
        _text_val(data["note"], "skills_profile.note", allow_empty=True)

    mode = _text_val(data.get("default_mode", "coexist"), "skills_profile.default_mode")
    if mode not in ALLOWED_COMBAT_MODES:
        raise ValueError(f"skills_profile.default_mode: 不支持的模式 {mode!r}")

    dual_attack_enabled = _bool_val(
        data.get("dual_attack_enabled", True),
        "skills_profile.dual_attack_enabled",
    )
    sub_attack_prob = _finite(
        data.get("sub_attack_prob", 0.35),
        "skills_profile.sub_attack_prob",
        ge=0.0,
        le=1.0,
    )

    single = _validate_skill_obj(data["single_skill"], "single_skill", "primary_single")
    sub_attack = (
        _validate_skill_obj(data["sub_attack"], "sub_attack", "sub_attack")
        if data.get("sub_attack") is not None
        else None
    )
    aoe = _validate_skill_obj(data["aoe_skill"], "aoe_skill", "primary_aoe")
    sec_aoe = (
        _validate_skill_obj(data["secondary_aoe"], "secondary_aoe", "secondary_aoe")
        if data.get("secondary_aoe") is not None
        else None
    )
    pots = _validate_potions(data["potions"])

    raw_buffs = data.get("buffs")
    buffs_list: list[TimedBuffSpec] = []
    if raw_buffs is not None:
        if not isinstance(raw_buffs, list):
            raise ValueError("skills_profile.buffs: 必须是数组")
        for idx, item in enumerate(raw_buffs):
            buffs_list.append(_validate_buff_obj(item, f"buffs[{idx}]", f"buff_{idx + 1}"))

    return SkillsProfile(
        single_skill=single,
        aoe_skill=aoe,
        potions=pots,
        secondary_aoe=sec_aoe,
        default_mode=mode,
        dual_attack_enabled=dual_attack_enabled,
        sub_attack=sub_attack,
        buffs=tuple(buffs_list),
        sub_attack_prob=sub_attack_prob,
    )


def _skill_to_dict(sk: SkillSpec) -> dict[str, Any]:
    return {
        "name": sk.name,
        "key": sk.key,
        "enabled": bool(sk.enabled),
        "direction_mode": str(sk.direction_mode),
        "reach_x": float(sk.reach_x),
        "behind_x": float(sk.behind_x),
        "reach_y_up": float(sk.reach_y_up),
        "reach_y_down": float(sk.reach_y_down),
        "cooldown_s": float(sk.cooldown_s),
        "cast_lock_ms": float(sk.cast_lock_ms),
        "cast_lock_jitter_pct": float(sk.cast_lock_jitter_pct),
        "min_targets": int(sk.min_targets),
        "allow_while_moving": bool(sk.allow_while_moving),
        "hold_attack": bool(sk.hold_attack),
        "hold_ms": float(sk.hold_ms),
    }


def save_skills_profile(profile: SkillsProfile, path: str | Path | None = None) -> Path:
    """将 `SkillsProfile` 原子写入磁盘 JSON。"""
    p = (
        DEFAULT_SKILLS_PROFILE
        if path is None or str(path).strip() == ""
        else resolve_workspace_path(path)
    )
    note = "cw 服务器独立技能与药水档案。所有键名均映射至 bot_config.json 的 hid.keymap。"
    if p.is_file():
        try:
            old_data = json.loads(p.read_text(encoding="utf-8-sig"))
            if isinstance(old_data, dict) and isinstance(old_data.get("note"), str):
                note = old_data["note"]
        except Exception:  # noqa: BLE001
            pass

    payload: dict[str, Any] = {
        "schema_version": 1,
        "note": note,
        "default_mode": str(profile.default_mode),
        "dual_attack_enabled": bool(profile.dual_attack_enabled),
        "sub_attack_prob": float(profile.sub_attack_prob),
        "single_skill": _skill_to_dict(profile.single_skill),
    }
    if profile.sub_attack is not None:
        payload["sub_attack"] = _skill_to_dict(profile.sub_attack)
    payload["aoe_skill"] = _skill_to_dict(profile.aoe_skill)
    if profile.secondary_aoe is not None:
        payload["secondary_aoe"] = _skill_to_dict(profile.secondary_aoe)
    payload["potions"] = {
        "hp_pot_key": profile.potions.hp_pot_key,
        "mp_pot_key": profile.potions.mp_pot_key,
        "hp_pot_threshold": float(profile.potions.hp_pot_threshold),
        "mp_pot_threshold": float(profile.potions.mp_pot_threshold),
        "hp_cooldown_s": float(profile.potions.hp_cooldown_s),
        "mp_cooldown_s": float(profile.potions.mp_cooldown_s),
        "jitter_min_s": float(profile.potions.jitter_min_s),
        "jitter_max_s": float(profile.potions.jitter_max_s),
        "sit_heal_enabled": bool(profile.potions.sit_heal_enabled),
        "sit_heal_threshold": float(profile.potions.sit_heal_threshold),
        "sit_heal_target_pct": float(profile.potions.sit_heal_target_pct),
    }
    payload["buffs"] = [
        {
            "name": b.name,
            "key": b.key,
            "enabled": bool(b.enabled),
            "interval_s": float(b.interval_s),
            "jitter_s": float(b.jitter_s),
            "cast_lock_ms": float(b.cast_lock_ms),
        }
        for b in profile.buffs
    ]

    # 写入前严格自检
    validate_skills_profile(payload)

    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = p.parent / f".{p.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, p)
    except Exception:
        try:
            if tmp_path.exists():
                os.remove(tmp_path)
        except OSError:
            pass
        raise
    return p


def load_skills_profile(path: str | Path | None = None) -> SkillsProfile:
    """从磁盘加载并校验技能档案；文件缺失时记录告警并返回安全默认档案。"""
    p = (
        DEFAULT_SKILLS_PROFILE
        if path is None or str(path).strip() == ""
        else resolve_workspace_path(path)
    )
    if not p.is_file():
        log.warning("技能档案不存在（使用安全默认档案）: %s", p)
        return default_skills_profile()
    try:
        raw = p.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ValueError(f"无法读取技能档案 {p}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"技能档案 JSON 语法错误 {p}: {exc}") from exc
    return validate_skills_profile(data)


def extract_wz_hitbox(skill_node: dict[str, Any]) -> tuple[float, float, float, float]:
    """将 WZ/JSON 技能节点中的 `lt`/`rb`（默认朝左约定）或 `range` 转为 `(reach_x, behind_x, reach_y_up, reach_y_down)`。"""
    if not isinstance(skill_node, dict):
        return (110.0, 0.0, 45.0, 25.0)
    lt = skill_node.get("lt")
    rb = skill_node.get("rb")
    if isinstance(lt, dict) and isinstance(rb, dict) and "x" in lt and "x" in rb:
        # MapleStory WZ 技能判定框默认以面朝左定义：lt.x 为前方负偏移，rb.x 为身后正偏移
        ltx = float(lt.get("x", -100.0))
        rbx = float(rb.get("x", 0.0))
        lty = float(lt.get("y", -45.0))
        rby = float(rb.get("y", 25.0))
        reach_x = max(1.0, abs(min(ltx, rbx)))
        behind_x = max(0.0, max(ltx, rbx))
        reach_y_up = max(0.0, abs(min(lty, rby)))
        reach_y_down = max(0.0, max(lty, rby))
        return (reach_x, behind_x, reach_y_up, reach_y_down)

    rng = float(skill_node.get("range", 110.0) or 110.0)
    return (max(1.0, rng), 0.0, 45.0, 25.0)


def _sweep_one_direction(
    mob_xs: Sequence[float],
    x_min: float,
    x_max: float,
    span_lo: float,
    span_hi: float,
    prefer_x: float,
) -> tuple[float, int]:
    """给定固定朝向偏移 `[span_lo, span_hi]`，在 `[x_min, x_max]` 内做 1D 扫描线求最大覆盖区间。

    若站位 `s` 能命中怪物 `m`，需满足 `s + span_lo <= m <= s + span_hi`，
    即每个怪物对应合法站位闭区间 `[m - span_hi, m - span_lo]` 与 `[x_min, x_max]` 的交集。
    """
    events: list[tuple[float, int]] = []
    for mx in mob_xs:
        lo = max(x_min, float(mx) - span_hi)
        hi = min(x_max, float(mx) - span_lo)
        if lo <= hi + 1e-9:
            events.append((lo, -1))  # 区间进入事件优先于离开事件，保证闭区间端点计入
            events.append((hi, +1))

    if not events:
        clamped = min(max(prefer_x, x_min), x_max)
        return clamped, 0

    events.sort(key=lambda ev: (ev[0], ev[1]))

    active = 0
    best_count = 0
    best_intervals: list[tuple[float, float]] = []
    seg_start = events[0][0]

    for pos, delta in events:
        if delta == -1:
            active += 1
            if active > best_count:
                best_count = active
                best_intervals = []
                seg_start = pos
            elif active == best_count:
                seg_start = pos
        else:
            if active == best_count:
                best_intervals.append((seg_start, pos))
            active -= 1

    if not best_intervals or best_count <= 0:
        clamped = min(max(prefer_x, x_min), x_max)
        return clamped, 0

    # 在所有达到最大覆盖数的闭区间中，选距离 prefer_x 最近的合法点；若 prefer_x 在区间内则原地无需移动
    best_x = best_intervals[0][0]
    best_dist = float("inf")
    for lo, hi in best_intervals:
        cand = min(max(prefer_x, lo), hi)
        dist = abs(cand - prefer_x)
        if dist < best_dist - 1e-6:
            best_dist = dist
            best_x = cand
        elif abs(dist - best_dist) <= 1e-6:
            # 等距时优先选择区间中点，留出双侧余量防怪物微动脱离
            mid = 0.5 * (lo + hi)
            if abs(mid - prefer_x) < abs(best_x - prefer_x):
                best_x = mid

    return float(best_x), int(best_count)


def find_best_aoe_stand_x(
    mobs: Sequence[tuple[float, float] | Any],
    player_x: float,
    player_y: float,
    skill: SkillSpec,
    x_min: float,
    x_max: float,
    margin: float = 8.0,
    extra_behind_x: float = 0.0,
) -> tuple[float, int, int]:
    """1D 扫描线算法：在 `[x_min + margin, x_max - margin]` 内求最大化命中活怪的站位。

    参数：
        mobs: 怪物坐标序列，支持 `(x, y)` 二元组或含 `.x`/`.cx` 与 `.y`/`.bottom` 属性的对象；
        player_x, player_y: 角色当前世界坐标（用于打破并列与减少多余位移）；
        skill: `SkillSpec` 技能判定范围；
        x_min, x_max: 当前所在平台左右边界；
        margin: 平台边缘安全留白（防止站到悬崖最外侧）。

    返回：
        `(best_stand_x, best_facing_dir, hit_count)`，其中 `best_facing_dir` 为 `+1`（右）或 `-1`（左）。
    """
    lo_bound = float(x_min) + max(0.0, float(margin))
    hi_bound = float(x_max) - max(0.0, float(margin))
    if lo_bound > hi_bound:
        mid = 0.5 * (float(x_min) + float(x_max))
        lo_bound = hi_bound = mid

    px = float(player_x)
    py = float(player_y)
    prefer_x = min(max(px, lo_bound), hi_bound)

    y_lo = py - float(skill.reach_y_up)
    y_hi = py + float(skill.reach_y_down)

    valid_xs: list[float] = []
    for m in mobs:
        if isinstance(m, (tuple, list)) and len(m) >= 2:
            mx, my = float(m[0]), float(m[1])
        else:
            mx = float(getattr(m, "x", getattr(m, "cx", 0.0)))
            my = float(getattr(m, "y", getattr(m, "bottom", 0.0)))
        if y_lo - 1e-6 <= my <= y_hi + 1e-6:
            valid_xs.append(mx)

    if not valid_xs:
        return prefer_x, 1, 0

    r_lo, r_hi = skill.horizontal_span(1, extra_behind_x=extra_behind_x)
    rx, r_cnt = _sweep_one_direction(valid_xs, lo_bound, hi_bound, r_lo, r_hi, prefer_x)

    l_lo, l_hi = skill.horizontal_span(-1, extra_behind_x=extra_behind_x)
    lx, l_cnt = _sweep_one_direction(valid_xs, lo_bound, hi_bound, l_lo, l_hi, prefer_x)

    if r_cnt > l_cnt:
        return rx, 1, r_cnt
    if l_cnt > r_cnt:
        return lx, -1, l_cnt

    # 覆盖数量相同时，优先移动距离更短的朝向
    if abs(rx - prefer_x) <= abs(lx - prefer_x):
        return rx, 1, r_cnt
    return lx, -1, l_cnt
