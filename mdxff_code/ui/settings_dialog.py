"""按键绑定、自动吃药阈值与定时随机抖动 Buff 设置对话框与无 GUI 持久化辅助。

设计约束：
    1. 零 Win32 键盘轮询（不使用 GetAsyncKeyState / GetForegroundWindow），录键仅依赖 Tk `<KeyPress>`；
    2. `vk_to_label` / `label_to_vk` / `save_ui_settings` 零 GUI 依赖，便于无头单测；
    3. 写盘严格采用同目录临时文件 + `os.replace()` 原子替换，绝不篡改 `hid.armed` 与其他无关配置。
"""
from __future__ import annotations

import json
import math
import os
import threading
from pathlib import Path
from typing import Any, Callable, Sequence

from combat.attack_skills import (
    ALLOWED_DIRECTION_MODES,
    DEFAULT_SKILLS_PROFILE,
    PotionPolicy,
    SkillSpec,
    SkillsProfile,
    TimedBuffSpec,
    default_skills_profile,
    load_skills_profile,
    save_skills_profile,
)
from common.config import DEFAULT_CONFIG, WORKSPACE_ROOT, resolve_workspace_path
from common.physics_profile import DEFAULT_PROFILE, load_physics_profile, validate_profile

DEFAULT_SKILL_CATALOG = WORKSPACE_ROOT / "config" / "skill_catalog.json"
NO_RANGE_PASSIVE_OPTION = "无"
MELEE_NORMAL_ATTACK_SKILL_ID = "0000000"
MELEE_NORMAL_ATTACK_JOB_IDS: frozenset[str] = frozenset(
    {"000", "100", "110", "120", "130", "400", "420"}
)

JOB_CN_NAMES: dict[str, str] = {
    "000": "新手",
    "100": "战士一转",
    "110": "剑客",
    "120": "准骑士",
    "130": "枪战士",
    "200": "法师一转",
    "210": "火毒",
    "220": "冰雷",
    "230": "牧师",
    "300": "弓箭手",
    "310": "猎人",
    "320": "弩弓手",
    "400": "飞侠",
    "410": "刺客",
    "420": "侠客",
}
_JOB_CN_TO_ID: dict[str, str] = {v: k for k, v in JOB_CN_NAMES.items()}

_VK_TO_LABEL: dict[int, str] = {
    0x08: "Backspace",
    0x09: "Tab",
    0x0D: "Enter",
    0x10: "Shift",
    0x11: "Ctrl",
    0x12: "Alt",
    0x1B: "Esc",
    0x20: "Space",
    0x21: "PgUp",
    0x22: "PgDn",
    0x23: "End",
    0x24: "Home",
    0x25: "Left",
    0x26: "Up",
    0x27: "Right",
    0x28: "Down",
    0x2D: "Ins",
    0x2E: "Del",
    0xA0: "Shift",
    0xA1: "Shift",
    0xA2: "Ctrl",
    0xA3: "Ctrl",
    0xA4: "Alt",
    0xA5: "Alt",
    0xBA: ";",
    0xBB: "=",
    0xBC: ",",
    0xBD: "-",
    0xBE: ".",
    0xBF: "/",
    0xC0: "`",
    0xDB: "[",
    0xDC: "\\",
    0xDD: "]",
    0xDE: "'",
}
for _d in range(10):
    _VK_TO_LABEL[0x30 + _d] = str(_d)
for _c in range(26):
    _VK_TO_LABEL[0x41 + _c] = chr(ord("A") + _c)
for _f in range(1, 13):
    _VK_TO_LABEL[0x6F + _f] = f"F{_f}"

_LABEL_TO_VK: dict[str, int] = {
    "backspace": 0x08,
    "tab": 0x09,
    "enter": 0x0D,
    "return": 0x0D,
    "shift": 0x10,
    "shift_l": 0x10,
    "shift_r": 0x10,
    "ctrl": 0x11,
    "control": 0x11,
    "control_l": 0x11,
    "control_r": 0x11,
    "alt": 0x12,
    "alt_l": 0x12,
    "alt_r": 0x12,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "pgup": 0x21,
    "pageup": 0x21,
    "page_up": 0x21,
    "prior": 0x21,
    "pgdn": 0x22,
    "pagedown": 0x22,
    "page_down": 0x22,
    "next": 0x22,
    "end": 0x23,
    "home": 0x24,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "ins": 0x2D,
    "insert": 0x2D,
    "del": 0x2E,
    "delete": 0x2E,
    ";": 0xBA,
    "semicolon": 0xBA,
    "=": 0xBB,
    "equal": 0xBB,
    "plus": 0xBB,
    ",": 0xBC,
    "comma": 0xBC,
    "-": 0xBD,
    "minus": 0xBD,
    ".": 0xBE,
    "period": 0xBE,
    "/": 0xBF,
    "slash": 0xBF,
    "`": 0xC0,
    "grave": 0xC0,
    "[": 0xDB,
    "bracketleft": 0xDB,
    "\\": 0xDC,
    "backslash": 0xDC,
    "]": 0xDD,
    "bracketright": 0xDD,
    "'": 0xDE,
    "apostrophe": 0xDE,
}
for _d in range(10):
    _LABEL_TO_VK[str(_d)] = 0x30 + _d
for _c in range(26):
    _LABEL_TO_VK[chr(ord("a") + _c)] = 0x41 + _c
for _f in range(1, 13):
    _LABEL_TO_VK[f"f{_f}"] = 0x6F + _f

KEY_BINDING_FIELDS: tuple[tuple[str, str], ...] = (
    ("attack", "主攻 (单体)"),
    ("skill_1", "副攻 (防呆板)"),
    ("skill_2", "群攻 (>2只怪)"),
    ("pickup", "拾取 (pickup)"),
    ("jump", "跳跃 (jump)"),
    ("hp_pot", "吃血药 (hp_pot)"),
    ("mp_pot", "吃蓝药 (mp_pot)"),
    ("teleport", "瞬移 (teleport)"),
    ("sit", "坐下(椅子)"),
)

DIRECTION_MODE_TO_LABEL: dict[str, str] = {
    "unidirectional": "单向",
    "bidirectional": "双向",
}
LABEL_TO_DIRECTION_MODE: dict[str, str] = {
    "单向": "unidirectional",
    "双向": "bidirectional",
    "unidirectional": "unidirectional",
    "bidirectional": "bidirectional",
}


def load_skill_catalog(path: str | Path | None = None) -> dict[str, Any]:
    """安全读取 config/skill_catalog.json；文件缺失或异常时返回空结构，绝不崩溃。"""
    empty: dict[str, Any] = {"jobs": [], "skills": [], "range_passives": []}
    try:
        catalog_p = (
            DEFAULT_SKILL_CATALOG
            if path is None or str(path).strip() == ""
            else resolve_workspace_path(path)
        )
        if not catalog_p.is_file():
            return empty
        raw = json.loads(catalog_p.read_text(encoding="utf-8-sig"))
    except Exception:  # noqa: BLE001
        return empty

    if not isinstance(raw, dict):
        return empty

    jobs = [item for item in (raw.get("jobs") or []) if isinstance(item, dict)]
    skills = [item for item in (raw.get("skills") or []) if isinstance(item, dict)]
    range_passives = [
        item for item in (raw.get("range_passives") or []) if isinstance(item, dict)
    ]
    out: dict[str, Any] = {
        "jobs": jobs,
        "skills": skills,
        "range_passives": range_passives,
    }
    if "schema_version" in raw:
        out["schema_version"] = raw["schema_version"]
    if isinstance(raw.get("summary"), dict):
        out["summary"] = dict(raw["summary"])
    return out


def _is_valid_player_job(job: dict[str, Any]) -> bool:
    """过滤管理员（800 / 800127）、9200+ 及无明确名称的无效职业条目。"""
    if not isinstance(job, dict):
        return False
    job_id = str(job.get("job_id") or "").strip()
    if not job_id or not job_id.isdigit():
        return False
    jid_num = int(job_id)
    if jid_num == 800 or jid_num >= 9200:
        return False
    cn = JOB_CN_NAMES.get(job_id, "").strip()
    en = str(job.get("job_name") or "").strip()
    return bool(cn or en)


def format_job_option(job: dict[str, Any]) -> str:
    """将职业目录项格式化为纯职业名称（如 '法师一转'）。"""
    if not _is_valid_player_job(job):
        return ""
    job_id = str(job.get("job_id") or "").strip()
    cn = JOB_CN_NAMES.get(job_id, "").strip()
    if cn:
        return cn
    return str(job.get("job_name") or "").strip()


def build_job_options(catalog: dict[str, Any], keyword: str = "") -> list[str]:
    """根据 skill_catalog 生成纯游戏职业下拉选项（无“全部职业”、无编号），支持关键字过滤。"""
    kw = str(keyword or "").strip().lower()
    jobs = catalog.get("jobs") if isinstance(catalog, dict) else []
    all_items: list[tuple[str, str]] = []
    for job in jobs or []:
        opt = format_job_option(job)
        if not opt:
            continue
        job_id = str(job.get("job_id") or "").strip()
        job_name = str(job.get("job_name") or "").strip()
        cn = JOB_CN_NAMES.get(job_id, "")
        search_blob = f"{opt} {job_id} {job_name} {cn}".lower()
        all_items.append((opt, search_blob))

    if not kw:
        return [opt for opt, _ in all_items]
    return [opt for opt, blob in all_items if kw in blob]


def parse_job_id_from_option(option: str, catalog: dict[str, Any] | None = None) -> str | None:
    """从职业下拉文本解析 job_id；空串返回 None。"""
    s = str(option or "").strip()
    if not s or s == "全部职业":
        return None
    if s in _JOB_CN_TO_ID:
        return _JOB_CN_TO_ID[s]
    if isinstance(catalog, dict):
        for job in catalog.get("jobs") or []:
            if not _is_valid_player_job(job):
                continue
            if format_job_option(job) == s or str(job.get("job_name") or "").strip() == s:
                return str(job.get("job_id") or "").strip()
    head = s.split()[0]
    if head.isdigit():
        return head
    return None


def format_range_passive_option(passive: dict[str, Any]) -> str:
    """将射程被动项格式化为下拉文本（如 'The Eye of Amazon (+120)'）。"""
    sid = str(passive.get("skill_id") or "").strip()
    name = str(passive.get("name") or "").strip() or sid
    try:
        bonus = int(round(float(passive.get("range_bonus") or 0.0)))
    except (TypeError, ValueError):
        bonus = 0
    return f"{name} (+{bonus})"


def build_range_passive_options(catalog: dict[str, Any]) -> list[str]:
    """生成射程被动下拉选项列表，首项固定为 '无'。"""
    passives = catalog.get("range_passives") if isinstance(catalog, dict) else []
    opts = [NO_RANGE_PASSIVE_OPTION]
    for p in passives or []:
        if isinstance(p, dict):
            opts.append(format_range_passive_option(p))
    return opts


def resolve_range_passive(option: str, catalog: dict[str, Any]) -> dict[str, Any] | None:
    """根据下拉框选中文本查找对应的 range_passive 记录；未选择或为 '无' 时返回 None。"""
    s = str(option or "").strip()
    if not s or s == NO_RANGE_PASSIVE_OPTION:
        return None
    passives = catalog.get("range_passives") if isinstance(catalog, dict) else []
    head = s.split()[0]
    for p in passives or []:
        if not isinstance(p, dict):
            continue
        if (
            format_range_passive_option(p) == s
            or str(p.get("name") or "").strip() == s
            or str(p.get("skill_id") or "").strip() == head
        ):
            return p
    return None


def format_skill_option(skill: dict[str, Any]) -> str:
    """将技能目录项格式化为纯技能名称（如 'Magic Claw'）。"""
    return (
        str(skill.get("name") or "").strip()
        or str(skill.get("name_cn") or "").strip()
        or str(skill.get("name_en") or "").strip()
        or "(未命名)"
    )


def is_damage_skill(skill: dict[str, Any]) -> bool:
    """判断技能是否为有名称的伤害攻击技能（排除被动、纯 Buff、瞬移、缓速及无名技能）。"""
    if not isinstance(skill, dict) or bool(skill.get("is_passive")):
        return False
    name = (
        str(skill.get("name") or "").strip()
        or str(skill.get("name_cn") or "").strip()
        or str(skill.get("name_en") or "").strip()
    )
    if not name:
        return False
    name_low = name.lower()
    if "teleport" in name_low or name_low in {"slow", "threaten", "steal"}:
        return False
    try:
        atk_cnt = int(skill.get("attackCount") or 0)
    except (TypeError, ValueError):
        atk_cnt = 0
    try:
        mob_cnt = int(skill.get("mobCount") or 0)
    except (TypeError, ValueError):
        mob_cnt = 0
    if atk_cnt > 0:
        return True
    if mob_cnt > 0 and skill.get("time") is None:
        return True
    return False


def filter_skills_by_job(
    catalog: dict[str, Any],
    job_id: str | None = None,
    *,
    include_passive: bool = False,
    keyword: str = "",
) -> list[dict[str, Any]]:
    """按职业（可选）与关键字（可选）过滤伤害攻击技能列表。"""
    skills = catalog.get("skills") if isinstance(catalog, dict) else []
    target_job = None
    if job_id is not None:
        raw_j = str(job_id).strip()
        if raw_j and raw_j != "全部职业":
            target_job = parse_job_id_from_option(raw_j, catalog) or raw_j.split()[0]
    kw = str(keyword or "").strip().lower()

    out: list[dict[str, Any]] = []
    for s in skills or []:
        if not isinstance(s, dict):
            continue
        s_job = str(s.get("job_id") or "").strip()
        if s_job.isdigit() and (int(s_job) == 800 or int(s_job) >= 9200):
            continue
        if not include_passive and not is_damage_skill(s):
            continue
        if include_passive and not (
            str(s.get("name") or "").strip()
            or str(s.get("name_cn") or "").strip()
            or str(s.get("name_en") or "").strip()
        ):
            continue
        if target_job is not None and s_job != target_job:
            sid = str(s.get("skill_id") or "").strip()
            if not (sid == MELEE_NORMAL_ATTACK_SKILL_ID and target_job in MELEE_NORMAL_ATTACK_JOB_IDS):
                continue
        if kw:
            blob = " ".join(
                str(s.get(k) or "")
                for k in ("skill_id", "name", "name_en", "name_cn", "job_id", "job_name")
            ).lower()
            if kw not in blob and kw not in format_skill_option(s).lower():
                continue
        out.append(s)
    return out


def is_ranged_skill(skill: dict[str, Any]) -> bool:
    """判断技能是否为可享受射程被动增益的远程攻击技能。"""
    if not isinstance(skill, dict) or bool(skill.get("is_passive")):
        return False
    if str(skill.get("direction_mode") or "").strip() == "bidirectional":
        return False

    raw_action = skill.get("action")
    actions: list[str] = []
    if isinstance(raw_action, str) and raw_action.strip():
        actions = [raw_action.strip().lower()]
    elif isinstance(raw_action, list):
        actions = [str(a).strip().lower() for a in raw_action if str(a).strip()]

    if any(a.startswith("shoot") for a in actions):
        return True
    if actions and all(a.startswith(("swing", "stab", "savage")) for a in actions):
        return False

    desc_low = str(skill.get("desc") or "").lower()
    name_low = str(skill.get("name") or skill.get("name_en") or "").lower()
    if "swings the bow" in desc_low or "using a dagger" in desc_low or "with a dagger" in desc_low:
        return False
    if "teleport" in name_low:
        return False

    # 纯自身 Buff（无 mobCount/attackCount 且有持续时间 time）不视为远程攻击
    if skill.get("mobCount") is None and skill.get("attackCount") is None and skill.get("time") is not None:
        return False

    try:
        reach_x = float(skill.get("reach_x") or 0.0)
    except (TypeError, ValueError):
        reach_x = 0.0

    if skill.get("lt") is None and reach_x >= 180.0:
        return True
    if any(tok in desc_low for tok in ("fires an arrow", "fires a ", "throwing star", "projectile")):
        return True
    return False


def _opt_float(val: Any, default: float) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def compute_skill_autofill(
    skill: dict[str, Any],
    *,
    range_passive: dict[str, Any] | None = None,
    range_bonus: float = 0.0,
    slot: str = "single_skill",
    current_min_targets: int | None = None,
) -> dict[str, Any]:
    """根据选中技能与可选射程被动，计算自动填充的范围、方向与群攻最少怪数。"""
    base_reach_x = max(1.0, _opt_float(skill.get("reach_x"), 110.0))
    behind_x = max(0.0, _opt_float(skill.get("behind_x"), 0.0))
    reach_y_up = max(0.0, _opt_float(skill.get("reach_y_up"), 45.0))
    reach_y_down = max(0.0, _opt_float(skill.get("reach_y_down"), 25.0))

    raw_dir = str(skill.get("direction_mode") or "unidirectional").strip()
    direction_mode = raw_dir if raw_dir in ALLOWED_DIRECTION_MODES else "unidirectional"

    passive_bonus = 0.0
    if isinstance(range_passive, dict):
        try:
            passive_bonus = max(0.0, float(range_passive.get("range_bonus") or 0.0))
        except (TypeError, ValueError):
            passive_bonus = 0.0
    elif range_bonus:
        passive_bonus = max(0.0, float(range_bonus))

    applied_bonus = passive_bonus if (passive_bonus > 0.0 and is_ranged_skill(skill)) else 0.0
    reach_x = base_reach_x + applied_bonus

    try:
        raw_min_targets = int(skill.get("min_targets") or 1)
    except (TypeError, ValueError):
        raw_min_targets = 1

    if slot == "aoe_skill":
        if raw_min_targets >= 2:
            min_targets = min(10, raw_min_targets)
        elif current_min_targets is not None and 2 <= int(current_min_targets) <= 10:
            min_targets = int(current_min_targets)
        else:
            min_targets = 3
    else:
        min_targets = max(1, raw_min_targets)

    slot_default_lock = 320.0 if slot == "aoe_skill" else (240.0 if slot == "sub_attack" else 220.0)
    raw_lock = skill.get("cast_lock_ms")
    if raw_lock is None or raw_lock == "":
        raw_lock = skill.get("delay_ms")
    if raw_lock is None or raw_lock == "":
        raw_lock = skill.get("delay")
    cast_lock_ms = max(0.0, min(10000.0, _opt_float(raw_lock, slot_default_lock)))

    return {
        "skill_id": str(skill.get("skill_id") or "").strip(),
        "name": str(skill.get("name") or skill.get("name_en") or "").strip(),
        "reach_x": reach_x,
        "behind_x": behind_x,
        "reach_y_up": reach_y_up,
        "reach_y_down": reach_y_down,
        "direction_mode": direction_mode,
        "direction_label": DIRECTION_MODE_TO_LABEL.get(direction_mode, "单向"),
        "min_targets": min_targets,
        "range_bonus_applied": applied_bonus,
        "cast_lock_ms": cast_lock_ms,
    }


def match_skill_in_catalog(
    spec: SkillSpec | None,
    catalog: dict[str, Any],
    preferred_job_id: str | None = None,
) -> dict[str, Any] | None:
    """根据已保存的 SkillSpec（name / reach_x / behind_x / reach_y / direction_mode）在 skill_catalog 中匹配技能。"""
    if spec is None or not isinstance(catalog, dict):
        return None
    candidates = filter_skills_by_job(catalog, None)
    if not candidates:
        return None

    spec_name = str(spec.name or "").strip().lower()
    pref_jid = str(preferred_job_id or "").strip() or None
    passives = [p for p in (catalog.get("range_passives") or []) if isinstance(p, dict)]
    passive_bonuses = [0.0]
    for p in passives:
        try:
            b = float(p.get("range_bonus") or 0.0)
            if b > 0.0:
                passive_bonuses.append(b)
        except (TypeError, ValueError):
            pass

    def _param_distance(s: dict[str, Any]) -> float:
        s_rx = _opt_float(s.get("reach_x"), 110.0)
        s_bx = _opt_float(s.get("behind_x"), 0.0)
        s_yu = _opt_float(s.get("reach_y_up"), 45.0)
        s_yd = _opt_float(s.get("reach_y_down"), 25.0)
        s_dir = str(s.get("direction_mode") or "unidirectional").strip()
        bonuses = passive_bonuses if is_ranged_skill(s) else [0.0]
        dx = min(abs((s_rx + b) - float(spec.reach_x)) for b in bonuses)
        dir_pen = 0.0 if s_dir == spec.direction_mode else 500.0
        return (
            dir_pen
            + dx
            + abs(s_bx - float(spec.behind_x))
            + abs(s_yu - float(spec.reach_y_up))
            + abs(s_yd - float(spec.reach_y_down))
        )

    def _job_rank(s: dict[str, Any]) -> int:
        if pref_jid is None:
            return 0
        s_jid = str(s.get("job_id") or "").strip()
        if s_jid == pref_jid:
            return 0
        if (
            str(s.get("skill_id") or "").strip() == MELEE_NORMAL_ATTACK_SKILL_ID
            and pref_jid in MELEE_NORMAL_ATTACK_JOB_IDS
        ):
            return 1
        return 2

    # 1. 优先精确匹配名称或 skill_id
    if spec_name:
        exact_matches: list[dict[str, Any]] = []
        for s in candidates:
            keys = {
                format_skill_option(s).strip().lower(),
                str(s.get("name") or "").strip().lower(),
                str(s.get("name_en") or "").strip().lower(),
                str(s.get("name_cn") or "").strip().lower(),
                str(s.get("skill_id") or "").strip().lower(),
            }
            keys.discard("")
            if spec_name in keys:
                exact_matches.append(s)
        if exact_matches:
            return min(exact_matches, key=lambda s: (_job_rank(s), _param_distance(s)))

    # 2. 回退参数匹配（兼容旧配置中 name 为 primary_single / sub_attack / primary_aoe 的情形）
    param_matches: list[tuple[int, float, dict[str, Any]]] = []
    for s in candidates:
        s_dir = str(s.get("direction_mode") or "unidirectional").strip()
        if s_dir != spec.direction_mode:
            continue
        s_rx = _opt_float(s.get("reach_x"), 110.0)
        s_bx = _opt_float(s.get("behind_x"), 0.0)
        s_yu = _opt_float(s.get("reach_y_up"), 45.0)
        s_yd = _opt_float(s.get("reach_y_down"), 25.0)
        bonuses = passive_bonuses if is_ranged_skill(s) else [0.0]
        dx = min(abs((s_rx + b) - float(spec.reach_x)) for b in bonuses)
        db = abs(s_bx - float(spec.behind_x))
        dyu = abs(s_yu - float(spec.reach_y_up))
        dyd = abs(s_yd - float(spec.reach_y_down))
        if dx <= 1.0 and db <= 1.0 and dyu <= 5.0 and dyd <= 5.0:
            param_matches.append((_job_rank(s), dx + db + dyu + dyd, s))

    if param_matches:
        param_matches.sort(key=lambda item: (item[0], item[1]))
        return param_matches[0][2]
    return None


def infer_profile_skill_echo(
    profile: SkillsProfile,
    catalog: dict[str, Any],
) -> dict[str, Any]:
    """根据 skills_profile 与 skill_catalog 推断打开 SettingsDialog 时应回显的职业、射程被动与各槽位技能。"""
    slot_specs: dict[str, SkillSpec | None] = {
        "single_skill": profile.single_skill,
        "sub_attack": profile.sub_attack,
        "aoe_skill": profile.aoe_skill,
    }
    first_pass: dict[str, dict[str, Any] | None] = {
        fk: match_skill_in_catalog(spec, catalog)
        for fk, spec in slot_specs.items()
    }

    # 优先采用非“新手(000)”职业，避免近战普攻(0000000)覆盖主职业
    inferred_job_id: str | None = None
    for fk in ("single_skill", "sub_attack", "aoe_skill"):
        m = first_pass.get(fk)
        if m is not None:
            jid = str(m.get("job_id") or "").strip()
            if jid and jid != "000":
                inferred_job_id = jid
                break
    if inferred_job_id is None:
        for fk in ("single_skill", "sub_attack", "aoe_skill"):
            m = first_pass.get(fk)
            if m is not None:
                jid = str(m.get("job_id") or "").strip()
                if jid:
                    inferred_job_id = jid
                    break

    matched_skills: dict[str, dict[str, Any] | None] = {}
    for fk, spec in slot_specs.items():
        matched_skills[fk] = (
            match_skill_in_catalog(spec, catalog, preferred_job_id=inferred_job_id)
            if inferred_job_id is not None
            else first_pass.get(fk)
        )

    job_option = ""
    if inferred_job_id is not None:
        for job in (catalog.get("jobs") or []) if isinstance(catalog, dict) else []:
            if str(job.get("job_id") or "").strip() == inferred_job_id:
                job_option = format_job_option(job)
                break
        if not job_option:
            job_option = JOB_CN_NAMES.get(inferred_job_id, "")

    # 推断是否使用了射程被动增益
    passive_option = NO_RANGE_PASSIVE_OPTION
    inferred_range_bonus = 0.0
    passives = [p for p in (catalog.get("range_passives") or []) if isinstance(p, dict)]
    for fk in ("single_skill", "sub_attack", "aoe_skill"):
        spec = slot_specs[fk]
        m = matched_skills.get(fk)
        if spec is None or m is None or not is_ranged_skill(m):
            continue
        base_rx = _opt_float(m.get("reach_x"), 110.0)
        for p in passives:
            try:
                bonus = float(p.get("range_bonus") or 0.0)
            except (TypeError, ValueError):
                bonus = 0.0
            if bonus > 0.0 and abs((base_rx + bonus) - float(spec.reach_x)) <= 1.0:
                passive_option = format_range_passive_option(p)
                inferred_range_bonus = bonus
                break
        if passive_option != NO_RANGE_PASSIVE_OPTION:
            break
        diff = float(spec.reach_x) - base_rx
        if diff > 1.0 and inferred_range_bonus <= 0.0:
            inferred_range_bonus = round(diff, 1)

    return {
        "job_id": inferred_job_id,
        "job_option": job_option,
        "range_passive_option": passive_option,
        "range_bonus": inferred_range_bonus,
        "skills": matched_skills,
        "skill_options": {
            fk: (format_skill_option(m) if m is not None else "")
            for fk, m in matched_skills.items()
        },
    }


def _parse_hex_vk(text: str) -> int | None:
    s = str(text or "").strip()
    if s.lower().startswith("0x"):
        try:
            v = int(s, 16)
        except ValueError:
            return None
        if 1 <= v <= 0xFF:
            return v
    return None


def vk_to_label(vk_str: str) -> str:
    """将虚拟键码字符串（如 '0x44'、'0x21'）转为人类可读标签（如 'D'、'PgUp'）。"""
    s = str(vk_str or "").strip()
    if not s:
        return ""
    v = _parse_hex_vk(s)
    if v is not None:
        return _VK_TO_LABEL.get(v, f"0x{v:02X}")
    low = s.lower()
    if low in _LABEL_TO_VK:
        return _VK_TO_LABEL[_LABEL_TO_VK[low]]
    return s


def label_to_vk(label: str) -> str:
    """将按键名称或 '0x..' 十六进制串统一转为规范 '0xXX' 虚拟键码。"""
    s = str(label or "").strip()
    if not s:
        raise ValueError("按键不能为空")
    v = _parse_hex_vk(s)
    if v is not None:
        return f"0x{v:02X}"
    low = s.lower()
    if low in _LABEL_TO_VK:
        return f"0x{_LABEL_TO_VK[low]:02X}"
    raise ValueError(f"不支持的按键名称或键码: {label!r}")


def tk_event_to_vk(event: Any) -> str | None:
    """将 Tk `<KeyPress>` 事件转为规范 '0xXX' 虚拟键码，无法识别时返回 None。"""
    keysym = str(getattr(event, "keysym", "") or "").strip()
    if keysym:
        try:
            return label_to_vk(keysym)
        except ValueError:
            pass
    kc = getattr(event, "keycode", None)
    if isinstance(kc, int) and 0x08 <= kc <= 0xFE:
        return f"0x{kc:02X}"
    return None


def _coerce_buff_spec(item: TimedBuffSpec | dict[str, Any], idx: int) -> TimedBuffSpec:
    if isinstance(item, TimedBuffSpec):
        raw_key = item.key
        name = item.name or f"buff_{idx + 1}"
        enabled = bool(item.enabled)
        interval_s = float(item.interval_s)
        jitter_s = float(item.jitter_s)
        cast_lock_ms = float(item.cast_lock_ms)
    elif isinstance(item, dict):
        raw_key = str(item.get("key", "")).strip()
        name = str(item.get("name") or f"buff_{idx + 1}").strip()
        enabled = bool(item.get("enabled", False))
        interval_s = float(item.get("interval_s", 120.0))
        jitter_s = float(item.get("jitter_s", 5.0))
        cast_lock_ms = float(item.get("cast_lock_ms", 250.0))
    else:
        raise ValueError(f"buffs[{idx}]: 不支持的类型")

    vk = label_to_vk(raw_key)
    if interval_s < 5.0:
        raise ValueError(f"buffs[{idx}].interval_s 必须 >= 5 秒")
    if jitter_s < 1.0:
        raise ValueError(f"buffs[{idx}].jitter_s 必须 >= 1 秒")
    return TimedBuffSpec(
        name=name,
        key=vk,
        enabled=enabled,
        interval_s=interval_s,
        jitter_s=jitter_s,
        cast_lock_ms=max(0.0, cast_lock_ms),
    )


def _coerce_direction_mode(raw: Any, label: str) -> str:
    s = str(raw or "").strip()
    mode = LABEL_TO_DIRECTION_MODE.get(s)
    if mode is None or mode not in ALLOWED_DIRECTION_MODES:
        raise ValueError(f"{label}.direction_mode: 不支持的方向模式 {raw!r}")
    return mode


def _apply_skill_overrides(
    base: SkillSpec,
    overrides: dict[str, Any] | None,
    label: str,
    enabled_override: bool | None = None,
    min_targets_override: int | None = None,
) -> SkillSpec:
    ov = dict(overrides or {})
    direction_mode = (
        _coerce_direction_mode(ov["direction_mode"], label)
        if "direction_mode" in ov and ov["direction_mode"] is not None
        else base.direction_mode
    )
    reach_x = float(ov["reach_x"]) if "reach_x" in ov and ov["reach_x"] is not None else float(base.reach_x)
    behind_x = float(ov["behind_x"]) if "behind_x" in ov and ov["behind_x"] is not None else float(base.behind_x)
    reach_y_up = (
        float(ov["reach_y_up"])
        if "reach_y_up" in ov and ov["reach_y_up"] is not None
        else float(base.reach_y_up)
    )
    reach_y_down = (
        float(ov["reach_y_down"])
        if "reach_y_down" in ov and ov["reach_y_down"] is not None
        else float(base.reach_y_down)
    )
    if reach_x < 1.0:
        raise ValueError(f"{label}.reach_x 必须 >= 1")
    if behind_x < 0.0 or reach_y_up < 0.0 or reach_y_down < 0.0:
        raise ValueError(f"{label}: 攻击范围偏移不允许为负数")

    enabled = bool(base.enabled)
    if "enabled" in ov and ov["enabled"] is not None:
        enabled = bool(ov["enabled"])
    if enabled_override is not None:
        enabled = bool(enabled_override)

    min_targets = int(base.min_targets)
    if "min_targets" in ov and ov["min_targets"] is not None:
        min_targets = int(ov["min_targets"])
    if min_targets_override is not None:
        min_targets = int(min_targets_override)
    if min_targets < 1:
        raise ValueError(f"{label}.min_targets 必须 >= 1")

    name = base.name
    if "name" in ov and ov["name"] is not None:
        raw_name = str(ov["name"]).strip()
        if raw_name:
            name = raw_name

    cast_lock_ms = (
        float(ov["cast_lock_ms"])
        if "cast_lock_ms" in ov and ov["cast_lock_ms"] is not None
        else float(base.cast_lock_ms)
    )
    if not (0.0 <= cast_lock_ms <= 10000.0):
        raise ValueError(f"{label}.cast_lock_ms 必须在 0~10000 之间，收到 {cast_lock_ms}")

    cast_lock_jitter_pct = (
        float(ov["cast_lock_jitter_pct"])
        if "cast_lock_jitter_pct" in ov and ov["cast_lock_jitter_pct"] is not None
        else float(base.cast_lock_jitter_pct)
    )
    if not (0.0 <= cast_lock_jitter_pct <= 200.0):
        raise ValueError(
            f"{label}.cast_lock_jitter_pct 必须在 0~200 之间，收到 {cast_lock_jitter_pct}"
        )

    return SkillSpec(
        name=name,
        key=base.key,
        reach_x=reach_x,
        behind_x=behind_x,
        reach_y_up=reach_y_up,
        reach_y_down=reach_y_down,
        cooldown_s=base.cooldown_s,
        cast_lock_ms=cast_lock_ms,
        min_targets=min_targets,
        allow_while_moving=base.allow_while_moving,
        enabled=enabled,
        hold_attack=base.hold_attack,
        hold_ms=base.hold_ms,
        direction_mode=direction_mode,
        cast_lock_jitter_pct=cast_lock_jitter_pct,
    )


def save_ui_settings(
    bot_cfg_path: str | Path | None,
    skills_cfg_path: str | Path | None,
    keymap_updates: dict[str, str],
    hp_threshold: float,
    mp_threshold: float,
    dual_attack_enabled: bool,
    buffs: Sequence[TimedBuffSpec | dict[str, Any]],
    sub_attack_prob: float | None = None,
    aoe_enabled: bool | None = None,
    aoe_min_targets: int | None = None,
    skill_ranges: dict[str, dict[str, Any]] | None = None,
    sit_heal_enabled: bool | None = None,
    sit_heal_threshold: float | None = None,
    sit_heal_target_pct: float | None = None,
    physics_cfg_path: str | Path | None = None,
    move_speed_pct: float | None = None,
    jump_power_pct: float | None = None,
) -> tuple[dict[str, str], SkillsProfile]:
    """原子持久化按键映射、吃药阈值、双技能防呆板、技能方向/范围、定时 Buff 与角色物理百分比，严格保留 `hid.armed` 等无关配置。"""
    bot_p = (
        DEFAULT_CONFIG
        if bot_cfg_path is None or str(bot_cfg_path).strip() == ""
        else resolve_workspace_path(bot_cfg_path)
    )
    skills_p = (
        DEFAULT_SKILLS_PROFILE
        if skills_cfg_path is None or str(skills_cfg_path).strip() == ""
        else resolve_workspace_path(skills_cfg_path)
    )

    hp_thr = float(hp_threshold)
    mp_thr = float(mp_threshold)
    if not (0.0 <= hp_thr <= 99.0):
        raise ValueError(f"HP 吃药阈值必须在 0~99 之间，收到 {hp_thr}")
    if not (0.0 <= mp_thr <= 99.0):
        raise ValueError(f"MP 吃药阈值必须在 0~99 之间，收到 {mp_thr}")

    if move_speed_pct is not None:
        if isinstance(move_speed_pct, bool):
            raise ValueError(f"移动速度(%) 必须是数字，收到 {move_speed_pct!r}")
        ms_val = float(move_speed_pct)
        if not (50.0 <= ms_val <= 200.0):
            raise ValueError(f"移动速度(%) 必须在 50~200 之间，收到 {ms_val}")
    else:
        ms_val = None

    if jump_power_pct is not None:
        if isinstance(jump_power_pct, bool):
            raise ValueError(f"跳跃力(%) 必须是数字，收到 {jump_power_pct!r}")
        jp_val = float(jump_power_pct)
        if not (50.0 <= jp_val <= 200.0):
            raise ValueError(f"跳跃力(%) 必须在 50~200 之间，收到 {jp_val}")
    else:
        jp_val = None

    norm_keymap_updates: dict[str, str] = {}
    for k, v in (keymap_updates or {}).items():
        k_clean = str(k).strip()
        if not k_clean:
            continue
        norm_keymap_updates[k_clean] = label_to_vk(str(v))

    coerced_buffs = tuple(_coerce_buff_spec(b, idx) for idx, b in enumerate(buffs or ()))

    # 1. 原子更新 bot_config.json（仅改 hid.keymap，绝不改动 hid.armed 与其他配置段）
    raw_bot = json.loads(bot_p.read_text(encoding="utf-8-sig"))
    if not isinstance(raw_bot, dict):
        raise ValueError("bot_config.json 顶层必须是 JSON 对象")
    hid_sec = raw_bot.get("hid")
    if not isinstance(hid_sec, dict):
        raise ValueError("bot_config.json 缺少 hid 配置段")
    orig_armed = hid_sec.get("armed")
    keymap = dict(hid_sec.get("keymap") or {})
    keymap.update(norm_keymap_updates)
    hid_sec["keymap"] = keymap
    if orig_armed is not None:
        hid_sec["armed"] = orig_armed

    tmp_bot = bot_p.parent / f".{bot_p.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        tmp_bot.write_text(
            json.dumps(raw_bot, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_bot, bot_p)
    except Exception:
        try:
            if tmp_bot.exists():
                os.remove(tmp_bot)
        except OSError:
            pass
        raise

    # 2. 原子更新 skills_profile.json
    cur_prof = load_skills_profile(skills_p)
    new_sub_prob = (
        float(cur_prof.sub_attack_prob)
        if sub_attack_prob is None
        else float(sub_attack_prob)
    )
    if not (0.0 <= new_sub_prob <= 1.0):
        raise ValueError(f"副攻概率必须在 0~1 之间，收到 {new_sub_prob}")

    aoe_min_t: int | None = None
    if aoe_min_targets is not None:
        if isinstance(aoe_min_targets, bool):
            raise ValueError(f"群攻最少怪数必须是整数，收到 {aoe_min_targets!r}")
        aoe_min_t = int(aoe_min_targets)
        if not (2 <= aoe_min_t <= 10):
            raise ValueError(f"群攻最少怪数必须在 2~10 之间，收到 {aoe_min_t}")

    ranges_map = dict(skill_ranges or {})
    new_single = _apply_skill_overrides(
        cur_prof.single_skill,
        ranges_map.get("single_skill"),
        "single_skill",
    )
    base_sub = cur_prof.sub_attack if cur_prof.sub_attack is not None else default_skills_profile().sub_attack
    new_sub = (
        _apply_skill_overrides(base_sub, ranges_map.get("sub_attack"), "sub_attack")
        if base_sub is not None
        else None
    )
    new_aoe = _apply_skill_overrides(
        cur_prof.aoe_skill,
        ranges_map.get("aoe_skill"),
        "aoe_skill",
        enabled_override=aoe_enabled,
        min_targets_override=aoe_min_t,
    )

    new_sit_enabled = (
        bool(cur_prof.potions.sit_heal_enabled)
        if sit_heal_enabled is None
        else bool(sit_heal_enabled)
    )
    new_sit_thr = (
        float(cur_prof.potions.sit_heal_threshold)
        if sit_heal_threshold is None
        else float(sit_heal_threshold)
    )
    new_sit_target = (
        float(cur_prof.potions.sit_heal_target_pct)
        if sit_heal_target_pct is None
        else float(sit_heal_target_pct)
    )
    if not (0.0 <= new_sit_thr <= 99.0):
        raise ValueError(f"安全区坐椅子回血阈值必须在 0~99 之间，收到 {new_sit_thr}")
    if not (1.0 <= new_sit_target <= 100.0):
        raise ValueError(f"安全区坐椅子回血目标必须在 1~100 之间，收到 {new_sit_target}")
    if new_sit_target < new_sit_thr:
        raise ValueError("安全区坐椅子回血目标百分比必须 >= 触发阈值")

    new_pots = PotionPolicy(
        hp_pot_key=cur_prof.potions.hp_pot_key,
        mp_pot_key=cur_prof.potions.mp_pot_key,
        hp_pot_threshold=hp_thr,
        mp_pot_threshold=mp_thr,
        hp_cooldown_s=cur_prof.potions.hp_cooldown_s,
        mp_cooldown_s=cur_prof.potions.mp_cooldown_s,
        jitter_min_s=cur_prof.potions.jitter_min_s,
        jitter_max_s=cur_prof.potions.jitter_max_s,
        sit_heal_enabled=new_sit_enabled,
        sit_heal_threshold=new_sit_thr,
        sit_heal_target_pct=new_sit_target,
    )
    new_prof = SkillsProfile(
        single_skill=new_single,
        aoe_skill=new_aoe,
        potions=new_pots,
        secondary_aoe=cur_prof.secondary_aoe,
        default_mode=cur_prof.default_mode,
        dual_attack_enabled=bool(dual_attack_enabled),
        sub_attack=new_sub,
        buffs=coerced_buffs,
        sub_attack_prob=new_sub_prob,
    )
    save_skills_profile(new_prof, skills_p)

    # 3. 原子更新 physics_profile.json（仅改 move_speed_pct / jump_power_pct，保留其余标定项）
    if ms_val is not None or jp_val is not None:
        if physics_cfg_path is not None and str(physics_cfg_path).strip() != "":
            phys_p = resolve_workspace_path(physics_cfg_path)
        else:
            nav_rel = (raw_bot.get("navigation") or {}).get("physics_profile_path")
            phys_p = resolve_workspace_path(nav_rel) if nav_rel else DEFAULT_PROFILE
        raw_phys = json.loads(phys_p.read_text(encoding="utf-8-sig"))
        if not isinstance(raw_phys, dict):
            raise ValueError("physics_profile.json 顶层必须是 JSON 对象")
        if ms_val is not None:
            raw_phys["move_speed_pct"] = round(ms_val, 2)
        if jp_val is not None:
            raw_phys["jump_power_pct"] = round(jp_val, 2)
        validate_profile(raw_phys)
        tmp_phys = phys_p.parent / f".{phys_p.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            tmp_phys.write_text(
                json.dumps(raw_phys, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp_phys, phys_p)
        except Exception:
            try:
                if tmp_phys.exists():
                    os.remove(tmp_phys)
            except OSError:
                pass
            raise

    return keymap, new_prof


class SettingsDialog:
    """暗色主题 Tk 模态设置面板（按键绑定 / 自动吃药 / 定时随机抖动 Buff）。"""

    BG = "#181d24"
    CARD_BG = "#0d1117"
    FG = "#e6edf3"
    MUTED = "#8b949e"
    ACCENT = "#1f6feb"
    SUCCESS = "#238636"

    def __init__(
        self,
        parent: Any,
        bot_cfg_path: str | Path | None = None,
        skills_cfg_path: str | Path | None = None,
        on_saved: Callable[[dict[str, str], SkillsProfile], None] | None = None,
        skill_catalog_path: str | Path | None = None,
        physics_cfg_path: str | Path | None = None,
    ) -> None:
        import tkinter as tk
        from tkinter import messagebox, ttk

        self._tk = tk
        self._ttk = ttk
        self._messagebox = messagebox
        self._parent = parent
        self._bot_cfg_path = (
            DEFAULT_CONFIG
            if bot_cfg_path is None or str(bot_cfg_path).strip() == ""
            else resolve_workspace_path(bot_cfg_path)
        )
        self._skills_cfg_path = (
            DEFAULT_SKILLS_PROFILE
            if skills_cfg_path is None or str(skills_cfg_path).strip() == ""
            else resolve_workspace_path(skills_cfg_path)
        )
        self._on_saved = on_saved
        self._recording_target: tuple[Any, Any] | None = None
        self._skill_catalog: dict[str, Any] = load_skill_catalog(skill_catalog_path)
        self._selected_catalog_skills: dict[str, dict[str, Any]] = {}
        self._skill_option_lookup: dict[str, dict[str, dict[str, Any]]] = {}

        raw_bot = json.loads(self._bot_cfg_path.read_text(encoding="utf-8-sig"))
        self._cur_keymap: dict[str, str] = dict((raw_bot.get("hid") or {}).get("keymap") or {})
        self._cur_profile: SkillsProfile = load_skills_profile(self._skills_cfg_path)
        if physics_cfg_path is not None and str(physics_cfg_path).strip() != "":
            self._physics_cfg_path = resolve_workspace_path(physics_cfg_path)
        else:
            nav_rel = (raw_bot.get("navigation") or {}).get("physics_profile_path")
            self._physics_cfg_path = resolve_workspace_path(nav_rel) if nav_rel else DEFAULT_PROFILE
        cur_move_speed_pct = 100.0
        cur_jump_power_pct = 100.0
        try:
            phys_prof = load_physics_profile(self._physics_cfg_path)
            cur_move_speed_pct = float(phys_prof.move_speed_pct)
            cur_jump_power_pct = float(phys_prof.jump_power_pct)
        except Exception:  # noqa: BLE001
            pass

        win = tk.Toplevel(parent)
        self.win = win
        win.title("按键 / 技能范围 / 吃药 / 定时 Buff 设置")
        win.configure(bg=self.BG)
        win.resizable(False, True)
        if parent is not None:
            win.transient(parent)
        win.grab_set()
        win.bind("<KeyPress>", self._on_key_press)
        win.protocol("WM_DELETE_WINDOW", self._on_close)

        self._key_vars: dict[str, Any] = {}
        self._key_rec_btns: dict[str, Any] = {}
        self._skill_range_rows: dict[str, dict[str, Any]] = {}
        self._buff_rows: list[dict[str, Any]] = []
        self._var_job = tk.StringVar(value="")
        self._var_range_passive = tk.StringVar(value="0")
        self._job_combo: Any = None
        self._passive_entry: Any = None
        self._var_dual = tk.BooleanVar(value=bool(self._cur_profile.dual_attack_enabled))
        self._var_sub_prob = tk.StringVar(
            value=f"{round(float(self._cur_profile.sub_attack_prob) * 100.0):d}"
        )
        self._var_aoe_enabled = tk.BooleanVar(value=bool(self._cur_profile.aoe_skill.enabled))
        aoe_min_default = max(2, min(10, int(self._cur_profile.aoe_skill.min_targets)))
        self._var_aoe_min_targets = tk.StringVar(value=str(aoe_min_default))
        self._var_hp = tk.StringVar(value=f"{self._cur_profile.potions.hp_pot_threshold:.0f}")
        self._var_mp = tk.StringVar(value=f"{self._cur_profile.potions.mp_pot_threshold:.0f}")
        self._var_sit_heal_enabled = tk.BooleanVar(value=bool(self._cur_profile.potions.sit_heal_enabled))
        self._var_sit_heal_threshold = tk.StringVar(value=f"{self._cur_profile.potions.sit_heal_threshold:.0f}")
        self._var_move_speed_pct = tk.StringVar(value=self._fmt_num(cur_move_speed_pct))
        self._var_jump_power_pct = tk.StringVar(value=self._fmt_num(cur_jump_power_pct))
        self._var_status = tk.StringVar(value="提示：可先选职业与技能自动填充范围，或点击“录键”录入按键；保存后立即热重载。")

        self._build_ui()

    @staticmethod
    def _fmt_num(val: float) -> str:
        s = f"{float(val):.1f}"
        return s.rstrip("0").rstrip(".")

    def _build_ui(self) -> None:
        tk = self._tk

        # 底部固定栏先行 pack(side=BOTTOM)，确保“保存并应用/取消”在任何分辨率下绝不被裁剪
        footer_wrap = tk.Frame(self.win, bg=self.BG, padx=12, pady=8)
        footer_wrap.pack(side=tk.BOTTOM, fill=tk.X)

        tk.Label(
            footer_wrap,
            textvariable=self._var_status,
            fg=self.MUTED,
            bg=self.BG,
            font=("Microsoft YaHei UI", 8),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 6))

        footer = tk.Frame(footer_wrap, bg=self.BG)
        footer.pack(fill=tk.X)
        tk.Button(
            footer,
            text="保存并应用",
            bg=self.SUCCESS,
            fg="#ffffff",
            activebackground="#2ea043",
            relief=tk.FLAT,
            font=("Microsoft YaHei UI", 9, "bold"),
            padx=14,
            pady=4,
            command=self._on_save,
        ).pack(side=tk.RIGHT, padx=(6, 0))

        tk.Button(
            footer,
            text="取消",
            bg="#30363d",
            fg=self.FG,
            activebackground="#484f58",
            relief=tk.FLAT,
            font=("Microsoft YaHei UI", 9),
            padx=12,
            pady=4,
            command=self._on_close,
        ).pack(side=tk.RIGHT)

        # 中部可滚动容器，适配小屏与高 DPI
        scroll_host = tk.Frame(self.win, bg=self.BG)
        scroll_host.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        canvas = tk.Canvas(scroll_host, bg=self.BG, highlightthickness=0, bd=0)
        vbar = tk.Scrollbar(scroll_host, orient=tk.VERTICAL, command=canvas.yview)
        canvas.configure(yscrollcommand=vbar.set)
        vbar.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        body = tk.Frame(canvas, bg=self.BG, padx=12, pady=8)
        win_id = canvas.create_window((0, 0), window=body, anchor="nw")

        def _sync_scroll(_ev: Any = None) -> None:
            canvas.configure(scrollregion=canvas.bbox("all"))

        def _sync_width(ev: Any) -> None:
            canvas.itemconfigure(win_id, width=ev.width)

        def _on_wheel(ev: Any) -> None:
            delta = getattr(ev, "delta", 0)
            if delta:
                canvas.yview_scroll(int(-delta / 120), "units")

        body.bind("<Configure>", _sync_scroll)
        canvas.bind("<Configure>", _sync_width)
        canvas.bind("<MouseWheel>", _on_wheel)

        ttk = self._ttk
        style = ttk.Style(self.win)
        try:
            if "clam" in style.theme_names():
                style.theme_use("clam")
            combo_cfg = dict(
                fieldbackground="#21262d",
                background="#30363d",
                foreground="#e6edf3",
                selectbackground="#1f6feb",
                selectforeground="#ffffff",
                arrowcolor="#e6edf3",
                insertcolor="#e6edf3",
                bordercolor="#30363d",
                lightcolor="#30363d",
                darkcolor="#21262d",
            )
            style.configure("TCombobox", **combo_cfg)
            style.configure("Dark.TCombobox", **combo_cfg)
            combo_map = dict(
                fieldbackground=[
                    ("readonly", "#21262d"),
                    ("disabled", "#161b22"),
                    ("focus", "#21262d"),
                    ("active", "#21262d"),
                ],
                foreground=[
                    ("readonly", "#e6edf3"),
                    ("disabled", "#8b949e"),
                    ("focus", "#e6edf3"),
                    ("active", "#e6edf3"),
                ],
                background=[
                    ("readonly", "#30363d"),
                    ("active", "#3b434b"),
                    ("pressed", "#1f6feb"),
                ],
                selectbackground=[
                    ("readonly", "#1f6feb"),
                    ("focus", "#1f6feb"),
                ],
                selectforeground=[
                    ("readonly", "#ffffff"),
                    ("focus", "#ffffff"),
                ],
                arrowcolor=[
                    ("disabled", "#8b949e"),
                    ("active", "#ffffff"),
                ],
            )
            style.map("TCombobox", **combo_map)
            style.map("Dark.TCombobox", **combo_map)
            self.win.option_add("*TCombobox*Listbox*Background", "#21262d")
            self.win.option_add("*TCombobox*Listbox*Foreground", "#e6edf3")
            self.win.option_add("*TCombobox*Listbox*selectBackground", "#1f6feb")
            self.win.option_add("*TCombobox*Listbox*selectForeground", "#ffffff")
        except Exception:  # noqa: BLE001
            pass

        # 0. 职业与射程被动快捷筛选（用于下拉选择技能自动填充攻击范围）
        tk.Label(
            body,
            text="职业与射程被动增益（选技能自动填充范围）",
            fg="#79c0ff",
            bg=self.BG,
            font=("Microsoft YaHei UI", 10, "bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 4))

        catalog_frame = tk.Frame(body, bg=self.CARD_BG, padx=8, pady=6)
        catalog_frame.pack(fill=tk.X, pady=(0, 8))

        tk.Label(
            catalog_frame,
            text="职业:",
            fg=self.FG,
            bg=self.CARD_BG,
            font=("Microsoft YaHei UI", 9),
        ).grid(row=0, column=0, padx=(2, 4), pady=2, sticky="w")

        self._job_combo = ttk.Combobox(
            catalog_frame,
            textvariable=self._var_job,
            values=build_job_options(self._skill_catalog),
            width=18,
            state="normal",
            style="Dark.TCombobox",
            font=("Microsoft YaHei UI", 9),
        )
        self._job_combo.grid(row=0, column=1, padx=(0, 14), pady=2, sticky="w")
        self._job_combo.bind("<<ComboboxSelected>>", self._on_job_changed)
        self._job_combo.bind("<KeyRelease>", self._on_job_filter_key)

        tk.Label(
            catalog_frame,
            text="被动射程增益(px):",
            fg=self.FG,
            bg=self.CARD_BG,
            font=("Microsoft YaHei UI", 9),
        ).grid(row=0, column=2, padx=(2, 4), pady=2, sticky="w")

        self._passive_entry = tk.Entry(
            catalog_frame,
            textvariable=self._var_range_passive,
            width=10,
            bg="#161b22",
            fg=self.FG,
            insertbackground=self.FG,
            relief=tk.FLAT,
            font=("Consolas", 9),
            justify=tk.CENTER,
        )
        self._passive_entry.grid(row=0, column=3, padx=(0, 4), pady=2, sticky="w")
        self._passive_entry.bind("<KeyRelease>", self._on_range_passive_changed)
        self._passive_entry.bind("<FocusOut>", self._on_range_passive_changed)

        # 1. 按键绑定（主攻 / 副攻 / 群攻 + 辅助键位）
        tk.Label(
            body,
            text="按键绑定与攻击策略",
            fg="#79c0ff",
            bg=self.BG,
            font=("Microsoft YaHei UI", 10, "bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 4))

        key_frame = tk.Frame(body, bg=self.CARD_BG, padx=8, pady=6)
        key_frame.pack(fill=tk.X, pady=(0, 8))

        def _make_key_widgets(parent: Any, row: int, col: int, action_name: str, label_txt: str, lbl_w: int = 13) -> None:
            tk.Label(
                parent,
                text=label_txt,
                fg=self.FG,
                bg=self.CARD_BG,
                font=("Microsoft YaHei UI", 9),
                width=lbl_w,
                anchor="w",
            ).grid(row=row, column=col, sticky="w", padx=(2, 4), pady=2)

            default_vk = "0xBB" if action_name == "sit" else ""
            var = tk.StringVar(value=vk_to_label(self._cur_keymap.get(action_name, default_vk)))
            self._key_vars[action_name] = var
            tk.Entry(
                parent,
                textvariable=var,
                width=7,
                bg="#161b22",
                fg=self.FG,
                insertbackground=self.FG,
                relief=tk.FLAT,
                font=("Consolas", 9),
                justify=tk.CENTER,
            ).grid(row=row, column=col + 1, padx=2, pady=2)

            btn = tk.Button(
                parent,
                text="录键",
                bg="#26303d",
                fg=self.FG,
                activebackground="#324052",
                relief=tk.FLAT,
                font=("Microsoft YaHei UI", 8),
                padx=6,
                pady=1,
            )
            btn.configure(command=lambda v=var, b=btn: self._start_record(v, b))
            btn.grid(row=row, column=col + 2, padx=(2, 8), pady=2)
            self._key_rec_btns[action_name] = btn

        # 前 3 行为主攻 / 副攻 / 群攻，附带副攻概率与群攻启用/最少怪数
        atk_frame = tk.Frame(key_frame, bg=self.CARD_BG)
        atk_frame.pack(fill=tk.X, pady=(0, 4))

        _make_key_widgets(atk_frame, 0, 0, "attack", "主攻 (单体)")

        _make_key_widgets(atk_frame, 1, 0, "skill_1", "副攻 (防呆板)")
        tk.Checkbutton(
            atk_frame,
            text="启用",
            variable=self._var_dual,
            fg=self.FG,
            bg=self.CARD_BG,
            selectcolor="#161b22",
            activebackground=self.CARD_BG,
            activeforeground=self.FG,
            font=("Microsoft YaHei UI", 8),
        ).grid(row=1, column=3, sticky="w", padx=(4, 6), pady=2)
        tk.Label(
            atk_frame,
            text="副攻概率 (%):",
            fg=self.MUTED,
            bg=self.CARD_BG,
            font=("Microsoft YaHei UI", 8),
        ).grid(row=1, column=4, sticky="e", padx=(2, 3), pady=2)
        tk.Entry(
            atk_frame,
            textvariable=self._var_sub_prob,
            width=5,
            bg="#161b22",
            fg=self.FG,
            insertbackground=self.FG,
            relief=tk.FLAT,
            font=("Consolas", 9),
            justify=tk.CENTER,
        ).grid(row=1, column=5, sticky="w", padx=(0, 4), pady=2)

        _make_key_widgets(atk_frame, 2, 0, "skill_2", "群攻 (>2只怪)")
        tk.Checkbutton(
            atk_frame,
            text="启用",
            variable=self._var_aoe_enabled,
            fg=self.FG,
            bg=self.CARD_BG,
            selectcolor="#161b22",
            activebackground=self.CARD_BG,
            activeforeground=self.FG,
            font=("Microsoft YaHei UI", 8),
        ).grid(row=2, column=3, sticky="w", padx=(4, 6), pady=2)
        tk.Label(
            atk_frame,
            text="最少怪数 (2~10):",
            fg=self.MUTED,
            bg=self.CARD_BG,
            font=("Microsoft YaHei UI", 8),
        ).grid(row=2, column=4, sticky="e", padx=(2, 3), pady=2)
        tk.Entry(
            atk_frame,
            textvariable=self._var_aoe_min_targets,
            width=5,
            bg="#161b22",
            fg=self.FG,
            insertbackground=self.FG,
            relief=tk.FLAT,
            font=("Consolas", 9),
            justify=tk.CENTER,
        ).grid(row=2, column=5, sticky="w", padx=(0, 4), pady=2)

        # 其余 5 个通用键位紧凑两列排布
        util_frame = tk.Frame(key_frame, bg=self.CARD_BG)
        util_frame.pack(fill=tk.X)
        util_fields = [item for item in KEY_BINDING_FIELDS if item[0] not in ("attack", "skill_1", "skill_2")]
        for idx, (action_name, label_txt) in enumerate(util_fields):
            _make_key_widgets(util_frame, idx // 2, (idx % 2) * 3, action_name, label_txt, lbl_w=13)

        # 1.5 各技能选择（方向与攻击范围由后台自动计算并保存，不在界面展示数值）
        tk.Label(
            body,
            text="技能选择（自动识别方向与攻击范围）",
            fg="#79c0ff",
            bg=self.BG,
            font=("Microsoft YaHei UI", 10, "bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 4))

        range_frame = tk.Frame(body, bg=self.CARD_BG, padx=8, pady=6)
        range_frame.pack(fill=tk.X, pady=(0, 8))

        range_headers = ("槽位", "选择技能 (自动填充)", "后摇(ms)", "后摇随机(+0~x%)")
        for col, htxt in enumerate(range_headers):
            tk.Label(
                range_frame,
                text=htxt,
                fg=self.MUTED,
                bg=self.CARD_BG,
                font=("Microsoft YaHei UI", 8),
            ).grid(row=0, column=col, padx=4, pady=(0, 3), sticky="w")

        fallback_sub = (
            self._cur_profile.sub_attack
            if self._cur_profile.sub_attack is not None
            else default_skills_profile().sub_attack
        )
        skill_rows_def: list[tuple[str, str, SkillSpec]] = [
            ("single_skill", "主攻 (单体)", self._cur_profile.single_skill),
            ("sub_attack", "副攻 (防呆板)", fallback_sub if fallback_sub is not None else self._cur_profile.single_skill),
            ("aoe_skill", "群攻 (>2只怪)", self._cur_profile.aoe_skill),
        ]
        for r_idx, (field_key, display_name, spec) in enumerate(skill_rows_def, start=1):
            tk.Label(
                range_frame,
                text=display_name,
                fg=self.FG,
                bg=self.CARD_BG,
                font=("Microsoft YaHei UI", 9),
                width=12,
                anchor="w",
            ).grid(row=r_idx, column=0, sticky="w", padx=4, pady=2)

            v_skill = tk.StringVar(value="")
            skill_combo = ttk.Combobox(
                range_frame,
                textvariable=v_skill,
                values=[],
                width=28,
                state="normal",
                style="Dark.TCombobox",
                font=("Consolas", 9),
            )
            skill_combo.grid(row=r_idx, column=1, padx=4, pady=2, sticky="w")
            skill_combo.bind(
                "<<ComboboxSelected>>",
                lambda _ev, fk=field_key: self._on_skill_selected(fk),
            )
            skill_combo.bind(
                "<KeyRelease>",
                lambda _ev, fk=field_key: self._on_skill_filter_key(fk),
            )

            v_cast_lock = tk.StringVar(value=self._fmt_num(spec.cast_lock_ms))
            tk.Entry(
                range_frame,
                textvariable=v_cast_lock,
                width=8,
                bg="#161b22",
                fg=self.FG,
                insertbackground=self.FG,
                relief=tk.FLAT,
                font=("Consolas", 9),
                justify=tk.CENTER,
            ).grid(row=r_idx, column=2, padx=4, pady=2, sticky="w")

            v_cast_lock_jitter = tk.StringVar(value=self._fmt_num(spec.cast_lock_jitter_pct))
            tk.Entry(
                range_frame,
                textvariable=v_cast_lock_jitter,
                width=8,
                bg="#161b22",
                fg=self.FG,
                insertbackground=self.FG,
                relief=tk.FLAT,
                font=("Consolas", 9),
                justify=tk.CENTER,
            ).grid(row=r_idx, column=3, padx=4, pady=2, sticky="w")

            # 后台隐藏变量：方向与前后上下距离自动计算填入，保存时写入 skills_profile.json
            v_dir = tk.StringVar(value=DIRECTION_MODE_TO_LABEL.get(spec.direction_mode, "单向"))
            v_rx = tk.StringVar(value=self._fmt_num(spec.reach_x))
            v_bx = tk.StringVar(value=self._fmt_num(spec.behind_x))
            v_yu = tk.StringVar(value=self._fmt_num(spec.reach_y_up))
            v_yd = tk.StringVar(value=self._fmt_num(spec.reach_y_down))

            self._skill_range_rows[field_key] = {
                "display_name": display_name,
                "skill_var": v_skill,
                "skill_combo": skill_combo,
                "cast_lock_ms": v_cast_lock,
                "cast_lock_jitter_pct": v_cast_lock_jitter,
                "direction_mode": v_dir,
                "reach_x": v_rx,
                "behind_x": v_bx,
                "reach_y_up": v_yu,
                "reach_y_down": v_yd,
            }

        self._restore_saved_skill_selections()

        # 2. 自动吃药百分比
        tk.Label(
            body,
            text="自动吃药阈值 (%)",
            fg="#79c0ff",
            bg=self.BG,
            font=("Microsoft YaHei UI", 10, "bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 4))

        pot_frame = tk.Frame(body, bg=self.CARD_BG, padx=8, pady=6)
        pot_frame.pack(fill=tk.X, pady=(0, 8))

        tk.Label(
            pot_frame,
            text="HP 低于 (%):",
            fg=self.FG,
            bg=self.CARD_BG,
            font=("Microsoft YaHei UI", 9),
        ).grid(row=0, column=0, padx=(2, 4), pady=2, sticky="w")
        tk.Entry(
            pot_frame,
            textvariable=self._var_hp,
            width=8,
            bg="#161b22",
            fg=self.FG,
            insertbackground=self.FG,
            relief=tk.FLAT,
            font=("Consolas", 9),
            justify=tk.CENTER,
        ).grid(row=0, column=1, padx=(0, 16), pady=2)

        tk.Label(
            pot_frame,
            text="MP 低于 (%):",
            fg=self.FG,
            bg=self.CARD_BG,
            font=("Microsoft YaHei UI", 9),
        ).grid(row=0, column=2, padx=(2, 4), pady=2, sticky="w")
        tk.Entry(
            pot_frame,
            textvariable=self._var_mp,
            width=8,
            bg="#161b22",
            fg=self.FG,
            insertbackground=self.FG,
            relief=tk.FLAT,
            font=("Consolas", 9),
            justify=tk.CENTER,
        ).grid(row=0, column=3, padx=(0, 8), pady=2)

        sit_row = tk.Frame(pot_frame, bg=self.CARD_BG)
        sit_row.grid(row=1, column=0, columnspan=4, sticky="w", pady=(4, 0))
        tk.Checkbutton(
            sit_row,
            text="安全区回血: 低于",
            variable=self._var_sit_heal_enabled,
            fg=self.FG,
            bg=self.CARD_BG,
            selectcolor="#161b22",
            activebackground=self.CARD_BG,
            activeforeground=self.FG,
            font=("Microsoft YaHei UI", 9),
        ).pack(side=tk.LEFT, padx=(0, 4))
        tk.Entry(
            sit_row,
            textvariable=self._var_sit_heal_threshold,
            width=6,
            bg="#161b22",
            fg=self.FG,
            insertbackground=self.FG,
            relief=tk.FLAT,
            font=("Consolas", 9),
            justify=tk.CENTER,
        ).pack(side=tk.LEFT, padx=(0, 4))
        tk.Label(
            sit_row,
            text="% 坐椅子回满",
            fg=self.FG,
            bg=self.CARD_BG,
            font=("Microsoft YaHei UI", 9),
        ).pack(side=tk.LEFT)

        # 2.5 角色物理属性（移动速度% / 跳跃力%，用于抛物线起跳拟合）
        tk.Label(
            body,
            text="角色物理属性（跳跃抛物线拟合）",
            fg="#79c0ff",
            bg=self.BG,
            font=("Microsoft YaHei UI", 10, "bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 4))

        phys_frame = tk.Frame(body, bg=self.CARD_BG, padx=8, pady=6)
        phys_frame.pack(fill=tk.X, pady=(0, 8))

        tk.Label(
            phys_frame,
            text="移动速度(%):",
            fg=self.FG,
            bg=self.CARD_BG,
            font=("Microsoft YaHei UI", 9),
        ).grid(row=0, column=0, padx=(2, 4), pady=2, sticky="w")
        tk.Entry(
            phys_frame,
            textvariable=self._var_move_speed_pct,
            width=8,
            bg="#161b22",
            fg=self.FG,
            insertbackground=self.FG,
            relief=tk.FLAT,
            font=("Consolas", 9),
            justify=tk.CENTER,
        ).grid(row=0, column=1, padx=(0, 16), pady=2)

        tk.Label(
            phys_frame,
            text="跳跃力(%):",
            fg=self.FG,
            bg=self.CARD_BG,
            font=("Microsoft YaHei UI", 9),
        ).grid(row=0, column=2, padx=(2, 4), pady=2, sticky="w")
        tk.Entry(
            phys_frame,
            textvariable=self._var_jump_power_pct,
            width=8,
            bg="#161b22",
            fg=self.FG,
            insertbackground=self.FG,
            relief=tk.FLAT,
            font=("Consolas", 9),
            justify=tk.CENTER,
        ).grid(row=0, column=3, padx=(0, 10), pady=2)

        tk.Label(
            phys_frame,
            text="(100=基准, 范围 50~200)",
            fg=self.MUTED,
            bg=self.CARD_BG,
            font=("Microsoft YaHei UI", 8),
        ).grid(row=0, column=4, padx=(2, 2), pady=2, sticky="w")

        # 3. 定时 Buff（4 组）
        tk.Label(
            body,
            text="定时 Buff（4 组，带随机抖动防检测）",
            fg="#79c0ff",
            bg=self.BG,
            font=("Microsoft YaHei UI", 10, "bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 4))

        buff_frame = tk.Frame(body, bg=self.CARD_BG, padx=8, pady=6)
        buff_frame.pack(fill=tk.X, pady=(0, 8))

        headers = ("启用", "槽位", "按键", "", "间隔(秒>=5)", "抖动(秒>=1)")
        for col, htxt in enumerate(headers):
            tk.Label(
                buff_frame,
                text=htxt,
                fg=self.MUTED,
                bg=self.CARD_BG,
                font=("Microsoft YaHei UI", 8),
            ).grid(row=0, column=col, padx=4, pady=(0, 3))

        existing_buffs = list(self._cur_profile.buffs)
        default_keys = ("0x33", "0x34", "0x35", "0x36")
        for idx in range(4):
            if idx < len(existing_buffs):
                b = existing_buffs[idx]
            else:
                b = TimedBuffSpec(
                    name=f"buff_{idx + 1}",
                    key=default_keys[idx],
                    enabled=False,
                    interval_s=120.0,
                    jitter_s=5.0,
                    cast_lock_ms=250.0,
                )
            v_en = tk.BooleanVar(value=bool(b.enabled))
            v_key = tk.StringVar(value=vk_to_label(b.key))
            v_int = tk.StringVar(value=f"{b.interval_s:.1f}".rstrip("0").rstrip("."))
            v_jit = tk.StringVar(value=f"{b.jitter_s:.1f}".rstrip("0").rstrip("."))

            r = idx + 1
            tk.Checkbutton(
                buff_frame,
                variable=v_en,
                bg=self.CARD_BG,
                selectcolor="#161b22",
                activebackground=self.CARD_BG,
            ).grid(row=r, column=0, padx=4, pady=2)

            tk.Label(
                buff_frame,
                text=b.name,
                fg=self.FG,
                bg=self.CARD_BG,
                font=("Consolas", 9),
                width=8,
            ).grid(row=r, column=1, padx=4, pady=2)

            tk.Entry(
                buff_frame,
                textvariable=v_key,
                width=8,
                bg="#161b22",
                fg=self.FG,
                insertbackground=self.FG,
                relief=tk.FLAT,
                font=("Consolas", 9),
                justify=tk.CENTER,
            ).grid(row=r, column=2, padx=4, pady=2)

            b_btn = tk.Button(
                buff_frame,
                text="录键",
                bg="#26303d",
                fg=self.FG,
                activebackground="#324052",
                relief=tk.FLAT,
                font=("Microsoft YaHei UI", 8),
                padx=6,
                pady=1,
            )
            b_btn.configure(command=lambda v=v_key, btn=b_btn: self._start_record(v, btn))
            b_btn.grid(row=r, column=3, padx=4, pady=2)

            tk.Entry(
                buff_frame,
                textvariable=v_int,
                width=9,
                bg="#161b22",
                fg=self.FG,
                insertbackground=self.FG,
                relief=tk.FLAT,
                font=("Consolas", 9),
                justify=tk.CENTER,
            ).grid(row=r, column=4, padx=4, pady=2)

            tk.Entry(
                buff_frame,
                textvariable=v_jit,
                width=9,
                bg="#161b22",
                fg=self.FG,
                insertbackground=self.FG,
                relief=tk.FLAT,
                font=("Consolas", 9),
                justify=tk.CENTER,
            ).grid(row=r, column=5, padx=4, pady=2)

            self._buff_rows.append(
                {
                    "name": b.name,
                    "cast_lock_ms": b.cast_lock_ms,
                    "enabled": v_en,
                    "key": v_key,
                    "interval_s": v_int,
                    "jitter_s": v_jit,
                }
            )

        # 根据屏幕高度自适应窗口尺寸，避免超屏裁剪底部按钮
        self.win.update_idletasks()
        screen_w = int(self.win.winfo_screenwidth() or 1280)
        screen_h = int(self.win.winfo_screenheight() or 720)
        req_w = max(body.winfo_reqwidth() + 28, 720)
        req_h = body.winfo_reqheight() + footer_wrap.winfo_reqheight() + 16
        fit_w = min(req_w, max(720, screen_w - 80))
        fit_h = min(req_h, max(440, screen_h - 100))
        self.win.geometry(f"{fit_w}x{fit_h}")
        self.win.minsize(640, min(420, fit_h))

    def _restore_saved_skill_selections(self) -> None:
        """打开对话框时，根据已保存的 skills_profile 自动回显职业、射程被动及各槽位技能名称。"""
        echo = infer_profile_skill_echo(self._cur_profile, self._skill_catalog)
        if echo.get("job_option"):
            self._var_job.set(str(echo["job_option"]))
        self._var_range_passive.set(self._fmt_num(float(echo.get("range_bonus", 0.0) or 0.0)))
        self._refresh_skill_comboboxes()
        matched_skills = echo.get("skills") or {}
        skill_options = echo.get("skill_options") or {}
        for fk, row in self._skill_range_rows.items():
            matched = matched_skills.get(fk)
            opt = str(skill_options.get(fk) or "").strip()
            if matched is not None and opt:
                self._selected_catalog_skills[fk] = matched
                row["skill_var"].set(opt)

    def _current_job_id(self) -> str | None:
        return parse_job_id_from_option(self._var_job.get(), self._skill_catalog)

    def _refresh_skill_comboboxes(self, field_key: str | None = None, keyword: str = "") -> None:
        job_id = self._current_job_id()
        targets = [field_key] if field_key is not None else list(self._skill_range_rows.keys())
        for fk in targets:
            row = self._skill_range_rows.get(fk)
            if not row:
                continue
            filtered = filter_skills_by_job(self._skill_catalog, job_id, keyword=keyword)
            options: list[str] = []
            lookup: dict[str, dict[str, Any]] = {}
            for s in filtered:
                opt = format_skill_option(s)
                options.append(opt)
                lookup[opt] = s
            self._skill_option_lookup[fk] = lookup
            combo = row.get("skill_combo")
            if combo is not None:
                combo.configure(values=options)

    def _on_job_filter_key(self, _event: Any = None) -> None:
        if self._job_combo is None:
            return
        kw = self._var_job.get().strip()
        self._job_combo.configure(values=build_job_options(self._skill_catalog, kw))
        self._refresh_skill_comboboxes()

    def _on_job_changed(self, _event: Any = None) -> None:
        self._refresh_skill_comboboxes()
        job_txt = self._var_job.get().strip() or "未筛选"
        self._var_status.set(f"已切换职业筛选：{job_txt}")

    def _on_skill_filter_key(self, field_key: str) -> None:
        row = self._skill_range_rows.get(field_key)
        if not row:
            return
        kw = row["skill_var"].get().strip()
        if kw in self._skill_option_lookup.get(field_key, {}):
            return
        self._refresh_skill_comboboxes(field_key=field_key, keyword=kw)

    def _parse_range_bonus(self) -> float:
        raw = self._var_range_passive.get().strip()
        if not raw or raw == NO_RANGE_PASSIVE_OPTION:
            return 0.0
        try:
            val = float(raw)
            return max(0.0, val) if math.isfinite(val) else 0.0
        except ValueError:
            passive = resolve_range_passive(raw, self._skill_catalog)
            if isinstance(passive, dict):
                try:
                    return max(0.0, float(passive.get("range_bonus") or 0.0))
                except (TypeError, ValueError):
                    return 0.0
            return 0.0

    def _apply_autofill_to_row(
        self,
        field_key: str,
        skill: dict[str, Any],
        *,
        update_cast_lock: bool = True,
    ) -> None:
        row = self._skill_range_rows.get(field_key)
        if not row:
            return
        bonus = self._parse_range_bonus()
        cur_aoe_min: int | None = None
        if field_key == "aoe_skill":
            try:
                cur_aoe_min = int(self._var_aoe_min_targets.get().strip())
            except (TypeError, ValueError):
                cur_aoe_min = None

        filled = compute_skill_autofill(
            skill,
            range_bonus=bonus,
            slot=field_key,
            current_min_targets=cur_aoe_min,
        )
        row["reach_x"].set(self._fmt_num(filled["reach_x"]))
        row["behind_x"].set(self._fmt_num(filled["behind_x"]))
        row["reach_y_up"].set(self._fmt_num(filled["reach_y_up"]))
        row["reach_y_down"].set(self._fmt_num(filled["reach_y_down"]))
        row["direction_mode"].set(filled["direction_label"])
        if update_cast_lock and "cast_lock_ms" in row:
            row["cast_lock_ms"].set(self._fmt_num(filled["cast_lock_ms"]))
        if field_key == "aoe_skill":
            self._var_aoe_min_targets.set(str(filled["min_targets"]))

        bonus_note = (
            f"，含射程增益+{self._fmt_num(filled['range_bonus_applied'])}"
            if filled["range_bonus_applied"] > 0.0
            else ""
        )
        self._var_status.set(
            f"已自动填充 [{row['display_name']}]：{format_skill_option(skill)}"
            f"（前X={self._fmt_num(filled['reach_x'])}，后摇={self._fmt_num(filled['cast_lock_ms'])}ms，{filled['direction_label']}{bonus_note}）"
        )

    def _on_skill_selected(self, field_key: str) -> None:
        row = self._skill_range_rows.get(field_key)
        if not row:
            return
        selected_txt = row["skill_var"].get().strip()
        skill = self._skill_option_lookup.get(field_key, {}).get(selected_txt)
        if skill is None:
            sid = selected_txt.split(" - ")[0].strip()
            for s in self._skill_catalog.get("skills", []):
                if (
                    format_skill_option(s) == selected_txt
                    or str(s.get("skill_id") or "").strip() == sid
                ):
                    skill = s
                    break
        if skill is None:
            return
        self._selected_catalog_skills[field_key] = skill
        self._apply_autofill_to_row(field_key, skill)

    def _on_range_passive_changed(self, _event: Any = None) -> None:
        bonus = self._parse_range_bonus()
        updated_any = False
        for field_key, skill in list(self._selected_catalog_skills.items()):
            self._apply_autofill_to_row(field_key, skill, update_cast_lock=False)
            updated_any = True
        if not updated_any:
            self._var_status.set(f"已设置被动射程增益：+{self._fmt_num(bonus)} px")

    def _reset_recording_btn(self) -> None:
        if self._recording_target is not None:
            _var, btn = self._recording_target
            try:
                btn.configure(text="录键", bg="#26303d")
            except Exception:  # noqa: BLE001
                pass
            self._recording_target = None

    def _start_record(self, target_var: Any, btn: Any) -> None:
        self._reset_recording_btn()
        self._recording_target = (target_var, btn)
        btn.configure(text="请按键...", bg=self.ACCENT)
        self._var_status.set("正在录键：请直接按下目标按键（Esc 取消录键）")
        self.win.focus_set()

    def _on_key_press(self, event: Any) -> str | None:
        if self._recording_target is None:
            return None
        target_var, _btn = self._recording_target
        keysym = str(getattr(event, "keysym", "") or "")
        if keysym == "Escape":
            self._reset_recording_btn()
            self._var_status.set("已取消录键")
            return "break"
        vk = tk_event_to_vk(event)
        if vk is not None:
            lbl = vk_to_label(vk)
            target_var.set(lbl)
            self._var_status.set(f"已录入按键：{lbl} ({vk})")
            self._reset_recording_btn()
            return "break"
        self._var_status.set(f"未识别按键：{keysym!r}，请重试")
        return "break"

    def _on_save(self) -> None:
        self._reset_recording_btn()
        try:
            keymap_updates = {
                action_name: var.get().strip()
                for action_name, var in self._key_vars.items()
                if var.get().strip()
            }
            hp_thr = float(self._var_hp.get().strip())
            mp_thr = float(self._var_mp.get().strip())
            sit_heal_enabled = bool(self._var_sit_heal_enabled.get())
            sit_heal_thr = float(self._var_sit_heal_threshold.get().strip())
            move_speed_pct = float(self._var_move_speed_pct.get().strip())
            jump_power_pct = float(self._var_jump_power_pct.get().strip())
            sub_prob_pct = float(self._var_sub_prob.get().strip())
            if not (0.0 <= sub_prob_pct <= 100.0):
                raise ValueError(f"副攻概率 (%) 必须在 0~100 之间，收到 {sub_prob_pct}")
            sub_prob = sub_prob_pct / 100.0
            aoe_min_targets = int(self._var_aoe_min_targets.get().strip())
            if not (2 <= aoe_min_targets <= 10):
                raise ValueError(f"群攻最少怪数必须在 2~10 之间，收到 {aoe_min_targets}")

            skill_ranges_payload: dict[str, dict[str, Any]] = {}
            for field_key, row in self._skill_range_rows.items():
                cast_lock_ms = float(row["cast_lock_ms"].get().strip())
                if not (0.0 <= cast_lock_ms <= 10000.0):
                    raise ValueError(f"{row['display_name']} 后摇(ms) 必须在 0~10000 之间，收到 {cast_lock_ms}")
                raw_jitter = row["cast_lock_jitter_pct"].get().strip() if "cast_lock_jitter_pct" in row else "0"
                cast_lock_jitter_pct = float(raw_jitter or "0")
                if not (0.0 <= cast_lock_jitter_pct <= 200.0):
                    raise ValueError(
                        f"{row['display_name']} 后摇随机(+0~x%) 必须在 0~200 之间，收到 {cast_lock_jitter_pct}"
                    )
                payload_item: dict[str, Any] = {
                    "direction_mode": _coerce_direction_mode(row["direction_mode"].get(), field_key),
                    "reach_x": float(row["reach_x"].get().strip()),
                    "behind_x": float(row["behind_x"].get().strip()),
                    "reach_y_up": float(row["reach_y_up"].get().strip()),
                    "reach_y_down": float(row["reach_y_down"].get().strip()),
                    "cast_lock_ms": cast_lock_ms,
                    "cast_lock_jitter_pct": cast_lock_jitter_pct,
                }
                selected_name = row["skill_var"].get().strip()
                if selected_name:
                    payload_item["name"] = selected_name
                skill_ranges_payload[field_key] = payload_item

            buffs_payload = []
            for row in self._buff_rows:
                buffs_payload.append(
                    {
                        "name": row["name"],
                        "key": row["key"].get().strip(),
                        "enabled": bool(row["enabled"].get()),
                        "interval_s": float(row["interval_s"].get().strip()),
                        "jitter_s": float(row["jitter_s"].get().strip()),
                        "cast_lock_ms": float(row["cast_lock_ms"]),
                    }
                )
            updated_keymap, new_prof = save_ui_settings(
                bot_cfg_path=self._bot_cfg_path,
                skills_cfg_path=self._skills_cfg_path,
                keymap_updates=keymap_updates,
                hp_threshold=hp_thr,
                mp_threshold=mp_thr,
                dual_attack_enabled=bool(self._var_dual.get()),
                buffs=buffs_payload,
                sub_attack_prob=sub_prob,
                aoe_enabled=bool(self._var_aoe_enabled.get()),
                aoe_min_targets=aoe_min_targets,
                skill_ranges=skill_ranges_payload,
                sit_heal_enabled=sit_heal_enabled,
                sit_heal_threshold=sit_heal_thr,
                physics_cfg_path=self._physics_cfg_path,
                move_speed_pct=move_speed_pct,
                jump_power_pct=jump_power_pct,
            )
        except Exception as exc:  # noqa: BLE001
            self._messagebox.showerror("保存失败", str(exc), parent=self.win)
            return

        if self._on_saved is not None:
            try:
                self._on_saved(updated_keymap, new_prof)
            except Exception as exc:  # noqa: BLE001
                self._messagebox.showwarning("热重载提示", f"配置已写盘，但热重载回调异常：{exc}", parent=self.win)
        self._on_close()

    def _on_close(self) -> None:
        self._reset_recording_btn()
        try:
            self.win.grab_release()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.win.destroy()
        except Exception:  # noqa: BLE001
            pass
