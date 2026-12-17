"""地图名 OCR 别名与罗马数字映射加载器。

设计口径：
    - 独立文件 `config/map_ocr_aliases.json`（不耦合进 bot_config 严格 schema）；
    - 文件缺失时安全降级为空表（optional）；
    - 文件存在但格式损坏/键不匹配/含空键值时严格抛出 ValueError。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ALIASES = WORKSPACE_ROOT / "config" / "map_ocr_aliases.json"

TOP_KEYS = {"schema_version", "note", "aliases", "roman", "street_aliases", "note_roman"}


@dataclass(frozen=True)
class OcrAliases:
    """校验后的 OCR 别名表集合。"""

    aliases: dict[str, str] = field(default_factory=dict)
    roman: dict[str, str] = field(default_factory=dict)
    street_aliases: dict[str, str] = field(default_factory=dict)

    def is_empty(self) -> bool:
        return not (self.aliases or self.roman or self.street_aliases)


def _table(value: Any, label: str) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ValueError(f"{label}: 必须是 JSON 对象")
    out: dict[str, str] = {}
    for k, v in value.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ValueError(f"{label}: 键与值必须均为字符串，问题项 {k!r}={v!r}")
        if not k.strip() or not v.strip():
            raise ValueError(f"{label}: 不允许空键或空值，问题项 {k!r}={v!r}")
        out[k] = v
    return out


def validate_aliases(data: Any) -> OcrAliases:
    """严格校验别名 JSON 结构。"""
    if not isinstance(data, dict):
        raise ValueError("map_ocr_aliases: 顶层必须是 JSON 对象")
    got = set(data)
    if got != TOP_KEYS:
        missing = sorted(TOP_KEYS - got)
        extra = sorted(got - TOP_KEYS)
        raise ValueError(f"map_ocr_aliases: 键集合不匹配，缺 {missing}，多 {extra}")
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("map_ocr_aliases: schema_version 必须是整数 1")
    return OcrAliases(
        aliases=_table(data["aliases"], "aliases"),
        roman=_table(data["roman"], "roman"),
        street_aliases=_table(data["street_aliases"], "street_aliases"),
    )


def load_ocr_aliases(path: str | Path = DEFAULT_ALIASES) -> OcrAliases:
    """加载别名配置；文件不存在时返回空表，存在但损坏时抛 ValueError。"""
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        cand = WORKSPACE_ROOT / p
        if cand.exists():
            p = cand
    if not p.is_file():
        return OcrAliases()
    try:
        raw = p.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ValueError(f"无法读取别名文件 {p}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"别名文件 JSON 语法错误 {p}: {exc}") from exc
    return validate_aliases(data)
