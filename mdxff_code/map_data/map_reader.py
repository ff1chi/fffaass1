"""地图名 OCR 解析、罗马字规整、别名匹配与画布模板消歧。

特性：
    1. 纯参数/配置路径注入（严禁硬编码外部绝对路径）；
    2. 支持 `map_names.json` 与 `map_name_index.txt` 双格式；
    3. 罗马数字形近字规整（I/II/III/IV 与 1/l/|/! 互纠）+ `OcrAliases` 语义映射；
    4. 别名优先 -> 精确（含 `exact_multi`）-> 后缀剥离（含 `suffix_multi`）-> 模糊匹配；
    5. 多候选重名地图支持尺寸与 `canvas_bgr` 模板比对消歧；
    6. `clamp_title_roi` 严格剥除亮天空边缘，避免裁剪框被天空撑大。
"""
from __future__ import annotations

import difflib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from common.config import WORKSPACE_ROOT, resolve_workspace_path
from common.map_aliases import OcrAliases, load_ocr_aliases
from map_data.map_loader import MapData, load_map_by_id, load_map_names

log = logging.getLogger("bot.map_reader")

# 常见尾部装饰后缀（剥离后再做精确匹配）
_COMMON_SUFFIX = (
    " townstreet",
    " town street",
    " town hall",
    " market",
    " weapon store",
    " department store",
    " park",
    " dungeon entrance",
)


_ROMAN_TOKEN_MAP: dict[str, tuple[str, int]] = {
    "i": ("i", 1),
    "1": ("i", 1),
    "l": ("i", 1),
    "|": ("i", 1),
    "!": ("i", 1),
    "]": ("i", 1),
    "ii": ("ii", 2),
    "11": ("ii", 2),
    "ll": ("ii", 2),
    "1l": ("ii", 2),
    "l1": ("ii", 2),
    "i1": ("ii", 2),
    "1i": ("ii", 2),
    "il": ("ii", 2),
    "li": ("ii", 2),
    "|1": ("ii", 2),
    "1|": ("ii", 2),
    "|i": ("ii", 2),
    "i|": ("ii", 2),
    "||": ("ii", 2),
    "u": ("ii", 2),
    "n": ("ii", 2),
    "h": ("ii", 2),
    "iii": ("iii", 3),
    "111": ("iii", 3),
    "lll": ("iii", 3),
    "1ii": ("iii", 3),
    "ii1": ("iii", 3),
    "i1i": ("iii", 3),
    "11i": ("iii", 3),
    "i11": ("iii", 3),
    "1i1": ("iii", 3),
    "lii": ("iii", 3),
    "iil": ("iii", 3),
    "ili": ("iii", 3),
    "lli": ("iii", 3),
    "ill": ("iii", 3),
    "lil": ("iii", 3),
    "1li": ("iii", 3),
    "l1i": ("iii", 3),
    "il1": ("iii", 3),
    "i1l": ("iii", 3),
    "1il": ("iii", 3),
    "li1": ("iii", 3),
    "|||": ("iii", 3),
    "iv": ("iv", 4),
    "1v": ("iv", 4),
    "lv": ("iv", 4),
    "|v": ("iv", 4),
    "v": ("v", 5),
    "vi": ("vi", 6),
    "v1": ("vi", 6),
    "vl": ("vi", 6),
    "v|": ("vi", 6),
    "vii": ("vii", 7),
    "v11": ("vii", 7),
    "vll": ("vii", 7),
    "v1l": ("vii", 7),
    "vl1": ("vii", 7),
    "vi1": ("vii", 7),
    "v1i": ("vii", 7),
    "vil": ("vii", 7),
    "vli": ("vii", 7),
    "viii": ("viii", 8),
    "v111": ("viii", 8),
    "vlll": ("viii", 8),
    "ix": ("ix", 9),
    "1x": ("ix", 9),
    "lx": ("ix", 9),
    "|x": ("ix", 9),
}

_GLUED_ROMAN_RE = re.compile(
    r"^([a-z]{3,}?)(iii|ii|viii|vii|vi|iv|ix|111|lll|11|ll|1l|l1|i1|1i|1v|lv|v1|vl|1x|lx)$"
)
# 避免把真实英文单词（如 radii / alibi / taxi / bikini / wiki / ski / chilli / broccoli 等）误拆成词根 + 罗马后缀
_GLUED_ROMAN_EXCLUSIONS = frozenset({
    "radii",
    "genii",
    "alibi",
    "alkali",
    "bikini",
    "broccoli",
    "chilli",
    "chili",
    "corgi",
    "fungi",
    "khaki",
    "kiwi",
    "koji",
    "maki",
    "mini",
    "multi",
    "nori",
    "origami",
    "paparazzi",
    "peperoni",
    "pepperoni",
    "salami",
    "sashimi",
    "semi",
    "ski",
    "spaghetti",
    "sushi",
    "swami",
    "taxi",
    "teriyaki",
    "tsunami",
    "wasabi",
    "wiki",
    "yeti",
    "zucchini",
})

_DIGIT_TO_INT: dict[str, int] = {str(k): k for k in range(1, 10)}
_EXACT_ROMAN_SUFFIX_RE = re.compile(
    r"^(.*\S)\s+(I|II|III|IV|V|VI|VII|VIII|IX)$",
    re.IGNORECASE,
)


# 末尾孤立形近竖线（含空格拆分如 "l l" / "1 1" 或结尾带 "!" 误识竖线如 "l!" / "l l!"）归正为 ii
_TRAILING_SPLIT_II_RE = re.compile(
    r"(?:^|\s)(?:[1li|!]\s+[1li|!]|[1li|]!)$"
)
# 前词末尾粘连单竖线 + 尾部独立竖线（如 "groundl l" / "ground1 !" / "groundl l!"）归正为 "<stem> ii"
_GLUED_SPLIT_II_RE = re.compile(
    r"^(.*\b[a-z]{3,}?)[1li|]\s+(?:[1li|]!|[1li|])$"
)
# 末尾孤立单竖误识（1 / l / | / ! / ]）归正为 i
_TRAILING_SINGLE_I_RE = re.compile(
    r"(?:^|\s)[1li|!\]]$"
)
# 前词紧贴非字母单竖误识（如 "ground1" / "ground|" / "ground!" / "ground]"）拆分为 "<stem> i"
_GLUED_SINGLE_I_SYM_RE = re.compile(
    r"^(.*\b[a-z]{3,}?)[1|!\]]$"
)
# 常见地名尾部词根紧贴 i/l（如 "groundi" / "groundl" / "foresti" / "templel"）拆分为 "<stem> i"
_GLUED_SINGLE_I_STEM_RE = re.compile(
    r"^(.*\b(?:ground|forest|temple|beach|north|south|east|west|swamp|park|field|dungeon|cave|croko|grew))[il]$"
)


def _split_attached_roman(token: str) -> str:
    """将紧贴前词尾部的罗马数字（如 `groundii` / `north1v` / `groundl!`）拆分为 `stem roman`。"""
    if len(token) < 5 or token in _GLUED_ROMAN_EXCLUSIONS or token in _ROMAN_TOKEN_MAP:
        return token
    m = _GLUED_ROMAN_RE.match(token)
    if not m:
        return token
    stem, raw_suf = m.group(1), m.group(2)
    mapped = _ROMAN_TOKEN_MAP.get(raw_suf)
    if mapped is None:
        return token
    # 词根末尾若同为 i/l/1 且后缀以 i 开头，避免把普通词尾切碎
    if mapped[0].startswith("i") and stem.endswith(("i", "l")):
        return token
    return f"{stem} {mapped[0]}"


def normalize_name(s: str) -> str:
    """归一化地图名：剥除首尾噪点标点、小写、压缩空白、罗马数字形近字与粘连尾部归正。"""
    if not s:
        return ""
    t = s.strip().lower()
    # 先剥离首尾常见 OCR 标点噪点（保留内部逗号/撇号；暂保留尾部 "!" 与 "]" 以免吞掉 I/II 的竖线）
    t = t.strip(".,:;\"'`~^*_-([{}<>\\/")
    t = re.sub(r"\s+", " ", t).strip()
    if not t:
        return ""

    # 在剥离末尾 "!" / "]" 之前，优先规整前词粘连单竖线 + 尾部独立竖线（如 "groundl l!" -> "ground ii"）及尾部形近竖线组合
    m_glued_split = _GLUED_SPLIT_II_RE.match(t)
    if m_glued_split and not m_glued_split.group(1).endswith(("i", "l")):
        t = f"{m_glued_split.group(1)} ii"
    elif _TRAILING_SPLIT_II_RE.search(t):
        t = _TRAILING_SPLIT_II_RE.sub(" ii", t).strip()
    elif t.endswith(("1!", "l!", "i!", "|!")):
        # 若末词紧贴单竖线 + "!"（如 "groundl!" / "ground1!"），在剥离 "!" 前转化为 "ground11" 供后续拆分为 "ground ii"
        t = t[:-1] + "1"
    elif _TRAILING_SINGLE_I_RE.search(t):
        t = _TRAILING_SINGLE_I_RE.sub(" i", t).strip()
    else:
        m_sym_i = _GLUED_SINGLE_I_SYM_RE.match(t)
        if m_sym_i and not m_sym_i.group(1).endswith(("i", "l")):
            t = f"{m_sym_i.group(1)} i"
        else:
            m_stem_i = _GLUED_SINGLE_I_STEM_RE.match(t)
            if m_stem_i:
                t = f"{m_stem_i.group(1)} i"

    t = t.rstrip("!]")
    t = re.sub(r"\s+", " ", t).strip()
    if not t:
        return ""

    parts = t.split(" ")
    if parts:
        # 末词若仍残留尾部句点/逗号/分号（如 "ii."），仅剥离末尾标点
        last = parts[-1].rstrip(".,:;\"'`~^*_-!]")
        if last:
            parts[-1] = last
        # 若末词粘连了尾部罗马数字（如 "groundii"），拆分为两词
        split_last = _split_attached_roman(parts[-1])
        if " " in split_last:
            stem, suf = split_last.split(" ", 1)
            parts[-1] = stem
            parts.append(suf)

    out_tokens: list[str] = []
    for idx, tok in enumerate(parts):
        # 剥离单个 token 尾部句点等残留（如 "ii."）
        clean_tok = tok.rstrip(".,:;\"'`") if idx == len(parts) - 1 else tok
        mapped = _ROMAN_TOKEN_MAP.get(clean_tok)
        if mapped is not None:
            # 独立单字母 "i" 位于首词时可能是英文代词（如 "I Love ..."），仅在非首词或纯数字/形近字符时归一化
            if clean_tok == "i" and idx == 0 and len(parts) > 1:
                out_tokens.append(clean_tok)
            else:
                out_tokens.append(mapped[0])
        else:
            out_tokens.append(clean_tok)

    return re.sub(r"\s+", " ", " ".join(out_tokens)).strip()


def _split_roman_suffix(norm: str) -> tuple[str, int | None]:
    """拆分归一化地图名末尾的罗马/阿拉伯序号（1..9），返回 `(主体名, 序号或 None)`。"""
    if not norm:
        return "", None
    tokens = norm.split(" ")
    last = tokens[-1]
    if last in _ROMAN_TOKEN_MAP:
        num = _ROMAN_TOKEN_MAP[last][1]
        base = " ".join(tokens[:-1]).strip()
        return base, num
    if last in _DIGIT_TO_INT:
        num = _DIGIT_TO_INT[last]
        base = " ".join(tokens[:-1]).strip()
        return base, num
    return norm, None


def _apply_roman_digits(norm: str, roman_map: dict[str, str]) -> str:
    """按别名表 `roman` 把归一化后的罗马数字词转换为阿拉伯数字串（生成等价检索变体）。"""
    if not norm or not roman_map:
        return norm
    tokens = norm.split(" ")
    mapped = [roman_map.get(tok, tok) for tok in tokens]
    return " ".join(mapped)


@dataclass
class MapMatch:
    """单次地图名解析结果。"""

    map_id: str = ""
    map_name: str = ""
    street: str = ""
    score: float = 0.0          # 0..1，1.0 表示精确或别名命中
    how: str = ""               # "exact" / "exact_multi" / "suffix" / "suffix_multi" / "fuzzy" / "alias"
    candidates: list[tuple[str, str, str]] = field(default_factory=list)

    def __repr__(self) -> str:
        return (
            f"MapMatch({self.map_id!r} {self.map_name!r} "
            f"score={self.score:.3f} how={self.how})"
        )


class MapNameIndex:
    """地图名 -> ID 索引，支持双格式读取、别名优先、后缀剥离与 canvas_bgr 消歧。"""

    def __init__(
        self,
        index_path: str | Path = "",
        aliases: OcrAliases | dict[str, str] | None = None,
        map_dir: str | Path = "",
    ) -> None:
        self.rows: list[tuple[str, str, str]] = []      # (原名, map_id, street)
        self._by_norm: dict[str, list[int]] = {}
        self._roman_series: dict[str, set[str]] = {}    # 小写前缀 -> 存在的罗马数字后缀集合
        self._canvas_wh: dict[str, tuple[int, int]] = {}
        self._canvas_cache: dict[str, MapData | None] = {}

        if isinstance(aliases, OcrAliases):
            self.aliases = {k.lower(): v for k, v in aliases.aliases.items()}
            self.roman_map = {k.lower(): v.lower() for k, v in aliases.roman.items()}
            self.street_aliases = dict(aliases.street_aliases)
        else:
            self.aliases = {str(k).lower(): str(v) for k, v in (aliases or {}).items()}
            self.roman_map = {}
            self.street_aliases = {}

        self.index_path = str(index_path) if index_path else ""
        self.map_dir = str(map_dir) if map_dir else ""
        self._load(self.index_path)
        if self.map_dir:
            self._load_canvas_sizes()

    @classmethod
    def from_config(
        cls,
        cfg: dict[str, Any] | None = None,
        root: str | Path = WORKSPACE_ROOT,
    ) -> "MapNameIndex":
        """从已校验的 bot_config 字典构建地图名索引与别名表。"""
        cfg = cfg or {}
        md_cfg = cfg.get("map_data") or {}
        paths_cfg = cfg.get("paths") or {}

        raw_dir = md_cfg.get("maps_dir") or paths_cfg.get("map_dir") or ""
        raw_idx = md_cfg.get("map_names_path") or paths_cfg.get("map_index") or ""
        raw_alias = md_cfg.get("aliases_path") or ""

        map_dir = str(resolve_workspace_path(raw_dir, root=root)) if raw_dir else ""
        idx_path = str(resolve_workspace_path(raw_idx, root=root)) if raw_idx else ""
        if raw_alias:
            aliases = load_ocr_aliases(resolve_workspace_path(raw_alias, root=root))
        else:
            aliases = load_ocr_aliases()
        return cls(index_path=idx_path, aliases=aliases, map_dir=map_dir)

    def _load(self, path: str) -> None:
        if path:
            self.rows = load_map_names(path)
        elif self.map_dir and Path(self.map_dir).is_dir():
            # 未显式给索引文件时，按目录内的地图 JSON 自动建立索引
            for p in sorted(Path(self.map_dir).glob("*.json")):
                md = load_map_by_id(self.map_dir, p.stem)
                if md is not None and md.map_name:
                    self.rows.append((md.map_name, md.map_id or p.stem, md.street_name))
                    self._canvas_cache[md.map_id or p.stem] = md

        for i, (name, _mid, _st) in enumerate(self.rows):
            n = normalize_name(name)
            self._by_norm.setdefault(n, []).append(i)
            m_rom = _EXACT_ROMAN_SUFFIX_RE.match((name or "").strip())
            if m_rom:
                rom_prefix = re.sub(r"\s+", " ", m_rom.group(1).strip().lower())
                if rom_prefix:
                    self._roman_series.setdefault(rom_prefix, set()).add(m_rom.group(2).upper())
            if self.roman_map:
                alt = _apply_roman_digits(n, self.roman_map)
                if alt != n:
                    self._by_norm.setdefault(alt, [])
                    if i not in self._by_norm[alt]:
                        self._by_norm[alt].append(i)

        log.info("地图名索引加载 %d 条（归一化键 %d 个）", len(self.rows), len(self._by_norm))

    def _load_canvas_sizes(self) -> None:
        """只预缓存 miniMap.canvas_w/h，用于快速尺寸筛选。"""
        import json

        d = Path(self.map_dir)
        if not d.is_dir():
            return
        n = 0
        for _name, mid, _st in self.rows:
            if mid in self._canvas_wh:
                continue
            p = d / f"{mid}.json"
            if not p.is_file():
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8-sig"))
                mm = data.get("miniMap") or {}
                cw, ch = mm.get("canvas_w"), mm.get("canvas_h")
                if isinstance(cw, int) and isinstance(ch, int) and cw > 0 and ch > 0:
                    self._canvas_wh[mid] = (cw, ch)
                    n += 1
            except Exception:  # noqa: BLE001
                continue
        if n:
            log.info("已缓存同名消歧用的 canvas 尺寸 %d 条", n)

    def _get_map_data(self, map_id: str) -> MapData | None:
        if map_id in self._canvas_cache:
            return self._canvas_cache[map_id]
        if not self.map_dir:
            return None
        md = load_map_by_id(self.map_dir, map_id)
        self._canvas_cache[map_id] = md
        if md is not None and md.scale.canvas_w > 0 and md.scale.canvas_h > 0:
            self._canvas_wh.setdefault(map_id, (md.scale.canvas_w, md.scale.canvas_h))
        return md

    def _lookup_norm(self, norm: str) -> list[int] | None:
        hit = self._by_norm.get(norm)
        if hit:
            return hit
        if self.roman_map:
            alt = _apply_roman_digits(norm, self.roman_map)
            if alt != norm:
                return self._by_norm.get(alt)
        return None

    def roman_series_for(self, ocr_text: str) -> tuple[str, frozenset[str]] | None:
        """检查 `ocr_text` 对应的地图前缀在 `map_names.json` 中是否存在罗马数字系列地图。

        存在时返回 `(series_prefix, frozenset(available_roman_suffixes))`，否则返回 `None`。
        """
        raw = (ocr_text or "").strip()
        if not raw or not self._roman_series:
            return None
        norm = normalize_name(raw)
        if not norm:
            return None

        base, num = _split_roman_suffix(norm)
        if base and base in self._roman_series:
            return base, frozenset(self._roman_series[base])
        if norm in self._roman_series:
            return norm, frozenset(self._roman_series[norm])

        # 若已是索引中精确命中的非罗马数字地图（如 "A Split Road" / "Ant Tunnel Park"），绝不误触发罗马系列匹配
        if num is None and self._lookup_norm(norm):
            return None

        probe = base or norm
        if len(probe) >= 4:
            cands = difflib.get_close_matches(
                probe,
                list(self._roman_series.keys()),
                n=1,
                cutoff=0.88,
            )
            if cands:
                key = cands[0]
                return key, frozenset(self._roman_series[key])
        return None

    def has_roman_series(self, ocr_text: str) -> bool:
        """判断 `ocr_text` 所属地图前缀在索引中是否存在罗马数字系列地图。"""
        return self.roman_series_for(ocr_text) is not None

    def match(self, ocr_text: str, accept_score: float = 0.72) -> MapMatch | None:
        """按「别名优先 -> 精确 -> 后缀剥离 -> 模糊」四级匹配地图名。"""
        raw = (ocr_text or "").strip()
        if not raw or not self.rows:
            return None

        # 1. 别名表优先（支持原始文本或归一化文本映射）
        alias_target = self.aliases.get(raw.lower())
        if alias_target is None:
            alias_target = self.aliases.get(normalize_name(raw))
        if alias_target is not None:
            want = str(alias_target).strip()
            hits = [
                (name, mid, street)
                for name, mid, street in self.rows
                if mid == want or name.lower() == want.lower()
            ]
            if hits:
                name, mid, street = hits[0]
                return MapMatch(mid, name, street, 1.0, "alias", hits[1:])

        norm = normalize_name(raw)

        # 2. 精确匹配（多候选显式标记 exact_multi）
        hit = self._lookup_norm(norm)
        if not hit and len(norm) >= 5 and norm[-1] in ("i", "l") and norm[-2].isalpha() and norm[-2] not in ("i", "l"):
            # 词典驱动的末位粘连罗马 I 兜底（如任意地名词根紧贴 i/l，且拆出 " i" 后精确命中索引）
            hit = self._lookup_norm(f"{norm[:-1]} i")
        if hit:
            name, mid, street = self.rows[hit[0]]
            rest = [self.rows[i] for i in hit[1:]]
            how = "exact" if not rest else "exact_multi"
            return MapMatch(mid, name, street, 1.0, how, rest)

        # 3. 尾部常见后缀剥离再精确匹配（多候选标记 suffix_multi）
        for suf in _COMMON_SUFFIX:
            s_clean = suf.strip()
            if norm.endswith(s_clean):
                trimmed = normalize_name(norm[: -len(s_clean)])
                if not trimmed:
                    continue
                hit = self._lookup_norm(trimmed)
                if hit:
                    name, mid, street = self.rows[hit[0]]
                    rest = [self.rows[i] for i in hit[1:]]
                    how = "suffix" if not rest else "suffix_multi"
                    return MapMatch(mid, name, street, 0.98, how, rest)

        # 4. 模糊匹配（按末尾罗马/阿拉伯序号分桶，防止长前缀掩盖 I/II/III/IV 差异）
        obs_base, obs_num = _split_roman_suffix(norm)
        all_keys = list(self._by_norm.keys())
        same_num_keys: list[str] = []
        diff_num_keys: list[str] = []
        for k in all_keys:
            _k_base, k_num = _split_roman_suffix(k)
            if k_num == obs_num:
                same_num_keys.append(k)
            else:
                diff_num_keys.append(k)

        def _fuzzy_ratio(a: str, b: str) -> float:
            ratio = difflib.SequenceMatcher(None, a, b).ratio()
            ca, cb = a.replace(" ", ""), b.replace(" ", "")
            if ca != a or cb != b:
                compact_ratio = difflib.SequenceMatcher(None, ca, cb).ratio()
                if compact_ratio > ratio:
                    ratio = compact_ratio
            return ratio

        def _rank_candidates(pool_keys: list[str], penalty: float) -> list[tuple[float, str]]:
            if not pool_keys:
                return []
            cutoff = max(0.45, accept_score - 0.15)
            cands = difflib.get_close_matches(norm, pool_keys, n=5, cutoff=cutoff)
            compact_norm = norm.replace(" ", "")
            compact_map: dict[str, list[str]] = {}
            for k in pool_keys:
                compact_map.setdefault(k.replace(" ", ""), []).append(k)
            compact_cands = difflib.get_close_matches(
                compact_norm, list(compact_map.keys()), n=5, cutoff=cutoff
            )
            seen_cands = set(cands)
            for ck in compact_cands:
                for orig_k in compact_map[ck]:
                    if orig_k not in seen_cands:
                        seen_cands.add(orig_k)
                        cands.append(orig_k)
            if not cands:
                prefix = norm[: max(4, len(norm) // 2)]
                if len(prefix) >= 3:
                    cands = [k for k in pool_keys if k.startswith(prefix)][:5]
            ranked: list[tuple[float, str]] = []
            for k in cands:
                raw_ratio = _fuzzy_ratio(norm, k)
                # 若观测文本带明确序号且前缀主体高度重合，额外核对主体相似度
                if obs_base:
                    k_base, _ = _split_roman_suffix(k)
                    if k_base:
                        base_ratio = _fuzzy_ratio(obs_base, k_base)
                        raw_ratio = 0.5 * raw_ratio + 0.5 * base_ratio
                eff_score = raw_ratio - penalty
                if eff_score >= accept_score:
                    ranked.append((eff_score, k))
            ranked.sort(key=lambda item: (-item[0], item[1]))
            return ranked

        ranked_same = _rank_candidates(same_num_keys, penalty=0.0)
        if obs_num is None and diff_num_keys:
            # 尾部罗马数字被 OCR 吞掉或误识为短尾噪点词（len<=3，如 m/n/l）时的退化容错：
            # 允许原串及剥离短尾词后的前缀结合去空格归一化比对系列前缀，
            # 命中多罗马后缀系列且置信度高于无序号弱匹配时直接返回 fuzzy_multi 供 canvas_bgr 画布消歧。
            probes: list[str] = [norm]
            tokens = norm.split(" ")
            if len(tokens) >= 2 and len(tokens[-1]) <= 3:
                stripped = " ".join(tokens[:-1]).strip()
                if len(stripped) >= 4:
                    probes.append(stripped)
            series_cutoff = max(0.82, accept_score)
            base_hits: list[tuple[float, int, str, str]] = []
            for k in diff_num_keys:
                k_base, k_num = _split_roman_suffix(k)
                if not k_base or k_num is None:
                    continue
                base_ratio = max(_fuzzy_ratio(p, k_base) for p in probes)
                if base_ratio >= series_cutoff:
                    base_hits.append((base_ratio, int(k_num), k_base, k))
            if base_hits:
                base_hits.sort(key=lambda item: (-item[0], item[1], item[3]))
                best_ratio, _, best_base, _ = base_hits[0]
                best_same = ranked_same[0][0] if ranked_same else 0.0
                if best_ratio > best_same:
                    ordered_idxs: list[int] = []
                    seen_idxs: set[int] = set()
                    for ratio, _k_num, k_base, k in base_hits:
                        if k_base != best_base and ratio < best_ratio - 0.02:
                            continue
                        for i in self._by_norm[k]:
                            if i not in seen_idxs:
                                seen_idxs.add(i)
                                ordered_idxs.append(i)
                    if ordered_idxs:
                        name, mid, street = self.rows[ordered_idxs[0]]
                        rest = [self.rows[i] for i in ordered_idxs[1:]]
                        how = "fuzzy_multi" if rest else "fuzzy"
                        return MapMatch(mid, name, street, float(best_ratio), how, rest)

        if ranked_same:
            ranked_all = ranked_same
        else:
            ranked_all = _rank_candidates(diff_num_keys, penalty=0.35)

        if not ranked_all:
            return None

        best_score, best_key = ranked_all[0]
        idxs = self._by_norm[best_key]
        name, mid, street = self.rows[idxs[0]]
        rest = [self.rows[i] for i in idxs[1:]]
        for _sc, k in ranked_all[1:]:
            for i in self._by_norm[k]:
                if i not in idxs:
                    rest.append(self.rows[i])
        return MapMatch(mid, name, street, float(best_score), "fuzzy", rest)

    def by_id(self, map_id: str) -> tuple[str, str, str] | None:
        for name, mid, street in self.rows:
            if mid == map_id:
                return (name, mid, street)
        return None

    @staticmethod
    def _template_similarity(cand_bgr: np.ndarray, obs_bgr: np.ndarray) -> float | None:
        """计算候选地图画布与当前观测画布的归一化互相关得分 [-1, 1]。"""
        if cand_bgr is None or obs_bgr is None:
            return None
        if cand_bgr.size == 0 or obs_bgr.size == 0:
            return None
        ch, cw = cand_bgr.shape[:2]
        oh, ow = obs_bgr.shape[:2]
        if ch < 4 or cw < 4 or oh < 4 or ow < 4:
            return None

        c_img = cand_bgr if cand_bgr.ndim == 3 else cv2.cvtColor(cand_bgr, cv2.COLOR_GRAY2BGR)
        o_img = obs_bgr if obs_bgr.ndim == 3 else cv2.cvtColor(obs_bgr, cv2.COLOR_GRAY2BGR)

        if float(o_img.std()) < 1.0 or float(c_img.std()) < 1.0:
            return None

        if ch >= oh and cw >= ow:
            res = cv2.matchTemplate(c_img, o_img, cv2.TM_CCOEFF_NORMED)
        elif oh >= ch and ow >= cw:
            res = cv2.matchTemplate(o_img, c_img, cv2.TM_CCOEFF_NORMED)
        else:
            mh, mw = min(ch, oh), min(cw, ow)
            res = cv2.matchTemplate(c_img[:mh, :mw], o_img[:mh, :mw], cv2.TM_CCOEFF_NORMED)

        res = np.nan_to_num(res, nan=0.0, posinf=1.0, neginf=-1.0)
        _, max_val, _, _ = cv2.minMaxLoc(res)
        return float(max_val)

    def disambiguate(
        self,
        m: MapMatch,
        canvas_wh: tuple[int, int] | None = None,
        canvas_bgr: np.ndarray | None = None,
        min_template_score: float = 0.55,
        score_margin: float = 0.05,
    ) -> tuple[MapMatch, bool]:
        """同名/近似候选消歧：先尺寸筛选，再结合 `canvas_bgr` 模板比对破平局。

        返回 `(选定的 MapMatch, 是否真正消歧成功)`：
            - 无候选或候选唯一命中 -> `(选定项, True)`
            - `canvas_bgr` 模板比对有清晰领先者（得分>=阈值且领先次佳>=margin）-> `(优胜项, True)`
            - 候选画布数据全同或无足够区分证据 -> `(首候选, False)`（严禁伪造成功）
        """
        if not m.candidates:
            return m, True

        pool = [m] + [
            MapMatch(mid, name, street, m.score, "candidate")
            for name, mid, street in m.candidates
        ]

        if canvas_wh and self._canvas_wh:
            want = (int(canvas_wh[0]), int(canvas_wh[1]))
            hit = [c for c in pool if self._canvas_wh.get(c.map_id) == want]
            if len(hit) == 1:
                return hit[0], True
            if hit:
                pool = hit

        # canvas_bgr 模板比对消歧（应对同尺寸重名图或跨分辨率窗口裁剪）
        if canvas_bgr is not None and getattr(canvas_bgr, "size", 0) > 0 and self.map_dir:
            scored: list[tuple[float, MapMatch]] = []
            for cand in pool:
                md = self._get_map_data(cand.map_id)
                if md is None or md.canvas_bgr is None:
                    continue
                sim = self._template_similarity(md.canvas_bgr, canvas_bgr)
                if sim is not None:
                    scored.append((sim, cand))
            if scored:
                scored.sort(key=lambda item: -item[0])
                best_score, best_cand = scored[0]
                if best_score >= min_template_score:
                    if len(scored) == 1 or (best_score - scored[1][0]) >= score_margin:
                        return best_cand, True

        sizes = {self._canvas_wh.get(c.map_id) for c in pool}
        if len(sizes) == 1 and None not in sizes:
            return pool[0], False
        return m, False


def clamp_title_roi(roi: np.ndarray | None, max_bright_ratio: float = 0.55) -> tuple[int, int, int, int]:
    """标题 ROI 严格收敛：剥除过亮天空边缘行/列，返回相对 ROI 的 `(x, y, w, h)`。"""
    if roi is None or getattr(roi, "size", 0) == 0:
        return (0, 0, 0, 0)
    h, w = roi.shape[:2]
    if h < 4 or w < 4:
        return (0, 0, w, h)

    gray = roi.mean(axis=2) if roi.ndim == 3 else roi
    bright = gray > 235

    y0, y1 = 0, h - 1
    while y0 < y1 and float(bright[y0].mean()) > max_bright_ratio:
        y0 += 1
    while y1 > y0 and float(bright[y1].mean()) > max_bright_ratio:
        y1 -= 1

    # 列统计仅在已收敛的行范围内执行，防止整行白边连坐剥光有效列
    x0, x1 = 0, w - 1
    while x0 < x1 and float(bright[y0 : y1 + 1, x0].mean()) > max_bright_ratio:
        x0 += 1
    while x1 > x0 and float(bright[y0 : y1 + 1, x1].mean()) > max_bright_ratio:
        x1 -= 1
    if x1 <= x0 or y1 <= y0:
        return (0, 0, w, h)
    # 右侧收敛保留至少 4px 缓冲，避免把细窄的末位罗马数字 I/II/III 切掉
    x1 = min(w - 1, x1 + 4)
    return (x0, y0, x1 - x0 + 1, y1 - y0 + 1)
