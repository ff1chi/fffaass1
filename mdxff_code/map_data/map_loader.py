"""统一 WZ/JSON 地图加载器与双格式地图索引读取器。

职责：
    1. 加载单张地图 JSON（保留斜坡 foothold、按上界排序 ladderRope、portal、
       补充导出 life/mob 刷新点、miniMap 元数据与 RGBA PNG IMREAD_UNCHANGED 画布）；
    2. 兼容读取 `map_names.json` 与 `map_name_index.txt` 双格式地图名称索引；
    3. 提供 `world_in_vr()` 世界视口边界保护；
    4. 外部资产缺失或字段异常时优雅记录告警并返回安全默认值，绝不崩溃。
"""
from __future__ import annotations

import base64
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from common.coord import MapScale

log = logging.getLogger("bot.map_loader")


@dataclass
class MobSpawn:
    """怪物刷新点条目（导出自 WZ/JSON `life` 或 `mob` 段）。"""

    mob_id: str = ""
    x: float = 0.0
    y: float = 0.0
    mob_time: int | None = None
    rx0: float | None = None
    rx1: float | None = None
    fh: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class MapData:
    """单张地图的完整几何与小地图元数据。"""

    map_id: str = ""
    map_name: str = ""
    street_name: str = ""
    scale: MapScale = field(default_factory=MapScale)
    canvas_bgr: np.ndarray | None = None      # 小地图缩略图（BGR，已剥离 alpha）
    canvas_gray: np.ndarray | None = None
    canvas_mask: np.ndarray | None = None     # 有效区域掩模（优先用 PNG 的 alpha）
    canvas_alpha: np.ndarray | None = None    # 原始 alpha（0=透明，255=实体）
    foothold: list[list[float]] = field(default_factory=list)   # [[x1,y1,x2,y2], ...] 保留斜坡
    ladder_rope: list[dict[str, Any]] = field(default_factory=list)  # 按上界 y1 升序
    portal: list[dict[str, Any]] = field(default_factory=list)
    life: list[dict[str, Any]] = field(default_factory=list)
    mob_spawns: list[MobSpawn] = field(default_factory=list)
    vr_top: int = 0
    vr_bottom: int = 0
    vr_left: int = 0
    vr_right: int = 0

    def __repr__(self) -> str:
        return (
            f"MapData(id={self.map_id!r}, name={self.map_name!r}, "
            f"world={self.scale.world_w:.0f}x{self.scale.world_h:.0f}, "
            f"center=({self.scale.center_x:.0f},{self.scale.center_y:.0f}), "
            f"canvas={self.scale.canvas_w}x{self.scale.canvas_h}, "
            f"foothold={len(self.foothold)}, ladder={len(self.ladder_rope)}, "
            f"portal={len(self.portal)}, mobs={len(self.mob_spawns)})"
        )


def _decode_canvas_source(raw_val: str, base_dir: Path | None = None) -> np.ndarray | None:
    """解码 `data:image/png;base64,...`、纯 base64 字符串或外部 PNG 路径（IMREAD_UNCHANGED）。"""
    if not raw_val:
        return None
    s = str(raw_val).strip()
    if not s:
        return None

    # 1. data URL 或纯 base64
    marker = "base64,"
    idx = s.find(marker)
    if idx >= 0:
        b64_part = s[idx + len(marker) :]
    elif s.lower().endswith((".png", ".bmp", ".jpg", ".jpeg")) or "/" in s or "\\" in s:
        p = Path(s)
        if not p.is_absolute() and base_dir is not None:
            p = base_dir / p
        if not p.is_file():
            log.warning("小地图外部画布文件不存在: %s", p)
            return None
        try:
            buf = np.fromfile(str(p), dtype=np.uint8)
        except OSError as exc:
            log.warning("读取小地图画布文件失败 %s: %s", p, exc)
            return None
        return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED) if buf.size else None
    else:
        b64_part = s

    try:
        raw = base64.b64decode(b64_part, validate=False)
    except Exception as exc:  # noqa: BLE001
        log.warning("canvas base64 解码失败: %s", exc)
        return None
    if not raw:
        return None
    buf = np.frombuffer(raw, dtype=np.uint8)
    # 必须用 IMREAD_UNCHANGED：保留 RGBA 透明通道构建精确掩模
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)


def build_canvas_mask(canvas_bgr: np.ndarray, dark_thresh: int = 8) -> np.ndarray:
    """画布非纯黑区域掩模（无 alpha 通道时回退使用）。"""
    if canvas_bgr is None or canvas_bgr.size == 0:
        return np.zeros((0, 0), np.uint8)
    gray = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2GRAY) if canvas_bgr.ndim == 3 else canvas_bgr
    return (gray > dark_thresh).astype(np.uint8) * 255


def _parse_footholds(raw_fh: Any) -> list[list[float]]:
    """解析 foothold 列表，兼容 [x1,y1,x2,y2] 与字典格式，严格过滤竖边并保留斜坡段。"""
    out: list[list[float]] = []
    if not isinstance(raw_fh, list):
        return out
    for seg in raw_fh:
        if isinstance(seg, (list, tuple)) and len(seg) >= 4:
            x1, y1, x2, y2 = float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
            if abs(x2 - x1) < 1e-6:
                continue
            out.append([
                int(x1) if x1.is_integer() else x1,
                int(y1) if y1.is_integer() else y1,
                int(x2) if x2.is_integer() else x2,
                int(y2) if y2.is_integer() else y2,
            ])
        elif isinstance(seg, dict) and all(k in seg for k in ("x1", "y1", "x2", "y2")):
            x1, y1 = float(seg["x1"]), float(seg["y1"])
            x2, y2 = float(seg["x2"]), float(seg["y2"])
            if abs(x2 - x1) < 1e-6:
                continue
            out.append([
                int(x1) if x1.is_integer() else x1,
                int(y1) if y1.is_integer() else y1,
                int(x2) if x2.is_integer() else x2,
                int(y2) if y2.is_integer() else y2,
            ])
    return out


def _parse_ladders(raw_lr: Any) -> list[dict[str, Any]]:
    """解析并按上界 y1 升序排序 ladderRope（同上界按 x 升序）。"""
    out: list[dict[str, Any]] = []
    if not isinstance(raw_lr, list):
        return out
    for item in raw_lr:
        if not isinstance(item, dict):
            continue
        if "x" not in item or "y1" not in item or "y2" not in item:
            continue
        rec = dict(item)
        y1 = float(rec["y1"])
        y2 = float(rec["y2"])
        if y1 > y2:
            rec["y1"], rec["y2"] = rec["y2"], rec["y1"]
        out.append(rec)
    out.sort(key=lambda r: (float(r["y1"]), float(r["x"])))
    return out


def _parse_life_and_mobs(j: dict[str, Any]) -> tuple[list[dict[str, Any]], list[MobSpawn]]:
    """统一提取 `life` 与 `mob` / `mobs` / `mob_spawns` 怪物刷新点。"""
    life_list = list(j.get("life") or []) if isinstance(j.get("life"), list) else []
    mob_sources: list[Any] = []
    for key in ("mob_spawns", "mobs", "mob"):
        val = j.get(key)
        if isinstance(val, list):
            mob_sources.extend(val)

    spawns: list[MobSpawn] = []
    seen_keys: set[tuple[str, float, float]] = set()

    def _add_mob(entry: dict[str, Any]) -> None:
        if "x" not in entry or "y" not in entry:
            return
        mid = str(entry.get("id") or entry.get("mob_id") or "")
        x = float(entry["x"])
        y = float(entry["y"])
        mt = entry.get("mobTime")
        mob_time = int(mt) if isinstance(mt, (int, float)) else None
        rx0 = float(entry["rx0"]) if isinstance(entry.get("rx0"), (int, float)) else None
        rx1 = float(entry["rx1"]) if isinstance(entry.get("rx1"), (int, float)) else None
        fh = int(entry["fh"]) if isinstance(entry.get("fh"), (int, float)) else None
        sig = (mid, x, y)
        if sig in seen_keys:
            return
        seen_keys.add(sig)
        spawns.append(
            MobSpawn(
                mob_id=mid,
                x=x,
                y=y,
                mob_time=mob_time,
                rx0=rx0,
                rx1=rx1,
                fh=fh,
                raw=dict(entry),
            )
        )

    for entry in life_list:
        if not isinstance(entry, dict):
            continue
        t = str(entry.get("type") or "m").strip().lower()
        # 仅导出怪物（'m' / 'mob' / 缺失 type 默认），排除 NPC（'n'）
        if t in ("m", "mob", ""):
            _add_mob(entry)

    for entry in mob_sources:
        if isinstance(entry, dict):
            _add_mob(entry)

    return life_list, spawns


def load_map_json_text(
    text: str,
    base_dir: Path | None = None,
    map_id_hint: str = "",
) -> MapData | None:
    """从 JSON 文本加载 MapData（兼容 WZ 导出与 maplestory.io 格式）。"""
    try:
        j = json.loads(text)
    except Exception as exc:  # noqa: BLE001
        log.error("地图 JSON 解析失败: %s", exc)
        return None
    if not isinstance(j, dict):
        log.error("地图 JSON 顶层不是对象")
        return None

    md = MapData()
    md.map_id = str(j.get("map_id") or map_id_hint or "")
    md.map_name = str(j.get("map_name") or "")
    md.street_name = str(j.get("street_name") or "")

    info = j.get("info") if isinstance(j.get("info"), dict) else {}
    if not md.map_name:
        md.map_name = str(info.get("mapName") or "")
    if not md.street_name:
        md.street_name = str(info.get("streetName") or "")
    md.vr_top = int(info.get("VRTop") or 0)
    md.vr_bottom = int(info.get("VRBottom") or 0)
    md.vr_left = int(info.get("VRLeft") or 0)
    md.vr_right = int(info.get("VRRight") or 0)

    mm = j.get("miniMap") if isinstance(j.get("miniMap"), dict) else {}
    s = md.scale
    s.world_w = float(mm.get("width") or 0.0)
    s.world_h = float(mm.get("height") or 0.0)
    s.center_x = float(mm.get("centerX") or 0.0)
    s.center_y = float(mm.get("centerY") or 0.0)
    s.canvas_w = int(mm.get("canvas_w") or 0)
    s.canvas_h = int(mm.get("canvas_h") or 0)

    # 优先读取 WZ 真实字段 `mag`，兼容旧版 `magnification`；未知时保持 None
    mag = mm.get("mag")
    if mag is None:
        mag = mm.get("magnification")
    s.magnification = int(mag) if isinstance(mag, (int, float)) and not isinstance(mag, bool) else None

    canvas_src = str(mm.get("canvas") or mm.get("canvas_path") or mm.get("png") or "")
    img = _decode_canvas_source(canvas_src, base_dir=base_dir)
    if img is None and base_dir is not None and md.map_id:
        fallback_png = base_dir / f"{md.map_id}.png"
        if fallback_png.is_file():
            img = _decode_canvas_source(str(fallback_png), base_dir=base_dir)

    if img is not None and img.size > 0:
        if img.ndim == 3 and img.shape[2] == 4:
            md.canvas_alpha = img[:, :, 3].copy()
            md.canvas_bgr = img[:, :, :3].copy()
            md.canvas_mask = (md.canvas_alpha > 0).astype(np.uint8) * 255
        elif img.ndim == 2:
            md.canvas_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            md.canvas_mask = build_canvas_mask(md.canvas_bgr)
        else:
            md.canvas_bgr = img[:, :, :3].copy()
            md.canvas_mask = build_canvas_mask(md.canvas_bgr)
        md.canvas_gray = cv2.cvtColor(md.canvas_bgr, cv2.COLOR_BGR2GRAY)
        if s.canvas_w <= 0 or s.canvas_h <= 0:
            s.canvas_h, s.canvas_w = md.canvas_bgr.shape[:2]

    md.foothold = _parse_footholds(j.get("foothold"))
    md.ladder_rope = _parse_ladders(j.get("ladderRope"))
    md.portal = list(j.get("portal") or []) if isinstance(j.get("portal"), list) else []
    md.life, md.mob_spawns = _parse_life_and_mobs(j)
    return md


def load_map_json_file(path: str | Path) -> MapData | None:
    """从磁盘 JSON 文件加载 MapData；缺失或损坏时优雅返回 None。"""
    p = Path(path)
    if not p.is_file():
        log.warning("地图 JSON 文件不存在: %s", p)
        return None
    try:
        text = p.read_text(encoding="utf-8-sig")
    except OSError as exc:
        log.error("地图 JSON 打不开 %s: %s", p, exc)
        return None
    md = load_map_json_text(text, base_dir=p.parent, map_id_hint=p.stem)
    return md


def load_map_by_id(maps_dir: str | Path, map_id: str) -> MapData | None:
    """按 map_id 从指定地图目录加载 `<map_id>.json`。"""
    if not maps_dir or not map_id:
        return None
    d = Path(maps_dir)
    if not d.is_dir():
        log.warning("地图目录不存在: %s", d)
        return None
    return load_map_json_file(d / f"{map_id}.json")


def load_map_names(path: str | Path) -> list[tuple[str, str, str]]:
    """加载地图名称索引，统一返回 `[(map_name, map_id, street_name), ...]`。

    同时支持：
        1. `map_names.json`（支持 `{id: name}`、`{id: {map_name, street}}`、`[{map_id, map_name, street}]` 或 `{"maps": [...]}`）
        2. `map_name_index.txt`（TSV：`mapName<TAB>map_id<TAB>streetName`，忽略 `#` 注释行）
    文件缺失或内容损坏时优雅记录告警并返回空列表。
    """
    if not path:
        return []
    p = Path(path)
    if not p.is_file():
        log.warning("地图名称索引不存在（降级为空表）: %s", p)
        return []

    try:
        raw = p.read_text(encoding="utf-8-sig")
    except OSError as exc:
        log.error("读取地图名称索引失败 %s: %s", p, exc)
        return []

    rows: list[tuple[str, str, str]] = []
    if p.suffix.lower() == ".json":
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            log.error("地图名称 JSON 语法错误 %s: %s", p, exc)
            return []

        if isinstance(data, dict) and any(k in data for k in ("maps", "rows", "items")):
            seq = data.get("maps") or data.get("rows") or data.get("items") or []
            data = seq

        if isinstance(data, dict):
            for k, v in data.items():
                mid = str(k).strip()
                if not mid:
                    continue
                if isinstance(v, str):
                    name = v.strip()
                    street = ""
                elif isinstance(v, dict):
                    name = str(v.get("map_name") or v.get("mapName") or v.get("name") or "").strip()
                    street = str(v.get("street_name") or v.get("streetName") or v.get("street") or "").strip()
                else:
                    continue
                if name:
                    rows.append((name, mid, street))
        elif isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue
                mid = str(item.get("map_id") or item.get("id") or "").strip()
                name = str(item.get("map_name") or item.get("mapName") or item.get("name") or "").strip()
                street = str(item.get("street_name") or item.get("streetName") or item.get("street") or "").strip()
                if name and mid:
                    rows.append((name, mid, street))
        return rows

    # TSV 文本格式（map_name_index.txt）
    for line in raw.splitlines():
        line = line.rstrip("\r\n")
        if not line or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        name = parts[0].strip()
        mid = parts[1].strip()
        street = parts[2].strip() if len(parts) > 2 else ""
        if name and mid:
            rows.append((name, mid, street))
    return rows


def world_in_vr(md: Any, w: Any, margin: float = 16.0) -> bool:
    """判断世界坐标是否处于地图镜头边界（VR）内；缺少 VR 数据时默认放行。"""
    if md is None or w is None:
        return True
    l = float(getattr(md, "vr_left", 0) or 0)
    r = float(getattr(md, "vr_right", 0) or 0)
    t = float(getattr(md, "vr_top", 0) or 0)
    b = float(getattr(md, "vr_bottom", 0) or 0)
    if r <= l or b <= t:
        return True
    if isinstance(w, (tuple, list)):
        wx, wy = float(w[0]), float(w[1])
    else:
        wx, wy = float(getattr(w, "x", 0.0)), float(getattr(w, "y", 0.0))
    return (l - margin <= wx <= r + margin) and (t - margin <= wy <= b + margin)
