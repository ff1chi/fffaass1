"""小地图标题栏「点阵字符建库 + 垂直投影切分 + 100% 确定性识别」模块。

针对冒险岛固定字号的白字 + 深色阴影标题栏：
    1. 提取高亮度低饱和度白字掩模，剥除四周 1~2px 边框线，并按水平投影仅保留最下方的主文字行（彻底丢弃上方区域名残留与边框噪点）；
    2. 基于垂直投影（column-sum == 0 为间隙）切分独立字符块，并按间隙宽度识别单词空格；
    3. `GlyphLibrary` 从工作区相对路径 `assets/glyphs/glyphs.json` 加载/保存单字符点阵模板（缺失时安全降级为空库）；
    4. `GlyphOcr.collect_from_title(roi_bgr, exact_text)` 按非空格字符数与切分块严格一一对齐，逐步收集补齐字库；
    5. `GlyphOcr.recognize(roi_bgr)` 仅在全部字符高置信度命中时输出 100% 确定性文本，有未命中字符时绝不乱猜。
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from common.config import WORKSPACE_ROOT, resolve_workspace_path

log = logging.getLogger("bot.glyph_ocr")

DEFAULT_GLYPHS_REL_PATH = "assets/glyphs/glyphs.json"
DEFAULT_MIN_MATCH_SCORE = 0.88
DEFAULT_MAX_DIM_DIFF = 1
DEFAULT_ROMAN_TEMPLATES: tuple[tuple[str, str], ...] = (
    ("III", "assets/glyphs/roman_III_mask.png"),
    ("II", "assets/glyphs/roman_II_mask.png"),
    ("I", "assets/glyphs/roman_I_mask.png"),
)
DEFAULT_ROMAN_MATCH_SCORE = 0.85
DEFAULT_ROMAN_TAIL_WIDTH = 16

_ROMAN_TEMPLATE_CACHE: dict[Path, tuple[int, np.ndarray]] = {}


@dataclass(frozen=True)
class GlyphSegment:
    """垂直投影切分得到的单个字符点阵块。"""

    x: int
    y: int
    w: int
    h: int
    bitmap: np.ndarray
    space_before: bool = False
    gap_before: int = 0
    y_offset: int = 0


def _strip_border_lines(mask: np.ndarray, line_ratio: float = 0.75) -> tuple[int, int, int, int]:
    """剥除掩模四周的 1~2px 整行/整列边框线，返回有效区域 `(x0, y0, x1, y1)`（右/下开区间）。"""
    h, w = mask.shape[:2]
    y0, y1 = 0, h
    x0, x1 = 0, w
    max_y_strip = min(3, max(0, h // 4))
    max_x_strip = min(3, max(0, w // 8))

    for _ in range(max_y_strip):
        if y1 - y0 <= 4:
            break
        if float(mask[y0, x0:x1].mean()) >= line_ratio:
            y0 += 1
        else:
            break
    for _ in range(max_y_strip):
        if y1 - y0 <= 4:
            break
        if float(mask[y1 - 1, x0:x1].mean()) >= line_ratio:
            y1 -= 1
        else:
            break
    for _ in range(max_x_strip):
        if x1 - x0 <= 4:
            break
        if float(mask[y0:y1, x0].mean()) >= line_ratio:
            x0 += 1
        else:
            break
    for _ in range(max_x_strip):
        if x1 - x0 <= 4:
            break
        if float(mask[y0:y1, x1 - 1].mean()) >= line_ratio:
            x1 -= 1
        else:
            break
    return x0, y0, x1, y1


def keep_bottom_text_line(mask: np.ndarray) -> np.ndarray:
    """按水平投影仅保留最下方的主文字行，彻底丢弃上方区域名（含半截残留）与上下边框噪点。"""
    if mask is None or getattr(mask, "size", 0) == 0 or mask.ndim != 2:
        return mask
    ch = int(mask.shape[0])
    if ch <= 0:
        return mask

    row_sum = (mask > 0).sum(axis=1)
    bands: list[tuple[int, int, int]] = []
    in_band = False
    b_start = 0
    for y in range(ch):
        if int(row_sum[y]) > 0:
            if not in_band:
                b_start = y
                in_band = True
        else:
            if in_band:
                bands.append((b_start, y, int(row_sum[b_start:y].sum())))
                in_band = False
    if in_band:
        bands.append((b_start, ch, int(row_sum[b_start:ch].sum())))

    if len(bands) < 2:
        return mask

    max_px = max(b[2] for b in bands)
    min_line_px = max(6, int(max_px * 0.05))
    text_bands = [b for b in bands if (b[1] - b[0]) >= 4 and b[2] >= min_line_px]
    if not text_bands:
        text_bands = [b for b in bands if (b[1] - b[0]) >= 4]
    if not text_bands:
        return mask

    keep_y0, keep_y1, _ = text_bands[-1]
    out = mask.copy()
    if keep_y0 > 0:
        out[:keep_y0, :] = 0
    for y0_b, y1_b, _px_b in bands:
        if y0_b < keep_y1:
            continue
        bh = y1_b - y0_b
        gap = y0_b - keep_y1
        touches_bottom = y1_b == ch
        if touches_bottom or gap >= 2 or bh >= 3:
            out[y0_b:y1_b, :] = 0
    return out


def extract_white_glyph_mask(
    roi_bgr: np.ndarray | None,
    v_min: int = 205,
    s_max: int = 55,
    min_rgb: int = 175,
) -> np.ndarray:
    """从标题栏 ROI 提取高亮度低饱和度白字二值掩模（0/1 uint8），裁掉边框噪点并修复字内抗锯齿 1px 断笔。"""
    if roi_bgr is None or getattr(roi_bgr, "size", 0) == 0:
        return np.zeros((0, 0), dtype=np.uint8)

    if roi_bgr.ndim == 3 and roi_bgr.shape[2] >= 3:
        bgr = roi_bgr[:, :, :3]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        s_ch = hsv[:, :, 1]
        v_ch = hsv[:, :, 2]
        min_c = bgr.min(axis=2)
        white = (v_ch >= v_min) & (s_ch <= s_max) & (min_c >= min_rgb)
        if int(white.sum()) < 4:
            white = (v_ch >= max(160, v_min - 25)) & (s_ch <= min(90, s_max + 20)) & (min_c >= max(130, min_rgb - 30))
        # 仅吸收中性灰白抗锯齿像素（低饱和度、高亮度）用于桥接单字符内部 1px 垂直断笔，绝不吸收深色阴影或蓝灰底
        weak_white = (v_ch >= max(165, v_min - 40)) & (s_ch <= min(45, s_max)) & (min_c >= max(155, min_rgb - 20))
    else:
        v_ch = roi_bgr
        white = v_ch >= v_min
        if int(white.sum()) < 4:
            white = v_ch >= max(160, v_min - 25)
        weak_white = v_ch >= max(165, v_min - 40)

    mask_u8 = white.astype(np.uint8)
    weak_u8 = weak_white.astype(np.uint8)
    bx0, by0, bx1, by1 = _strip_border_lines(mask_u8, line_ratio=0.75)
    if by1 <= by0 or bx1 <= bx0:
        return np.zeros((0, 0), dtype=np.uint8)
    cropped = mask_u8[by0:by1, bx0:bx1].copy()
    weak_crop = weak_u8[by0:by1, bx0:bx1]

    # 修复字内 1px 垂直抗锯齿断笔（如 o/p 顶部/底部细弧）：仅当该弱白像素左右两侧均紧邻强白像素时桥接
    ch, cw = cropped.shape[:2]
    if cw >= 3 and ch >= 3:
        left_strong = np.zeros_like(cropped, dtype=bool)
        right_strong = np.zeros_like(cropped, dtype=bool)
        for dy in (-1, 0, 1):
            y_src_s = max(0, -dy)
            y_src_e = ch - max(0, dy)
            y_dst_s = max(0, dy)
            y_dst_e = ch - max(0, -dy)
            left_strong[y_dst_s:y_dst_e, 1:] |= cropped[y_src_s:y_src_e, :-1] > 0
            right_strong[y_dst_s:y_dst_e, :-1] |= cropped[y_src_s:y_src_e, 1:] > 0
        bridge = (cropped == 0) & (weak_crop > 0) & left_strong & right_strong
        cropped[bridge] = 1

    # 在水平投影分行前剔除贯穿全高的垂直窗口边框线（如距右边缘 2~5px 的 18px 全高白色边框，
    # 避免拉偏 xs[-1] 或将上下行粘连，同时绝不误伤 9px 高的正常字母 I/II/III）
    if ch >= 12 and cw > 0:
        min_full_px = int(ch * 0.78)
        min_edge_span = ch - 2
        for x in range(cw):
            ys = np.nonzero(cropped[:, x] > 0)[0]
            if ys.size == 0:
                continue
            in_edge = (x < 6) or (x >= cw - 6)
            span = int(ys[-1] - ys[0]) + 1
            if int(ys.size) >= min_full_px or (in_edge and span >= min_edge_span):
                cropped[:, x] = 0

    # 按水平投影仅保留最下方的主文字行，彻底丢弃上方半截区域名与上下边缘边框残留
    cropped = keep_bottom_text_line(cropped)

    # 过滤最外圈 1~2px 边缘的极小孤立噪点（保留正文内部如 i/j 顶部圆点）
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(cropped, connectivity=8)
    if n_cc > 1:
        col_has_body = np.zeros(cw, dtype=bool)
        for cid in range(1, n_cc):
            if int(stats[cid, cv2.CC_STAT_AREA]) >= 3:
                cx = int(stats[cid, cv2.CC_STAT_LEFT])
                cw_c = int(stats[cid, cv2.CC_STAT_WIDTH])
                col_has_body[cx : cx + cw_c] = True
        for cid in range(1, n_cc):
            area_c = int(stats[cid, cv2.CC_STAT_AREA])
            if area_c > 2:
                continue
            cx = int(stats[cid, cv2.CC_STAT_LEFT])
            cy = int(stats[cid, cv2.CC_STAT_TOP])
            cw_c = int(stats[cid, cv2.CC_STAT_WIDTH])
            ch_c = int(stats[cid, cv2.CC_STAT_HEIGHT])
            near_outer = (cy <= 1) or (cy + ch_c >= ch - 1) or (cx <= 1) or (cx + cw_c >= cw - 1)
            overlaps_body = bool(col_has_body[cx : cx + cw_c].any())
            if near_outer or not overlaps_body:
                cropped[labels == cid] = 0

    return np.ascontiguousarray(cropped)


def segment_glyphs(
    mask: np.ndarray | None,
    space_gap_px: int | None = None,
    min_height: int = 4,
    min_area: int = 3,
) -> list[GlyphSegment]:
    """基于垂直投影（column-sum == 0）切分字符块，过滤极小噪点碎片并按间隙宽度判定单词空格。"""
    if mask is None or getattr(mask, "size", 0) == 0 or mask.ndim != 2:
        return []

    bin_mask = (mask > 0).astype(np.uint8)
    h, w = bin_mask.shape
    if h <= 0 or w <= 0:
        return []

    col_sum = bin_mask.sum(axis=0)
    raw_runs: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for x in range(w):
        if col_sum[x] > 0:
            if not in_run:
                start = x
                in_run = True
        else:
            if in_run:
                raw_runs.append((start, x))
                in_run = False
    if in_run:
        raw_runs.append((start, w))

    if not raw_runs:
        return []

    min_h = max(1, int(min_height))
    min_a = max(1, int(min_area))
    valid_runs: list[tuple[int, int, int, int]] = []
    for x0, x1 in raw_runs:
        sub = bin_mask[:, x0:x1]
        ys, _ = np.nonzero(sub)
        if ys.size == 0:
            continue
        gy0 = int(ys.min())
        gy1 = int(ys.max()) + 1
        gh = gy1 - gy0
        area = int(sub.sum())
        if gh < min_h or area < min_a:
            continue
        valid_runs.append((x0, x1, gy0, gy1))

    if not valid_runs:
        return []

    line_y0 = min(r[2] for r in valid_runs)
    line_y1 = max(r[3] for r in valid_runs)
    line_h = max(1, line_y1 - line_y0)

    widths = [x1 - x0 for x0, x1, _, _ in valid_runs]
    median_w = float(np.median(widths)) if widths else 5.0
    if space_gap_px is not None and space_gap_px > 0:
        space_thr = int(space_gap_px)
    else:
        est = int(round(median_w * 0.60))
        cap = max(4, int(round(line_h * 0.50)))
        space_thr = max(3, min(est, cap))
        # 当存在明显双峰间隙（词内间隙 vs 词间空格）时自动取中位阈值防误拆/漏拆
        if len(valid_runs) >= 3:
            gaps = [valid_runs[i][0] - valid_runs[i - 1][1] for i in range(1, len(valid_runs))]
            min_gap = min(gaps)
            max_gap = max(gaps)
            if max_gap >= max(4, min_gap * 2 + 2):
                small_gaps = [g for g in gaps if g <= min_gap + 1]
                if small_gaps:
                    space_thr = max(max(small_gaps) + 2, min(space_thr, (max(small_gaps) + max_gap) // 2 + 1))

    segments: list[GlyphSegment] = []
    prev_x1 = valid_runs[0][0]
    for idx, (x0, x1, gy0, gy1) in enumerate(valid_runs):
        bmp = np.ascontiguousarray(bin_mask[gy0:gy1, x0:x1])
        gap = (x0 - prev_x1) if idx > 0 else 0
        space_before = bool(idx > 0 and gap >= space_thr)
        segments.append(
            GlyphSegment(
                x=int(x0),
                y=int(gy0),
                w=int(x1 - x0),
                h=int(gy1 - gy0),
                bitmap=bmp,
                space_before=space_before,
                gap_before=int(gap),
                y_offset=int(gy0 - line_y0),
            )
        )
        prev_x1 = x1
    return segments


def _bitmap_to_rows(bitmap: np.ndarray) -> list[str]:
    b = (bitmap > 0).astype(np.uint8)
    return ["".join("1" if v else "0" for v in row) for row in b]


def _rows_to_bitmap(rows: list[str]) -> np.ndarray | None:
    if not rows:
        return None
    w = len(rows[0])
    if w <= 0 or any(len(r) != w for r in rows):
        return None
    arr = np.zeros((len(rows), w), dtype=np.uint8)
    for y, r in enumerate(rows):
        for x, ch in enumerate(r):
            if ch == "1":
                arr[y, x] = 1
    return arr


def _score_bitmap_pair(
    cand: np.ndarray,
    tpl: np.ndarray,
    max_dw: int = DEFAULT_MAX_DIM_DIFF,
    max_dh: int = DEFAULT_MAX_DIM_DIFF,
) -> float:
    """计算候选点阵与模板点阵的相似度 [0.0, 1.0]（精确命中=1.0，严格尺寸门控允许 ±1px 微抖动）。"""
    ch, cw = cand.shape[:2]
    th, tw = tpl.shape[:2]
    if ch <= 0 or cw <= 0 or th <= 0 or tw <= 0:
        return 0.0

    dh = abs(ch - th)
    dw = abs(cw - tw)
    if dh > max_dh or dw > max_dw:
        return 0.0

    if ch == th and cw == tw:
        if np.array_equal(cand, tpl):
            return 1.0
        a = cand > 0
        b = tpl > 0
        inter = float(np.count_nonzero(a & b))
        union = float(np.count_nonzero(a | b))
        iou = (inter / union) if union > 0.0 else 0.0
        acc = float(np.count_nonzero(a == b)) / float(ch * cw)
        # 若两图均非恒定值，融合归一化互相关提升对笔画错位的敏感度
        af = cand.astype(np.float32)
        bf = tpl.astype(np.float32)
        if float(af.std()) > 1e-4 and float(bf.std()) > 1e-4:
            ncc = float(cv2.matchTemplate(af, bf, cv2.TM_CCOEFF_NORMED)[0, 0])
            ncc = max(0.0, min(1.0, ncc))
            return 0.55 * iou + 0.25 * ncc + 0.20 * acc
        return 0.70 * iou + 0.30 * acc

    bh = max(ch, th)
    bw = max(cw, tw)
    best = 0.0
    for dy_c in range(bh - ch + 1):
        for dx_c in range(bw - cw + 1):
            pa = np.zeros((bh, bw), dtype=np.uint8)
            pa[dy_c : dy_c + ch, dx_c : dx_c + cw] = cand
            for dy_t in range(bh - th + 1):
                for dx_t in range(bw - tw + 1):
                    pb = np.zeros((bh, bw), dtype=np.uint8)
                    pb[dy_t : dy_t + th, dx_t : dx_t + tw] = tpl
                    a = pa > 0
                    b = pb > 0
                    inter = float(np.count_nonzero(a & b))
                    union = float(np.count_nonzero(a | b))
                    iou = (inter / union) if union > 0.0 else 0.0
                    acc = float(np.count_nonzero(a == b)) / float(bh * bw)
                    sc = 0.70 * iou + 0.30 * acc - 0.03 * float(dh + dw)
                    if sc > best:
                        best = sc
    return max(0.0, best)


class GlyphLibrary:
    """单字符点阵模板库（支持从工作区相对路径加载与原子持久化）。"""

    def __init__(
        self,
        path: str | Path | None = None,
        templates: dict[str, list[np.ndarray]] | None = None,
        root: str | Path = WORKSPACE_ROOT,
    ) -> None:
        self.path: Path | None = (
            resolve_workspace_path(path, root=root)
            if path is not None and str(path).strip()
            else resolve_workspace_path(DEFAULT_GLYPHS_REL_PATH, root=root)
        )
        self.templates: dict[str, list[np.ndarray]] = {}
        if templates:
            for ch, arrs in templates.items():
                for arr in arrs:
                    self.add_template(ch, arr)

    @property
    def char_count(self) -> int:
        return len(self.templates)

    @property
    def template_count(self) -> int:
        return sum(len(v) for v in self.templates.values())

    def has_char(self, ch: str) -> bool:
        return bool(self.templates.get(ch))

    def add_template(self, ch: str, bitmap: np.ndarray) -> bool:
        """收录单个字符点阵模板（精确去重）；新增返回 True，已存在返回 False。"""
        if not ch or len(ch) != 1 or ch.isspace():
            return False
        if bitmap is None or getattr(bitmap, "size", 0) == 0 or bitmap.ndim != 2:
            return False
        norm = np.ascontiguousarray((bitmap > 0).astype(np.uint8))
        bucket = self.templates.setdefault(ch, [])
        for existing in bucket:
            if existing.shape == norm.shape and np.array_equal(existing, norm):
                return False
        bucket.append(norm)
        return True

    @classmethod
    def load(
        cls,
        path: str | Path | None = None,
        root: str | Path = WORKSPACE_ROOT,
    ) -> "GlyphLibrary":
        """加载字库文件；文件不存在时安全降级为空库。"""
        lib = cls(path=path, root=root)
        target = lib.path
        if target is None or not target.is_file():
            return lib
        try:
            raw = json.loads(target.read_text(encoding="utf-8-sig"))
        except Exception as exc:  # noqa: BLE001
            log.warning("读取点阵字库失败（降级为空库） %s: %s", target, exc)
            return lib

        glyphs_obj = raw.get("glyphs") if isinstance(raw, dict) else None
        if not isinstance(glyphs_obj, dict):
            return lib

        for ch, entries in glyphs_obj.items():
            if not isinstance(ch, str) or len(ch) != 1 or not isinstance(entries, list):
                continue
            for item in entries:
                rows = item.get("rows") if isinstance(item, dict) else None
                if isinstance(rows, list):
                    bmp = _rows_to_bitmap([str(r) for r in rows])
                    if bmp is not None:
                        lib.add_template(ch, bmp)
        return lib

    def save(self, path: str | Path | None = None, root: str | Path = WORKSPACE_ROOT) -> Path:
        """原子写回 JSON 点阵字库文件。"""
        target = (
            resolve_workspace_path(path, root=root)
            if path is not None and str(path).strip()
            else (self.path or resolve_workspace_path(DEFAULT_GLYPHS_REL_PATH, root=root))
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "schema_version": 1,
            "glyphs": {},
        }
        for ch in sorted(self.templates.keys()):
            payload["glyphs"][ch] = [
                {
                    "w": int(bmp.shape[1]),
                    "h": int(bmp.shape[0]),
                    "rows": _bitmap_to_rows(bmp),
                }
                for bmp in self.templates[ch]
            ]
        tmp_path = target.with_suffix(target.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp_path.replace(target)
        self.path = target
        return target

    def match(
        self,
        bitmap: np.ndarray,
        max_dw: int = DEFAULT_MAX_DIM_DIFF,
        max_dh: int = DEFAULT_MAX_DIM_DIFF,
    ) -> tuple[str | None, float]:
        """在字库中查找最佳匹配字符，返回 `(char_or_none, best_score)`。

        严格尺寸门控：候选模板与待测字形必须同时满足 `abs(w1 - w2) <= max_dw` 且 `abs(h1 - h2) <= max_dh`
        （默认均为 1px）；若无模板满足尺寸门控，直接判为未命中 `(None, 0.0)`，绝不跨尺寸乱猜。
        """
        if not self.templates or bitmap is None or getattr(bitmap, "size", 0) == 0 or bitmap.ndim != 2:
            return None, 0.0
        cand = (bitmap > 0).astype(np.uint8)
        cand_h, cand_w = cand.shape[:2]
        if cand_h <= 0 or cand_w <= 0:
            return None, 0.0
        lim_w = max(0, int(max_dw))
        lim_h = max(0, int(max_dh))
        best_ch: str | None = None
        best_sc = 0.0
        for ch, bucket in self.templates.items():
            for tpl in bucket:
                tpl_h, tpl_w = tpl.shape[:2]
                if abs(cand_w - tpl_w) > lim_w or abs(cand_h - tpl_h) > lim_h:
                    continue
                sc = _score_bitmap_pair(cand, tpl, max_dw=lim_w, max_dh=lim_h)
                if sc > best_sc:
                    best_sc = sc
                    best_ch = ch
                    if best_sc >= 1.0:
                        return best_ch, 1.0
        if best_ch is None or best_sc <= 0.0:
            return None, 0.0
        return best_ch, float(best_sc)


class GlyphOcr:
    """基于点阵字库与垂直投影切分的 100% 确定性小地图标题识别器。"""

    def __init__(
        self,
        library: GlyphLibrary | None = None,
        library_path: str | Path | None = None,
        min_score: float = DEFAULT_MIN_MATCH_SCORE,
        space_gap_px: int | None = None,
        root: str | Path = WORKSPACE_ROOT,
    ) -> None:
        self.library = (
            library
            if library is not None
            else GlyphLibrary.load(path=library_path, root=root)
        )
        self.min_score = float(min_score)
        self.space_gap_px = space_gap_px

    def collect_from_title(
        self,
        roi_bgr: np.ndarray | None,
        exact_text: str,
        save: bool = True,
    ) -> tuple[bool, int, str]:
        """已知准确地图名时，按非空格字符数与切分块严格对齐并收录未收录字符点阵。

        返回 `(aligned_ok, newly_added_count, message)`。
        """
        clean = (exact_text or "").strip()
        chars = [ch for ch in clean if not ch.isspace()]
        if not chars:
            return False, 0, "empty_exact_text"

        mask = extract_white_glyph_mask(roi_bgr)
        segments = segment_glyphs(mask, space_gap_px=self.space_gap_px)
        if len(segments) != len(chars):
            return (
                False,
                0,
                f"segment_count_mismatch: segs={len(segments)} != chars={len(chars)}",
            )

        added = 0
        for ch, seg in zip(chars, segments):
            if self.library.add_template(ch, seg.bitmap):
                added += 1

        if added > 0 and save and self.library.path is not None:
            self.library.save()
        return True, added, "ok"

    def recognize(
        self,
        roi_bgr: np.ndarray | None,
        min_score: float | None = None,
    ) -> tuple[str, float, list[str]]:
        """识别标题栏 ROI，返回 `(识别文本, 最低字符置信度, 未命中字符信息列表)`。

        仅当所有切分字符均达到 `min_score` 阈值时才返回确定性文本；
        若存在任意未命中字符，文本返回空串 `""` 并在 `misses` 中报告详情（绝不乱猜）。
        """
        thr = self.min_score if min_score is None else float(min_score)
        if self.library.template_count == 0:
            return "", 0.0, ["empty_library"]

        mask = extract_white_glyph_mask(roi_bgr)
        segments = segment_glyphs(mask, space_gap_px=self.space_gap_px)
        if not segments:
            return "", 0.0, ["no_segments"]

        out_chars: list[str] = []
        misses: list[str] = []
        min_conf = 1.0

        for idx, seg in enumerate(segments):
            if idx > 0 and seg.space_before:
                out_chars.append(" ")
            ch, sc = self.library.match(seg.bitmap)
            if sc < min_conf:
                min_conf = sc
            if ch is not None and sc >= thr:
                out_chars.append(ch)
            else:
                misses.append(
                    f"#{idx}@x={seg.x}({seg.w}x{seg.h},best={ch or '?'}@{sc:.2f})"
                )

        if misses:
            return "", float(min_conf), misses
        return "".join(out_chars), float(min_conf), []


def _load_roman_templates(
    root: str | Path = WORKSPACE_ROOT,
) -> list[tuple[str, np.ndarray]]:
    """按 III -> II -> I（宽度由大到小）加载实机纯白罗马数字掩模模板，缺失项安全跳过。"""
    loaded: list[tuple[str, np.ndarray]] = []
    for label, rel_path in DEFAULT_ROMAN_TEMPLATES:
        target = resolve_workspace_path(rel_path, root=root)
        if not target.is_file():
            continue
        try:
            mtime_ns = int(target.stat().st_mtime_ns)
        except OSError:
            continue
        cached = _ROMAN_TEMPLATE_CACHE.get(target)
        if cached is not None and cached[0] == mtime_ns:
            tpl = cached[1]
        else:
            try:
                raw_buf = np.fromfile(str(target), dtype=np.uint8)
                img = cv2.imdecode(raw_buf, cv2.IMREAD_GRAYSCALE)
            except Exception as exc:  # noqa: BLE001
                log.warning("读取罗马数字模板失败 %s: %s", target, exc)
                continue
            if img is None or getattr(img, "size", 0) == 0 or img.ndim != 2:
                continue
            tpl = np.ascontiguousarray((img > 0).astype(np.float32))
            if float(tpl.sum()) <= 0.0:
                continue
            _ROMAN_TEMPLATE_CACHE[target] = (mtime_ns, tpl)
        loaded.append((label, tpl))

    loaded.sort(key=lambda item: (-int(item[1].shape[1]), -len(item[0])))
    return loaded


def match_trailing_roman_template(
    roi_bgr: np.ndarray | None,
    root: str | Path = WORKSPACE_ROOT,
    min_score: float = DEFAULT_ROMAN_MATCH_SCORE,
    tail_width: int = DEFAULT_ROMAN_TAIL_WIDTH,
) -> str | None:
    """用实机纯白罗马数字模板（III -> II -> I）匹配标题栏 ROI 右侧末尾区域。

    模板文件缺失或未达到高分阈值时安全返回 `None`。
    """
    if roi_bgr is None or getattr(roi_bgr, "size", 0) == 0:
        return None
    templates = _load_roman_templates(root=root)
    if not templates:
        return None

    mask = extract_white_glyph_mask(roi_bgr)
    if mask is None or getattr(mask, "size", 0) == 0 or mask.ndim != 2:
        return None

    xs = np.nonzero((mask > 0).any(axis=0))[0]
    if xs.size == 0:
        return None

    x_end = int(xs[-1]) + 1
    tw = max(1, int(tail_width))
    x_start = max(0, x_end - tw)
    tail = (mask[:, x_start:x_end] > 0).astype(np.float32)
    tail_h, tail_w = tail.shape[:2]
    if tail_h <= 0 or tail_w <= 0:
        return None

    # 四周补 1px 黑色边距，同时给模板左右补 1px 黑色边距，确保纯白单竖 I 模板非恒定且要求两侧留白
    tail_pad = np.pad(tail, ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
    thr = float(min_score)

    for label, tpl in templates:
        tpl_h, tpl_w = tpl.shape[:2]
        ptpl = np.pad(tpl, ((0, 0), (1, 1)), mode="constant", constant_values=0.0)
        if tail_pad.shape[0] < ptpl.shape[0] or tail_pad.shape[1] < ptpl.shape[1]:
            continue
        try:
            res = cv2.matchTemplate(tail_pad, ptpl, cv2.TM_CCOEFF_NORMED)
        except cv2.error:
            continue
        res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        # 仅接受落在右侧末尾（±2px 容差）的命中，避免误匹配前词内部的竖线字符
        if float(max_val) >= thr and (int(max_loc[0]) + tpl_w >= tail_w - 2):
            return label
    return None
