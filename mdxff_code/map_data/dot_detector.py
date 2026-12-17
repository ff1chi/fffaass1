"""小地图角色黄点检测与多维评分模块。

特性：
    - HSV 阈值 + 8 连通域 + 粘连滑窗切割；
    - 静态背景差分剔除地图固定黄色图标/任务灯泡；
    - `core_s_min` / `dot_score_min` 支持从 `config/bot_config.json` -> `dot` 段注入覆盖；
    - 多候选用参考点 `ref`（按轴独立滚动/贴边状态）择优。
"""
from __future__ import annotations

import dataclasses as _dc
import logging
import os
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from common.coord import MinimapPt

log = logging.getLogger("bot.dot")


def _diag() -> bool:
    return os.environ.get("BOT_DIAG") is not None


@dataclass
class TrackerConfig:
    """黄点检测参数配置，支持通过 `config/bot_config.json` 的 `dot` 段覆盖。"""

    h_lo: int = 22
    h_hi: int = 32
    s_lo: int = 80
    s_hi: int = 255
    v_lo: int = 185
    v_hi: int = 255
    area_min: int = 5
    area_max: int = 60
    density_min: float = 0.28
    core_s_min: float = 150.0
    dot_score_min: float = 2.60
    bg_diff_min: float = 18.0
    red_area_min: int = 2
    red_area_max: int = 60
    portal_area_min: int = 4
    portal_area_max: int = 120

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "TrackerConfig":
        """从字典覆盖黄点参数（自动忽略非配置字段如 `note`）。"""
        base = cls()
        if not d:
            return base
        kw: dict[str, Any] = {}
        for f in _dc.fields(cls):
            if f.name in d and d[f.name] is not None:
                kw[f.name] = type(getattr(base, f.name))(d[f.name])
        return _dc.replace(base, **kw) if kw else base

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> "TrackerConfig":
        """从完整 `bot_config` 字典的 `dot` 段加载。"""
        return cls.from_dict((cfg or {}).get("dot"))


_SIZE_SET = (
    (4, 4),
    (4, 5),
    (5, 4),
    (5, 5),
    (6, 5),
    (5, 6),
    (6, 6),
    (6, 7),
    (7, 6),
    (7, 7),
)


def size_allowed(w: int, h: int) -> bool:
    return (w, h) in _SIZE_SET


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """二值掩模交并比。"""
    inter = int(np.count_nonzero(np.logical_and(a, b)))
    uni = int(np.count_nonzero(np.logical_or(a, b)))
    if uni <= 0:
        return 0.0
    return inter / uni


@dataclass
class _Blk:
    x: int
    y: int
    w: int
    h: int
    area: int


@dataclass
class _Cand:
    x: int
    y: int
    w: int
    h: int
    score: float


def pick_by_ref(cands: list[Any], ref: Any) -> Any | None:
    """从多个候选中挑离参考点 `ref` 最近的一个。"""
    if ref is None or not cands:
        return None
    pick, best = None, 1e18
    for c in cands:
        cx = c.x + c.w * 0.5
        cy = c.y + c.h * 0.5
        d = float(((cx - ref.x) ** 2 + (cy - ref.y) ** 2) ** 0.5)
        if d < best:
            best, pick = d, c
    return pick


def find_yellow_dot(
    inner: np.ndarray | None,
    cfg: TrackerConfig | None = None,
    score_out: list[float] | None = None,
    background: np.ndarray | None = None,
    ref: MinimapPt | None = None,
) -> MinimapPt | None:
    """在小地图画布图内检测角色黄点并返回画布内亚像素质心坐标。"""
    cfg = cfg or TrackerConfig()
    if inner is None or getattr(inner, "size", 0) == 0 or inner.ndim != 3 or inner.shape[2] != 3:
        return None

    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        np.array([cfg.h_lo, cfg.s_lo, cfg.v_lo], np.uint8),
        np.array([cfg.h_hi, cfg.s_hi, cfg.v_hi], np.uint8),
    )
    if cv2.countNonZero(mask) < cfg.area_min:
        return None

    n, _labels, stats, _cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    if _diag():
        log.info("  yellow: mask_px=%d comps=%d", cv2.countNonZero(mask), n - 1)

    blocks: list[_Blk] = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        if area < 4:
            continue

        density = area / float(bw * bh)
        normal = (
            cfg.area_min <= area <= cfg.area_max
            and size_allowed(bw, bh)
            and density >= cfg.density_min
        )
        if normal:
            blocks.append(_Blk(bx, by, bw, bh, area))
            continue

        # 粘连切割：黄点与平台/边框粘连成大连通域时内部 5x5 / 6x6 滑窗搜索
        smeared = (bw > 8 or bh > 8) and area > cfg.area_max
        if not smeared:
            continue
        for win in (5, 6):
            if bw < win or bh < win:
                continue
            for yy in range(by, by + bh - win + 1):
                for xx in range(bx, bx + bw - win + 1):
                    wm = mask[yy : yy + win, xx : xx + win]
                    cnt = cv2.countNonZero(wm)
                    if cnt < cfg.area_min or cnt > cfg.area_max:
                        continue
                    d = cnt / float(win * win)
                    if d < cfg.density_min:
                        continue
                    blocks.append(_Blk(xx, yy, win, win, cnt))

    # 静态背景差分剔除固定黄块（NPC/任务灯泡/黄砖）
    dropped_static = 0
    if background is not None and getattr(background, "size", 0) > 0 and blocks:
        bh_, bw_ = inner.shape[:2]
        bg = background
        if bg.shape[0] < bh_ or bg.shape[1] < bw_:
            pad = np.zeros((bh_, bw_, 3), np.uint8)
            pad[: bg.shape[0], : bg.shape[1]] = bg[:bh_, :bw_]
            bg = pad
        else:
            bg = bg[:bh_, :bw_]
        diff = cv2.absdiff(inner, bg)
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        kept: list[_Blk] = []
        for blk in blocks:
            region = diff_gray[blk.y : blk.y + blk.h, blk.x : blk.x + blk.w]
            if region.size == 0:
                continue
            if float(region.mean()) < cfg.bg_diff_min:
                dropped_static += 1
                continue
            kept.append(blk)
        if dropped_static and _diag():
            log.info("  yellow: 背景差分剔除 %d 个静态候选，保留 %d 个", dropped_static, len(kept))
        blocks = kept

    if not blocks:
        return None

    ih, iw = inner.shape[:2]
    best = -1e9
    best_rect = (0, 0, 0, 0)
    cands: list[_Cand] = []
    diags: list[tuple[Any, ...]] = []
    diag_on = _diag()

    for blk in blocks:
        if blk.x < 0 or blk.y < 0 or blk.x + blk.w > iw or blk.y + blk.h > ih:
            continue
        r = (blk.x, blk.y, blk.w, blk.h)
        sub = inner[blk.y : blk.y + blk.h, blk.x : blk.x + blk.w]
        smask = mask[blk.y : blk.y + blk.h, blk.x : blk.x + blk.w]
        shsv = hsv[blk.y : blk.y + blk.h, blk.x : blk.x + blk.w]

        s_ch = shsv[:, :, 1]
        core = (s_ch >= cfg.core_s_min) & (smask > 0)
        core_ratio = np.count_nonzero(core) / float(blk.w * blk.h)

        pix = sub[smask > 0]
        sd = float(pix.std(axis=0).mean()) if pix.size > 0 else 0.0
        ch_fit = max(0.0, 1.0 - sd / 28.0)

        area_fit = min(1.0, max(0.0, 1.0 - abs(blk.area - 25.0) / 25.0))
        wf = float(blk.w)
        hf = float(blk.h)
        square_fit = 1.0 - abs(wf - hf) / max(wf, hf)
        dens = blk.area / (wf * hf)
        density_fit = max(0.0, 1.0 - abs(dens - 0.55) / 0.55)

        sm_bool = smask > 0
        sym = 0.5 * (iou(sm_bool, np.fliplr(sm_bool)) + iou(sm_bool, np.flipud(sm_bool)))

        s = (
            1.35 * core_ratio
            + 1.00 * ch_fit
            + 0.55 * area_fit
            + 0.35 * square_fit
            + 0.45 * density_fit
            + 0.55 * sym
        )
        if diag_on:
            diags.append((s, core_ratio, ch_fit, area_fit, square_fit, density_fit, sym, r))
        if s > best:
            best = s
            best_rect = r
        if s >= cfg.dot_score_min:
            cands.append(_Cand(blk.x, blk.y, blk.w, blk.h, s))

    if diag_on and diags:
        diags.sort(key=lambda d: -d[0])
        for i, d in enumerate(diags[:6]):
            log.info(
                "  dot[%d] S=%.3f @(%d,%d %dx%d) core=%.2f ch=%.2f area=%.2f sq=%.2f dens=%.2f sym=%.2f",
                i,
                d[0],
                d[7][0],
                d[7][1],
                d[7][2],
                d[7][3],
                d[1],
                d[2],
                d[3],
                d[4],
                d[5],
                d[6],
            )

    if not cands or best_rect[2] <= 0:
        return None

    if len(cands) > 1 and ref is not None:
        chosen = pick_by_ref(cands, ref)
        if chosen is not None:
            best_rect = (chosen.x, chosen.y, chosen.w, chosen.h)
            best = chosen.score

    x, y, w, h = best_rect
    smask = mask[y : y + h, x : x + w]
    ys, xs = np.nonzero(smask)
    if xs.size > 0:
        px = x + float(xs.mean()) + 0.5
        py = y + float(ys.mean()) + 0.5
    else:
        px = x + w * 0.5
        py = y + h * 0.5

    if score_out is not None:
        while len(score_out) < 1:
            score_out.append(0.0)
        score_out[0] = float(best)

    return MinimapPt(px, py)
