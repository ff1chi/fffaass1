"""小地图卷轴偏移逆解器（masked ZNCC + 3 帧跳变共识 + 独立 `offset==0` 判别）。

铁律：
    1. `offset == 0` 是完全合法的结果，必须使用独立布尔 `matched` / `matched_x` / `matched_y`
       判别，严禁 `if offset:` / `if offset_x:` / `if offset_y:` 真值判断；
    2. 区分 `trusted`（可显示）与 `can_act`（允许导航/战斗发键）；
    3. 跳变大于 `jump_px` 时强制经过 `consensus_n`（默认 3 帧）共识确认；
    4. 带掩模路径走精确 masked ZNCC，屏蔽透明天空干扰。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from common.coord import lround_int

log = logging.getLogger("bot.scroll")


@dataclass
class ScrollResult:
    """单帧卷轴逆解结果。"""

    matched: bool = False
    trusted: bool = False
    can_act: bool = False
    matched_x: bool = False
    matched_y: bool = False
    offset_x: int = 0
    offset_y: int = 0
    score: float = 0.0
    age_frames: int = 0
    peak_gap: float = 0.0
    reason: str = ""


@dataclass
class ScrollConfig:
    """卷轴逆解参数配置。"""

    normed: bool = True
    min_score: float = 0.75
    min_score_mask: float = 0.70
    min_texture_std: float = 1.0
    hold_frames: int = 30
    use_mask: bool = True
    sentinel: float = -2.0
    hard_stop: float = -1.9
    jump_px: int = 4
    consensus_n: int = 3
    peak_margin: float = 0.04
    margin_radius: int = 5


def _sanitize(m: np.ndarray) -> None:
    """清洗响应矩阵：NaN -> 0，截断到 [-1, 1]。"""
    np.nan_to_num(m, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
    np.clip(m, -1.0, 1.0, out=m)


def _crop_mask(canvas_mask: np.ndarray | None, ox: int, oy: int, w: int, h: int) -> np.ndarray | None:
    if canvas_mask is None or getattr(canvas_mask, "size", 0) == 0 or w <= 0 or h <= 0:
        return None
    fh, fw = canvas_mask.shape[:2]
    out = np.zeros((h, w), np.uint8)
    x0, y0 = max(0, int(ox)), max(0, int(oy))
    x1, y1 = min(fw, int(ox) + w), min(fh, int(oy) + h)
    if x1 <= x0 or y1 <= y0:
        return None
    out[y0 - int(oy) : y1 - int(oy), x0 - int(ox) : x1 - int(ox)] = (
        canvas_mask[y0:y1, x0:x1] > 0
    ).astype(np.uint8)
    return out if int(out.sum()) >= 16 else None


def second_peak(res: np.ndarray, loc: tuple[int, int], radius: int = 5) -> float:
    """挖除主峰 ±radius 邻域后的次高峰得分，用于检测模糊/重复纹理帧。"""
    x, y = int(loc[0]), int(loc[1])
    x0, x1 = max(0, x - radius), min(res.shape[1], x + radius + 1)
    if res.ndim == 2 and res.shape[0] > 1:
        y0, y1 = max(0, y - radius), min(res.shape[0], y + radius + 1)
        tmp = res.copy()
        tmp[y0:y1, x0:x1] = -1.0
        return float(tmp.max())
    row = res.reshape(-1).copy()
    row[x0:x1] = -1.0
    return float(row.max())


class ScrollSolver:
    """完整 Canvas 模板匹配求视口卷轴偏移。"""

    def __init__(self, cfg: ScrollConfig | None = None) -> None:
        self.cfg = cfg or ScrollConfig()
        self._full_gray: np.ndarray | None = None
        self._full_mask: np.ndarray | None = None
        self._full_f32: np.ndarray | None = None
        self._full_sq: np.ndarray | None = None
        self._last_mask_used = False
        self._have_last = False
        self._last_ox = 0
        self._last_oy = 0
        self._miss_frames = 0
        self._cand_ox = 0
        self._cand_oy = 0
        self._cand_cnt = 0

    def reset(self) -> None:
        """换图时重置历史偏移、掉分计数与 3 帧共识缓存。"""
        self._have_last = False
        self._last_ox = 0
        self._last_oy = 0
        self._miss_frames = 0
        self._cand_ox = 0
        self._cand_oy = 0
        self._cand_cnt = 0
        self._last_mask_used = False

    def _masked_zncc(self, crop: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """掩模内去均值归一化互相关（3 次 TM_CCORR 精确求解）。"""
        assert self._full_gray is not None
        I = self._full_f32
        if I is None:
            I = self._full_gray.astype(np.float32)
            self._full_f32 = I
        I2 = self._full_sq
        if I2 is None:
            I2 = I * I
            self._full_sq = I2
        t = crop.astype(np.float32)
        M = (mask > 0).astype(np.float32)
        area = float(M.sum())
        if area <= 0.0:
            return np.zeros((1, 1), np.float32)
        mu = float((t * M).sum() / area)
        T = M * (t - mu)
        st2 = float((T * T).sum())
        if st2 <= 1e-9:
            return np.zeros((1, 1), np.float32)
        num = cv2.matchTemplate(I, T, cv2.TM_CCORR)
        sI = cv2.matchTemplate(I, M, cv2.TM_CCORR)
        sI2 = cv2.matchTemplate(I2, M, cv2.TM_CCORR)
        var = np.maximum(sI2 - sI * sI / area, 1e-6)
        return num / np.sqrt(st2 * var)

    def set_canvas(
        self, canvas_gray: np.ndarray | None, canvas_mask: np.ndarray | None = None
    ) -> bool:
        """设置当前地图完整缩略图与透明掩模。"""
        self._full_f32 = None
        self._full_sq = None
        if canvas_gray is None or getattr(canvas_gray, "size", 0) == 0:
            self._full_gray = None
            self._full_mask = None
            return False
        if canvas_gray.ndim == 3:
            self._full_gray = cv2.cvtColor(canvas_gray, cv2.COLOR_BGR2GRAY).copy()
        else:
            self._full_gray = canvas_gray.copy()
        if canvas_mask is not None and getattr(canvas_mask, "size", 0) > 0:
            m = canvas_mask
            if m.ndim == 3:
                m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
            if m.shape[:2] != self._full_gray.shape[:2]:
                m = cv2.resize(
                    m,
                    (self._full_gray.shape[1], self._full_gray.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            self._full_mask = (m > 0).astype(np.uint8)
        else:
            self._full_mask = None
        self._miss_frames = 0
        return True

    def has_canvas(self) -> bool:
        return self._full_gray is not None and self._full_gray.size > 0

    @property
    def canvas_w(self) -> int:
        return 0 if self._full_gray is None else int(self._full_gray.shape[1])

    @property
    def canvas_h(self) -> int:
        return 0 if self._full_gray is None else int(self._full_gray.shape[0])

    def _consensus(self, ox: int, oy: int) -> tuple[bool, str]:
        """3 帧共识机制：小幅滚动立即接受，大幅跳变需连续 `consensus_n` 帧一致。"""
        cfg = self.cfg
        if not self._have_last:
            return True, "same"
        dx = abs(ox - self._last_ox)
        dy = abs(oy - self._last_oy)
        if dx <= cfg.jump_px and dy <= cfg.jump_px:
            self._cand_cnt = 0
            return True, "same"

        if (
            self._cand_cnt > 0
            and abs(ox - self._cand_ox) <= cfg.jump_px
            and abs(oy - self._cand_oy) <= cfg.jump_px
        ):
            self._cand_cnt += 1
        else:
            self._cand_ox, self._cand_oy = ox, oy
            self._cand_cnt = 1

        if self._cand_cnt >= cfg.consensus_n:
            self._cand_cnt = 0
            return True, f"跳变已确认({cfg.consensus_n}帧)"
        return False, (
            f"疑似跳变待确认 {self._cand_cnt}/{cfg.consensus_n} "
            f"({self._last_ox},{self._last_oy})->({ox},{oy})"
        )

    def solve(
        self,
        inner_gray: np.ndarray | None,
        inner_mask: np.ndarray | None = None,
        local_x: float = 0.0,
        local_y: float = 0.0,
        offset_hint: tuple[int, int] | None = None,
    ) -> ScrollResult:
        """求解当前视口在完整画布内的偏移 `(offset_x, offset_y)`。"""
        cfg = self.cfg
        self._last_mask_used = False
        r = ScrollResult()
        if not self.has_canvas() or inner_gray is None or getattr(inner_gray, "size", 0) == 0:
            r.score = cfg.sentinel
            r.reason = "无 Canvas 或无视口"
            return r

        assert self._full_gray is not None
        crop = (
            cv2.cvtColor(inner_gray, cv2.COLOR_BGR2GRAY)
            if inner_gray.ndim == 3
            else inner_gray
        )
        fh, fw = self._full_gray.shape[:2]
        ch_, cw_ = crop.shape[:2]

        # 视口覆盖整图：无卷轴，offset=(0,0) 合法命中
        if cw_ >= fw and ch_ >= fh:
            r.matched = r.trusted = r.can_act = True
            r.matched_x = r.matched_y = True
            r.offset_x = r.offset_y = 0
            r.score = 1.0
            r.reason = "视口覆盖整图"
            self._have_last = True
            self._last_ox = self._last_oy = 0
            self._miss_frames = 0
            return r

        if cw_ > fw or ch_ > fh:
            crop = crop[0 : min(ch_, fh), 0 : min(cw_, fw)]

        if inner_mask is None and cfg.use_mask and self._full_mask is not None and offset_hint is not None:
            inner_mask = _crop_mask(
                self._full_mask,
                int(offset_hint[0]),
                int(offset_hint[1]),
                crop.shape[1],
                crop.shape[0],
            )

        mask = None
        if cfg.use_mask and inner_mask is not None and getattr(inner_mask, "size", 0) > 0:
            mask = inner_mask
            if mask.ndim == 3:
                mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
            if mask.shape[:2] != crop.shape[:2]:
                mask = cv2.resize(
                    mask,
                    (crop.shape[1], crop.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            mask = (mask > 0).astype(np.uint8)
            if cv2.countNonZero(mask) < 16:
                mask = None

        if float(crop.std()) < cfg.min_texture_std:
            self._miss_frames += 1
            r.matched = False
            r.matched_x = r.matched_y = False
            r.score = cfg.sentinel if self._have_last else -1.0
            r.trusted = False
            r.can_act = False
            r.offset_x = self._last_ox if self._have_last else 0
            r.offset_y = self._last_oy if self._have_last else 0
            r.reason = "视口无纹理"
            return r

        if mask is not None:
            self._last_mask_used = True
            res = self._masked_zncc(crop, mask)
            min_score = cfg.min_score_mask
        else:
            method = cv2.TM_CCOEFF_NORMED if cfg.normed else cv2.TM_CCOEFF
            res = cv2.matchTemplate(self._full_gray, crop, method)
            min_score = cfg.min_score
        _sanitize(res)

        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        max_val = float(max_val)

        hit = np.isfinite(max_val) and max_val >= min_score
        gap: float | None = None
        if hit and cfg.peak_margin > 0.0:
            sec = second_peak(res, max_loc, cfg.margin_radius)
            gap = max_val - sec
            r.peak_gap = gap
            if gap < cfg.peak_margin:
                hit = False
                r.score = max_val
                r.reason = f"主次峰太近（{max_val:.3f} vs {sec:.3f}）"

        if hit:
            nx, ny = int(max_loc[0]), int(max_loc[1])
            accept, why = self._consensus(nx, ny)
            r.score = max_val
            r.matched_x = r.matched_y = True
            if accept:
                r.matched = r.trusted = r.can_act = True
                if gap is not None:
                    r.peak_gap = gap
                r.offset_x, r.offset_y = nx, ny
                r.reason = "模板匹配命中" if why == "same" else f"模板匹配命中（{why}）"
                self._have_last = True
                self._last_ox, self._last_oy = nx, ny
                self._miss_frames = 0
            else:
                r.matched = False
                r.trusted = self._have_last
                r.can_act = False
                r.offset_x = self._last_ox if self._have_last else nx
                r.offset_y = self._last_oy if self._have_last else ny
                r.reason = why
                self._miss_frames = 0
            return r

        # 三级兜底
        self._miss_frames += 1
        if self._have_last and self._miss_frames <= cfg.hold_frames:
            r.matched = False
            r.trusted = True
            r.can_act = True
            r.matched_x = r.matched_y = True
            r.offset_x, r.offset_y = self._last_ox, self._last_oy
            r.score = max_val
            r.age_frames = self._miss_frames
            r.reason = f"短时沿用·连续{self._miss_frames}帧掉分"
            return r

        if self._have_last:
            r.matched = False
            r.trusted = False
            r.can_act = False
            r.matched_x = r.matched_y = False
            r.offset_x, r.offset_y = self._last_ox, self._last_oy
            r.score = cfg.sentinel
            r.age_frames = self._miss_frames
            r.reason = f"几何兜底·连续{self._miss_frames}帧不可信"
            log.warning("scroll: %s", r.reason)
            return r

        # 冷启动：线性贴边几何兜底（可显示但 can_act=False）
        vw = float(crop.shape[1])
        vh = float(crop.shape[0])
        cw = float(fw)
        chh = float(fh)

        def axis(local: float, visible: float, canvas: float) -> float:
            if visible >= canvas:
                return 0.0
            if local <= visible * 0.45:
                return 0.0
            if local >= visible * 0.55:
                return canvas - visible
            ratio = (local - visible * 0.45) / (visible * 0.10)
            return (canvas - visible) * ratio

        r.matched = False
        r.trusted = True
        r.can_act = False
        r.matched_x = r.matched_y = True
        r.offset_x = lround_int(axis(local_x, vw, cw))
        r.offset_y = lround_int(axis(local_y, vh, chh))
        r.score = max_val
        r.reason = "冷启动几何兜底"
        self._have_last = True
        self._last_ox, self._last_oy = r.offset_x, r.offset_y
        return r
