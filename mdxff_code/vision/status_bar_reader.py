"""10 Hz 状态栏读取器与异步 OCR 校准 / EXP 统计模块。

核心能力：
    1. 调用 `cv2.setNumThreads(1)`；
    2. 接受配置归一化底栏 ROI `status_bar.roi_norm`（或自定义标定区域）；
    3. `update(frame, now)` 按 `sample_hz`（默认 10 Hz）通过 HSV 颜色条快速测算
       `hp_pct` / `mp_pct`（支持条内白色数字覆盖的水平闭运算桥接）；
    4. 复用隔离异步 `OcrWorker`（绝不在 `update()` 中同步阻塞跑 OCR）完成
       HP/MP 分母校准与 EXP 整数读取；
    5. 内置防跳位/插位毛刺过滤（4x~10x 量级突跳与单调性异常剔除，连续确认才允许升级归零）
       及 10 分钟滚动 `exp_per_hour` / `exp_per_min` / `session_exp` 统计。
"""
from __future__ import annotations

import logging
import re
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from common.coord import lround_int
from map_data.ocr_worker import OcrWorker
from vision.yolo_detector import norm_rect_to_pixels

cv2.setNumThreads(1)

log = logging.getLogger("bot.vision.status_bar")

_HP_LABELED_RE = re.compile(
    r"HP(?:(?!(?:MP|EXP|EXR))[^\d/]){0,5}?(\d+)\s*/\s*(\d+)", re.IGNORECASE
)
_MP_LABELED_RE = re.compile(
    r"MP(?:(?!(?:HP|EXP|EXR))[^\d/]){0,5}?(\d+)\s*/\s*(\d+)", re.IGNORECASE
)
_EXP_LABELED_RE = re.compile(r"(?:EXP|EXR)\s*[:\[\(\{]?\s*(\d+)", re.IGNORECASE)
_EXP_TAG_RE = re.compile(r"(?:EXP|EXR)", re.IGNORECASE)
_MP_TAG_RE = re.compile(r"MP", re.IGNORECASE)
_HP_TAG_RE = re.compile(r"HP", re.IGNORECASE)
_PAIR_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
_PCT_SPAN_RE = re.compile(r"[\(\[]?\s*\d+(?:[.:]\d+)?\s*%\s*[\)\]]?")
_INT_RE = re.compile(r"\b(\d+)\b")


@dataclass
class StatusSnapshot:
    """状态栏 10 Hz 采样与经验效率快照。"""

    hp_pct: float = 0.0
    mp_pct: float = 0.0
    hp_cur: int = 0
    hp_max: int = 0
    mp_cur: int = 0
    mp_max: int = 0
    exp_val: int = 0
    exp_per_min: float = 0.0
    exp_per_hour: float = 0.0
    session_exp: int = 0
    calibrated: bool = False
    timestamp: float = 0.0


@dataclass
class StatusBarConfig:
    """状态栏归一化区域与采样配置。"""

    roi_norm: tuple[float, float, float, float] = (0.22, 0.91, 0.56, 0.085)
    # 以下子区域默认按 status_bar ROI 内部归一化坐标 [x, y, w, h] 切分，可按 cw HUD 微调
    hp_sub_norm: tuple[float, float, float, float] = (0.30, 0.48, 0.20, 0.24)
    mp_sub_norm: tuple[float, float, float, float] = (0.52, 0.48, 0.20, 0.24)
    ocr_sub_norm: tuple[float, float, float, float] = (0.26, 0.05, 0.72, 0.90)
    sample_hz: float = 10.0
    ocr_interval_s: float = 2.0
    exp_window_s: float = 600.0
    min_rate_window_s: float = 1.0
    outlier_confirm_frames: int = 3

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "StatusBarConfig":
        sb = dict(cfg.get("status_bar") or {})
        roi = sb.get("roi_norm", [0.22, 0.91, 0.56, 0.085])
        hp_sub = sb.get("hp_sub_norm", [0.30, 0.48, 0.20, 0.24])
        mp_sub = sb.get("mp_sub_norm", [0.52, 0.48, 0.20, 0.24])
        ocr_sub = sb.get("ocr_sub_norm", [0.26, 0.05, 0.72, 0.90])
        return cls(
            roi_norm=tuple(float(v) for v in roi),  # type: ignore[arg-type]
            hp_sub_norm=tuple(float(v) for v in hp_sub),  # type: ignore[arg-type]
            mp_sub_norm=tuple(float(v) for v in mp_sub),  # type: ignore[arg-type]
            ocr_sub_norm=tuple(float(v) for v in ocr_sub),  # type: ignore[arg-type]
            sample_hz=float(sb.get("sample_hz", 10.0)),
            ocr_interval_s=float(sb.get("ocr_interval_s", 2.0)),
            exp_window_s=float(sb.get("exp_window_s", 600.0)),
            min_rate_window_s=float(sb.get("min_rate_window_s", 1.0)),
            outlier_confirm_frames=int(sb.get("outlier_confirm_frames", 3)),
        )


def _crop_norm(img: np.ndarray, sub_norm: tuple[float, float, float, float]) -> np.ndarray:
    h, w = img.shape[:2]
    x, y, rw, rh = norm_rect_to_pixels(sub_norm, w, h)
    if rw <= 0 or rh <= 0:
        return img[0:0, 0:0]
    return img[y : y + rh, x : x + rw]


def measure_hsv_bar_fill(bar_bgr: np.ndarray | None, color: str) -> float:
    """用 HSV 颜色掩模测算单条 HP/MP 填充百分比 `[0.0, 100.0]`。"""
    if bar_bgr is None or getattr(bar_bgr, "size", 0) == 0:
        return 0.0
    h, w = bar_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return 0.0

    hsv = cv2.cvtColor(bar_bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    if color == "red":
        mask = ((hue <= 14) | (hue >= 166)) & (sat >= 75) & (val >= 55)
    elif color == "blue":
        mask = (hue >= 95) & (hue <= 135) & (sat >= 75) & (val >= 55)
    else:
        raise ValueError(f"不支持的颜色条类型: {color!r}")

    col_frac = mask.mean(axis=0)
    active = (col_frac >= 0.25).astype(np.uint8).reshape(1, w)
    if w >= 12:
        k_open = np.ones((1, 2), dtype=np.uint8)
        active = cv2.morphologyEx(active, cv2.MORPH_OPEN, k_open)
    gap_w = max(3, min(11, w // 10))
    if gap_w % 2 == 0:
        gap_w += 1
    k_close = np.ones((1, gap_w), dtype=np.uint8)
    closed = cv2.morphologyEx(active, cv2.MORPH_CLOSE, k_close)

    filled_cols = np.flatnonzero(closed[0] > 0)
    if filled_cols.size == 0:
        return 0.0
    rightmost = int(filled_cols[-1])
    pct = 100.0 * float(rightmost + 1) / float(w)
    return min(100.0, max(0.0, pct))


def parse_status_ocr_text(
    text: str,
) -> tuple[tuple[int, int] | None, tuple[int, int] | None, int | None]:
    """从状态栏 OCR 文本提取 `(hp_pair, mp_pair, exp_val)`。"""
    if not text or not str(text).strip():
        return None, None, None

    cleaned = str(text)
    # 全角数字/字母/括号/斜杠转半角并移除千位逗号
    trans = str.maketrans(
        "０１２３４５６７８９／：（）［］"
        "ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ"
        "ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ",
        "0123456789/:()[]"
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "abcdefghijklmnopqrstuvwxyz",
    )
    cleaned = cleaned.translate(trans)
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)

    hp_pair: tuple[int, int] | None = None
    mp_pair: tuple[int, int] | None = None
    hp_num_span: tuple[int, int] | None = None
    mp_num_span: tuple[int, int] | None = None

    m_hp = _HP_LABELED_RE.search(cleaned)
    if m_hp:
        hp_pair = (int(m_hp.group(1)), int(m_hp.group(2)))
        hp_num_span = (m_hp.start(1), m_hp.end(2))
    m_mp = _MP_LABELED_RE.search(cleaned)
    if m_mp:
        mp_pair = (int(m_mp.group(1)), int(m_mp.group(2)))
        mp_num_span = (m_mp.start(1), m_mp.end(2))

    if hp_pair is None or mp_pair is None:
        m_mp_tag = _MP_TAG_RE.search(cleaned)
        mp_tag_pos = m_mp_tag.start() if m_mp_tag else None
        m_exp_tag = _EXP_TAG_RE.search(cleaned)
        exp_tag_pos = m_exp_tag.start() if m_exp_tag else None

        unclaimed: list[tuple[tuple[int, int], tuple[int, int]]] = []
        for m in _PAIR_RE.finditer(cleaned):
            span = (m.start(1), m.end(2))
            if span == hp_num_span or span == mp_num_span:
                continue
            unclaimed.append((span, (int(m.group(1)), int(m.group(2)))))

        used_spans: set[tuple[int, int]] = set()
        if hp_pair is None:
            for span, pair in unclaimed:
                if mp_tag_pos is not None and span[0] >= mp_tag_pos:
                    continue
                if exp_tag_pos is not None and span[0] >= exp_tag_pos:
                    continue
                hp_pair = pair
                used_spans.add(span)
                break
        if mp_pair is None:
            for span, pair in unclaimed:
                if span in used_spans:
                    continue
                if exp_tag_pos is not None and span[0] >= exp_tag_pos:
                    continue
                mp_pair = pair
                used_spans.add(span)
                break

    # 先剔除百分比段与 A/B 数值对，再优先匹配 EXP/EXR 标签后的整数
    stripped = _PCT_SPAN_RE.sub(" ", cleaned)
    stripped = _PAIR_RE.sub(" ", stripped)

    exp_val: int | None = None
    m_exp = _EXP_LABELED_RE.search(stripped)
    if m_exp:
        exp_val = int(m_exp.group(1))
    elif not _EXP_TAG_RE.search(stripped):
        search_tail = stripped
        m_mp_s = _MP_TAG_RE.search(stripped)
        m_hp_s = _HP_TAG_RE.search(stripped)
        if m_mp_s is not None:
            search_tail = stripped[m_mp_s.end() :]
        elif m_hp_s is not None:
            search_tail = stripped[m_hp_s.end() :]
        nums = [int(m.group(1)) for m in _INT_RE.finditer(search_tail)]
        if nums:
            exp_val = nums[-1]

    return hp_pair, mp_pair, exp_val


class StatusBarReader:
    """10 Hz HSV 血蓝读取 + 隔离异步 OCR 分母/EXP 校准与抗毛刺统计器。"""

    def __init__(
        self,
        config: StatusBarConfig | None = None,
        ocr_worker: OcrWorker | None = None,
        enable_ocr: bool = True,
        auto_start_ocr: bool = True,
        custom_rect: tuple[int, int, int, int] | None = None,
    ) -> None:
        cv2.setNumThreads(1)
        self.cfg = config or StatusBarConfig()
        self.custom_rect = custom_rect
        self.enable_ocr = bool(enable_ocr)
        self.auto_start_ocr = bool(auto_start_ocr)

        self._owns_ocr = ocr_worker is None and self.enable_ocr
        self._ocr: OcrWorker | None = ocr_worker
        if self._ocr is None and self.enable_ocr:
            self._ocr = OcrWorker(backend="thread", use_preprocess=True)

        self._hsv_interval_s = 1.0 / max(0.5, float(self.cfg.sample_hz))
        self._last_hsv_t: float | None = None
        self._last_ocr_submit_t: float = -1e9
        self._last_ocr_stamp: float = 0.0

        self._hp_pct: float = 0.0
        self._mp_pct: float = 0.0
        self._hp_cur: int = 0
        self._hp_max: int = 0
        self._mp_cur: int = 0
        self._mp_max: int = 0
        self._hp_outliers: list[int] = []
        self._mp_outliers: list[int] = []

        self._has_exp = False
        self._last_exp: int = 0
        self._session_exp: int = 0
        self._exp_spike_outliers: list[int] = []
        self._exp_drop_outliers: list[int] = []
        self._exp_history: deque[tuple[float, int]] = deque(maxlen=1200)
        self._last_snap = StatusSnapshot()

    @classmethod
    def from_config(
        cls,
        cfg: dict[str, Any],
        ocr_worker: OcrWorker | None = None,
        enable_ocr: bool = True,
    ) -> "StatusBarReader":
        return cls(
            config=StatusBarConfig.from_config(cfg),
            ocr_worker=ocr_worker,
            enable_ocr=enable_ocr,
        )

    def start(self) -> bool:
        if self._ocr is not None and self.enable_ocr:
            return self._ocr.start()
        return False

    def stop(self) -> None:
        if self._owns_ocr and self._ocr is not None:
            self._ocr.stop()

    def close(self) -> None:
        self.stop()

    def set_roi_norm(self, roi_norm: tuple[float, float, float, float]) -> None:
        self.cfg.roi_norm = tuple(float(v) for v in roi_norm)  # type: ignore[assignment]
        self.custom_rect = None

    def set_custom_rect(self, rect: tuple[int, int, int, int] | None) -> None:
        self.custom_rect = rect

    def status_rect(self, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
        """计算当前帧中状态栏的像素矩形 `(x, y, w, h)`（也可直接传给 `exclude_rects`）。"""
        if self.custom_rect is not None:
            rx, ry, rw, rh = self.custom_rect
            x0 = max(0, int(rx))
            y0 = max(0, int(ry))
            w0 = max(0, min(frame_w - x0, int(rw)))
            h0 = max(0, min(frame_h - y0, int(rh)))
            return (x0, y0, w0, h0)
        return norm_rect_to_pixels(self.cfg.roi_norm, frame_w, frame_h)

    def _update_denominator(
        self,
        cur: int,
        max_val: int,
        prev_max: int,
        outliers: list[int],
    ) -> tuple[int, bool]:
        """校准并过滤跳位/插位分母异常（如 10x 量级突跳）。"""
        if max_val <= 0 or cur < 0 or cur > int(max_val * 1.05):
            return prev_max, False
        if prev_max <= 0:
            outliers.clear()
            return max_val, True

        ratio = float(max_val) / float(prev_max)
        if 0.4 <= ratio <= 2.5:
            outliers.clear()
            return max_val, True

        # 疑似跳位/插位毛刺：需连续多次同量级确认（如角色升级或换装）
        if outliers and 0.8 <= (float(max_val) / float(outliers[-1])) <= 1.25:
            outliers.append(max_val)
        else:
            outliers.clear()
            outliers.append(max_val)

        if len(outliers) >= max(2, self.cfg.outlier_confirm_frames):
            med = int(round(float(np.median(outliers))))
            outliers.clear()
            return med, True
        return prev_max, False

    def _accept_exp(self, cand: int, ts: float) -> None:
        """EXP 防插位/跳位与单调性异常处理，并维护 10 分钟滚动序列。"""
        if cand < 0:
            return
        if not self._has_exp:
            self._has_exp = True
            self._last_exp = cand
            self._session_exp = 0
            self._exp_history.append((ts, 0))
            return

        # 1. 量级突跳/插位检测（如 10000 -> 100000 或首尾插位导致 >= 7.5x 突跳）
        if self._last_exp >= 500 and cand >= self._last_exp * 7.5:
            self._exp_drop_outliers.clear()
            if (
                self._exp_spike_outliers
                and 0.7 <= (float(cand) / float(self._exp_spike_outliers[-1])) <= 1.4
            ):
                self._exp_spike_outliers.append(cand)
            else:
                self._exp_spike_outliers = [cand]
            if len(self._exp_spike_outliers) < max(2, self.cfg.outlier_confirm_frames):
                return
            # 连续多帧确认确实跃升（如任务交还大额经验）
            delta = max(0, cand - self._last_exp)
            self._last_exp = cand
            self._session_exp += delta
            self._exp_spike_outliers.clear()
            self._record_exp_point(ts)
            return

        # 2. 单调性下降检测（单帧截断如 10000 -> 1000 剔除；连续低值确认升级归零）
        if cand < self._last_exp:
            self._exp_spike_outliers.clear()
            if (
                self._exp_drop_outliers
                and cand >= self._exp_drop_outliers[-1]
                and cand < self._last_exp
            ):
                self._exp_drop_outliers.append(cand)
            else:
                self._exp_drop_outliers = [cand]

            if len(self._exp_drop_outliers) >= max(2, self.cfg.outlier_confirm_frames):
                # 确认为升级重置：仅累计新基线之后的增量，session_exp 保持单调不减
                gain_after_reset = max(0, cand - self._exp_drop_outliers[0])
                self._last_exp = cand
                self._session_exp += gain_after_reset
                self._exp_drop_outliers.clear()
                self._record_exp_point(ts)
            return

        # 3. 正常单调增长
        self._exp_spike_outliers.clear()
        self._exp_drop_outliers.clear()
        delta = cand - self._last_exp
        self._last_exp = cand
        self._session_exp += delta
        self._record_exp_point(ts)

    def _record_exp_point(self, ts: float) -> None:
        self._exp_history.append((ts, self._session_exp))
        cutoff = ts - self.cfg.exp_window_s
        while len(self._exp_history) > 2 and self._exp_history[1][0] <= cutoff:
            self._exp_history.popleft()

    def _compute_exp_rates(self, ts: float) -> tuple[float, float]:
        if len(self._exp_history) < 2:
            return 0.0, 0.0
        cutoff = ts - self.cfg.exp_window_s
        while len(self._exp_history) > 2 and self._exp_history[1][0] <= cutoff:
            self._exp_history.popleft()
        t0, e0 = self._exp_history[0]
        t1, e1 = self._exp_history[-1]
        dt = t1 - t0
        if dt < self.cfg.min_rate_window_s:
            return 0.0, 0.0
        gain = max(0, e1 - e0)
        per_min = (float(gain) / dt) * 60.0
        return per_min, per_min * 60.0

    def process_ocr_text(self, text: str, now: float | None = None) -> None:
        """解析 OCR 文本并执行分母校准与 EXP 毛刺过滤。"""
        ts = time.monotonic() if now is None else float(now)
        hp_pair, mp_pair, exp_val = parse_status_ocr_text(text)

        if hp_pair is not None:
            cur, mx = hp_pair
            new_max, accepted = self._update_denominator(cur, mx, self._hp_max, self._hp_outliers)
            if accepted:
                self._hp_max = new_max
                self._hp_cur = min(cur, new_max)

        if mp_pair is not None:
            cur, mx = mp_pair
            new_max, accepted = self._update_denominator(cur, mx, self._mp_max, self._mp_outliers)
            if accepted:
                self._mp_max = new_max
                self._mp_cur = min(cur, new_max)

        if exp_val is not None:
            self._accept_exp(exp_val, ts)

    def _build_snapshot(self, ts: float) -> StatusSnapshot:
        exp_pm, exp_ph = self._compute_exp_rates(ts)
        calibrated = self._hp_max > 0 or self._mp_max > 0
        hp_cur = (
            lround_int((self._hp_pct / 100.0) * self._hp_max)
            if self._hp_max > 0
            else self._hp_cur
        )
        mp_cur = (
            lround_int((self._mp_pct / 100.0) * self._mp_max)
            if self._mp_max > 0
            else self._mp_cur
        )
        snap = StatusSnapshot(
            hp_pct=round(self._hp_pct, 2),
            mp_pct=round(self._mp_pct, 2),
            hp_cur=hp_cur,
            hp_max=self._hp_max,
            mp_cur=mp_cur,
            mp_max=self._mp_max,
            exp_val=self._last_exp,
            exp_per_min=round(exp_pm, 2),
            exp_per_hour=round(exp_ph, 2),
            session_exp=self._session_exp,
            calibrated=calibrated,
            timestamp=ts,
        )
        self._last_snap = snap
        return snap

    def update(self, frame: np.ndarray | None, now: float | None = None) -> StatusSnapshot:
        """非阻塞更新状态栏读数（10 Hz HSV 条采样 + 异步 OCR 校准与 EXP 统计）。"""
        ts = time.monotonic() if now is None else float(now)

        # 1. 非阻塞拉取后台 OCR 最新文本
        if self._ocr is not None and self.enable_ocr:
            if self.auto_start_ocr and not self._ocr.running:
                self._ocr.start()
            text, stamp = self._ocr.latest()
            if stamp > self._last_ocr_stamp and text:
                self._last_ocr_stamp = stamp
                self.process_ocr_text(text, now=ts)

        if frame is None or getattr(frame, "size", 0) == 0:
            return self._build_snapshot(ts)

        fh, fw = frame.shape[:2]
        sx, sy, sw, sh = self.status_rect(fw, fh)
        if sw <= 0 or sh <= 0:
            return self._build_snapshot(ts)
        roi_bgr = frame[sy : sy + sh, sx : sx + sw]

        # 2. 按 10 Hz 节拍执行快速 HSV 填充率测算
        if self._last_hsv_t is None or (ts - self._last_hsv_t) >= self._hsv_interval_s - 1e-6:
            self._last_hsv_t = ts
            hp_crop = _crop_norm(roi_bgr, self.cfg.hp_sub_norm)
            mp_crop = _crop_norm(roi_bgr, self.cfg.mp_sub_norm)
            if hp_crop.size > 0:
                self._hp_pct = measure_hsv_bar_fill(hp_crop, "red")
            if mp_crop.size > 0:
                self._mp_pct = measure_hsv_bar_fill(mp_crop, "blue")

        # 3. 低频非阻塞投递 OCR ROI（绝不阻塞当前 10/30/60 Hz 线程）
        if (
            self._ocr is not None
            and self.enable_ocr
            and (ts - self._last_ocr_submit_t) >= self.cfg.ocr_interval_s - 1e-6
        ):
            self._last_ocr_submit_t = ts
            ocr_crop = _crop_norm(roi_bgr, self.cfg.ocr_sub_norm)
            if ocr_crop.size > 0:
                if ocr_crop.shape[0] < 36:
                    ocr_crop = cv2.resize(
                        ocr_crop, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC
                    )
                self._ocr.submit(ocr_crop)

        return self._build_snapshot(ts)
