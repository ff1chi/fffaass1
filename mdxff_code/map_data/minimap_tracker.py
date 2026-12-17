"""60 Hz 小地图定位核心管线（UI 定位 -> 异步 OCR 换图消歧 -> 卷轴求解 -> 黄点差分 -> Kalman）。

契约与不变量：
    1. 输出 `LocalizationSnapshot(trusted, can_act, map_id, map_name, world_x, world_y,
       raw_wx, raw_wy, vx, dot_score, scroll_ox, scroll_oy, frozen_frame, reason)`；
    2. 消费 `FrameHub` / `FrameSource`（默认 `1366x768`）并读取 `config.latency` 计算帧龄与链路延迟；
    3. 冷启动 `solve()` 首帧允许不带掩模（标注 `# audit-ok`），稳态必传 `inner_mask` 与 `offset_hint`；
    4. 换图时级联重置 `ScrollSolver.reset()`、`DotHolder.reset()`、`Kalman.reset()` 与回调钩子；
    5. 遇 `exact_multi`/`suffix_multi` 触发画布消歧未完成、`frozen_frame`、`!world_in_vr()` 或 `not can_act` 时保持 `can_act=False`；
    6. 消费 `CharacterActions.consume_tap_impulse()` 驱动 `Kalman.apply_tap_impulse()`，并在爬绳时调用 `anchor_to_rope` / `anchor_if_near`。
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from common.config import WORKSPACE_ROOT, latency_section, load_config, resolve_workspace_path
from common.coord import CanvasPt, MinimapPt, canvas_to_world, lround_int
from common.frame_dedup import FrameDeduper
from common.latency import Latency, measure as measure_latency
from map_data.dot_detector import TrackerConfig, find_yellow_dot
from map_data.dot_hold import MAX_HOLD_FRAMES, DotHolder
from map_data.dot_select import build_dot_ref, crop_background, crop_mask
from map_data.glyph_ocr import match_trailing_roman_template
from map_data.map_loader import MapData, load_map_by_id, world_in_vr
from map_data.map_reader import MapMatch, MapNameIndex, clamp_title_roi
from map_data.minimap_ui import MinimapUiLocator, UiAnchor, UiOffsets, _clip_box
from map_data.ocr_worker import OcrWorker
from map_data.scroll_solver import ScrollConfig, ScrollResult, ScrollSolver
from vision.kalman import InputAwareHorizontalKalman, KalmanConfig

log = logging.getLogger("bot.minimap_tracker")


@dataclass(frozen=True)
class LocalizationSnapshot:
    """60 Hz 小地图定位输出快照（14 个核心契约字段）。"""

    trusted: bool = False
    can_act: bool = False
    map_id: str = ""
    map_name: str = ""
    world_x: float = 0.0
    world_y: float = 0.0
    raw_wx: float = 0.0
    raw_wy: float = 0.0
    vx: float = 0.0
    dot_score: float = 0.0
    scroll_ox: int = 0
    scroll_oy: int = 0
    frozen_frame: bool = False
    reason: str = ""


class MinimapTracker:
    """60 Hz 小地图定位与换图级联管理器。"""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        map_data: MapData | None = None,
        name_index: MapNameIndex | None = None,
        ui_locator: MinimapUiLocator | None = None,
        ui_offsets: UiOffsets | None = None,
        ocr_worker: OcrWorker | None = None,
        dot_cfg: TrackerConfig | None = None,
        scroll_cfg: ScrollConfig | None = None,
        kalman_cfg: KalmanConfig | None = None,
        map_dir: str | Path = "",
        dedup_after: int = 2,
        ocr_period_s: float = 1.0,
        on_map_change: Callable[[MapData], None] | None = None,
        map_loader_fn: Callable[[str], MapData | None] | None = None,
        root: str | Path = WORKSPACE_ROOT,
    ) -> None:
        self.config = config or {}
        self._workspace_root = Path(root)
        md_cfg = self.config.get("map_data") or {}
        paths_cfg = self.config.get("paths") or {}

        if map_dir:
            self.map_dir = str(map_dir)
        else:
            raw_dir = md_cfg.get("maps_dir") or paths_cfg.get("map_dir") or ""
            self.map_dir = str(resolve_workspace_path(raw_dir)) if raw_dir else ""

        self.ui_offsets = ui_offsets or UiOffsets.from_config(self.config)
        self.ui_locator = ui_locator or MinimapUiLocator.from_config(self.config)
        if self.ui_locator.offsets is None:
            self.ui_locator.offsets = self.ui_offsets
        self.name_index = name_index or MapNameIndex.from_config(self.config)
        self.ocr_worker = ocr_worker

        self.dot_cfg = dot_cfg or TrackerConfig.from_config(self.config)
        self.dot_holder = DotHolder(hold_max=MAX_HOLD_FRAMES)
        self.solver = ScrollSolver(scroll_cfg)
        self.kalman = InputAwareHorizontalKalman(kalman_cfg)
        self.deduper = FrameDeduper(dup_after=dedup_after)
        self.ocr_period_s = max(0.05, float(ocr_period_s))

        # 延迟模型：优先读取 config.latency
        lat_cfg = dict(self.config.get("latency") or {})
        self.capture_latency_ms = float(lat_cfg.get("capture_latency_ms", 0.0) or 0.0)
        self.e2e_latency_ms = float(lat_cfg.get("e2e_latency_ms", 0.0) or 0.0)
        self.pipeline_lag_s = (
            self.e2e_latency_ms if self.e2e_latency_ms > 0.0 else self.capture_latency_ms
        ) / 1000.0
        self.last_latency = Latency(frame_age_s=0.0, pipeline_s=self.pipeline_lag_s)

        self._map_loader_fn = map_loader_fn or (
            lambda mid: load_map_by_id(self.map_dir, mid) if self.map_dir else None
        )
        self._map_change_hooks: list[Callable[[MapData], None]] = []
        if on_map_change is not None:
            self._map_change_hooks.append(on_map_change)

        self.map_data: MapData | None = None
        self.map_id: str = ""
        self.map_name: str = ""

        self._scroll_ok = False
        self._scroll_ox = 0
        self._scroll_oy = 0
        self._scroll_fail = 0
        self._last_dot: MinimapPt | None = None
        self._last_raw_wx: float = 0.0
        self._last_wy: float = 0.0
        self._last_update_t: float = 0.0
        self._last_frame_ts: float = -1.0
        self._last_dedup_frozen: bool = False

        self._last_ocr_submit_t: float = 0.0
        self._last_ocr_stamp: float = 0.0
        self._ocr_force: bool = True
        self._last_ocr_text: str = ""
        self._last_title_roi: np.ndarray | None = None
        self._pending_disambig: MapMatch | None = None

        self.last_anchor: UiAnchor | None = None
        self.last_cut_xy: tuple[int, int] = (0, 0)
        self.last_dot_xy: tuple[int, int] | None = None
        self.last_snapshot: LocalizationSnapshot | None = None

        if map_data is not None:
            self.set_map_data(map_data, trigger_hooks=False)

    @classmethod
    def from_config(
        cls,
        config_path: str | Path | None = None,
        root: str | Path = WORKSPACE_ROOT,
        ocr_worker: OcrWorker | None = None,
        map_data: MapData | None = None,
    ) -> "MinimapTracker":
        """从 `config/bot_config.json` 一站式构建 MinimapTracker。"""
        cfg = load_config() if config_path is None else load_config(config_path)
        if "latency" not in cfg:
            cfg = dict(cfg)
            cfg["latency"] = latency_section(config_path)
        return cls(
            config=cfg,
            map_data=map_data,
            name_index=MapNameIndex.from_config(cfg, root=root),
            ui_locator=MinimapUiLocator.from_config(cfg, root=root),
            ui_offsets=UiOffsets.from_config(cfg),
            ocr_worker=ocr_worker,
            root=root,
        )

    def register_map_change_hook(self, cb: Callable[[MapData], None]) -> None:
        """注册换图回调钩子（如 M3 OffsetCalibrator.on_map_change / PlatformLocator 重建）。"""
        if cb not in self._map_change_hooks:
            self._map_change_hooks.append(cb)

    def set_map_data(self, md: MapData, trigger_hooks: bool = True) -> None:
        """切换当前活动地图并执行全链路级联重置。"""
        self.map_data = md
        self.map_id = md.map_id
        self.map_name = md.map_name

        # 级联重置：ScrollSolver -> DotHolder -> Kalman -> 瞬态游标
        self.solver.reset()
        if md.canvas_gray is not None:
            self.solver.set_canvas(md.canvas_gray, md.canvas_mask)
        else:
            self.solver.set_canvas(None, None)

        self.dot_holder.reset()
        self.kalman.reset(0.0)
        if md.scale.valid():
            self.kalman.set_measurement_step(md.scale.scale_xy()[0])

        self._scroll_ok = False
        self._scroll_ox = 0
        self._scroll_oy = 0
        self._scroll_fail = 0
        self._last_dot = None
        self._last_raw_wx = 0.0
        self._last_wy = 0.0
        self._ocr_force = True
        self.last_cut_xy = (0, 0)
        self.last_dot_xy = None

        if trigger_hooks:
            for hook in self._map_change_hooks:
                hook(md)

    def _load_and_switch_map(self, map_id: str) -> bool:
        if not map_id:
            return False
        if map_id == self.map_id and self.map_data is not None:
            return True
        md = self._map_loader_fn(map_id)
        if md is None:
            log.warning("换图加载失败，找不到地图 %s", map_id)
            return False
        self.set_map_data(md, trigger_hooks=True)
        return True

    def _try_collect_title_glyphs(
        self,
        title_roi: np.ndarray | None,
        map_name: str,
    ) -> None:
        """在当前地图唯一确认后，安全地把标题 ROI 喂给 OcrWorker 白色字模库自动建库。"""
        if self.ocr_worker is None or title_roi is None or getattr(title_roi, "size", 0) == 0:
            return
        clean_name = (map_name or "").strip()
        if not clean_name:
            return
        fn = getattr(self.ocr_worker, "collect_title_glyphs", None)
        if not callable(fn):
            return
        try:
            fn(title_roi, clean_name)
        except Exception as exc:  # noqa: BLE001
            log.debug("自动收集标题白色字模失败（忽略）: %s", exc)

    def _handle_ocr_text(
        self,
        ocr_text: str,
        raw_canvas: np.ndarray | None,
        title_roi: np.ndarray | None = None,
    ) -> None:
        self._last_ocr_text = ocr_text
        if not self.name_index.rows:
            return

        roi_for_collect = title_roi if title_roi is not None else self._last_title_roi
        query_text = ocr_text
        series = self.name_index.roman_series_for(ocr_text)
        if series and roi_for_collect is not None and getattr(roi_for_collect, "size", 0) > 0:
            rom = match_trailing_roman_template(roi_for_collect, root=self._workspace_root)
            if rom in ("I", "II", "III"):
                prefix = series[0] if isinstance(series, tuple) else str(series)
                query_text = f"{prefix} {rom}"
        matched = self.name_index.match(query_text)
        if matched is None:
            return

        if matched.how in ("exact_multi", "suffix_multi") or bool(matched.candidates):
            self._pending_disambig = matched
            c_wh = (
                (raw_canvas.shape[1], raw_canvas.shape[0])
                if raw_canvas is not None and raw_canvas.size > 0
                else None
            )
            pick, ok = self.name_index.disambiguate(
                matched,
                canvas_wh=c_wh,
                canvas_bgr=raw_canvas,
            )
            if ok:
                self._pending_disambig = None
                if pick.map_id != self.map_id:
                    self._load_and_switch_map(pick.map_id)
                confirmed_name = (
                    self.map_data.map_name
                    if self.map_data is not None and self.map_data.map_name
                    else pick.map_name
                )
                self._try_collect_title_glyphs(roi_for_collect, confirmed_name)
            return

        self._pending_disambig = None
        if matched.map_id and matched.map_id != self.map_id:
            self._load_and_switch_map(matched.map_id)
        confirmed_name = (
            self.map_data.map_name
            if self.map_data is not None and self.map_data.map_name
            else matched.map_name
        )
        self._try_collect_title_glyphs(roi_for_collect, confirmed_name)

    @staticmethod
    def fit_canvas_to_map(raw_canvas: np.ndarray, md: MapData) -> tuple[np.ndarray, int, int]:
        """按地图画布与小地图视口尺寸关系执行四象限裁剪，返回 `(cropped_canvas, cut_x, cut_y)`。"""
        cw_md, ch_md = int(md.scale.canvas_w), int(md.scale.canvas_h)
        rh, rw = raw_canvas.shape[:2]
        if cw_md <= 0 or ch_md <= 0 or rw <= 0 or rh <= 0:
            return raw_canvas, 0, 0

        # 1. 双轴均不超过视口且至少一轴严格更小（室内/小图）：模板匹配或居中裁剪
        if cw_md <= rw and ch_md <= rh and (cw_md < rw or ch_md < rh):
            best, pt = 0.0, (0, 0)
            if md.canvas_gray is not None and md.canvas_gray.shape[:2] == (ch_md, cw_md):
                try:
                    raw_gray = cv2.cvtColor(raw_canvas, cv2.COLOR_BGR2GRAY)
                    m = cv2.matchTemplate(raw_gray, md.canvas_gray, cv2.TM_CCOEFF_NORMED)
                    m = np.nan_to_num(m, nan=0.0, posinf=1.0, neginf=-1.0)
                    _, best, _, pt = cv2.minMaxLoc(m)
                except cv2.error:
                    best, pt = 0.0, (0, 0)
            if best >= 0.45:
                cut_x, cut_y = int(pt[0]), int(pt[1])
            else:
                cut_x = (rw - cw_md) // 2
                cut_y = (rh - ch_md) // 2
            return raw_canvas[cut_y : cut_y + ch_md, cut_x : cut_x + cw_md].copy(), cut_x, cut_y

        # 2. 仅 X 轴窄、Y 轴需卷轴（如 010001010: 138x116 放在 238x80 视口内）
        if cw_md < rw and ch_md > rh:
            cut_x = (rw - cw_md) // 2
            return raw_canvas[:, cut_x : cut_x + cw_md].copy(), cut_x, 0

        # 3. 仅 Y 轴矮、X 轴需卷轴
        if cw_md > rw and ch_md < rh:
            cut_y = (rh - ch_md) // 2
            return raw_canvas[cut_y : cut_y + ch_md, :].copy(), 0, cut_y

        # 4. 双轴均大于等于视口（全卷轴）
        return raw_canvas, 0, 0

    def _solve_scroll(self, canvas: np.ndarray, md: MapData) -> ScrollResult:
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        cx = canvas.shape[1] * 0.5
        cy = canvas.shape[0] * 0.5
        if self._scroll_ok:
            inner_mask = crop_mask(
                md.canvas_mask,
                self._scroll_ox,
                self._scroll_oy,
                canvas.shape[1],
                canvas.shape[0],
            )
            sr = self.solver.solve(
                gray,
                inner_mask,
                cx,
                cy,
                offset_hint=(self._scroll_ox, self._scroll_oy),
            )
        else:
            sr = self.solver.solve(gray, None, cx, cy)  # audit-ok: 冷启动首帧尚未建立偏移提示
            if sr.matched and md.canvas_mask is not None:
                refined_mask = crop_mask(
                    md.canvas_mask,
                    sr.offset_x,
                    sr.offset_y,
                    canvas.shape[1],
                    canvas.shape[0],
                )
                if refined_mask is not None:
                    sr = self.solver.solve(
                        gray,
                        refined_mask,
                        cx,
                        cy,
                        offset_hint=(sr.offset_x, sr.offset_y),
                    )

        if sr.matched:
            self._scroll_ox = sr.offset_x
            self._scroll_oy = sr.offset_y
            self._scroll_ok = True
            self._scroll_fail = 0
        else:
            self._scroll_fail += 1
            if self._scroll_fail >= 3:
                self._scroll_ok = False
        return sr

    def update(
        self,
        frame: np.ndarray | None,
        dt_s: float | None = None,
        dir_cmd: int = 0,
        tap_impulses: Sequence[Any] | None = None,
        exec_climb: bool = False,
        map_id_hint: str = "",
        rope_x: float | None = None,
        ladder_stable: bool = False,
        frame_ts: float = 0.0,
        now: float | None = None,
        is_frozen: bool = False,
    ) -> LocalizationSnapshot:
        """执行单帧 60 Hz 小地图定位更新并返回 `LocalizationSnapshot`。"""
        now_t = time.monotonic() if now is None else float(now)
        if dt_s is None:
            dt = (now_t - self._last_update_t) if self._last_update_t > 0.0 else 0.0
            dt = max(0.0, min(dt, 0.25))
        else:
            dt = max(0.0, float(dt_s))
        self._last_update_t = now_t
        self.last_latency = measure_latency(frame_ts, self.pipeline_lag_s, now=now_t)

        if map_id_hint and map_id_hint != self.map_id:
            self._load_and_switch_map(map_id_hint)

        if frame is None or getattr(frame, "size", 0) == 0:
            self.last_anchor = None
            self.last_dot_xy = None
            snap = LocalizationSnapshot(
                trusted=False,
                can_act=False,
                map_id=self.map_id,
                map_name=self.map_name,
                world_x=float(self.kalman.x),
                world_y=float(self._last_wy),
                raw_wx=float(self._last_raw_wx),
                raw_wy=float(self._last_wy),
                vx=float(self.kalman.vx),
                dot_score=0.0,
                scroll_ox=self._scroll_ox,
                scroll_oy=self._scroll_oy,
                frozen_frame=True,
                reason="无有效帧",
            )
            self.last_snapshot = snap
            return snap

        same_frame_ts = (
            frame_ts > 0.0
            and self._last_frame_ts > 0.0
            and abs(float(frame_ts) - self._last_frame_ts) < 1e-9
        )
        if same_frame_ts:
            dedup_dup = self._last_dedup_frozen
        else:
            dedup_dup = self.deduper.is_duplicate(frame)
            self._last_dedup_frozen = dedup_dup
            self._last_frame_ts = float(frame_ts) if frame_ts > 0.0 else -1.0
        dup = bool(is_frozen) or dedup_dup

        anchor = self.ui_locator.locate(frame)
        self.last_anchor = anchor
        if not anchor.found:
            self._ocr_force = True
            self.last_dot_xy = None
            snap = LocalizationSnapshot(
                trusted=False,
                can_act=False,
                map_id=self.map_id,
                map_name=self.map_name,
                world_x=float(self.kalman.x),
                world_y=float(self._last_wy),
                raw_wx=float(self._last_raw_wx),
                raw_wy=float(self._last_wy),
                vx=float(self.kalman.vx),
                dot_score=0.0,
                scroll_ox=self._scroll_ox,
                scroll_oy=self._scroll_oy,
                frozen_frame=dup,
                reason=f"小地图UI未定位(score={anchor.score:.3f})",
            )
            self.last_snapshot = snap
            return snap

        fh, fw = frame.shape[:2]
        cb = (
            _clip_box(anchor.canvas_box, fw, fh)
            if anchor.canvas_box.valid()
            else _clip_box(self.ui_offsets.canvas_box(anchor.ui_box, anchor.tpl_box, frame=frame), fw, fh)
        )
        nb = (
            _clip_box(anchor.name_box, fw, fh)
            if anchor.name_box.valid()
            else _clip_box(self.ui_offsets.name_box(anchor.ui_box, anchor.tpl_box), fw, fh)
        )
        anchor.canvas_box = cb
        anchor.name_box = nb
        if not cb.valid():
            self.last_dot_xy = None
            snap = LocalizationSnapshot(
                trusted=False,
                can_act=False,
                map_id=self.map_id,
                map_name=self.map_name,
                world_x=float(self.kalman.x),
                world_y=float(self._last_wy),
                raw_wx=float(self._last_raw_wx),
                raw_wy=float(self._last_wy),
                vx=float(self.kalman.vx),
                dot_score=0.0,
                scroll_ox=self._scroll_ox,
                scroll_oy=self._scroll_oy,
                frozen_frame=dup,
                reason="画布裁剪框越界",
            )
            self.last_snapshot = snap
            return snap

        raw_canvas = frame[cb.y : cb.y + cb.h, cb.x : cb.x + cb.w].copy()

        # 非阻塞异步 OCR 投递与消费
        cur_title_roi: np.ndarray | None = None
        if self.ocr_worker is not None:
            if nb.valid() and (
                self._ocr_force or (now_t - self._last_ocr_submit_t) >= self.ocr_period_s
            ):
                self._last_ocr_submit_t = now_t
                self._ocr_force = False
                roi = frame[nb.y : nb.y + nb.h, nb.x : nb.x + nb.w]
                x0, y0, w0, h0 = clamp_title_roi(roi)
                if w0 > 4 and h0 > 4:
                    sub_box = UiOffsets.lower_half(type(nb)(nb.x + x0, nb.y + y0, w0, h0))
                    sub_roi = frame[sub_box.y : sub_box.y + sub_box.h, sub_box.x : sub_box.x + sub_box.w]
                    cur_title_roi = sub_roi.copy()
                    self._last_title_roi = cur_title_roi
                    self.ocr_worker.submit(sub_roi)

            txt, stamp = self.ocr_worker.latest()
            if txt and stamp != self._last_ocr_stamp:
                self._last_ocr_stamp = stamp
                self._handle_ocr_text(txt, raw_canvas, title_roi=cur_title_roi)

        # 若存在挂起的多候选重名地图，持续尝试用当前画布模板消歧
        if self._pending_disambig is not None:
            pick, ok = self.name_index.disambiguate(
                self._pending_disambig,
                canvas_wh=(raw_canvas.shape[1], raw_canvas.shape[0]),
                canvas_bgr=raw_canvas,
            )
            if ok:
                self._pending_disambig = None
                if pick.map_id != self.map_id:
                    self._load_and_switch_map(pick.map_id)
                confirmed_name = (
                    self.map_data.map_name
                    if self.map_data is not None and self.map_data.map_name
                    else pick.map_name
                )
                self._try_collect_title_glyphs(
                    cur_title_roi if cur_title_roi is not None else self._last_title_roi,
                    confirmed_name,
                )
        elif (
            cur_title_roi is not None
            and self.map_data is not None
            and self.map_data.map_name
        ):
            self._try_collect_title_glyphs(cur_title_roi, self.map_data.map_name)

        if dup:
            snap = LocalizationSnapshot(
                trusted=False,
                can_act=False,
                map_id=self.map_id,
                map_name=self.map_name,
                world_x=float(self.kalman.x),
                world_y=float(self._last_wy),
                raw_wx=float(self._last_raw_wx),
                raw_wy=float(self._last_wy),
                vx=float(self.kalman.vx),
                dot_score=0.0,
                scroll_ox=self._scroll_ox,
                scroll_oy=self._scroll_oy,
                frozen_frame=True,
                reason="冻帧/重复帧",
            )
            self.last_snapshot = snap
            return snap

        md = self.map_data
        if md is None or not md.scale.valid():
            dot_raw = find_yellow_dot(raw_canvas, cfg=self.dot_cfg)
            if dot_raw is not None:
                self.last_dot_xy = (
                    max(0, min(cb.w - 1, lround_int(dot_raw.x))),
                    max(0, min(cb.h - 1, lround_int(dot_raw.y))),
                )
            else:
                self.last_dot_xy = None
            snap = LocalizationSnapshot(
                trusted=False,
                can_act=False,
                map_id=self.map_id,
                map_name=self.map_name,
                world_x=0.0,
                world_y=0.0,
                raw_wx=0.0,
                raw_wy=0.0,
                vx=0.0,
                dot_score=0.0,
                scroll_ox=0,
                scroll_oy=0,
                frozen_frame=False,
                reason="缺少有效地图数据",
            )
            self.last_snapshot = snap
            return snap

        canvas, cut_x, cut_y = self.fit_canvas_to_map(raw_canvas, md)
        self.last_cut_xy = (int(cut_x), int(cut_y))
        sr = self._solve_scroll(canvas, md)

        bg = (
            crop_background(md.canvas_bgr, sr.offset_x, sr.offset_y, canvas.shape[1], canvas.shape[0])
            if sr.trusted
            else None
        )
        ref, _sx, _sy = build_dot_ref(
            canvas.shape[1],
            canvas.shape[0],
            sr.offset_x,
            sr.offset_y,
            md.scale.canvas_w,
            md.scale.canvas_h,
            self._last_dot,
        )
        sc = [0.0]
        dot = find_yellow_dot(canvas, cfg=self.dot_cfg, score_out=sc, background=bg, ref=ref)
        dot, _dot_held, _dot_age = self.dot_holder.update(dot)
        if dot is not None:
            self._last_dot = dot
            self.last_dot_xy = (
                max(0, min(cb.w - 1, int(cut_x) + lround_int(dot.x))),
                max(0, min(cb.h - 1, int(cut_y) + lround_int(dot.y))),
            )
        else:
            self.last_dot_xy = None

        raw_world = None
        in_vr = True
        if dot is not None and sr.trusted:
            cp = CanvasPt(float(sr.offset_x) + float(dot.x), float(sr.offset_y) + float(dot.y))
            cand_world = canvas_to_world(cp, md.scale)
            in_vr = world_in_vr(md, cand_world)
            if in_vr:
                raw_world = cand_world

        # 输入感知 Kalman 更新：先注入方向与 tap 脉冲，再推进并按观测校正
        self.kalman.set_direction(dir_cmd)
        if tap_impulses:
            for imp in tap_impulses:
                self.kalman.apply_tap_impulse(imp)
        self.kalman.predict(dt)

        if raw_world is not None:
            self.kalman.observe(float(raw_world.x), now=now_t)
            self._last_raw_wx = float(raw_world.x)
            self._last_wy = float(raw_world.y)

        if (exec_climb or ladder_stable) and rope_x is not None:
            ref_wx = float(raw_world.x) if raw_world is not None else float(self.kalman.x)
            if exec_climb and dir_cmd == 0:
                if abs(float(rope_x) - ref_wx) <= self.kalman.cfg.measurement_step_px:
                    self.kalman.anchor_to_rope(float(rope_x))
            else:
                self.kalman.anchor_if_near(float(rope_x), ref_wx)

        disambig_pending = self._pending_disambig is not None
        trusted = bool(sr.trusted and dot is not None and in_vr)
        can_act = bool(sr.can_act and dot is not None and in_vr and not disambig_pending)

        if not in_vr:
            reason = "世界坐标超出VR边界"
        elif disambig_pending:
            reason = f"同名地图消歧未完成({self._pending_disambig.how})"
        elif dot is None:
            reason = "黄点丢失"
        elif not sr.can_act:
            reason = sr.reason or "卷轴未确认"
        else:
            reason = "OK"

        snap = LocalizationSnapshot(
            trusted=trusted,
            can_act=can_act,
            map_id=self.map_id,
            map_name=self.map_name,
            world_x=float(self.kalman.x),
            world_y=float(self._last_wy),
            raw_wx=float(self._last_raw_wx),
            raw_wy=float(self._last_wy),
            vx=float(self.kalman.vx),
            dot_score=float(sc[0]),
            scroll_ox=int(sr.offset_x),
            scroll_oy=int(sr.offset_y),
            frozen_frame=False,
            reason=reason,
        )
        self.last_snapshot = snap
        return snap

    def update_from_hub(
        self,
        hub: Any,
        actions: Any | None = None,
        dt_s: float | None = None,
        exec_climb: bool = False,
        map_id_hint: str = "",
        rope_x: float | None = None,
        ladder_stable: bool = False,
    ) -> LocalizationSnapshot:
        """从 `capture.frame_hub.FrameHub` 取最新帧并消费 `CharacterActions` 脉冲。"""
        frame, frame_ts, status = hub.latest(copy=False)
        dir_cmd = int(getattr(actions, "dir_held", 0)) if actions is not None else 0
        impulses = actions.consume_tap_impulse() if actions is not None else None
        return self.update(
            frame=frame,
            dt_s=dt_s,
            dir_cmd=dir_cmd,
            tap_impulses=impulses,
            exec_climb=exec_climb,
            map_id_hint=map_id_hint,
            rope_x=rope_x,
            ladder_stable=ladder_stable,
            frame_ts=float(frame_ts),
            is_frozen=bool(getattr(status, "frozen", False)),
        )

    def update_from_source(
        self,
        source: Any,
        actions: Any | None = None,
        dt_s: float | None = None,
        exec_climb: bool = False,
        map_id_hint: str = "",
        rope_x: float | None = None,
        ladder_stable: bool = False,
    ) -> LocalizationSnapshot:
        """从 `capture.grabber.FrameSource` 读一帧并消费 `CharacterActions` 脉冲。"""
        frame = source.read()
        dir_cmd = int(getattr(actions, "dir_held", 0)) if actions is not None else 0
        impulses = actions.consume_tap_impulse() if actions is not None else None
        return self.update(
            frame=frame,
            dt_s=dt_s,
            dir_cmd=dir_cmd,
            tap_impulses=impulses,
            exec_climb=exec_climb,
            map_id_hint=map_id_hint,
            rope_x=rope_x,
            ladder_stable=ladder_stable,
            frame_ts=time.monotonic(),
            is_frozen=bool(getattr(source, "frozen", False)),
        )
