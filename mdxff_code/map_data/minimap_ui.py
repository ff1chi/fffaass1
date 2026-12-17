"""小地图 UI 定位与配置化偏移推算模块。

核心口径（适配 `cw` 及任意分辨率/大地图/精简小地图）：
    1. 从 `config/bot_config.json` -> `map_data` 加载 `anchor_origin`、`ui_w`、`ui_h`、`ui_offsets` 及左右模板路径；
    2. 缺失模板文件时优雅返回未定位（`UiAnchor(found=False)`），绝不崩溃；
    3. `anchor_origin=True` 时 `ui_box` 以画面左上 `(0, corner_box.y)` 为锚点延伸到 `tpl_box` 右下角，兼容任意尺寸大地图；`anchor_origin=False` 时保留由 `tpl_box` 右下角减去 `(ui_w, ui_h)` 反推模式；
    4. 支持 `2.bmp`（WORLD 按钮）右边缘锚定，在边框重复假候选中锁定真右下角，并在无标题头精简小地图下自动回退白框检测。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from common.config import WORKSPACE_ROOT, resolve_workspace_path
from common.coord import Box, lround_int

log = logging.getLogger("bot.minimap_ui")

UI_W = 221
UI_H = 160


def _clip_box(b: Box, w: int, h: int) -> Box:
    """将矩形裁剪到 `(0, 0, w, h)` 范围内。"""
    x0 = max(0, b.x)
    y0 = max(0, b.y)
    x1 = min(w, b.x + b.w)
    y1 = min(h, b.y + b.h)
    if x1 <= x0 or y1 <= y0:
        return Box()
    return Box(x0, y0, x1 - x0, y1 - y0)


def _read_image_safe(path: str | Path) -> np.ndarray | None:
    """安全读取含中文路径的图片（失败或缺失返回 None）。"""
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    try:
        buf = np.fromfile(str(p), dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)


@dataclass
class UiAnchor:
    """单帧小地图 UI 定位结果。"""

    found: bool = False
    score: float = 0.0
    tpl_box: Box = field(default_factory=Box)     # 1.bmp 模板匹配矩形
    corner_box: Box = field(default_factory=Box)  # 2.bmp 右侧/WORLD 按钮矩形
    corner_score: float = 0.0
    ui_box: Box = field(default_factory=Box)      # 由 tpl_box 右下角反推的小地图 UI 整体矩形
    name_box: Box = field(default_factory=Box)    # 地图名标题区
    canvas_box: Box = field(default_factory=Box)  # 小地图内画布区

    def __repr__(self) -> str:
        return (
            f"UiAnchor(found={self.found}, score={self.score:.4f}, "
            f"tpl={self.tpl_box}, ui={self.ui_box})"
        )


@dataclass
class UiOffsets:
    """小地图 UI 内部偏移配置（同时兼容 config 矩形偏移与相对边缘偏移两套格式）。"""

    valid: bool = True
    # 传统相对边缘偏移（相对于 ui_box 左上 / tpl_box 右下）
    canvas_l: int = 6
    canvas_t: int = 72
    canvas_r: int = -5
    canvas_b: int = -14
    icon_r: int = 43
    icon_t: int = 27
    icon_b: int = 58

    # config/bot_config.json -> map_data.ui_offsets 矩形格式（>0 时优先生效）
    title_x: int = 0
    title_y: int = 0
    title_w: int = 0
    title_h: int = 0
    canvas_x: int = 0
    canvas_y: int = 0
    canvas_w: int = 0
    canvas_h: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "UiOffsets":
        """从配置字典构造 UiOffsets（支持矩形偏移与相对偏移键）。"""
        base = cls()
        if not d:
            return base
        return cls(
            valid=bool(d.get("valid", True)),
            canvas_l=int(d.get("canvas_l", base.canvas_l)),
            canvas_t=int(d.get("canvas_t", base.canvas_t)),
            canvas_r=int(d.get("canvas_r", base.canvas_r)),
            canvas_b=int(d.get("canvas_b", base.canvas_b)),
            icon_r=int(d.get("icon_r", base.icon_r)),
            icon_t=int(d.get("icon_t", base.icon_t)),
            icon_b=int(d.get("icon_b", base.icon_b)),
            title_x=int(d.get("title_x", 0)),
            title_y=int(d.get("title_y", 0)),
            title_w=int(d.get("title_w", 0)),
            title_h=int(d.get("title_h", 0)),
            canvas_x=int(d.get("canvas_x", 0)),
            canvas_y=int(d.get("canvas_y", 0)),
            canvas_w=int(d.get("canvas_w", 0)),
            canvas_h=int(d.get("canvas_h", 0)),
        )

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> "UiOffsets":
        """从完整 `bot_config` 字典读取 `map_data.ui_offsets`。"""
        md_cfg = (cfg or {}).get("map_data") or {}
        return cls.from_dict(md_cfg.get("ui_offsets"))

    def canvas_box(self, ui: Box, tpl: Box | None = None, frame: np.ndarray | None = None) -> Box:
        """根据 `ui_box` 与 `tpl_box` 计算画布区域（画面坐标），精简小地图自动回退白框检测。"""
        if not self.valid or not ui.valid():
            return Box()
        if self.canvas_w > 0 and self.canvas_h > 0:
            return Box(ui.x + self.canvas_x, ui.y + self.canvas_y, self.canvas_w, self.canvas_h)
        tpl_use = tpl if (tpl is not None and tpl.valid()) else ui
        x0 = ui.x + self.canvas_l
        y0 = ui.y + self.canvas_t
        x1 = tpl_use.x + tpl_use.w + self.canvas_r
        y1 = tpl_use.y + tpl_use.h + self.canvas_b
        if frame is not None and (y1 - y0) < 28:
            search = Box(ui.x + 2, ui.y + 18, max(4, ui.w - 4), max(4, ui.h - 22))
            wb = detect_canvas_by_white(frame, search, white_thresh=235, inset=1)
            if wb.w >= 20 and wb.h >= 20:
                return wb
        return Box(x0, y0, max(1, x1 - x0), max(1, y1 - y0))

    def name_box(self, ui: Box, tpl: Box | None = None) -> Box:
        """根据 `ui_box` 与 `tpl_box` 计算地图名标题区（画面坐标）。"""
        if not self.valid or not ui.valid():
            return Box()
        if self.title_w > 0 and self.title_h > 0:
            return Box(ui.x + self.title_x, ui.y + self.title_y, self.title_w, self.title_h)
        tpl_use = tpl if (tpl is not None and tpl.valid()) else ui
        x0 = ui.x + self.icon_r
        y0 = ui.y + self.icon_t
        x1 = tpl_use.x + tpl_use.w + 2
        y1 = ui.y + self.icon_b
        return Box(x0, y0, max(1, x1 - x0), max(1, y1 - y0))

    @staticmethod
    def lower_half(name: Box) -> Box:
        """地图名区下半部分（实际地图名称所在行），向上多保留 2px 缓冲防削顶。"""
        start_y = max(0, name.h // 2 - 2)
        return Box(name.x, name.y + start_y, name.w, max(1, name.h - start_y))


class MinimapUiLocator:
    """小地图 UI 定位器：模板匹配面板边界并反推 `ui_box`。"""

    def __init__(
        self,
        tpl: np.ndarray | None = None,
        corner_tpl: np.ndarray | None = None,
        ui_w: int = UI_W,
        ui_h: int = UI_H,
        offsets: UiOffsets | None = None,
        min_score: float = 0.35,
        search_ratio_x: float = 0.40,
        search_ratio_y: float = 0.40,
        anchor_origin: bool = False,
    ) -> None:
        self._tpl_gray: np.ndarray | None = None
        self._tpl_w = 0
        self._tpl_h = 0
        self._corner_gray: np.ndarray | None = None
        self._corner_w = 0
        self._corner_h = 0

        self.ui_w = max(1, int(ui_w))
        self.ui_h = max(1, int(ui_h))
        self.offsets = offsets
        self.min_score = float(min_score)
        self.search_ratio_x = float(search_ratio_x)
        self.search_ratio_y = float(search_ratio_y)
        self.anchor_origin = bool(anchor_origin)

        self.corner_score_min = 0.60
        self.corner_tol_px = 2
        self.corner_anchor_min_score = 0.35

        if tpl is not None:
            self.set_template(tpl)
        if corner_tpl is not None:
            self.set_corner_template(corner_tpl)

    @classmethod
    def from_config(
        cls,
        cfg: dict[str, Any] | None = None,
        root: str | Path = WORKSPACE_ROOT,
    ) -> "MinimapUiLocator":
        """从配置加载 `ui_w`/`ui_h`/`ui_offsets` 与左/右模板；缺失模板时安全降级。"""
        cfg = cfg or {}
        md_cfg = cfg.get("map_data") or {}
        paths_cfg = cfg.get("paths") or {}

        ui_w = int(md_cfg.get("ui_w", UI_W) or UI_W)
        ui_h = int(md_cfg.get("ui_h", UI_H) or UI_H)
        min_score = float(md_cfg.get("min_score", 0.35))
        anchor_origin = bool(md_cfg.get("anchor_origin", True))
        offsets = UiOffsets.from_dict(md_cfg.get("ui_offsets"))

        tpl_left = md_cfg.get("ui_template_left") or paths_cfg.get("ui_template") or ""
        tpl_right = md_cfg.get("ui_template_right") or paths_cfg.get("ui_corner_template") or ""

        left_img = None
        if tpl_left:
            lp = resolve_workspace_path(str(tpl_left), root=root)
            left_img = _read_image_safe(lp)
            if left_img is None:
                log.warning("小地图 UI 模板缺失或不可读（将安全返回未定位）: %s", lp)

        right_img = None
        if tpl_right:
            rp = resolve_workspace_path(str(tpl_right), root=root)
            right_img = _read_image_safe(rp)
            if right_img is None:
                log.info("小地图角标辅助模板不存在，降级为单模板模式: %s", rp)

        return cls(
            tpl=left_img,
            corner_tpl=right_img,
            ui_w=ui_w,
            ui_h=ui_h,
            offsets=offsets,
            min_score=min_score,
            anchor_origin=anchor_origin,
        )

    @staticmethod
    def _to_gray(tpl: np.ndarray | None) -> np.ndarray | None:
        if tpl is None or getattr(tpl, "size", 0) == 0:
            return None
        if tpl.ndim == 3 and tpl.shape[2] == 3:
            return cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY)
        if tpl.ndim == 3 and tpl.shape[2] == 4:
            return cv2.cvtColor(tpl, cv2.COLOR_BGRA2GRAY)
        return tpl.copy()

    def set_template(self, tpl: np.ndarray | None) -> bool:
        g = self._to_gray(tpl)
        if g is None:
            self._tpl_gray = None
            self._tpl_w = self._tpl_h = 0
            return False
        self._tpl_gray = g
        self._tpl_h, self._tpl_w = g.shape[:2]
        return self._tpl_w > 0 and self._tpl_h > 0

    def set_corner_template(self, tpl: np.ndarray | None) -> bool:
        g = self._to_gray(tpl)
        if g is None:
            self._corner_gray = None
            self._corner_w = self._corner_h = 0
            return False
        self._corner_gray = g
        self._corner_h, self._corner_w = g.shape[:2]
        return self._corner_w > 0 and self._corner_h > 0

    def has_template(self) -> bool:
        return self._tpl_gray is not None and self._tpl_w > 0 and self._tpl_h > 0

    def locate(self, frame: np.ndarray | None) -> UiAnchor:
        """在画面左上方搜索小地图面板模板，并从右下角反推 `ui_box`。"""
        a = UiAnchor()
        if frame is None or getattr(frame, "size", 0) == 0 or self._tpl_gray is None:
            return a
        fh, fw = frame.shape[:2]
        roi_w = max(self._tpl_w + 1, min(fw, lround_int(fw * self.search_ratio_x)))
        roi_h = max(self._tpl_h + 1, min(fh, lround_int(fh * self.search_ratio_y)))
        if fw < self._tpl_w or fh < self._tpl_h:
            return a

        sub = frame[0:roi_h, 0:roi_w]
        if sub.ndim == 3 and sub.shape[2] == 3:
            roi = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
        elif sub.ndim == 3 and sub.shape[2] == 4:
            roi = cv2.cvtColor(sub, cv2.COLOR_BGRA2GRAY)
        else:
            roi = sub
        if roi.shape[0] < self._tpl_h or roi.shape[1] < self._tpl_w:
            return a
        # 模板常数为纯平图时防止无意义匹配
        if float(roi.std()) < 1e-6:
            return a

        res = cv2.matchTemplate(roi, self._tpl_gray, cv2.TM_CCOEFF_NORMED)
        res = np.nan_to_num(res, nan=0.0, posinf=1.0, neginf=-1.0)
        np.clip(res, -1.0, 1.0, out=res)

        _, best, _, best_pt = cv2.minMaxLoc(res)
        if not np.isfinite(best):
            return a

        # 右侧辅助模板（2.bmp）存在时，用右边缘对齐消除边框重复假候选
        if self._corner_gray is not None and roi.shape[0] >= self._corner_h and roi.shape[1] >= self._corner_w:
            cres = cv2.matchTemplate(roi, self._corner_gray, cv2.TM_CCOEFF_NORMED)
            cres = np.nan_to_num(cres, nan=0.0, posinf=1.0, neginf=-1.0)
            np.clip(cres, -1.0, 1.0, out=cres)
            _, cbest, _, cpt = cv2.minMaxLoc(cres)
            if np.isfinite(cbest) and cbest >= self.corner_score_min:
                a.corner_score = float(cbest)
                a.corner_box = Box(int(cpt[0]), int(cpt[1]), self._corner_w, self._corner_h)
                target_right = int(cpt[0]) + self._corner_w
                rights = np.arange(res.shape[1]) + self._tpl_w
                cols = np.where(np.abs(rights - target_right) <= self.corner_tol_px)[0]
                if cols.size:
                    sub = res[:, cols]
                    yy, xx = np.unravel_index(int(np.argmax(sub)), sub.shape)
                    cand = float(sub[yy, xx])
                    if cand >= self.corner_anchor_min_score:
                        best = cand
                        best_pt = (int(cols[xx]), int(yy))

        a.score = float(best)
        bx, by = int(best_pt[0]), int(best_pt[1])
        a.tpl_box = Box(bx, by, self._tpl_w, self._tpl_h)

        br_x = bx + self._tpl_w
        br_y = by + self._tpl_h
        if self.anchor_origin:
            ui_x = 0
            ui_y = int(a.corner_box.y) if a.corner_box.valid() else 0
        else:
            ui_x = max(0, br_x - self.ui_w)
            ui_y = max(0, br_y - self.ui_h)
        a.ui_box = Box(ui_x, ui_y, br_x - ui_x, br_y - ui_y)

        a.found = (
            a.score >= self.min_score
            and a.ui_box.w > self._tpl_w
            and a.ui_box.h > self._tpl_h
        )
        if a.found and self.offsets is not None:
            a.name_box = _clip_box(self.offsets.name_box(a.ui_box, a.tpl_box), fw, fh)
            a.canvas_box = _clip_box(self.offsets.canvas_box(a.ui_box, a.tpl_box, frame=frame), fw, fh)
        return a


def detect_canvas_by_white(
    frame: np.ndarray | None,
    search: Box,
    white_thresh: int = 235,
    inset: int = 1,
) -> Box:
    """在指定区域内检测白边外框并内缩 `inset` 像素返回画布矩形。"""
    if frame is None or getattr(frame, "size", 0) == 0 or not search.valid():
        return Box()
    fh, fw = frame.shape[:2]
    r = _clip_box(search, fw, fh)
    if r.w < 4 or r.h < 4:
        return Box()

    sub = frame[r.y : r.y + r.h, r.x : r.x + r.w]
    if sub.ndim == 3 and sub.shape[2] == 3:
        b, g, rr = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
        white = (b >= white_thresh) & (g >= white_thresh) & (rr >= white_thresh)
    else:
        white = sub >= white_thresh

    ys, xs = np.nonzero(white)
    if xs.size == 0:
        return Box()

    x0, x1 = int(xs.min()) + inset, int(xs.max()) - inset
    y0, y1 = int(ys.min()) + inset, int(ys.max()) - inset
    if x1 - x0 + 1 < 4 or y1 - y0 + 1 < 4:
        return Box()
    return Box(r.x + x0, r.y + y0, x1 - x0 + 1, y1 - y0 + 1)
