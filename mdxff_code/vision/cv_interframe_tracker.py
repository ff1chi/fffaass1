"""YOLO 关键帧之间的 CV 帧间跟踪器（全局相机偏移估计 + 多目标紧 ROI 模板桥接）。

核心职责：
    1. 调用 `cv2.setNumThreads(1)`；
    2. 在排除 HUD 与前景目标区域的背景像素上，通过稀疏光流（Shi-Tomasi +
       Lucas-Kanade，低纹理时回退相位相关）估计帧间全局相机偏移 `(camera_dx, camera_dy)`；
       约定：画面背景像素向右移动 `+shift_x` 时，相机向左平移，故 `camera_dx = -shift_x`；
    3. 在 YOLO 关键帧之间，利用全局偏移前瞻 + 紧 ROI 归一化互相关（`TM_CCOEFF_NORMED`）
       同步追踪 `live_mobs`、`drops` 与 `player`，使下游获得 `>= 30 FPS` 流畅目标列表。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import cv2
import numpy as np

from common.coord import lround_int
from vision.yolo_detector import Detection, GroupedDetections, YoloDetector

cv2.setNumThreads(1)


def _to_gray(frame: np.ndarray | None) -> np.ndarray | None:
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


@dataclass
class TrackBox:
    """CV 跟踪目标框（同时兼容旧版 `PlayerTracker` 与新版多目标接口）。"""

    x: float
    y: float
    w: float
    h: float
    score: float = 0.0
    cls: int = -1
    name: str = ""
    group: str = ""
    track_id: int = 0
    player_scores: dict[str, float] = field(default_factory=dict)
    player_cls_scores: dict[int, float] = field(default_factory=dict)

    @property
    def cx(self) -> float:
        return self.x + self.w * 0.5

    @property
    def cy(self) -> float:
        return self.y + self.h * 0.5

    @property
    def bottom(self) -> float:
        return self.y + self.h

    @property
    def is_player(self) -> bool:
        return self.group.startswith("player") or bool(self.player_scores)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (
            lround_int(self.x),
            lround_int(self.y),
            lround_int(self.w),
            lround_int(self.h),
        )

    def to_detection(self) -> Detection:
        return Detection(
            cls=self.cls,
            score=self.score,
            x=self.x,
            y=self.y,
            w=self.w,
            h=self.h,
            name=self.name,
            group=self.group,
            player_scores=dict(self.player_scores),
            player_cls_scores=dict(self.player_cls_scores),
        )


@dataclass
class CvTrackResult:
    """单帧 CV 桥接更新结果。"""

    live_mobs: list[Detection] = field(default_factory=list)
    drops: list[Detection] = field(default_factory=list)
    player: Detection | None = None
    camera_dx: float = 0.0
    camera_dy: float = 0.0
    shift_confidence: float = 0.0


class CameraShiftEstimator:
    """基于背景特征光流（带相位相关兜底）的全局相机偏移估计器。"""

    def __init__(
        self,
        max_corners: int = 80,
        min_corners: int = 6,
        downsample_threshold_w: int = 640,
        snap_eps: float = 0.1,
    ) -> None:
        self.max_corners = max(16, int(max_corners))
        self.min_corners = max(3, int(min_corners))
        self.downsample_threshold_w = int(downsample_threshold_w)
        self.snap_eps = float(snap_eps)

    def _build_bg_mask(
        self,
        h: int,
        w: int,
        exclude_rects: Iterable[tuple[int, int, int, int]] | None,
    ) -> np.ndarray | None:
        if not exclude_rects:
            return None
        mask = np.full((h, w), 255, dtype=np.uint8)
        has_any = False
        for rx, ry, rw, rh in exclude_rects:
            if rw <= 0 or rh <= 0:
                continue
            x0 = max(0, int(rx))
            y0 = max(0, int(ry))
            x1 = min(w, int(rx + rw))
            y1 = min(h, int(ry + rh))
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = 0
                has_any = True
        return mask if has_any else None

    def estimate(
        self,
        prev_gray: np.ndarray | None,
        curr_gray: np.ndarray | None,
        exclude_rects: Iterable[tuple[int, int, int, int]] | None = None,
    ) -> tuple[float, float, float]:
        """估计从 `prev_gray` 到 `curr_gray` 的相机位移 `(camera_dx, camera_dy, confidence)`。"""
        if prev_gray is None or curr_gray is None:
            return 0.0, 0.0, 0.0
        if prev_gray.shape != curr_gray.shape or prev_gray.size == 0:
            return 0.0, 0.0, 0.0

        h, w = prev_gray.shape[:2]
        mask = self._build_bg_mask(h, w, exclude_rects)

        scale = 1.0
        p_img = prev_gray
        c_img = curr_gray
        m_img = mask
        if w >= self.downsample_threshold_w:
            scale = 2.0
            p_img = prev_gray[::2, ::2]
            c_img = curr_gray[::2, ::2]
            if mask is not None:
                m_img = mask[::2, ::2]

        p_sub = p_img[::4, ::4]
        c_sub = c_img[::4, ::4]
        if p_sub.size > 0 and float(cv2.absdiff(p_sub, c_sub).mean()) <= 0.6:
            return 0.0, 0.0, 1.0

        pts0 = cv2.goodFeaturesToTrack(
            p_img,
            maxCorners=self.max_corners,
            qualityLevel=0.01,
            minDistance=14,
            mask=m_img,
        )

        if pts0 is not None and len(pts0) >= self.min_corners:
            pts1, status, _err = cv2.calcOpticalFlowPyrLK(
                p_img,
                c_img,
                pts0,
                None,
                winSize=(17, 17),
                maxLevel=3,
            )
            if pts1 is not None and status is not None:
                valid = status.reshape(-1) == 1
                if int(np.count_nonzero(valid)) >= self.min_corners:
                    deltas = (pts1[valid] - pts0[valid]).reshape(-1, 2)
                    med_x = float(np.median(deltas[:, 0]))
                    med_y = float(np.median(deltas[:, 1]))
                    # 鲁棒剔除前景离群点，计算一致性置信度
                    dist = np.hypot(deltas[:, 0] - med_x, deltas[:, 1] - med_y)
                    inliers = deltas[dist <= 2.5]
                    if len(inliers) >= max(3, self.min_corners // 2):
                        med_x = float(np.median(inliers[:, 0])) * scale
                        med_y = float(np.median(inliers[:, 1])) * scale
                        conf = min(1.0, float(len(inliers)) / float(len(deltas)))
                        cam_dx = 0.0 if abs(med_x) < self.snap_eps else -med_x
                        cam_dy = 0.0 if abs(med_y) < self.snap_eps else -med_y
                        return cam_dx, cam_dy, conf

        # 低角点密度时回退到相位相关（仅在整帧纹理变化平缓平移时有效）
        try:
            p_f = np.float32(p_img)
            c_f = np.float32(c_img)
            if m_img is not None:
                valid_f = (m_img > 0).astype(np.float32)
                p_mean = float(np.mean(p_f))
                c_mean = float(np.mean(c_f))
                p_f = np.where(valid_f > 0, p_f, p_mean)
                c_f = np.where(valid_f > 0, c_f, c_mean)
            (shift_x, shift_y), response = cv2.phaseCorrelate(p_f, c_f)
            if response >= 0.15 and np.isfinite(shift_x) and np.isfinite(shift_y):
                sx = float(shift_x) * scale
                sy = float(shift_y) * scale
                cam_dx = 0.0 if abs(sx) < self.snap_eps else -sx
                cam_dy = 0.0 if abs(sy) < self.snap_eps else -sy
                return cam_dx, cam_dy, float(min(1.0, response))
        except Exception:  # noqa: BLE001
            pass

        return 0.0, 0.0, 0.0


class _RoiTemplateSlot:
    """单个目标的紧 ROI 模板匹配跟踪槽位。"""

    def __init__(
        self,
        box: TrackBox,
        gray: np.ndarray,
        search_pad: int = 44,
        patch_pad: int = 2,
        min_score: float = 0.55,
        max_miss: int = 12,
        min_size: int = 6,
    ) -> None:
        self.search_pad = max(4, int(search_pad))
        self.patch_pad = max(0, int(patch_pad))
        self.min_score = float(min_score)
        self.max_miss = max(0, int(max_miss))
        self.min_size = max(4, int(min_size))

        self.box: TrackBox | None = None
        self._patch: np.ndarray | None = None
        self._patch_off: tuple[int, int] = (0, 0)
        self._miss = 0
        self.score = 0.0
        self.anchor(gray, box)

    def anchor(self, gray: np.ndarray, box: TrackBox) -> bool:
        if gray is None or gray.size == 0:
            return False
        x, y, w, h = box.as_tuple()
        if w < self.min_size or h < self.min_size:
            return False
        p = self.patch_pad
        x0 = max(0, x - p)
        y0 = max(0, y - p)
        x1 = min(gray.shape[1], x + w + p)
        y1 = min(gray.shape[0], y + h + p)
        if x1 - x0 < self.min_size or y1 - y0 < self.min_size:
            return False
        patch = gray[y0:y1, x0:x1]
        self._patch = patch.copy()
        self._patch_off = (x0 - x, y0 - y)
        self.box = TrackBox(
            x=float(x),
            y=float(y),
            w=float(w),
            h=float(h),
            score=float(box.score),
            cls=box.cls,
            name=box.name,
            group=box.group,
            track_id=box.track_id,
            player_scores=dict(box.player_scores),
            player_cls_scores=dict(box.player_cls_scores),
        )
        self._miss = 0
        self.score = 1.0
        return True

    def step(
        self,
        gray: np.ndarray,
        scene_dx: float = 0.0,
        scene_dy: float = 0.0,
    ) -> TrackBox | None:
        if self._patch is None or self.box is None or gray is None or gray.size == 0:
            return None

        pred_x = self.box.x + float(scene_dx)
        pred_y = self.box.y + float(scene_dy)
        bx = lround_int(pred_x)
        by = lround_int(pred_y)
        bw = lround_int(self.box.w)
        bh = lround_int(self.box.h)

        pad = self.search_pad
        sx0 = max(0, bx - pad)
        sy0 = max(0, by - pad)
        sx1 = min(gray.shape[1], bx + bw + pad)
        sy1 = min(gray.shape[0], by + bh + pad)
        win = gray[sy0:sy1, sx0:sx1]
        ph, pw = self._patch.shape[:2]

        if win.shape[0] < ph or win.shape[1] < pw:
            self._miss += 1
            if self._miss > self.max_miss:
                self.box = None
                self._patch = None
                return None
            self.box.x = pred_x
            self.box.y = pred_y
            return self.box

        res = np.nan_to_num(cv2.matchTemplate(win, self._patch, cv2.TM_CCOEFF_NORMED), nan=0.0)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        self.score = float(max_val)

        if max_val >= self.min_score:
            ox, oy = self._patch_off
            self.box = TrackBox(
                x=float(sx0 + max_loc[0] - ox),
                y=float(sy0 + max_loc[1] - oy),
                w=float(bw),
                h=float(bh),
                score=float(self.box.score),
                cls=self.box.cls,
                name=self.box.name,
                group=self.box.group,
                track_id=self.box.track_id,
                player_scores=dict(self.box.player_scores),
                player_cls_scores=dict(self.box.player_cls_scores),
            )
            self._miss = 0
        else:
            self._miss += 1
            if self._miss > self.max_miss:
                self.box = None
                self._patch = None
                return None
            # 失配窗口内先随全局相机平移，等待下次重锚或匹配恢复
            self.box.x = pred_x
            self.box.y = pred_y
        return self.box


class PlayerTracker:
    """兼容单目标 API 的玩家 ROI 模板跟踪器。"""

    def __init__(
        self,
        search_pad: int = 48,
        patch_pad: int = 2,
        min_score: float = 0.55,
        max_miss: int = 25,
    ) -> None:
        self.search_pad = int(search_pad)
        self.patch_pad = int(patch_pad)
        self.min_score = float(min_score)
        self.max_miss = int(max_miss)
        self.box: TrackBox | None = None
        self.arrow = ""
        self.score = 0.0
        self._slot: _RoiTemplateSlot | None = None

    def anchor(self, gray: np.ndarray, box: TrackBox, arrow: str = "") -> bool:
        g = _to_gray(gray)
        if g is None:
            return False
        slot = _RoiTemplateSlot(
            box,
            g,
            search_pad=self.search_pad,
            patch_pad=self.patch_pad,
            min_score=self.min_score,
            max_miss=self.max_miss,
            min_size=8,
        )
        if slot.box is None:
            return False
        self._slot = slot
        self.box = slot.box
        if arrow:
            self.arrow = arrow
        self.score = 1.0
        return True

    def track(self, gray: np.ndarray, scene_dx: float = 0.0, scene_dy: float = 0.0) -> TrackBox | None:
        if self._slot is None or gray is None:
            return self.box
        g = _to_gray(gray)
        if g is None:
            return self.box
        res = self._slot.step(g, scene_dx=scene_dx, scene_dy=scene_dy)
        self.score = self._slot.score
        self.box = res
        if res is None:
            self._slot = None
        return res

    def reset(self) -> None:
        self._slot = None
        self.box = None
        self.arrow = ""
        self.score = 0.0


class MultiTargetCvTracker:
    """多目标帧间 CV 跟踪器（全局相机偏移 + `live_mobs`/`drops`/`player` 紧 ROI 桥接）。"""

    def __init__(
        self,
        search_pad: int = 44,
        patch_pad: int = 2,
        min_score: float = 0.52,
        max_miss_mob: int = 10,
        max_miss_drop: int = 10,
        max_miss_player: int = 20,
        max_mobs: int = 32,
        max_drops: int = 32,
        shift_estimator: CameraShiftEstimator | None = None,
    ) -> None:
        cv2.setNumThreads(1)
        self.search_pad = int(search_pad)
        self.patch_pad = int(patch_pad)
        self.min_score = float(min_score)
        self.max_miss_mob = int(max_miss_mob)
        self.max_miss_drop = int(max_miss_drop)
        self.max_miss_player = int(max_miss_player)
        self.max_mobs = max(1, int(max_mobs))
        self.max_drops = max(1, int(max_drops))
        self.shift_estimator = shift_estimator or CameraShiftEstimator()

        self._prev_gray: np.ndarray | None = None
        self._player_slot: _RoiTemplateSlot | None = None
        self._mob_slots: list[_RoiTemplateSlot] = []
        self._drop_slots: list[_RoiTemplateSlot] = []
        self._next_track_id = 1

    def _alloc_id(self) -> int:
        tid = self._next_track_id
        self._next_track_id += 1
        return tid

    @staticmethod
    def _det_to_trackbox(det: Detection, track_id: int) -> TrackBox:
        return TrackBox(
            x=det.x,
            y=det.y,
            w=det.w,
            h=det.h,
            score=det.score,
            cls=det.cls,
            name=det.name,
            group=det.group,
            track_id=track_id,
            player_scores=dict(det.player_scores),
            player_cls_scores=dict(det.player_cls_scores),
        )

    def _make_slot(self, det: Detection, gray: np.ndarray, max_miss: int) -> _RoiTemplateSlot | None:
        tb = self._det_to_trackbox(det, self._alloc_id())
        slot = _RoiTemplateSlot(
            tb,
            gray,
            search_pad=self.search_pad,
            patch_pad=self.patch_pad,
            min_score=self.min_score,
            max_miss=max_miss,
            min_size=6,
        )
        return slot if slot.box is not None else None

    def anchor(
        self,
        frame: np.ndarray | None,
        grouped: GroupedDetections,
    ) -> None:
        """用 YOLO 关键帧结果重锚所有目标模板。"""
        gray = _to_gray(frame)
        if gray is None:
            return
        self._prev_gray = gray.copy()

        self._player_slot = (
            self._make_slot(grouped.player, gray, self.max_miss_player)
            if grouped.player is not None
            else None
        )

        self._mob_slots = []
        for d in sorted(grouped.live_mobs, key=lambda item: -item.score)[: self.max_mobs]:
            slot = self._make_slot(d, gray, self.max_miss_mob)
            if slot is not None:
                self._mob_slots.append(slot)

        self._drop_slots = []
        for d in sorted(grouped.drops, key=lambda item: -item.score)[: self.max_drops]:
            slot = self._make_slot(d, gray, self.max_miss_drop)
            if slot is not None:
                self._drop_slots.append(slot)

    def _active_fg_rects(self) -> list[tuple[int, int, int, int]]:
        rects: list[tuple[int, int, int, int]] = []
        if self._player_slot is not None and self._player_slot.box is not None:
            rects.append(self._player_slot.box.as_tuple())
        for s in self._mob_slots:
            if s.box is not None:
                rects.append(s.box.as_tuple())
        for s in self._drop_slots:
            if s.box is not None:
                rects.append(s.box.as_tuple())
        return rects

    def step(
        self,
        frame: np.ndarray | None,
        exclude_rects: list[tuple[int, int, int, int]] | None = None,
    ) -> CvTrackResult:
        """基于上一帧模板与全局相机偏移更新当前帧多目标位置。"""
        gray = _to_gray(frame)
        if gray is None:
            return CvTrackResult()

        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray.copy()
            return CvTrackResult()

        all_excl = list(exclude_rects or []) + self._active_fg_rects()
        cam_dx, cam_dy, conf = self.shift_estimator.estimate(
            self._prev_gray, gray, exclude_rects=all_excl
        )
        scene_dx = -cam_dx
        scene_dy = -cam_dy

        player_det: Detection | None = None
        if self._player_slot is not None:
            pbox = self._player_slot.step(gray, scene_dx=scene_dx, scene_dy=scene_dy)
            if pbox is None:
                self._player_slot = None
            else:
                det = pbox.to_detection()
                if exclude_rects and YoloDetector.is_excluded(det, exclude_rects):
                    self._player_slot = None
                else:
                    player_det = det

        live_mobs: list[Detection] = []
        kept_mobs: list[_RoiTemplateSlot] = []
        for s in self._mob_slots:
            mbox = s.step(gray, scene_dx=scene_dx, scene_dy=scene_dy)
            if mbox is None:
                continue
            det = mbox.to_detection()
            if exclude_rects and YoloDetector.is_excluded(det, exclude_rects):
                continue
            kept_mobs.append(s)
            live_mobs.append(det)
        self._mob_slots = kept_mobs

        drops: list[Detection] = []
        kept_drops: list[_RoiTemplateSlot] = []
        for s in self._drop_slots:
            dbox = s.step(gray, scene_dx=scene_dx, scene_dy=scene_dy)
            if dbox is None:
                continue
            det = dbox.to_detection()
            if exclude_rects and YoloDetector.is_excluded(det, exclude_rects):
                continue
            kept_drops.append(s)
            drops.append(det)
        self._drop_slots = kept_drops

        self._prev_gray = gray.copy()
        return CvTrackResult(
            live_mobs=live_mobs,
            drops=drops,
            player=player_det,
            camera_dx=cam_dx,
            camera_dy=cam_dy,
            shift_confidence=conf,
        )

    def reset(self) -> None:
        self._prev_gray = None
        self._player_slot = None
        self._mob_slots.clear()
        self._drop_slots.clear()
