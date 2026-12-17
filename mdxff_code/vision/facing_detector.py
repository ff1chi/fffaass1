"""独立于小地图定位源的多信号视觉朝向判定模块。

设计规范：
    1. 绝不读取任何小地图定位输出（满足 `independently of locator source`）；
    2. 支持三路信号融合：
       ① 可选镜像分类器 / 对称 HOG 线性分类器（`add_classifier()`，内置
          `MirroredHogClassifier` 轻量镜像特征模型）；
       ② YOLO 方向姿态票（兼容 `player_scores` 的 `"left"`/`"center"`/`"right"`
          与可配置 `ClassGroups` 映射）；
       ③ 屏幕横向运动迟滞票（低通速度估计 + 可选相机平移补偿）与 `hold_frames`
          连续帧切换迟滞，防止转身或受击退瞬间的单帧抖动误判。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import cv2
import numpy as np

from vision.yolo_detector import ClassGroups

cv2.setNumThreads(1)

LEFT = "left"
RIGHT = "right"
CENTER = "center"
UNKNOWN = "unknown"

_GROUP_TO_POSE = {
    "player_left": LEFT,
    "player_right": RIGHT,
    "player_center": CENTER,
}


def extract_mirrored_hog_diff(crop: np.ndarray | None, size: tuple[int, int] = (32, 48)) -> np.ndarray:
    """提取图像块与其水平镜像之间的轻量 HOG 梯度方向直方图差向量。

    由于水平镜像后方向特征满足反对称性，单个线性权重即可同时判别朝左/朝右。
    """
    if crop is None or getattr(crop, "size", 0) == 0:
        return np.zeros(36, dtype=np.float32)
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    flipped = cv2.flip(resized, 1)

    def _cell_hist(img: np.ndarray) -> np.ndarray:
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        ang = np.mod(ang, 180.0)
        h, w = img.shape
        # 2x2 网格、每格 9 个方向 bin = 36 维
        feats: list[np.ndarray] = []
        hy, hx = h // 2, w // 2
        for cy in (0, hy):
            for cx in (0, hx):
                sub_m = mag[cy : cy + hy, cx : cx + hx]
                sub_a = ang[cy : cy + hy, cx : cx + hx]
                hist, _ = np.histogram(sub_a, bins=9, range=(0.0, 180.0), weights=sub_m)
                norm = float(np.linalg.norm(hist)) + 1e-6
                feats.append((hist / norm).astype(np.float32))
        return np.concatenate(feats)

    return _cell_hist(resized) - _cell_hist(flipped)


class MirroredHogClassifier:
    """轻量反对称镜像 HOG 线性分类器（或参考模板镜像匹配器）。"""

    def __init__(
        self,
        weights: np.ndarray | None = None,
        threshold: float = 0.05,
        right_template: np.ndarray | None = None,
    ) -> None:
        self.threshold = float(threshold)
        self.weights = np.asarray(weights, dtype=np.float32) if weights is not None else None
        self._right_tpl: np.ndarray | None = None
        self._left_tpl: np.ndarray | None = None
        if right_template is not None and getattr(right_template, "size", 0) > 0:
            g = (
                right_template
                if right_template.ndim == 2
                else cv2.cvtColor(right_template, cv2.COLOR_BGR2GRAY)
            )
            self._right_tpl = cv2.resize(g, (24, 32), interpolation=cv2.INTER_AREA)
            self._left_tpl = cv2.flip(self._right_tpl, 1)

    def fit_pair(self, left_crop: np.ndarray, right_crop: np.ndarray) -> None:
        """从一对左右朝向样本初始化反对称线性判别向量。"""
        diff_r = extract_mirrored_hog_diff(right_crop)
        diff_l = extract_mirrored_hog_diff(left_crop)
        w = diff_r - diff_l
        norm = float(np.linalg.norm(w))
        if norm > 1e-6:
            self.weights = (w / norm).astype(np.float32)

    def __call__(self, crop: np.ndarray | None) -> str:
        if crop is None or getattr(crop, "size", 0) == 0:
            return UNKNOWN
        if self.weights is not None:
            feat = extract_mirrored_hog_diff(crop)
            score = float(np.dot(self.weights, feat))
            if score >= self.threshold:
                return RIGHT
            if score <= -self.threshold:
                return LEFT
            return UNKNOWN
        if self._right_tpl is not None and self._left_tpl is not None:
            g = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            probe = cv2.resize(g, (24, 32), interpolation=cv2.INTER_AREA)
            sr = float(cv2.matchTemplate(probe, self._right_tpl, cv2.TM_CCOEFF_NORMED)[0, 0])
            sl = float(cv2.matchTemplate(probe, self._left_tpl, cv2.TM_CCOEFF_NORMED)[0, 0])
            if sr - sl >= self.threshold:
                return RIGHT
            if sl - sr >= self.threshold:
                return LEFT
        return UNKNOWN


@dataclass
class FacingState:
    """朝向估计状态快照。"""

    facing: str = UNKNOWN
    confidence: float = 0.0
    pose_vote: str = UNKNOWN
    motion_vote: str = UNKNOWN
    classifier_vote: str = UNKNOWN
    switches: int = 0
    history: list[str] = field(default_factory=list)


class FacingDetector:
    """多信号视觉朝向判定器（镜像分类器 > YOLO 姿态 > 运动迟滞 + hold_frames）。"""

    def __init__(
        self,
        hold_frames: int = 4,
        margin: float = 0.10,
        motion_px: float = 2.0,
        motion_alpha: float = 0.5,
        class_groups: ClassGroups | None = None,
        pose_by_class: dict[int, str] | None = None,
    ) -> None:
        self.hold_frames = max(1, int(hold_frames))
        self.margin = float(margin)
        self.motion_px = float(motion_px)
        self.motion_alpha = min(1.0, max(0.0, float(motion_alpha)))
        self.class_groups = class_groups
        self.pose_by_class = dict(pose_by_class or {})

        self.state = FacingState()
        self._last_cx: float | None = None
        self._vel = 0.0
        self._candidate: str | None = None
        self._candidate_hits = 0
        self._classifier: Callable[[np.ndarray], str] | None = None

    def add_classifier(self, fn: Callable[[np.ndarray], str] | None) -> None:
        """挂载可选第三路镜像/HOG 分类器：`fn(crop_bgr) -> 'left'|'right'|'center'|'unknown'`。"""
        self._classifier = fn

    def _extract_pose_vote(self, player: Any) -> tuple[str, float]:
        # 1. 优先消费标准字符串键 player_scores（由可配置 ClassGroups 聚合生成）
        pose_scores: dict[str, float] = {}
        raw_ps = getattr(player, "player_scores", None) or {}
        for k, v in raw_ps.items():
            if isinstance(k, str) and k in (LEFT, RIGHT, CENTER):
                pose_scores[k] = max(pose_scores.get(k, 0.0), float(v))
            elif isinstance(k, int):
                p = self._map_cls_to_pose(k)
                if p:
                    pose_scores[p] = max(pose_scores.get(p, 0.0), float(v))

        # 2. 回退读取 player_cls_scores 或单一 cls/group
        if not pose_scores:
            cls_scores = getattr(player, "player_cls_scores", None) or {}
            for cid, sc in cls_scores.items():
                p = self._map_cls_to_pose(int(cid))
                if p:
                    pose_scores[p] = max(pose_scores.get(p, 0.0), float(sc))

        if not pose_scores:
            grp = str(getattr(player, "group", "") or "")
            p = _GROUP_TO_POSE.get(grp, "")
            if not p and hasattr(player, "cls"):
                p = self._map_cls_to_pose(int(getattr(player, "cls")))
            sc = float(getattr(player, "score", 0.0) or 0.0)
            if p:
                pose_scores[p] = sc

        if not pose_scores:
            return UNKNOWN, float(getattr(player, "score", 0.0) or 0.0)

        ranked = sorted(pose_scores.items(), key=lambda kv: -kv[1])
        top_pose, top_sc = ranked[0]
        second_sc = ranked[1][1] if len(ranked) > 1 else 0.0
        if top_sc - second_sc >= self.margin:
            return top_pose, float(top_sc)
        return UNKNOWN, float(top_sc)

    def _map_cls_to_pose(self, cls_id: int) -> str:
        if cls_id in self.pose_by_class:
            return self.pose_by_class[cls_id]
        if self.class_groups is not None:
            return self.class_groups.pose_for_class(cls_id)
        return ""

    def update(
        self,
        player: Any,
        frame_idx: int = 0,
        crop: np.ndarray | None = None,
        camera_dx: float = 0.0,
    ) -> FacingState:
        """根据主画面角色检测框与局部图像更新朝向状态。"""
        del frame_idx
        st = self.state
        if player is None:
            # 暂时丢框时保持上一次有效朝向，清空候选切换计数防止半路累加
            self._candidate = None
            self._candidate_hits = 0
            return st

        # ① YOLO L/C/R 姿态票
        pose, top_sc = self._extract_pose_vote(player)
        st.pose_vote = pose

        # ② 屏幕横向位移（叠加相机平移补偿）低通运动票
        cx = float(player.cx)
        if self._last_cx is not None:
            dv = (cx - self._last_cx) + float(camera_dx)
            self._vel = self.motion_alpha * dv + (1.0 - self.motion_alpha) * self._vel
        self._last_cx = cx

        if self._vel <= -self.motion_px:
            motion = LEFT
        elif self._vel >= self.motion_px:
            motion = RIGHT
        else:
            motion = UNKNOWN
        st.motion_vote = motion

        # ③ 可选镜像 / HOG 分类器票
        clf = UNKNOWN
        if self._classifier is not None and crop is not None and getattr(crop, "size", 0) > 0:
            try:
                clf = str(self._classifier(crop) or UNKNOWN)
            except Exception:  # noqa: BLE001
                clf = UNKNOWN
        st.classifier_vote = clf

        # ④ 多路融合 + 连续 hold_frames 切换迟滞
        vote = self._fuse(pose, motion, clf)
        st.confidence = float(top_sc)
        if vote == UNKNOWN or vote == st.facing:
            self._candidate = None
            self._candidate_hits = 0
            return st

        if vote == self._candidate:
            self._candidate_hits += 1
        else:
            self._candidate = vote
            self._candidate_hits = 1

        if self._candidate_hits >= self.hold_frames:
            st.facing = vote
            st.switches += 1
            st.history.append(vote)
            self._candidate = None
            self._candidate_hits = 0
        return st

    @staticmethod
    def _fuse(pose: str, motion: str, clf: str) -> str:
        """融合优先级：镜像分类器 > YOLO 姿态（与运动无直接冲突时）> 运动 > 居中姿态。"""
        if clf in (LEFT, RIGHT):
            return clf
        if pose in (LEFT, RIGHT):
            if motion == UNKNOWN or motion == pose:
                return pose
            return UNKNOWN
        if motion in (LEFT, RIGHT):
            return motion
        if pose == CENTER:
            return CENTER
        return UNKNOWN

    def set_facing(self, direction: int | str | None) -> str:
        """由外部按键朝向（-1/1 或 'left'/'right'）直接同步角色朝向状态。"""
        val: str | None = None
        if direction == -1 or str(direction).strip().lower() == LEFT:
            val = LEFT
        elif direction == 1 or str(direction).strip().lower() == RIGHT:
            val = RIGHT
        if val is None:
            return self.state.facing
        st = self.state
        if st.facing != val:
            st.facing = val
            st.switches += 1
            st.history.append(val)
        st.confidence = 1.0
        self._candidate = None
        self._candidate_hits = 0
        return st.facing

    def reset(self) -> None:
        self.state = FacingState()
        self._last_cx = None
        self._vel = 0.0
        self._candidate = None
        self._candidate_hits = 0
