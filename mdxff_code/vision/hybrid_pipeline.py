"""混合 YOLO + CV >=30 FPS 视觉推理与追踪管线。

架构设计：
    1. 调用 `cv2.setNumThreads(1)`；
    2. 后台异步 YOLO 关键帧线程（latest-wins，绝不阻塞主循环）结合前景 CV
       `MultiTargetCvTracker`（全局相机偏移 + 紧 ROI 模板桥接），在低 GPU/CPU
       负载下稳定输出 `>= 30 FPS` 平滑目标列表；
    3. 支持实时调节 `target_fps`、`cap_fps_30`、`show_box_labels` 与 `set_paused(bool)`；
    4. 输出 `VisionSnapshot(live_mobs, dying_mobs, drops, player, facing, camera_dx, camera_dy, fps)`；
    5. 提供 `draw_overlay(frame, snap)` 辅助叠加绘制（支持框标签开关与排除矩形预览）。
"""
from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from common.coord import lround_int
from vision.cv_interframe_tracker import MultiTargetCvTracker, _to_gray
from vision.facing_detector import UNKNOWN, FacingDetector
from vision.mob_hp_tracker import MobHpBar, MobHpTracker
from vision.yolo_detector import Detection, GroupedDetections, YoloDetector

cv2.setNumThreads(1)

log = logging.getLogger("bot.vision.pipeline")


@dataclass(frozen=True)
class WorldPrior:
    """小地图世界坐标与地图 VR 边界先验（用于镜头滚动对齐与主角色框防跳/补全）。"""

    world_x: float
    feet_y: float
    vr_left: float
    vr_right: float
    vr_top: float
    vr_bottom: float
    camera_offset_x: float | None = None
    camera_offset_y: float | None = None


DEFAULT_CAMERA_DEADZONE_HALF_X = 72.0
DEFAULT_CAMERA_DEADZONE_HALF_Y = 32.0
DEFAULT_CAMERA_SPRING_K = 3.6
DEFAULT_CAMERA_STEADY_OFFSET_X = 120.0
DEFAULT_ONLINE_CAM_EMA_ALPHA = 0.35
DEFAULT_ONLINE_CAM_OFF_Y_ALPHA = 0.25


def compute_camera_top_left(
    world_x: float,
    feet_y: float,
    vr_left: float,
    vr_right: float,
    vr_top: float,
    vr_bottom: float,
    fw: int | float,
    fh: int | float,
    camera_offset: tuple[float, float] = (0.0, 0.0),
    prev_cam_x: float | None = None,
    dt: float | None = None,
    deadzone_half_x: float = DEFAULT_CAMERA_DEADZONE_HALF_X,
    spring_k: float | None = DEFAULT_CAMERA_SPRING_K,
    prev_cam_y: float | None = None,
    deadzone_half_y: float = DEFAULT_CAMERA_DEADZONE_HALF_Y,
    spring_k_y: float | None = None,
) -> tuple[float, float]:
    """根据 `(world_x, feet_y)` 与地图 VR 边界计算镜头左上角 `(cam_x, cam_y)`。

    - 无历史帧（`prev_cam_x is None`）时采用静态居中 + VR clamp；
    - 有历史帧时采用实测最优水平镜头模型：**内死区（默认 `±72px`）+ 一阶阻尼弹簧（默认 `k = 3.6 /s`，
      正常移速稳态偏移约 `±120px`）+ VR clamp**；
    - 垂直轴提供 `prev_cam_y` 时结合在线锚定与死区阻尼平滑跟随，避免丢框瞬间硬切 `fh * 0.5` 上飘；
    - 若某轴 VR 跨度不大于画面尺寸，则沿该轴居中锁定。
    """
    fw_f = max(1.0, float(fw))
    fh_f = max(1.0, float(fh))
    off_x, off_y = float(camera_offset[0]), float(camera_offset[1])
    v_left, v_right = (
        (float(vr_left), float(vr_right))
        if float(vr_left) <= float(vr_right)
        else (float(vr_right), float(vr_left))
    )
    v_top, v_bottom = (
        (float(vr_top), float(vr_bottom))
        if float(vr_top) <= float(vr_bottom)
        else (float(vr_bottom), float(vr_top))
    )

    vr_w = v_right - v_left
    vr_h = v_bottom - v_top

    raw_cam_x = float(world_x) - fw_f * 0.5 + off_x
    raw_cam_y = float(feet_y) - fh_f * 0.5 + off_y

    if vr_w <= fw_f:
        cam_x = (v_left + v_right - fw_f) * 0.5
    elif prev_cam_x is None:
        cam_x = max(v_left, min(v_right - fw_f, raw_cam_x))
    else:
        dz_x = max(0.0, float(deadzone_half_x))
        low_cam_x = raw_cam_x - dz_x
        high_cam_x = raw_cam_x + dz_x
        prev_x = float(prev_cam_x)
        if prev_x < low_cam_x:
            target_x = low_cam_x
        elif prev_x > high_cam_x:
            target_x = high_cam_x
        else:
            target_x = prev_x
        if spring_k is None or dt is None:
            cam_x = target_x
        else:
            dt_f = max(0.0, float(dt))
            k_f = max(0.0, float(spring_k))
            alpha = 1.0 - math.exp(-k_f * dt_f) if (dt_f > 0.0 and k_f > 0.0) else 0.0
            cam_x = prev_x + alpha * (target_x - prev_x)
        cam_x = max(v_left, min(v_right - fw_f, cam_x))

    if vr_h <= fh_f:
        cam_y = (v_top + v_bottom - fh_f) * 0.5
    elif prev_cam_y is None:
        cam_y = max(v_top, min(v_bottom - fh_f, raw_cam_y))
    else:
        dz_y = max(0.0, float(deadzone_half_y))
        low_cam_y = raw_cam_y - dz_y
        high_cam_y = raw_cam_y + dz_y
        prev_y = float(prev_cam_y)
        if prev_y < low_cam_y:
            target_y = low_cam_y
        elif prev_y > high_cam_y:
            target_y = high_cam_y
        else:
            target_y = prev_y
        eff_ky = spring_k if spring_k_y is None else spring_k_y
        if eff_ky is None or dt is None:
            cam_y = target_y
        else:
            dt_f = max(0.0, float(dt))
            k_f = max(0.0, float(eff_ky))
            alpha_y = 1.0 - math.exp(-k_f * dt_f) if (dt_f > 0.0 and k_f > 0.0) else 0.0
            cam_y = prev_y + alpha_y * (target_y - prev_y)
        cam_y = max(v_top, min(v_bottom - fh_f, cam_y))

    return (cam_x, cam_y)


def predict_player_screen_pos(
    world_x: float,
    feet_y: float,
    vr_left: float,
    vr_right: float,
    vr_top: float,
    vr_bottom: float,
    fw: int | float,
    fh: int | float,
    camera_offset: tuple[float, float] = (0.0, 0.0),
    prev_cam_x: float | None = None,
    dt: float | None = None,
    deadzone_half_x: float = DEFAULT_CAMERA_DEADZONE_HALF_X,
    spring_k: float | None = DEFAULT_CAMERA_SPRING_K,
    prev_cam_y: float | None = None,
    deadzone_half_y: float = DEFAULT_CAMERA_DEADZONE_HALF_Y,
    spring_k_y: float | None = None,
) -> tuple[float, float, float, float]:
    """根据小地图世界坐标与 VR 边界推算角色屏幕先验坐标 `(pred_sx, pred_sy, cam_x, cam_y)`。"""
    cam_x, cam_y = compute_camera_top_left(
        world_x=world_x,
        feet_y=feet_y,
        vr_left=vr_left,
        vr_right=vr_right,
        vr_top=vr_top,
        vr_bottom=vr_bottom,
        fw=fw,
        fh=fh,
        camera_offset=camera_offset,
        prev_cam_x=prev_cam_x,
        dt=dt,
        deadzone_half_x=deadzone_half_x,
        spring_k=spring_k,
        prev_cam_y=prev_cam_y,
        deadzone_half_y=deadzone_half_y,
        spring_k_y=spring_k_y,
    )
    pred_sx = float(world_x) - cam_x
    pred_sy = float(feet_y) - cam_y
    return (pred_sx, pred_sy, cam_x, cam_y)


DEFAULT_PLAYER_SAFE_HALF_W = 140.0
DEFAULT_PLAYER_SAFE_HALF_H = 140.0


def compute_player_safe_zone(
    base_sx: float,
    base_sy: float,
    fw: int | float,
    fh: int | float,
    half_w: float = DEFAULT_PLAYER_SAFE_HALF_W,
    half_h: float = DEFAULT_PLAYER_SAFE_HALF_H,
) -> tuple[float, float, float, float]:
    """以小地图黄点反推基准位置 `(base_sx, base_sy)` 为中心构建宽松安全区域 `(x0, y0, x1, y1)`。"""
    hw = max(1.0, float(half_w))
    hh = max(1.0, float(half_h))
    x0 = float(base_sx) - hw
    y0 = float(base_sy) - hh
    x1 = float(base_sx) + hw
    y1 = float(base_sy) + hh
    fw_f = float(fw)
    fh_f = float(fh)
    if fw_f > 0.0:
        x0 = max(0.0, min(fw_f, x0))
        x1 = max(x0, min(fw_f, x1))
    if fh_f > 0.0:
        y0 = max(0.0, min(fh_f, y0))
        y1 = max(y0, min(fh_f, y1))
    return (x0, y0, x1, y1)


def _in_safe_zone(det: Detection, safe_zone: tuple[float, float, float, float]) -> bool:
    x0, y0, x1, y1 = safe_zone
    return (x0 <= float(det.cx) <= x1) and (y0 <= float(det.bottom) <= y1)


def _make_prior_player_box(
    base_sx: float,
    base_sy: float,
    fw: int | float,
    fh: int | float,
    last_size: tuple[float, float],
    last_facing: str,
) -> Detection:
    bw = max(16.0, float(last_size[0]))
    bh = max(24.0, float(last_size[1]))
    bx = float(base_sx) - bw * 0.5
    by = float(base_sy) - bh
    fw_f = float(fw)
    fh_f = float(fh)
    if fw_f > 0.0:
        bx = max(0.0, min(max(0.0, fw_f - bw), bx))
    if fh_f > 0.0:
        by = max(0.0, min(max(0.0, fh_f - bh), by))
    pose = str(last_facing or "").strip().lower()
    group = f"player_{pose}" if pose in ("left", "right", "center") else "player"
    return Detection(
        cls=-1,
        score=0.0,
        x=bx,
        y=by,
        w=bw,
        h=bh,
        name="player_prior",
        group=group,
    )


def stabilize_player_box(
    player: Detection | None,
    pred_sx: float = 0.0,
    pred_sy: float = 0.0,
    fw: int | float = 0.0,
    fh: int | float = 0.0,
    last_size: tuple[float, float] = (52.0, 76.0),
    last_facing: str = UNKNOWN,
    max_dist: float = 120.0,
    fill_missing: bool = True,
    last_player: Detection | None = None,
    candidates: list[Detection] | None = None,
    safe_half_w: float = DEFAULT_PLAYER_SAFE_HALF_W,
    safe_half_h: float = DEFAULT_PLAYER_SAFE_HALF_H,
    has_prior: bool | None = None,
) -> tuple[Detection | None, bool, bool]:
    """主角色框安全区过滤与兜底稳定器。

    1. 有小地图黄点先验 `(pred_sx, pred_sy)` 时，构建安全区（默认左右 ±140px、上下 ±140px），
       仅保留落入安全区内的 YOLO `player` 框，过滤屏幕其他位置的其他玩家干扰；
       安全区内若有多个候选，优先选离上一帧自己（或安全区中心）最近的框；
    2. 安全区内未检出主角色框（如被特效遮挡）时，若上一帧已知角色框仍在安全区内则沿用，
       否则用 `(pred_sx, pred_sy)` 合成兜底框，保证角色框全程跟住不丢失；
    3. 无小地图先验时，优先沿用 YOLO 检出，丢框时按 `last_player` 短时原位保持。

    返回 `(stabilized_player, was_filtered, was_filled)`。
    """
    _ = max_dist
    pool: list[Detection] = []
    if candidates:
        pool.extend(d for d in candidates if d is not None)
    if player is not None and not any(d is player for d in pool):
        pool.append(player)

    if has_prior is None:
        use_prior = (float(fw) > 0.0 and float(fh) > 0.0) and (
            float(pred_sx) != 0.0 or float(pred_sy) != 0.0
        )
    else:
        use_prior = bool(has_prior)

    if use_prior:
        safe_zone = compute_player_safe_zone(
            pred_sx,
            pred_sy,
            fw,
            fh,
            half_w=safe_half_w,
            half_h=safe_half_h,
        )
        in_zone = [d for d in pool if _in_safe_zone(d, safe_zone)]
        was_filtered = len(in_zone) < len(pool)
        if in_zone:
            if len(in_zone) == 1:
                chosen = in_zone[0]
            else:
                if last_player is not None and _in_safe_zone(last_player, safe_zone):
                    anchor_x, anchor_y = float(last_player.cx), float(last_player.bottom)
                else:
                    anchor_x, anchor_y = float(pred_sx), float(pred_sy)
                chosen = min(
                    in_zone,
                    key=lambda d: math.hypot(float(d.cx) - anchor_x, float(d.bottom) - anchor_y),
                )
            return (chosen, was_filtered, False)

        if fill_missing:
            if last_player is not None and _in_safe_zone(last_player, safe_zone):
                return (_offset_detection(last_player, 0.0, 0.0), was_filtered, True)
            fallback = _make_prior_player_box(
                pred_sx,
                pred_sy,
                fw,
                fh,
                last_size=last_size,
                last_facing=last_facing,
            )
            return (fallback, was_filtered, True)
        return (None, was_filtered, False)

    if pool:
        if len(pool) == 1:
            return (pool[0], False, False)
        if last_player is not None:
            chosen = min(
                pool,
                key=lambda d: math.hypot(
                    float(d.cx) - float(last_player.cx),
                    float(d.bottom) - float(last_player.bottom),
                ),
            )
        else:
            chosen = max(pool, key=lambda d: float(d.score))
        return (chosen, False, False)

    if fill_missing and last_player is not None:
        return (_offset_detection(last_player, 0.0, 0.0), False, True)

    return (None, False, False)


DEFAULT_COMBAT_ROI_HALF_W = 500
DEFAULT_COMBAT_ROI_UP_H = 200
DEFAULT_COMBAT_ROI_DOWN_H = 100
DEFAULT_YOLO_ROI_INTERVAL_S = 1.0 / 15.0
DEFAULT_YOLO_FULL_INTERVAL_S = 1.0 / 5.0
DEFAULT_PLAYER_HOLD_TTL_S = 0.4
DEFAULT_PLAYER_STATIONARY_HOLD_TTL_S = 1.5
DEFAULT_PLAYER_STATIONARY_DIST_PX = 24.0
DEFAULT_BOX_DEADZONE_PX = 4.0


def compute_combat_roi(
    px: float,
    py: float,
    fw: int,
    fh: int,
    half_w: int = DEFAULT_COMBAT_ROI_HALF_W,
    up_h: int = DEFAULT_COMBAT_ROI_UP_H,
    down_h: int = DEFAULT_COMBAT_ROI_DOWN_H,
) -> tuple[int, int, int, int] | None:
    """以角色屏幕位置 `(px, py)` 为中心构建打怪 ROI `(x, y, w, h)` 并自动 clamp 到画面边界。

    范围：左右各 `half_w`（默认 500px，总宽 <= 1000px）、上方 `up_h`（默认 200px）、下方 `down_h`（默认 100px）。
    """
    fw_i = int(fw)
    fh_i = int(fh)
    if fw_i <= 0 or fh_i <= 0:
        return None
    hw = max(1, int(half_w))
    uh = max(1, int(up_h))
    dh = max(1, int(down_h))
    x0 = max(0, min(fw_i - 1, lround_int(float(px) - hw)))
    x1 = max(x0, min(fw_i, lround_int(float(px) + hw)))
    y0 = max(0, min(fh_i - 1, lround_int(float(py) - uh)))
    y1 = max(y0, min(fh_i, lround_int(float(py) + dh)))
    w = x1 - x0
    h = y1 - y0
    if w <= 0 or h <= 0:
        return None
    return (x0, y0, w, h)


def _point_in_rect(cx: float, cy: float, rect: tuple[int, int, int, int]) -> bool:
    rx, ry, rw, rh = rect
    return (rx <= float(cx) <= rx + rw) and (ry <= float(cy) <= ry + rh)


def _translate_exclude_rects(
    exclude_rects: list[tuple[int, int, int, int]],
    rx: int,
    ry: int,
    rw: int,
    rh: int,
) -> list[tuple[int, int, int, int]]:
    out: list[tuple[int, int, int, int]] = []
    for ex, ey, ew, eh in exclude_rects:
        if ew <= 0 or eh <= 0:
            continue
        ix0 = max(rx, int(ex))
        iy0 = max(ry, int(ey))
        ix1 = min(rx + rw, int(ex + ew))
        iy1 = min(ry + rh, int(ey + eh))
        if ix1 > ix0 and iy1 > iy0:
            out.append((ix0 - rx, iy0 - ry, ix1 - ix0, iy1 - iy0))
    return out


def _copy_det_with_box(det: Detection, x: float, y: float, w: float, h: float) -> Detection:
    return Detection(
        cls=det.cls,
        score=det.score,
        x=float(x),
        y=float(y),
        w=float(w),
        h=float(h),
        name=det.name,
        group=det.group,
        player_scores=dict(det.player_scores),
        player_cls_scores=dict(det.player_cls_scores),
        hp_bar_locked=det.hp_bar_locked,
        hp_ratio=det.hp_ratio,
    )


def stabilize_boxes_deadzone(
    curr: list[Detection],
    prev: list[Detection],
    deadzone_px: float = DEFAULT_BOX_DEADZONE_PX,
) -> list[Detection]:
    """轻量框坐标防抖：同类别且中心距离与宽高变化均 <= deadzone_px 时沿用上一帧坐标。"""
    dz = float(deadzone_px)
    if dz <= 0.0 or not curr or not prev:
        return list(curr)
    used: set[int] = set()
    out: list[Detection] = []
    for det in curr:
        best_idx = -1
        best_dist = dz + 1.0
        for idx, p in enumerate(prev):
            if idx in used or p.cls != det.cls:
                continue
            if abs(det.w - p.w) > dz or abs(det.h - p.h) > dz:
                continue
            dist = math.hypot(det.cx - p.cx, det.cy - p.cy)
            if dist <= dz and dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx >= 0:
            used.add(best_idx)
            p = prev[best_idx]
            out.append(_copy_det_with_box(det, p.x, p.y, p.w, p.h))
        else:
            out.append(det)
    return out


def _offset_detection(det: Detection, dx: float, dy: float) -> Detection:
    return Detection(
        cls=det.cls,
        score=det.score,
        x=det.x + dx,
        y=det.y + dy,
        w=det.w,
        h=det.h,
        name=det.name,
        group=det.group,
        player_scores=dict(det.player_scores),
        player_cls_scores=dict(det.player_cls_scores),
        hp_bar_locked=det.hp_bar_locked,
        hp_ratio=det.hp_ratio,
    )


def _extract_players(grouped: GroupedDetections | None) -> list[Detection]:
    if grouped is None:
        return []
    if grouped.players:
        return list(grouped.players)
    if grouped.all_detections:
        found = [d for d in grouped.all_detections if d.is_player]
        if found:
            return found
    if grouped.player is not None:
        return [grouped.player]
    return []


def _offset_grouped(grouped: GroupedDetections, dx: float, dy: float) -> GroupedDetections:
    if dx == 0.0 and dy == 0.0:
        return grouped
    return GroupedDetections(
        live_mobs=[_offset_detection(d, dx, dy) for d in grouped.live_mobs],
        dying_mobs=[_offset_detection(d, dx, dy) for d in grouped.dying_mobs],
        drops=[_offset_detection(d, dx, dy) for d in grouped.drops],
        player=_offset_detection(grouped.player, dx, dy) if grouped.player is not None else None,
        players=[_offset_detection(d, dx, dy) for d in grouped.players],
        others=[_offset_detection(d, dx, dy) for d in grouped.others],
        all_detections=[_offset_detection(d, dx, dy) for d in grouped.all_detections],
    )


@dataclass
class VisionSnapshot:
    """混合视觉管线每帧输出快照。"""

    live_mobs: list[Detection] = field(default_factory=list)
    dying_mobs: list[Detection] = field(default_factory=list)
    drops: list[Detection] = field(default_factory=list)
    player: Detection | None = None
    mob_hp_bars: list[MobHpBar] = field(default_factory=list)
    facing: str = UNKNOWN
    camera_dx: float = 0.0
    camera_dy: float = 0.0
    fps: float = 0.0
    yolo_fps: float = 0.0
    yolo_roi_fps: float = 0.0
    yolo_full_fps: float = 0.0
    combat_roi: tuple[int, int, int, int] | None = None
    mobs_source: str = "none"
    keyframe_seq: int = 0
    paused: bool = False
    timestamp: float = 0.0

    @property
    def facing_dir(self) -> int | None:
        f = str(self.facing or "").strip().lower()
        if f == "left":
            return -1
        if f == "right":
            return 1
        return None


def draw_overlay(
    frame: np.ndarray | None,
    snap: VisionSnapshot,
    show_labels: bool = True,
    exclude_rects: list[tuple[int, int, int, int]] | None = None,
    in_place: bool = False,
    facing_dir: int | None = None,
) -> np.ndarray | None:
    """在画面副本（或原地）绘制检测框、朝向与相机偏移调试叠加层。"""
    if frame is None or getattr(frame, "size", 0) == 0:
        return frame
    canvas = frame if in_place else frame.copy()
    fh, fw = canvas.shape[:2]

    if exclude_rects:
        for rx, ry, rw, rh in exclude_rects:
            if rw <= 0 or rh <= 0:
                continue
            x0 = max(0, int(rx))
            y0 = max(0, int(ry))
            x1 = min(fw - 1, int(rx + rw))
            y1 = min(fh - 1, int(ry + rh))
            cv2.rectangle(canvas, (x0, y0), (x1, y1), (180, 120, 40), 1)

    combat_roi = getattr(snap, "combat_roi", None)
    if combat_roi is not None and len(combat_roi) == 4:
        crx, cry, crw, crh = combat_roi
        if crw > 0 and crh > 0:
            cx0 = max(0, min(fw - 1, int(crx)))
            cy0 = max(0, min(fh - 1, int(cry)))
            cx1 = max(cx0, min(fw - 1, int(crx + crw - 1)))
            cy1 = max(cy0, min(fh - 1, int(cry + crh - 1)))
            # 淡蓝色/青色细框 BGR (255, 210, 120), 1px
            cv2.rectangle(canvas, (cx0, cy0), (cx1, cy1), (255, 210, 120), 1)
            if show_labels:
                cv2.putText(
                    canvas,
                    "COMBAT ROI",
                    (cx0 + 4, max(12, cy0 + 13)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 210, 120),
                    1,
                    cv2.LINE_AA,
                )

    def _draw_box(det: Detection, color: tuple[int, int, int], tag: str) -> None:
        x0 = max(0, min(fw - 1, lround_int(det.x)))
        y0 = max(0, min(fh - 1, lround_int(det.y)))
        x1 = max(0, min(fw - 1, lround_int(det.x + det.w)))
        y1 = max(0, min(fh - 1, lround_int(det.y + det.h)))
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)
        if show_labels:
            label = f"{tag} {det.score:.2f}"
            cv2.putText(
                canvas,
                label,
                (x0, max(12, y0 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

    for d in snap.dying_mobs:
        _draw_box(d, (140, 140, 140), d.name or "dying")
    for d in snap.drops:
        _draw_box(d, (0, 220, 255), d.name or "drop")
    for d in snap.live_mobs:
        if getattr(d, "hp_bar_locked", False):
            _draw_box(d, (0, 140, 255), f"{d.name or 'mob'}[HP]")
        else:
            _draw_box(d, (40, 220, 60), d.name or "mob")
    for bar in getattr(snap, "mob_hp_bars", ()) or ():
        bx0 = max(0, min(fw - 1, lround_int(bar.x)))
        by0 = max(0, min(fh - 1, lround_int(bar.y)))
        bx1 = max(0, min(fw - 1, lround_int(bar.x + bar.w)))
        by1 = max(0, min(fh - 1, lround_int(bar.y + bar.h)))
        cv2.rectangle(canvas, (bx0, by0), (bx1, by1), (0, 165, 255), 1)

    eff_facing = (
        "left"
        if facing_dir == -1
        else ("right" if facing_dir == 1 else snap.facing)
    )

    if snap.player is not None:
        _draw_box(snap.player, (255, 220, 0), f"player:{eff_facing}")
        cx = lround_int(snap.player.cx)
        cy = lround_int(snap.player.cy)
        if eff_facing == "left":
            cv2.arrowedLine(canvas, (cx, cy), (max(0, cx - 28), cy), (255, 220, 0), 2, tipLength=0.35)
        elif eff_facing == "right":
            cv2.arrowedLine(canvas, (cx, cy), (min(fw - 1, cx + 28), cy), (255, 220, 0), 2, tipLength=0.35)

    if show_labels:
        hud_txt = (
            f"FPS:{snap.fps:.1f} YOLO:{snap.yolo_fps:.1f} "
            f"(R:{snap.yolo_roi_fps:.1f}/F:{snap.yolo_full_fps:.1f}) "
            f"facing:{eff_facing} cam:({snap.camera_dx:+.1f},{snap.camera_dy:+.1f})"
        )
        if snap.paused:
            hud_txt += " [PAUSED]"
        cv2.putText(
            canvas,
            hud_txt,
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


class HybridVisionPipeline:
    """分层异步 YOLO（打怪 ROI 15 FPS + 全屏 1 FPS）与可选轻量 CV 桥接视觉管线。"""

    def __init__(
        self,
        detector: YoloDetector | None = None,
        cv_tracker: MultiTargetCvTracker | None = None,
        facing_detector: FacingDetector | None = None,
        target_fps: float = 15.0,
        cap_fps_30: bool = True,
        yolo_interval_s: float | None = None,
        yolo_roi_interval_s: float | None = None,
        yolo_full_interval_s: float | None = None,
        combat_roi_half_w: int = DEFAULT_COMBAT_ROI_HALF_W,
        combat_roi_up_h: int = DEFAULT_COMBAT_ROI_UP_H,
        combat_roi_down_h: int = DEFAULT_COMBAT_ROI_DOWN_H,
        enable_cv_bridge: bool | None = None,
        show_box_labels: bool = True,
        exclude_rects: list[tuple[int, int, int, int]] | None = None,
        async_yolo: bool = True,
        auto_start: bool = True,
        camera_offset: tuple[float, float] = (0.0, 0.0),
        camera_deadzone_half_x: float = DEFAULT_CAMERA_DEADZONE_HALF_X,
        camera_spring_k: float = DEFAULT_CAMERA_SPRING_K,
        player_prior_max_dist: float = 120.0,
        player_safe_half_w: float = DEFAULT_PLAYER_SAFE_HALF_W,
        player_safe_half_h: float = DEFAULT_PLAYER_SAFE_HALF_H,
        player_hold_ttl_s: float = DEFAULT_PLAYER_HOLD_TTL_S,
        player_stationary_hold_ttl_s: float = DEFAULT_PLAYER_STATIONARY_HOLD_TTL_S,
        player_stationary_dist_px: float = DEFAULT_PLAYER_STATIONARY_DIST_PX,
        mob_hp_tracker: MobHpTracker | None = None,
        enable_mob_hp_tracker: bool = True,
        box_deadzone_px: float = DEFAULT_BOX_DEADZONE_PX,
    ) -> None:
        cv2.setNumThreads(1)
        self.detector = detector or YoloDetector()
        self.cv_tracker = cv_tracker or MultiTargetCvTracker()
        self.facing_detector = facing_detector or FacingDetector(
            class_groups=self.detector.class_groups
        )
        self.mob_hp_tracker = mob_hp_tracker or MobHpTracker()
        self.enable_mob_hp_tracker = bool(enable_mob_hp_tracker)
        self.target_fps = max(1.0, float(target_fps))
        self.cap_fps_30 = bool(cap_fps_30)
        self.async_yolo = bool(async_yolo)

        if yolo_roi_interval_s is not None:
            self.yolo_roi_interval_s = max(0.0, float(yolo_roi_interval_s))
        elif yolo_interval_s is not None:
            self.yolo_roi_interval_s = max(0.0, float(yolo_interval_s))
        else:
            self.yolo_roi_interval_s = DEFAULT_YOLO_ROI_INTERVAL_S

        if yolo_full_interval_s is not None:
            self.yolo_full_interval_s = max(0.0, float(yolo_full_interval_s))
        elif yolo_interval_s is not None and yolo_roi_interval_s is None and not self.async_yolo:
            self.yolo_full_interval_s = max(0.0, float(yolo_interval_s))
        else:
            self.yolo_full_interval_s = DEFAULT_YOLO_FULL_INTERVAL_S

        self.yolo_interval_s = self.yolo_roi_interval_s
        self.combat_roi_half_w = max(1, int(combat_roi_half_w))
        self.combat_roi_up_h = max(1, int(combat_roi_up_h))
        self.combat_roi_down_h = max(1, int(combat_roi_down_h))
        self.enable_cv_bridge = (not self.async_yolo) if enable_cv_bridge is None else bool(enable_cv_bridge)
        self.show_box_labels = bool(show_box_labels)
        self.exclude_rects: list[tuple[int, int, int, int]] = list(exclude_rects or [])
        self._auto_start = bool(auto_start)
        self.camera_offset: tuple[float, float] = (
            float(camera_offset[0]),
            float(camera_offset[1]),
        )
        self.camera_deadzone_half_x: float = max(0.0, float(camera_deadzone_half_x))
        self.camera_spring_k: float = max(0.0, float(camera_spring_k))
        self._cam_x: float | None = None
        self._cam_y: float | None = None
        self._cam_ts: float = -1e9
        self._cam_last_wx: float | None = None
        self._cam_vr_bounds: tuple[float, float, float, float] | None = None
        self._cam_anchored_by_yolo: bool = False
        self._online_cam_off_y: float | None = None
        self._last_yolo_world_xy: tuple[float, float] | None = None
        self.player_prior_max_dist: float = max(10.0, float(player_prior_max_dist))
        self.player_safe_half_w: float = max(20.0, float(player_safe_half_w))
        self.player_safe_half_h: float = max(20.0, float(player_safe_half_h))
        self.player_hold_ttl_s: float = max(0.0, float(player_hold_ttl_s))
        self.player_stationary_hold_ttl_s: float = max(
            self.player_hold_ttl_s, float(player_stationary_hold_ttl_s)
        )
        self.player_stationary_dist_px: float = max(0.0, float(player_stationary_dist_px))
        self.box_deadzone_px: float = max(0.0, float(box_deadzone_px))
        self._last_player_size: tuple[float, float] = (52.0, 76.0)
        self._last_player_det: Detection | None = None
        self._last_player_ts: float = -1e9
        self._dz_live_mobs: list[Detection] = []
        self._dz_dying_mobs: list[Detection] = []
        self._dz_drops: list[Detection] = []
        self._dz_player: Detection | None = None

        self._paused = threading.Event()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._manually_stopped = False

        self._pending_job: tuple[
            str,
            tuple[int, int, int, int] | None,
            np.ndarray,
            np.ndarray | None,
            list[tuple[int, int, int, int]],
            float,
            int,
        ] | None = None
        self._yolo_busy = False
        self._latest_result: tuple[
            int,
            str,
            tuple[int, int, int, int] | None,
            np.ndarray | None,
            GroupedDetections,
            float,
        ] | None = None
        self._submitted_seq = 0
        self._consumed_seq = 0
        self._last_yolo_submit_t = -1e9
        self._last_roi_yolo_t = -1e9
        self._last_full_yolo_t = -1e9
        self._roi_grouped: GroupedDetections | None = None
        self._roi_stamp = -1e9
        self._roi_last_rect: tuple[int, int, int, int] | None = None
        self._full_grouped: GroupedDetections | None = None
        self._full_stamp = -1e9
        self._last_hp_bar_t = -1e9
        self._last_hp_bars: list[MobHpBar] = []

        self._frame_idx = 0
        self._dying_cache: list[Detection] = []
        self._dying_stamp = 0.0
        self._frame_times: deque[float] = deque(maxlen=40)
        self._yolo_times: deque[float] = deque(maxlen=20)
        self._yolo_roi_times: deque[float] = deque(maxlen=20)
        self._yolo_full_times: deque[float] = deque(maxlen=10)
        self._last_snap = VisionSnapshot()

    @classmethod
    def from_config(
        cls,
        cfg: dict[str, Any],
        detector: YoloDetector | None = None,
        exclude_rects: list[tuple[int, int, int, int]] | None = None,
        async_yolo: bool = True,
    ) -> "HybridVisionPipeline":
        vis = dict(cfg.get("vision") or {})
        det = detector or YoloDetector.from_config(cfg)
        raw_cam_off = vis.get("camera_offset")
        cam_off = (
            (float(raw_cam_off[0]), float(raw_cam_off[1]))
            if isinstance(raw_cam_off, (list, tuple)) and len(raw_cam_off) >= 2
            else (0.0, 0.0)
        )
        roi_interval = (
            float(vis["yolo_roi_interval_s"])
            if "yolo_roi_interval_s" in vis
            else (float(vis["yolo_interval_s"]) if "yolo_interval_s" in vis else DEFAULT_YOLO_ROI_INTERVAL_S)
        )
        return cls(
            detector=det,
            target_fps=float(vis.get("target_fps", 15.0)),
            cap_fps_30=bool(vis.get("cap_fps_30", True)),
            yolo_roi_interval_s=roi_interval,
            yolo_full_interval_s=float(vis.get("yolo_full_interval_s", DEFAULT_YOLO_FULL_INTERVAL_S)),
            combat_roi_half_w=int(vis.get("combat_roi_half_w", DEFAULT_COMBAT_ROI_HALF_W)),
            combat_roi_up_h=int(vis.get("combat_roi_up_h", DEFAULT_COMBAT_ROI_UP_H)),
            combat_roi_down_h=int(vis.get("combat_roi_down_h", DEFAULT_COMBAT_ROI_DOWN_H)),
            enable_cv_bridge=bool(vis.get("enable_cv_bridge", False)),
            show_box_labels=bool(vis.get("show_box_labels", True)),
            exclude_rects=exclude_rects,
            async_yolo=async_yolo,
            camera_offset=cam_off,
            camera_deadzone_half_x=float(
                vis.get("camera_deadzone_half_x", DEFAULT_CAMERA_DEADZONE_HALF_X)
            ),
            camera_spring_k=float(vis.get("camera_spring_k", DEFAULT_CAMERA_SPRING_K)),
            player_prior_max_dist=float(vis.get("player_prior_max_dist", 120.0)),
            player_safe_half_w=float(vis.get("player_safe_half_w", DEFAULT_PLAYER_SAFE_HALF_W)),
            player_safe_half_h=float(vis.get("player_safe_half_h", DEFAULT_PLAYER_SAFE_HALF_H)),
            player_hold_ttl_s=float(vis.get("player_hold_ttl_s", DEFAULT_PLAYER_HOLD_TTL_S)),
            enable_mob_hp_tracker=bool(vis.get("enable_mob_hp_tracker", True)),
            box_deadzone_px=float(vis.get("box_deadzone_px", DEFAULT_BOX_DEADZONE_PX)),
        )

    @property
    def effective_target_fps(self) -> float:
        return min(self.target_fps, 30.0) if self.cap_fps_30 else self.target_fps

    def set_options(
        self,
        target_fps: float | None = None,
        cap_fps_30: bool | None = None,
        show_box_labels: bool | None = None,
        yolo_interval_s: float | None = None,
        yolo_roi_interval_s: float | None = None,
        yolo_full_interval_s: float | None = None,
        enable_cv_bridge: bool | None = None,
    ) -> None:
        """实时更新帧率上限、分层采样间隔与叠加显示选项。"""
        if target_fps is not None:
            self.target_fps = max(1.0, float(target_fps))
        if cap_fps_30 is not None:
            self.cap_fps_30 = bool(cap_fps_30)
        if show_box_labels is not None:
            self.show_box_labels = bool(show_box_labels)
        if yolo_roi_interval_s is not None:
            self.yolo_roi_interval_s = max(0.0, float(yolo_roi_interval_s))
            self.yolo_interval_s = self.yolo_roi_interval_s
        elif yolo_interval_s is not None:
            self.yolo_roi_interval_s = max(0.0, float(yolo_interval_s))
            self.yolo_interval_s = self.yolo_roi_interval_s
        if yolo_full_interval_s is not None:
            self.yolo_full_interval_s = max(0.0, float(yolo_full_interval_s))
        if enable_cv_bridge is not None:
            self.enable_cv_bridge = bool(enable_cv_bridge)

    def is_paused(self) -> bool:
        return self._paused.is_set()

    def set_paused(self, paused: bool) -> None:
        """暂停或恢复视觉管线；暂停时停止投递 YOLO 并清空过时状态。"""
        was_paused = self._paused.is_set()
        if paused:
            self._paused.set()
            with self._lock:
                self._pending_job = None
        else:
            self._paused.clear()
            if was_paused:
                self.reset_transient()

    def reset_transient(self) -> None:
        """恢复运行时重置瞬态 CV 模板与分层关键帧缓存。"""
        with self._lock:
            self._pending_job = None
            self._latest_result = None
            self._last_yolo_submit_t = -1e9
            self._last_roi_yolo_t = -1e9
            self._last_full_yolo_t = -1e9
            self._roi_grouped = None
            self._roi_stamp = -1e9
            self._roi_last_rect = None
            self._full_grouped = None
            self._full_stamp = -1e9
            self._last_hp_bar_t = -1e9
            self._last_hp_bars = []
            self._dying_cache = []
            self._last_player_ts = -1e9
            self._dz_live_mobs = []
            self._dz_dying_mobs = []
            self._dz_drops = []
            self._dz_player = None
            self._cam_x = None
            self._cam_y = None
            self._cam_ts = -1e9
            self._cam_last_wx = None
            self._cam_vr_bounds = None
            self._cam_anchored_by_yolo = False
            self._online_cam_off_y = None
            self._last_yolo_world_xy = None
        self.cv_tracker.reset()
        self.mob_hp_tracker.reset()

    def reset(self) -> None:
        self.reset_transient()
        self.facing_detector.reset()
        self._frame_times.clear()
        self._yolo_times.clear()
        self._yolo_roi_times.clear()
        self._yolo_full_times.clear()
        self._last_player_size = (52.0, 76.0)
        self._last_player_det = None
        self._last_player_ts = -1e9
        self._last_snap = VisionSnapshot()

    def start(self) -> bool:
        """启动后台异步 YOLO 推理线程（幂等）。"""
        if not self.async_yolo:
            return True
        if self._thread is not None and self._thread.is_alive():
            return True
        self._stop.clear()
        self._manually_stopped = False
        self._thread = threading.Thread(
            target=self._yolo_loop,
            name="vision-yolo-bg",
            daemon=True,
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        """停止后台 YOLO 线程并等待回收。"""
        self._manually_stopped = True
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self._lock:
            self._pending_job = None

    def _run_detector_for_mode(
        self,
        frame_bgr: np.ndarray,
        excl: list[tuple[int, int, int, int]],
        mode: str,
        roi_rect: tuple[int, int, int, int] | None,
    ) -> GroupedDetections:
        fh, fw = frame_bgr.shape[:2]
        if mode == "roi" and roi_rect is not None:
            rx, ry, rw, rh = roi_rect
            if rx == 0 and ry == 0 and rw == fw and rh == fh:
                return self.detector.detect_grouped(frame_bgr, exclude=excl)
            crop = frame_bgr[ry : ry + rh, rx : rx + rw]
            local_excl = _translate_exclude_rects(excl, rx, ry, rw, rh)
            grouped_local = self.detector.detect_grouped(crop, exclude=local_excl)
            return _offset_grouped(grouped_local, float(rx), float(ry))
        return self.detector.detect_grouped(frame_bgr, exclude=excl)

    def _yolo_loop(self) -> None:
        cv2.setNumThreads(1)
        while not self._stop.is_set():
            if not self._wake.wait(0.05):
                continue
            self._wake.clear()
            while not self._stop.is_set():
                with self._lock:
                    job = self._pending_job
                    self._pending_job = None
                    if job is None:
                        self._yolo_busy = False
                        break
                    self._yolo_busy = True
                if self._paused.is_set():
                    with self._lock:
                        self._yolo_busy = False
                    break

                mode, roi_rect, crop_bgr, frame_gray, local_excl, ts, seq = job
                try:
                    grouped_local = self.detector.detect_grouped(crop_bgr, exclude=local_excl)
                    if mode == "roi" and roi_rect is not None:
                        grouped = _offset_grouped(grouped_local, float(roi_rect[0]), float(roi_rect[1]))
                    else:
                        grouped = grouped_local
                except Exception as exc:  # noqa: BLE001
                    log.warning("后台 YOLO 推理异常 (%s): %s", mode, exc)
                    grouped = GroupedDetections()

                now_done = time.monotonic()
                with self._lock:
                    self._latest_result = (seq, mode, roi_rect, frame_gray, grouped, ts)
                    self._yolo_times.append(now_done)
                    if mode == "roi":
                        self._yolo_roi_times.append(now_done)
                    else:
                        self._yolo_full_times.append(now_done)
                    if self._pending_job is None:
                        self._yolo_busy = False
                        break

    def _submit_yolo_async(
        self,
        frame: np.ndarray,
        gray: np.ndarray | None,
        excl: list[tuple[int, int, int, int]],
        ts: float,
        mode: str,
        roi_rect: tuple[int, int, int, int] | None,
    ) -> None:
        if not self.detector.available:
            return
        if self._thread is None and self._auto_start and not self._manually_stopped:
            self.start()
        fh, fw = frame.shape[:2]
        if mode == "roi" and roi_rect is not None:
            rx, ry, rw, rh = roi_rect
            if rx == 0 and ry == 0 and rw == fw and rh == fh:
                crop_bgr = frame.copy()
                local_excl = list(excl)
                eff_roi: tuple[int, int, int, int] | None = (0, 0, fw, fh)
            else:
                crop_bgr = frame[ry : ry + rh, rx : rx + rw].copy()
                local_excl = _translate_exclude_rects(excl, rx, ry, rw, rh)
                eff_roi = roi_rect
        else:
            crop_bgr = frame.copy()
            local_excl = list(excl)
            eff_roi = None

        with self._lock:
            if self._yolo_busy and self._pending_job is not None:
                if not (mode == "full" and self._pending_job[0] == "roi"):
                    return
            self._submitted_seq += 1
            self._pending_job = (
                mode,
                eff_roi,
                crop_bgr,
                gray.copy() if (self.enable_cv_bridge and gray is not None) else None,
                local_excl,
                ts,
                self._submitted_seq,
            )
            self._last_yolo_submit_t = ts
            if mode == "full":
                self._last_full_yolo_t = ts
            else:
                self._last_roi_yolo_t = ts
        self._wake.set()

    def _compute_rate(self, times: deque[float]) -> float:
        if len(times) < 2:
            return 0.0
        span = times[-1] - times[0]
        if span <= 1e-6:
            return 0.0
        return (len(times) - 1) / span

    def _crop_player(self, frame: np.ndarray, player: Detection | None) -> np.ndarray | None:
        if player is None:
            return None
        fh, fw = frame.shape[:2]
        x0 = max(0, lround_int(player.x))
        y0 = max(0, lround_int(player.y))
        x1 = min(fw, lround_int(player.x + player.w))
        y1 = min(fh, lround_int(player.y + player.h))
        if x1 <= x0 or y1 <= y0:
            return None
        return frame[y0:y1, x0:x1]

    def _unpack_world_prior(
        self,
        world_prior: WorldPrior | tuple[float, float, float, float, float, float] | None,
    ) -> tuple[float, float, float, float, float, float, float, float, bool] | None:
        if world_prior is None:
            return None
        if isinstance(world_prior, WorldPrior):
            wx = float(world_prior.world_x)
            fy = float(world_prior.feet_y)
            vr_l = float(world_prior.vr_left)
            vr_r = float(world_prior.vr_right)
            vr_t = float(world_prior.vr_top)
            vr_b = float(world_prior.vr_bottom)
            off_x = (
                float(world_prior.camera_offset_x)
                if world_prior.camera_offset_x is not None
                else self.camera_offset[0]
            )
            explicit_off_y = world_prior.camera_offset_y is not None
            off_y = (
                float(world_prior.camera_offset_y)
                if explicit_off_y and world_prior.camera_offset_y is not None
                else self.camera_offset[1]
            )
            return (wx, fy, vr_l, vr_r, vr_t, vr_b, off_x, off_y, explicit_off_y)
        wx, fy, vr_l, vr_r, vr_t, vr_b = (float(v) for v in world_prior[:6])
        off_x, off_y = self.camera_offset
        return (wx, fy, vr_l, vr_r, vr_t, vr_b, off_x, off_y, False)

    def _anchor_camera_from_player(
        self,
        player: Detection,
        world_prior: WorldPrior | tuple[float, float, float, float, float, float],
        fw: int,
        fh: int,
        ts: float,
    ) -> None:
        """用 YOLO 实测角色框在线闭环锚定镜头左上角 `(cam_x, cam_y)` 与垂直偏移低通均值。"""
        unpacked = self._unpack_world_prior(world_prior)
        if unpacked is None:
            return
        wx, fy, vr_l, vr_r, vr_t, vr_b, _off_x, _off_y, _explicit_off_y = unpacked
        v_left, v_right = (vr_l, vr_r) if vr_l <= vr_r else (vr_r, vr_l)
        v_top, v_bottom = (vr_t, vr_b) if vr_t <= vr_b else (vr_b, vr_t)
        fw_f = max(1.0, float(fw))
        fh_f = max(1.0, float(fh))
        vr_w = v_right - v_left
        vr_h = v_bottom - v_top
        vr_bounds = (vr_l, vr_r, vr_t, vr_b)

        obs_cam_x = wx - float(player.cx)
        obs_cam_y = fy - float(player.bottom)
        if vr_w > fw_f:
            obs_cam_x_c = max(v_left, min(v_right - fw_f, obs_cam_x))
        else:
            obs_cam_x_c = (v_left + v_right - fw_f) * 0.5
        if vr_h > fh_f:
            obs_cam_y_c = max(v_top, min(v_bottom - fh_f, obs_cam_y))
        else:
            obs_cam_y_c = (v_top + v_bottom - fh_f) * 0.5

        same_vr = self._cam_vr_bounds == vr_bounds
        if not self._cam_anchored_by_yolo or not same_vr or self._cam_x is None:
            self._cam_x = obs_cam_x_c
        else:
            a = DEFAULT_ONLINE_CAM_EMA_ALPHA
            self._cam_x = (1.0 - a) * self._cam_x + a * obs_cam_x_c

        if not self._cam_anchored_by_yolo or not same_vr or self._cam_y is None:
            self._cam_y = obs_cam_y_c
        else:
            a = DEFAULT_ONLINE_CAM_EMA_ALPHA
            self._cam_y = (1.0 - a) * self._cam_y + a * obs_cam_y_c

        # 仅在非 VR 边缘锁死帧更新垂直镜头偏移低通均值，避免地图底边/顶边夹紧污染偏移估计
        if vr_h > fh_f + 16.0:
            min_cam_y = v_top
            max_cam_y = v_bottom - fh_f
            if (min_cam_y + 8.0) < obs_cam_y < (max_cam_y - 8.0):
                obs_off_y = obs_cam_y - (fy - fh_f * 0.5)
                max_off = fh_f * 0.45
                obs_off_y = max(-max_off, min(max_off, obs_off_y))
                if self._online_cam_off_y is None or not same_vr:
                    self._online_cam_off_y = obs_off_y
                else:
                    a_off = DEFAULT_ONLINE_CAM_OFF_Y_ALPHA
                    self._online_cam_off_y = (
                        (1.0 - a_off) * self._online_cam_off_y + a_off * obs_off_y
                    )

        self._cam_anchored_by_yolo = True
        self._last_yolo_world_xy = (wx, fy)
        self._cam_vr_bounds = vr_bounds
        self._cam_last_wx = wx
        self._cam_ts = ts

    def _predict_prior_xy(
        self,
        world_prior: WorldPrior | tuple[float, float, float, float, float, float] | None,
        fw: int,
        fh: int,
        now: float | None = None,
    ) -> tuple[float, float] | None:
        unpacked = self._unpack_world_prior(world_prior)
        if unpacked is None:
            return None
        wx, fy, vr_l, vr_r, vr_t, vr_b, off_x, base_off_y, explicit_off_y = unpacked
        vr_bounds = (vr_l, vr_r, vr_t, vr_b)
        if self._cam_vr_bounds is not None and self._cam_vr_bounds != vr_bounds:
            self._online_cam_off_y = None
            self._cam_anchored_by_yolo = False
            self._last_yolo_world_xy = None
        off_y = (
            base_off_y
            if explicit_off_y
            else (
                self._online_cam_off_y
                if self._online_cam_off_y is not None
                else base_off_y
            )
        )
        ts_val = float(now) if now is not None else None
        dt = (ts_val - self._cam_ts) if (ts_val is not None and self._cam_ts > -1e8) else None
        teleport_jump = (
            self._cam_last_wx is not None
            and abs(wx - self._cam_last_wx) > max(350.0, float(fw) * 0.4)
        )
        if teleport_jump:
            self._cam_anchored_by_yolo = False
        use_history = (
            self._cam_x is not None
            and self._cam_vr_bounds == vr_bounds
            and dt is not None
            and 0.0 <= dt <= 1.5
            and not teleport_jump
        )
        pred_sx, pred_sy, cam_x, cam_y = predict_player_screen_pos(
            world_x=wx,
            feet_y=fy,
            vr_left=vr_l,
            vr_right=vr_r,
            vr_top=vr_t,
            vr_bottom=vr_b,
            fw=fw,
            fh=fh,
            camera_offset=(off_x, off_y),
            prev_cam_x=self._cam_x if use_history else None,
            prev_cam_y=self._cam_y if use_history else None,
            dt=dt if use_history else None,
            deadzone_half_x=self.camera_deadzone_half_x,
            spring_k=self.camera_spring_k if self.camera_spring_k > 0.0 else None,
        )
        self._cam_x = cam_x
        self._cam_y = cam_y
        self._cam_last_wx = wx
        self._cam_vr_bounds = vr_bounds
        if ts_val is not None:
            self._cam_ts = ts_val
        return (pred_sx, pred_sy)

    def _resolve_combat_roi(
        self,
        fw: int,
        fh: int,
        prior_xy: tuple[float, float] | None,
        player: Detection | None = None,
    ) -> tuple[int, int, int, int] | None:
        anchor_p = player if player is not None else self._last_player_det
        if anchor_p is not None:
            px, py = float(anchor_p.cx), float(anchor_p.bottom)
            return compute_combat_roi(
                px,
                py,
                fw,
                fh,
                half_w=self.combat_roi_half_w,
                up_h=self.combat_roi_up_h,
                down_h=self.combat_roi_down_h,
            )
        if prior_xy is not None:
            return compute_combat_roi(
                prior_xy[0],
                prior_xy[1],
                fw,
                fh,
                half_w=self.combat_roi_half_w,
                up_h=self.combat_roi_up_h,
                down_h=self.combat_roi_down_h,
            )
        return None

    def _select_next_yolo_mode(
        self,
        ts: float,
        combat_roi: tuple[int, int, int, int] | None,
    ) -> str | None:
        if not self.detector.available:
            return None
        full_due = (self._last_full_yolo_t < -1e8) or (
            (ts - self._last_full_yolo_t) >= self.yolo_full_interval_s
        )
        if full_due:
            return "full"
        if combat_roi is not None and (ts - self._last_yolo_submit_t) >= self.yolo_roi_interval_s:
            return "roi"
        return None

    def _pick_valid_player(
        self,
        grouped: GroupedDetections,
        prior_xy: tuple[float, float] | None,
        fw: int,
        fh: int,
    ) -> Detection | None:
        cands = _extract_players(grouped)
        if not cands:
            return None
        if prior_xy is None:
            return grouped.player if grouped.player is not None else cands[0]
        chosen, _filt, _fill = stabilize_player_box(
            player=None,
            pred_sx=prior_xy[0],
            pred_sy=prior_xy[1],
            fw=fw,
            fh=fh,
            fill_missing=False,
            last_player=self._last_player_det,
            candidates=cands,
            safe_half_w=self.player_safe_half_w,
            safe_half_h=self.player_safe_half_h,
            has_prior=True,
        )
        return chosen

    def _record_yolo_result(
        self,
        mode: str,
        roi_rect: tuple[int, int, int, int] | None,
        grouped: GroupedDetections,
        kf_ts: float,
        prior_xy: tuple[float, float] | None = None,
        fw: int = 0,
        fh: int = 0,
    ) -> None:
        valid_p = self._pick_valid_player(grouped, prior_xy, fw, fh)
        if mode == "roi":
            self._roi_grouped = grouped
            self._roi_stamp = kf_ts
            self._roi_last_rect = roi_rect
            self._dying_cache = list(grouped.dying_mobs)
            self._dying_stamp = kf_ts
            if valid_p is not None:
                self._last_player_det = valid_p
                self._last_player_ts = kf_ts
            return

        self._full_grouped = grouped
        self._full_stamp = kf_ts
        roi_ttl = max(0.5, self.yolo_roi_interval_s * 8.0)
        roi_fresh = self._roi_grouped is not None and (kf_ts - self._roi_stamp) <= roi_ttl
        if roi_fresh and self._roi_last_rect is not None:
            outside_dying = [
                d for d in grouped.dying_mobs if not _point_in_rect(d.cx, d.cy, self._roi_last_rect)
            ]
            if not self._dying_cache and outside_dying:
                self._dying_cache = outside_dying
                self._dying_stamp = kf_ts
            roi_valid_p = (
                self._pick_valid_player(self._roi_grouped, prior_xy, fw, fh)
                if self._roi_grouped is not None
                else None
            )
            if (
                valid_p is not None
                and roi_valid_p is None
                and not _point_in_rect(valid_p.cx, valid_p.cy, self._roi_last_rect)
            ):
                self._last_player_det = valid_p
                self._last_player_ts = kf_ts
        else:
            self._dying_cache = list(grouped.dying_mobs)
            self._dying_stamp = kf_ts
            if valid_p is not None:
                self._last_player_det = valid_p
                self._last_player_ts = kf_ts

    def _merge_layered_outputs(
        self,
        ts: float,
        combat_roi: tuple[int, int, int, int] | None,
    ) -> tuple[list[Detection], list[Detection], list[Detection], str]:
        roi_ttl = max(0.5, self.yolo_roi_interval_s * 8.0)
        full_ttl = max(2.0, self.yolo_full_interval_s * 2.5)
        roi_ok = self._roi_grouped is not None and (ts - self._roi_stamp) <= roi_ttl
        full_ok = self._full_grouped is not None and (ts - self._full_stamp) <= full_ttl

        def _in_roi_region(det: Detection) -> bool:
            if combat_roi is not None and _point_in_rect(det.cx, det.cy, combat_roi):
                return True
            if self._roi_last_rect is not None and _point_in_rect(det.cx, det.cy, self._roi_last_rect):
                return True
            return False

        live_mobs: list[Detection] = []
        mobs_source = "none"

        if roi_ok:
            # 15 FPS ROI 有效时，combat_roi 内部完全以 15 FPS ROI 为准，
            # 1 FPS 全屏结果绝不覆盖或重复叠加 ROI 内的框，仅补充 ROI 之外区域的怪物。
            assert self._roi_grouped is not None
            if self._roi_grouped.live_mobs:
                live_mobs = list(self._roi_grouped.live_mobs)
                mobs_source = "roi"
            elif full_ok:
                assert self._full_grouped is not None
                if combat_roi is not None or self._roi_last_rect is not None:
                    live_mobs = [
                        m for m in self._full_grouped.live_mobs if not _in_roi_region(m)
                    ]
                else:
                    live_mobs = list(self._full_grouped.live_mobs)
                mobs_source = "full" if live_mobs else "none"
        elif full_ok:
            assert self._full_grouped is not None
            if combat_roi is not None:
                in_roi = [
                    m for m in self._full_grouped.live_mobs if _point_in_rect(m.cx, m.cy, combat_roi)
                ]
                if in_roi:
                    live_mobs = in_roi
                    mobs_source = "roi"
                else:
                    live_mobs = list(self._full_grouped.live_mobs)
                    mobs_source = "full" if live_mobs else "none"
            else:
                live_mobs = list(self._full_grouped.live_mobs)
                mobs_source = "full" if live_mobs else "none"

        if roi_ok:
            assert self._roi_grouped is not None
            drops = list(self._roi_grouped.drops)
            if not drops and full_ok and self._full_grouped is not None:
                drops = [
                    d for d in self._full_grouped.drops if not _in_roi_region(d)
                ]
            player_cands = _extract_players(self._roi_grouped)
            if full_ok and self._full_grouped is not None:
                for fp in _extract_players(self._full_grouped):
                    if not _in_roi_region(fp):
                        player_cands.append(fp)
        elif full_ok:
            assert self._full_grouped is not None
            drops = list(self._full_grouped.drops)
            player_cands = _extract_players(self._full_grouped)
        else:
            drops = []
            player_cands = []

        return live_mobs, drops, player_cands, mobs_source

    def set_facing_dir(self, direction: int | None) -> None:
        """由外部左/右方向键直接同步人物左右朝向判定。"""
        if direction not in (-1, 1):
            return
        self.facing_detector.set_facing(int(direction))
        if self._last_snap is not None:
            self._last_snap.facing = "left" if int(direction) == -1 else "right"

    def update(
        self,
        frame: np.ndarray | None,
        now: float | None = None,
        exclude_rects: list[tuple[int, int, int, int]] | None = None,
        world_prior: WorldPrior | tuple[float, float, float, float, float, float] | None = None,
        facing_dir: int | None = None,
    ) -> VisionSnapshot:
        """处理当前主画面帧并返回 `VisionSnapshot`（绝不在前台阻塞 YOLO）。"""
        ts = time.monotonic() if now is None else float(now)
        if facing_dir in (-1, 1):
            self.facing_detector.set_facing(int(facing_dir))

        if self._paused.is_set() or frame is None or getattr(frame, "size", 0) == 0:
            snap = VisionSnapshot(
                facing=(
                    "left"
                    if facing_dir == -1
                    else ("right" if facing_dir == 1 else self.facing_detector.state.facing)
                ),
                paused=self._paused.is_set(),
                timestamp=ts,
            )
            self._last_snap = snap
            return snap

        self._frame_idx += 1
        self._frame_times.append(ts)
        fh, fw = frame.shape[:2]
        excl = list(exclude_rects if exclude_rects is not None else self.exclude_rects)
        prior_xy = self._predict_prior_xy(world_prior, fw, fh, now=ts)
        combat_roi = self._resolve_combat_roi(fw, fh, prior_xy)

        gray: np.ndarray | None = _to_gray(frame) if self.enable_cv_bridge else None

        cam_dx = 0.0
        cam_dy = 0.0
        live_mobs: list[Detection] = []
        dying_mobs: list[Detection] = []
        drops: list[Detection] = []
        player: Detection | None = None
        player_cands: list[Detection] = []
        mobs_source = "none"
        consumed_new_keyframe = False

        if self.async_yolo:
            with self._lock:
                res = self._latest_result
                if res is not None and res[0] > self._consumed_seq:
                    self._consumed_seq = res[0]
                    consumed_new_keyframe = True
                else:
                    res = None

            if consumed_new_keyframe and res is not None:
                kf_seq, kf_mode, kf_roi, kf_gray, grouped, kf_ts = res
                self._record_yolo_result(kf_mode, kf_roi, grouped, kf_ts, prior_xy=prior_xy, fw=fw, fh=fh)
                combat_roi = self._resolve_combat_roi(fw, fh, prior_xy)
                live_mobs, drops, player_cands, mobs_source = self._merge_layered_outputs(ts, combat_roi)
                player = player_cands[0] if player_cands else None
                if self.enable_cv_bridge and gray is not None and kf_gray is not None:
                    merged_for_cv = GroupedDetections(
                        live_mobs=live_mobs,
                        dying_mobs=list(grouped.dying_mobs),
                        drops=drops,
                        player=player,
                        players=list(player_cands),
                    )
                    self.cv_tracker.anchor(kf_gray, merged_for_cv)
                    if not (kf_seq == self._submitted_seq and np.array_equal(kf_gray, gray)):
                        tracked = self.cv_tracker.step(gray, exclude_rects=excl)
                        live_mobs = tracked.live_mobs
                        drops = tracked.drops
                        player = tracked.player
                        player_cands = [player] if player is not None else []
                        cam_dx = tracked.camera_dx
                        cam_dy = tracked.camera_dy
            else:
                if self.enable_cv_bridge and gray is not None:
                    tracked = self.cv_tracker.step(gray, exclude_rects=excl)
                    live_mobs = tracked.live_mobs
                    drops = tracked.drops
                    player = tracked.player
                    player_cands = [player] if player is not None else []
                    cam_dx = tracked.camera_dx
                    cam_dy = tracked.camera_dy
                    mobs_source = "roi" if (combat_roi is not None and live_mobs) else ("full" if live_mobs else "none")
                else:
                    live_mobs, drops, player_cands, mobs_source = self._merge_layered_outputs(ts, combat_roi)
                    player = player_cands[0] if player_cands else None

            next_mode = self._select_next_yolo_mode(ts, combat_roi)
            if next_mode is not None:
                self._submit_yolo_async(
                    frame,
                    gray,
                    excl,
                    ts,
                    mode=next_mode,
                    roi_rect=combat_roi if next_mode == "roi" else None,
                )
        else:
            # 同步确定性模式（常用于离线单测与可控步进验证）
            next_mode = self._select_next_yolo_mode(ts, combat_roi)
            if next_mode is not None:
                self._submitted_seq += 1
                self._consumed_seq = self._submitted_seq
                self._last_yolo_submit_t = ts
                if next_mode == "full":
                    self._last_full_yolo_t = ts
                else:
                    self._last_roi_yolo_t = ts
                req_roi = combat_roi if next_mode == "roi" else None
                grouped = self._run_detector_for_mode(frame, excl, next_mode, req_roi)
                self._record_yolo_result(next_mode, req_roi, grouped, ts, prior_xy=prior_xy, fw=fw, fh=fh)
                consumed_new_keyframe = True
                self._yolo_times.append(ts)
                if next_mode == "roi":
                    self._yolo_roi_times.append(ts)
                else:
                    self._yolo_full_times.append(ts)
                combat_roi = self._resolve_combat_roi(fw, fh, prior_xy)
                live_mobs, drops, player_cands, mobs_source = self._merge_layered_outputs(ts, combat_roi)
                player = player_cands[0] if player_cands else None
                if self.enable_cv_bridge and gray is not None:
                    merged_for_cv = GroupedDetections(
                        live_mobs=live_mobs,
                        dying_mobs=list(grouped.dying_mobs),
                        drops=drops,
                        player=player,
                        players=list(player_cands),
                    )
                    self.cv_tracker.anchor(gray, merged_for_cv)
            else:
                if self.enable_cv_bridge and gray is not None:
                    tracked = self.cv_tracker.step(gray, exclude_rects=excl)
                    live_mobs = tracked.live_mobs
                    drops = tracked.drops
                    player = tracked.player
                    player_cands = [player] if player is not None else []
                    cam_dx = tracked.camera_dx
                    cam_dy = tracked.camera_dy
                    mobs_source = "roi" if (combat_roi is not None and live_mobs) else ("full" if live_mobs else "none")
                else:
                    live_mobs, drops, player_cands, mobs_source = self._merge_layered_outputs(ts, combat_roi)
                    player = player_cands[0] if player_cands else None

        # 死亡动画缓存跟随全局相机平移并限时衰减
        if self._dying_cache and (ts - self._dying_stamp) <= 0.5:
            if not consumed_new_keyframe and (cam_dx != 0.0 or cam_dy != 0.0):
                shifted: list[Detection] = []
                for dm in self._dying_cache:
                    shifted.append(
                        Detection(
                            cls=dm.cls,
                            score=dm.score,
                            x=dm.x - cam_dx,
                            y=dm.y - cam_dy,
                            w=dm.w,
                            h=dm.h,
                            name=dm.name,
                            group=dm.group,
                        )
                    )
                self._dying_cache = shifted
            dying_mobs = list(self._dying_cache)
        else:
            self._dying_cache = []

        was_filled = False
        has_prior = prior_xy is not None
        pred_sx, pred_sy = prior_xy if prior_xy is not None else (0.0, 0.0)
        effective_hold_ttl = self.player_hold_ttl_s
        if (
            self.player_hold_ttl_s > 0.0
            and self.player_stationary_hold_ttl_s > effective_hold_ttl
            and world_prior is not None
            and self._last_yolo_world_xy is not None
        ):
            unpacked_wp = self._unpack_world_prior(world_prior)
            if unpacked_wp is not None:
                lwx, lwy = self._last_yolo_world_xy
                if math.hypot(unpacked_wp[0] - lwx, unpacked_wp[1] - lwy) <= self.player_stationary_dist_px:
                    effective_hold_ttl = self.player_stationary_hold_ttl_s
        hold_candidate = (
            self._last_player_det
            if (
                self._last_player_det is not None
                and 0.0 <= (ts - self._last_player_ts) <= effective_hold_ttl
            )
            else None
        )
        player, _was_filtered, was_filled = stabilize_player_box(
            player=player,
            pred_sx=pred_sx,
            pred_sy=pred_sy,
            fw=fw,
            fh=fh,
            last_size=self._last_player_size,
            last_facing=self.facing_detector.state.facing,
            max_dist=self.player_prior_max_dist,
            fill_missing=True,
            last_player=hold_candidate,
            candidates=player_cands,
            safe_half_w=self.player_safe_half_w,
            safe_half_h=self.player_safe_half_h,
            has_prior=has_prior,
        )

        if player is not None and self.box_deadzone_px > 0.0 and self._dz_player is not None:
            player = stabilize_boxes_deadzone(
                [player],
                [self._dz_player],
                deadzone_px=self.box_deadzone_px,
            )[0]
        self._dz_player = player

        if player is not None and not was_filled and player.w > 8.0 and player.h > 12.0:
            self._last_player_size = (float(player.w), float(player.h))
            self._last_player_det = player
            if consumed_new_keyframe or self.enable_cv_bridge:
                self._last_player_ts = ts
            if world_prior is not None:
                self._anchor_camera_from_player(player, world_prior, fw, fh, ts)

        combat_roi = self._resolve_combat_roi(fw, fh, prior_xy, player=player)

        if facing_dir in (-1, 1):
            facing_val = self.facing_detector.set_facing(int(facing_dir))
        elif was_filled:
            facing_val = self.facing_detector.state.facing
        else:
            player_crop = self._crop_player(frame, player)
            facing_state = self.facing_detector.update(
                player,
                frame_idx=self._frame_idx,
                crop=player_crop,
                camera_dx=cam_dx,
            )
            facing_val = facing_state.facing

        mob_hp_bars: list[MobHpBar] = []
        if self.enable_mob_hp_tracker:
            run_hp_scan = (
                consumed_new_keyframe
                or self.enable_cv_bridge
                or (ts - self._last_hp_bar_t) >= self.yolo_roi_interval_s
            )
            if run_hp_scan:
                live_mobs, mob_hp_bars = self.mob_hp_tracker.update(
                    frame,
                    live_mobs=live_mobs,
                    dying_mobs=dying_mobs,
                    player=player,
                    now=ts,
                    camera_dx=cam_dx,
                    camera_dy=cam_dy,
                    exclude_rects=excl,
                )
                self._last_hp_bars = list(mob_hp_bars)
                self._last_hp_bar_t = ts
            else:
                mob_hp_bars = list(self._last_hp_bars)

        if self.box_deadzone_px > 0.0:
            live_mobs = stabilize_boxes_deadzone(
                live_mobs, self._dz_live_mobs, deadzone_px=self.box_deadzone_px
            )
            dying_mobs = stabilize_boxes_deadzone(
                dying_mobs, self._dz_dying_mobs, deadzone_px=self.box_deadzone_px
            )
            drops = stabilize_boxes_deadzone(
                drops, self._dz_drops, deadzone_px=self.box_deadzone_px
            )
        self._dz_live_mobs = list(live_mobs)
        self._dz_dying_mobs = list(dying_mobs)
        self._dz_drops = list(drops)

        snap = VisionSnapshot(
            live_mobs=live_mobs,
            dying_mobs=dying_mobs,
            drops=drops,
            player=player,
            mob_hp_bars=mob_hp_bars,
            facing=facing_val,
            camera_dx=cam_dx,
            camera_dy=cam_dy,
            fps=self._compute_rate(self._frame_times),
            yolo_fps=self._compute_rate(self._yolo_times),
            yolo_roi_fps=self._compute_rate(self._yolo_roi_times),
            yolo_full_fps=self._compute_rate(self._yolo_full_times),
            combat_roi=combat_roi,
            mobs_source=mobs_source,
            keyframe_seq=self._consumed_seq,
            paused=False,
            timestamp=ts,
        )
        self._last_snap = snap
        return snap

    def draw_overlay(
        self,
        frame: np.ndarray | None,
        snap: VisionSnapshot | None = None,
        in_place: bool = False,
    ) -> np.ndarray | None:
        return draw_overlay(
            frame,
            snap or self._last_snap,
            show_labels=self.show_box_labels,
            exclude_rects=self.exclude_rects,
            in_place=in_place,
        )
