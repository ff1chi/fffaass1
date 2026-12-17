"""导航包：物理运动学、Portal 脚底锚定、平台/绳索定位、图内与跨图非阻塞导航。"""
from __future__ import annotations

from navigation.offset_calibrator import OffsetCalibrator
from navigation.physics import (
    KFALL_SPEED,
    KGRAVITY_ACC,
    KJUMP_SPEED,
    KWALK_DRAG,
    KWALK_FORCE,
    KWALK_SPEED,
    HorizontalTrace,
    PhysicsModel,
    VerticalTrace,
    grab_check,
    horizontal_at,
    jump_height,
    stop_distance,
    time_to_reach,
    v_max,
    vertical_at,
)
from navigation.platform_locator import (
    ACT_CLIMB,
    ACT_DOWN_JUMP,
    ACT_JUMP,
    ACT_NONE,
    Hit,
    LocateResult,
    PlatformLocator,
    Seg,
)
from navigation.rope_locator import RopeHit, RopeStabilizer, find_rope

__all__ = [
    "ACT_CLIMB",
    "ACT_DOWN_JUMP",
    "ACT_JUMP",
    "ACT_NONE",
    "Hit",
    "HorizontalTrace",
    "KFALL_SPEED",
    "KGRAVITY_ACC",
    "KJUMP_SPEED",
    "KWALK_DRAG",
    "KWALK_FORCE",
    "KWALK_SPEED",
    "LocateResult",
    "OffsetCalibrator",
    "PhysicsModel",
    "PlatformLocator",
    "RopeHit",
    "RopeStabilizer",
    "Seg",
    "VerticalTrace",
    "find_rope",
    "grab_check",
    "horizontal_at",
    "jump_height",
    "stop_distance",
    "time_to_reach",
    "v_max",
    "vertical_at",
]
