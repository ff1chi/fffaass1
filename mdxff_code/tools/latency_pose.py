"""姿态延迟标定工具 —— 基于 `ms2131` 采集卡/离线文件与易键鼠盒子测量动作到画面变化端到端延迟。

严格遵守双机隔离与反作弊第 6 条硬约束：
    1. 通过 `common.config` + `capture.grabber.open_source` + `hid.hid_box.open_hid` 获取视频源与盒子，
       **严禁**引用任何本地截屏 API（`WgcSource`/`BitBlt`/`mss`/`ImageGrab`）；
    2. **严禁以固定间隔重复触发同一按键**：每次采样交替不同方向键（或自定义键表），
       且相邻试次等待间隔与按键保持时长均引入 `random.Random.uniform()` 随机抖动；
    3. 全程包裹 `try ... finally: hid.release_all(); hid.close(); src.close()` 确保零卡键。

用法：
    python tools/latency_pose.py --dryrun --file assets/sample.png
    python tools/latency_pose.py --roi 430,610,100,1000 --trials 12
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from capture.grabber import FrameSource, open_source
from common.config import DEFAULT_CONFIG, capture_section, hid_section
from hid.hid_box import HidBackend, InputEvent, open_hid


def frame_diff(a: np.ndarray, b: np.ndarray, stride: int = 2) -> float:
    """降采样后计算两帧平均绝对像素差。"""
    sa = a[::stride, ::stride].astype(np.int16)
    sb = b[::stride, ::stride].astype(np.int16)
    return float(np.abs(sa - sb).mean())


def suggest_lag(latencies_ms: list[float]) -> float:
    """取 p90 并转换为秒（`obs_lag_sec`），宁可略偏大也不欠补偿。"""
    if not latencies_ms:
        return 0.0
    s = sorted(float(v) for v in latencies_ms)
    p90 = s[min(len(s) - 1, int(len(s) * 0.9))]
    return round(p90 / 1000.0, 3)


def parse_roi(text: str) -> tuple[int, int, int, int] | None:
    """解析 `'y0,y1,x0,x1'` 为四元组；空串返回 `None`（全帧）。"""
    if not text or not text.strip():
        return None
    parts = [int(v.strip()) for v in text.split(",")]
    if len(parts) != 4:
        raise ValueError("--roi 需要四个整数：y0,y1,x0,x1")
    y0, y1, x0, x1 = parts
    if y1 <= y0 or x1 <= x0:
        raise ValueError("--roi 必须满足 y1 > y0 且 x1 > x0")
    return (y0, y1, x0, x1)


def _grab_roi(src: FrameSource, roi: tuple[int, int, int, int] | None) -> np.ndarray | None:
    f = src.read()
    if f is None:
        return None
    if roi is None:
        return f
    y0, y1, x0, x1 = roi
    return f[y0:y1, x0:x1]


def measure_pose_latency(
    src: FrameSource,
    hid: HidBackend,
    roi: tuple[int, int, int, int] | None = None,
    trials: int = 12,
    hold_ms_range: tuple[float, float] = (65.0, 125.0),
    gap_s_range: tuple[float, float] = (0.42, 0.95),
    timeout_s: float = 0.6,
    keys: tuple[str, ...] = ("left", "right"),
    rng: random.Random | None = None,
    sleep_fn=time.sleep,
) -> dict[str, Any]:
    """用交替方向键与随机抖动间隔实测姿态变化端到端延迟。"""
    if not getattr(src, "opened", False) or not getattr(hid, "opened", False):
        return {"latencies_ms": [], "suggested_obs_lag_sec": 0.0, "threshold": 0.0}

    r = rng or random.Random()
    key_pool = tuple(k for k in keys if str(k).strip()) or ("left", "right")

    # 1. 基线静置噪声采样（随机短间隔，不发任何按键）
    ds: list[float] = []
    for _ in range(16):
        a = _grab_roi(src, roi)
        sleep_fn(r.uniform(0.03, 0.06))
        b = _grab_roi(src, roi)
        if a is not None and b is not None:
            ds.append(frame_diff(a, b))
    ds.sort()
    idle_max = ds[-1] if ds else 0.0
    thr = max(0.8, idle_max * 2.0 + 0.3)

    latencies: list[float] = []
    try:
        for i in range(max(1, int(trials))):
            # 交替方向键 + 随机间隔（严禁固定间隔重复按同一键）
            key_name = key_pool[i % len(key_pool)]
            sleep_fn(r.uniform(gap_s_range[0], gap_s_range[1]))

            base = _grab_roi(src, roi)
            if base is None:
                continue

            t0 = time.perf_counter_ns()
            if not hid.send([InputEvent("key", key_name, True)]):
                continue

            got_ns: int | None = None
            deadline_ns = t0 + int(timeout_s * 1e9)
            while time.perf_counter_ns() < deadline_ns:
                cur = _grab_roi(src, roi)
                if cur is not None and frame_diff(cur, base) > thr:
                    got_ns = time.perf_counter_ns()
                    break
                sleep_fn(r.uniform(0.001, 0.003))

            hold_s = r.uniform(hold_ms_range[0], hold_ms_range[1]) / 1000.0
            sleep_fn(hold_s)
            hid.send([InputEvent("key", key_name, False)])
            hid.release_all()

            if got_ns is not None:
                latencies.append((got_ns - t0) / 1e6)
    finally:
        hid.release_all()

    s = sorted(latencies)
    med = round(statistics.median(s), 1) if s else 0.0
    p90 = round(s[min(len(s) - 1, int(len(s) * 0.9))], 1) if s else 0.0
    return {
        "latencies_ms": [round(v, 1) for v in latencies],
        "median_ms": med,
        "p90_ms": p90,
        "suggested_obs_lag_sec": suggest_lag(latencies),
        "threshold": round(thr, 3),
    }


def _slice_roi(frame: np.ndarray, roi: tuple[int, int, int, int] | None) -> np.ndarray:
    if roi is None:
        return frame
    fh, fw = frame.shape[:2]
    y0, y1, x0, x1 = roi
    y0 = max(0, min(fh - 1, int(y0)))
    y1 = max(y0 + 1, min(fh, int(y1)))
    x0 = max(0, min(fw - 1, int(x0)))
    x1 = max(x0 + 1, min(fw, int(x1)))
    return frame[y0:y1, x0:x1]


def measure_crouch_latency(
    get_frame_fn: Callable[[], tuple[np.ndarray | None, int]],
    hid: HidBackend | None,
    hid_lock: Any = None,
    roi: tuple[int, int, int, int] | None = None,
    down_key: str = "0x28",
    timeout_s: float = 1.0,
    hold_after_ms: float = 160.0,
    sleep_fn=time.sleep,
) -> dict[str, Any]:
    """单次 60 帧趴下测延迟：先采静止基线，再单次长按下键并在 finally 全松键。"""
    if hid is None or not getattr(hid, "opened", False):
        return {"ok": False, "reason": "HID 未就绪"}

    # 1. 60 帧静止基线：采集约 10~12 帧不同 seq 的新帧
    baseline_frames: list[np.ndarray] = []
    last_seq: int | None = None
    base_deadline_ns = time.perf_counter_ns() + int(max(1.5, float(timeout_s) * 2.0) * 1e9)
    polls = 0
    while len(baseline_frames) < 11 and time.perf_counter_ns() < base_deadline_ns and polls < 1200:
        polls += 1
        frame, seq = get_frame_fn()
        if frame is not None and (last_seq is None or seq != last_seq):
            last_seq = seq
            crop = _slice_roi(frame, roi)
            if crop.size > 0:
                baseline_frames.append(crop.copy())
        else:
            sleep_fn(0.002)

    if len(baseline_frames) < 2:
        return {"ok": False, "reason": "采集帧不足，无法建立静止基线"}

    idle_diffs = [
        frame_diff(baseline_frames[i - 1], baseline_frames[i], stride=1)
        for i in range(1, len(baseline_frames))
    ]
    idle_max = max(idle_diffs) if idle_diffs else 0.0
    if idle_max > 6.0:
        return {
            "ok": False,
            "reason": "角色未静止，请保持静止后再测",
            "idle_max": round(idle_max, 3),
        }

    thr = max(1.8, idle_max * 2.5 + 0.8)
    base = baseline_frames[-1]
    head_h = max(1, int(round(base.shape[0] * 0.55)))
    base_head = base[:head_h, :]

    def _lock_ctx():
        return hid_lock if hid_lock is not None else nullcontext()

    got_ns: int | None = None
    frames = 0
    max_diff = 0.0
    t0 = 0
    try:
        with _lock_ctx():
            t0 = time.perf_counter_ns()
            sent = bool(hid.send([InputEvent("key", down_key, True)]))
        if not sent:
            return {
                "ok": False,
                "reason": "下发按键失败",
                "idle_max": round(idle_max, 3),
                "threshold": round(thr, 3),
            }

        deadline_ns = t0 + int(max(0.05, float(timeout_s)) * 1e9)
        poll_count = 0
        while time.perf_counter_ns() < deadline_ns and poll_count < 2000:
            poll_count += 1
            frame, seq = get_frame_fn()
            if frame is not None and seq != last_seq:
                last_seq = seq
                frames += 1
                crop = _slice_roi(frame, roi)
                if crop.shape == base.shape and crop.size > 0:
                    d_full = frame_diff(crop, base, stride=1)
                    d_head = frame_diff(crop[:head_h, :], base_head, stride=1)
                    diff = max(d_full, d_head)
                    if diff > max_diff:
                        max_diff = diff
                    if diff > thr:
                        got_ns = time.perf_counter_ns()
                        break
            else:
                sleep_fn(0.002)

        if float(hold_after_ms) > 0.0:
            sleep_fn(float(hold_after_ms) / 1000.0)
    finally:
        with _lock_ctx():
            try:
                hid.send([InputEvent("key", down_key, False)])
            except Exception:  # noqa: BLE001
                pass
            try:
                hid.release_all()
            except Exception:  # noqa: BLE001
                pass

    if got_ns is None:
        return {
            "ok": False,
            "reason": "超时未检测到趴下变化",
            "frames": frames,
            "idle_max": round(idle_max, 3),
            "threshold": round(thr, 3),
            "max_diff": round(max_diff, 3),
        }

    latency_ms = round((got_ns - t0) / 1e6, 1)
    obs_lag_sec = round(latency_ms / 1000.0, 3)
    return {
        "ok": True,
        "latency_ms": latency_ms,
        "obs_lag_sec": obs_lag_sec,
        "frames": frames,
        "idle_max": round(idle_max, 3),
        "threshold": round(thr, 3),
        "max_diff": round(max_diff, 3),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="反作弊合规姿态延迟测量工具（MS2131 + 易键鼠盒子）")
    ap.add_argument("--config", default="", help="配置文件路径（默认 config/bot_config.json）")
    ap.add_argument("--file", default="", help="可选离线图片/视频文件源（替代采集卡）")
    ap.add_argument("--dryrun", action="store_true", help="使用 DryRunHid 验证，不驱动真实盒子")
    ap.add_argument("--roi", default="", help="监测区域 y0,y1,x0,x1；空=全帧")
    ap.add_argument("--trials", type=int, default=12, help="交替测试次数")
    ap.add_argument("--keys", default="left,right", help="交替测试键位列表（逗号分隔）")
    ap.add_argument("--mode", choices=("pose", "crouch"), default="pose", help="测延迟模式: pose(默认) / crouch(单次趴下)")
    ap.add_argument("--json-out", default="", help="可选输出 JSON 结果路径")
    args = ap.parse_args(argv)

    cfg_path = args.config or str(DEFAULT_CONFIG)
    cap_cfg = capture_section(cfg_path)
    hid_cfg = hid_section(cfg_path)

    if args.file.strip():
        cap_cfg = {
            "type": "file",
            "path": args.file.strip(),
            "game_width": int(cap_cfg.get("game_width", 1366)),
            "game_height": int(cap_cfg.get("game_height", 768)),
            "crop_left": 0,
            "crop_top": 0,
            "crop_right": 0,
            "crop_bottom": 0,
            "normalize": True,
            "fps": 60.0,
            "loop": True,
        }
    if args.dryrun:
        hid_cfg["type"] = "dryrun"

    roi = parse_roi(args.roi)
    keys = tuple(k.strip() for k in args.keys.split(",") if k.strip()) or ("left", "right")

    src = open_source(cap_cfg)
    if not src.opened:
        print(f"打开采集源失败: {getattr(src, 'last_error', '')}")
        return 2

    hid = open_hid(hid_cfg)
    if not hid.opened:
        print(f"打开 HID 失败: {hid.stats.last_error}")
        src.close()
        return 3

    try:
        if args.mode == "crouch":
            seq_box = [0]

            def _get_src_frame():
                f = src.read()
                if f is not None:
                    seq_box[0] += 1
                return f, seq_box[0]

            down_key = str((hid_cfg.get("keymap") or {}).get("down") or "0x28")
            res = measure_crouch_latency(
                get_frame_fn=_get_src_frame,
                hid=hid,
                roi=roi,
                down_key=down_key,
            )
            ok_exit = bool(res.get("ok")) or bool(args.dryrun)
        else:
            res = measure_pose_latency(
                src=src,
                hid=hid,
                roi=roi,
                trials=args.trials,
                keys=keys,
            )
            ok_exit = bool(res["latencies_ms"]) or bool(args.dryrun)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if args.json_out.strip():
            Path(args.json_out).write_text(
                json.dumps(res, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return 0 if ok_exit else 4
    finally:
        try:
            hid.release_all()
        finally:
            hid.close()
        src.close()


if __name__ == "__main__":
    raise SystemExit(main())
