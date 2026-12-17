"""可配置化 YOLO 检测器（支持 ONNX / PyTorch、居中 Letterbox 与 cw 类别分组）。

核心特性：
    1. 调用 `cv2.setNumThreads(1)` 防止 OpenCV 线程池抢占 CPU；
    2. 主路径支持 `.onnx`（ORT 按 `CUDAExecutionProvider -> DmlExecutionProvider ->
       CPUExecutionProvider` 顺序回退并执行 warmup），可选支持 `.pt`（PyTorch/Ultralytics
       CUDA FP16 与可选 CUDA Graph）；
    3. 权重文件缺失时优雅置 `available=False` 并记录清晰提示，绝不静默崩溃；
    4. 采用**居中 letterbox**（非左上角 `(0, 0)` 贴图）并精确反算回原图坐标；
    5. 自动兼容未 NMS `(N, 4+nc)` / `(4+nc, N)` 与已 NMS `(N, 6)` 输出张量；
    6. 完全配置化 `cw` 类别分组（`live_mobs` / `dying_mobs` / `drops` /
       `player_left` / `player_center` / `player_right`），支持 `exclude_rects` 排除小地图与状态栏。
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from common.config import WORKSPACE_ROOT, resolve_workspace_path
from common.coord import lround_int

cv2.setNumThreads(1)

log = logging.getLogger("bot.vision.yolo")

_GROUP_ALIASES = {
    "live_mobs": ("live_mobs", "live_mob", "mobs"),
    "dying_mobs": ("dying_mobs", "dying_mob"),
    "drops": ("drops", "drop"),
    "player_left": ("player_left", "player_l"),
    "player_center": ("player_center", "player_c"),
    "player_right": ("player_right", "player_r"),
}


@dataclass(frozen=True)
class ClassGroups:
    """可配置的 cw 类别分组索引集合。"""

    live_mobs: frozenset[int] = field(default_factory=frozenset)
    dying_mobs: frozenset[int] = field(default_factory=frozenset)
    drops: frozenset[int] = field(default_factory=frozenset)
    player_left: frozenset[int] = field(default_factory=frozenset)
    player_center: frozenset[int] = field(default_factory=frozenset)
    player_right: frozenset[int] = field(default_factory=frozenset)

    @property
    def player_all(self) -> frozenset[int]:
        return self.player_left | self.player_center | self.player_right

    def is_player_class(self, cls_id: int) -> bool:
        return int(cls_id) in self.player_all

    def pose_for_class(self, cls_id: int) -> str:
        cid = int(cls_id)
        if cid in self.player_left:
            return "left"
        if cid in self.player_right:
            return "right"
        if cid in self.player_center:
            return "center"
        return ""

    def group_for_class(self, cls_id: int) -> str:
        cid = int(cls_id)
        if cid in self.live_mobs:
            return "live_mobs"
        if cid in self.dying_mobs:
            return "dying_mobs"
        if cid in self.drops:
            return "drops"
        if cid in self.player_left:
            return "player_left"
        if cid in self.player_center:
            return "player_center"
        if cid in self.player_right:
            return "player_right"
        return "other"

    @classmethod
    def from_config(
        cls,
        names: dict[int, str],
        raw_groups: dict[str, Any] | None = None,
    ) -> "ClassGroups":
        """根据类别名表与配置字典解析各组类别 ID（支持名称、整数 ID 与别名）。"""
        raw = raw_groups or {}
        name_to_ids: dict[str, list[int]] = {}
        for cid, cname in names.items():
            key = str(cname).strip().lower()
            if key:
                name_to_ids.setdefault(key, []).append(int(cid))

        resolved: dict[str, frozenset[int]] = {}
        for canon_key, aliases in _GROUP_ALIASES.items():
            entries: Any = None
            for alias in aliases:
                if alias in raw:
                    entries = raw[alias]
                    break
            ids: set[int] = set()
            if isinstance(entries, (list, tuple, set)):
                for item in entries:
                    if isinstance(item, int) and not isinstance(item, bool):
                        ids.add(int(item))
                        continue
                    text = str(item).strip()
                    if not text:
                        continue
                    low = text.lower()
                    if low in name_to_ids:
                        ids.update(name_to_ids[low])
                    elif text.lstrip("-").isdigit():
                        ids.add(int(text))
            resolved[canon_key] = frozenset(ids)

        return cls(
            live_mobs=resolved["live_mobs"],
            dying_mobs=resolved["dying_mobs"],
            drops=resolved["drops"],
            player_left=resolved["player_left"],
            player_center=resolved["player_center"],
            player_right=resolved["player_right"],
        )


@dataclass
class Detection:
    """单个视觉检测框（原图左上角 X/Y + 宽高像素坐标）。"""

    cls: int
    score: float
    x: float
    y: float
    w: float
    h: float
    name: str = ""
    group: str = ""
    player_scores: dict[str, float] = field(default_factory=dict)
    player_cls_scores: dict[int, float] = field(default_factory=dict)
    hp_bar_locked: bool = False
    hp_ratio: float | None = None

    @property
    def cx(self) -> float:
        return self.x + self.w * 0.5

    @property
    def cy(self) -> float:
        return self.y + self.h * 0.5

    @property
    def bottom(self) -> float:
        """检测框底边 Y（用于脚底位置参考）。"""
        return self.y + self.h

    @property
    def is_player(self) -> bool:
        return self.group.startswith("player") or bool(self.player_scores)


@dataclass
class GroupedDetections:
    """按 cw 类别分组后的检测结果。"""

    live_mobs: list[Detection] = field(default_factory=list)
    dying_mobs: list[Detection] = field(default_factory=list)
    drops: list[Detection] = field(default_factory=list)
    player: Detection | None = None
    players: list[Detection] = field(default_factory=list)
    others: list[Detection] = field(default_factory=list)
    all_detections: list[Detection] = field(default_factory=list)


def _iou(a: Detection, b: Detection) -> float:
    x1 = max(a.x, b.x)
    y1 = max(a.y, b.y)
    x2 = min(a.x + a.w, b.x + b.w)
    y2 = min(a.y + a.h, b.y + b.h)
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0.0 else 0.0


def centered_letterbox(
    frame: np.ndarray,
    imgsz: int | tuple[int, int] = 640,
    pad_val: int = 114,
) -> tuple[np.ndarray, float, float, int, int]:
    """居中 letterbox 缩放，返回 `(canvas, sx, sy, pad_x, pad_y)`。

    与左上角 `(0, 0)` 贴图不同，居中贴图使上下或左右对称留白，
    并按真实缩放比例 `(nw / w, nh / h)` 与整型偏移 `(pad_x, pad_y)` 反算原图坐标。
    """
    if isinstance(imgsz, (tuple, list)):
        tw, th = int(imgsz[0]), int(imgsz[1])
    else:
        tw = th = int(imgsz)
    tw = max(1, tw)
    th = max(1, th)

    h, w = frame.shape[:2]
    scale = min(tw / float(w), th / float(h))
    nw = max(1, min(tw, lround_int(w * scale)))
    nh = max(1, min(th, lround_int(h * scale)))
    pad_x = (tw - nw) // 2
    pad_y = (th - nh) // 2

    canvas = np.full((th, tw, 3), int(pad_val), dtype=np.uint8)
    interp = cv2.INTER_AREA if (nw < w or nh < h) else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (nw, nh), interpolation=interp)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, float(nw) / float(w), float(nh) / float(h), pad_x, pad_y


def unletterbox_xyxy(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    sx: float,
    sy: float,
    pad_x: int,
    pad_y: int,
    frame_w: int,
    frame_h: int,
) -> tuple[float, float, float, float]:
    """将 letterbox 坐标系下的 `(x1, y1, x2, y2)` 精确反算回原图 `(x, y, w, h)`。"""
    ox1 = max(0.0, min(float(frame_w), (float(x1) - float(pad_x)) / sx))
    oy1 = max(0.0, min(float(frame_h), (float(y1) - float(pad_y)) / sy))
    ox2 = max(0.0, min(float(frame_w), (float(x2) - float(pad_x)) / sx))
    oy2 = max(0.0, min(float(frame_h), (float(y2) - float(pad_y)) / sy))
    return ox1, oy1, max(0.0, ox2 - ox1), max(0.0, oy2 - oy1)


def hud_band(frame_h: int, ratio: float = 0.84, frame_w: int = 10**6) -> tuple[int, int, int, int]:
    """兜底：按比例构造底部 HUD 排除矩形 `(x, y, w, h)`。"""
    y0 = max(0, min(int(frame_h), lround_int(float(frame_h) * float(ratio))))
    return (0, y0, int(frame_w), max(0, int(frame_h) - y0))


def norm_rect_to_pixels(
    roi_norm: list[float] | tuple[float, float, float, float],
    frame_w: int,
    frame_h: int,
) -> tuple[int, int, int, int]:
    """将归一化 `[nx, ny, nw, nh]` 转换为整数像素矩形 `(x, y, w, h)`。"""
    if len(roi_norm) != 4:
        return (0, 0, 0, 0)
    nx, ny, nw, nh = (float(v) for v in roi_norm)
    x = max(0, lround_int(nx * frame_w))
    y = max(0, lround_int(ny * frame_h))
    w = max(0, min(frame_w - x, lround_int(nw * frame_w)))
    h = max(0, min(frame_h - y, lround_int(nh * frame_h)))
    return (x, y, w, h)


def find_hud_roi(
    frame: np.ndarray | None,
    template: np.ndarray | None,
    thr: float = 0.80,
) -> tuple[int, int, int, int] | None:
    """用模板匹配在主画面中精确定位底部状态栏 ROI。"""
    if frame is None or template is None or getattr(frame, "size", 0) == 0 or getattr(template, "size", 0) == 0:
        return None
    g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    t = template if template.ndim == 2 else cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    if t.shape[0] >= g.shape[0] or t.shape[1] >= g.shape[1]:
        return None
    res = np.nan_to_num(cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED))
    _, best, _, pt = cv2.minMaxLoc(res)
    if best < thr:
        return None
    return (int(pt[0]), int(pt[1]), int(t.shape[1]), int(t.shape[0]))


def _normalize_names(raw_names: Any) -> dict[int, str]:
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    if isinstance(raw_names, (list, tuple)):
        return {i: str(v) for i, v in enumerate(raw_names)}
    return {}


def _is_nms_xyxy(arr: np.ndarray, expected_raw_cols: int | None) -> bool:
    """判断二维输出矩阵是否为已 NMS `(N, 6)` `[x1, y1, x2, y2, score, cls]` 格式。"""
    if arr.ndim != 2 or arr.shape[1] != 6 or arr.shape[0] == 0:
        return False
    # 若已知 raw 列数不等于 6，则 6 列必为 NMS 输出
    if expected_raw_cols is not None and expected_raw_cols != 6:
        return True
    col5 = arr[:, 5]
    cls_is_int = bool(np.all(np.abs(col5 - np.round(col5)) < 1e-3))
    xy_ordered = bool(np.all(arr[:, 2] >= arr[:, 0]) and np.all(arr[:, 3] >= arr[:, 1]))
    has_ge1_cls = bool(np.any(col5 >= 1.0))
    return cls_is_int and xy_ordered and (has_ge1_cls or expected_raw_cols is None)


def parse_yolo_output(
    out: Any,
    conf: float,
    names: dict[int, str],
    sx: float,
    sy: float,
    pad_x: int,
    pad_y: int,
    frame_w: int,
    frame_h: int,
    output_format: str = "auto",
    class_groups: ClassGroups | None = None,
) -> list[Detection]:
    """统一解析无 NMS `(N, 4+nc)` / `(4+nc, N)` 与已 NMS `(N, 6)` 输出张量。"""
    if out is None:
        return []
    arr = np.asarray(out, dtype=np.float32)
    if arr.size == 0:
        return []
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        return []

    expected_raw_cols = (4 + len(names)) if names else None
    fmt = str(output_format or "auto").lower()

    if fmt == "nms" or (fmt == "auto" and _is_nms_xyxy(arr, expected_raw_cols)):
        dets: list[Detection] = []
        for row in arr:
            score = float(row[4])
            if score < conf:
                continue
            cls_id = int(lround_int(float(row[5])))
            if cls_id < 0:
                continue
            x, y, w, h = unletterbox_xyxy(
                float(row[0]),
                float(row[1]),
                float(row[2]),
                float(row[3]),
                sx,
                sy,
                pad_x,
                pad_y,
                frame_w,
                frame_h,
            )
            if w <= 0.0 or h <= 0.0:
                continue
            grp = class_groups.group_for_class(cls_id) if class_groups else "other"
            dets.append(
                Detection(
                    cls=cls_id,
                    score=score,
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    name=names.get(cls_id, str(cls_id)),
                    group=grp,
                )
            )
        return dets

    # 无 NMS 原始输出：统一规范为 (N, 4+nc)
    r, c = arr.shape
    if c < 5 and r >= 5:
        arr = arr.T
    elif r >= 5 and c >= 5:
        if expected_raw_cols is not None:
            if r == expected_raw_cols and c != expected_raw_cols:
                arr = arr.T
        elif r < c and c >= 64:
            arr = arr.T

    if arr.shape[1] < 5:
        return []

    cls_scores = arr[:, 4:]
    best_cls = np.argmax(cls_scores, axis=1)
    best_scores = cls_scores[np.arange(arr.shape[0]), best_cls]
    keep_idx = np.flatnonzero(best_scores >= conf)

    dets = []
    for idx in keep_idx:
        row = arr[int(idx)]
        cls_id = int(best_cls[int(idx)])
        score = float(best_scores[int(idx)])
        cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        x, y, w, h = unletterbox_xyxy(
            cx - bw * 0.5,
            cy - bh * 0.5,
            cx + bw * 0.5,
            cy + bh * 0.5,
            sx,
            sy,
            pad_x,
            pad_y,
            frame_w,
            frame_h,
        )
        if w <= 0.0 or h <= 0.0:
            continue
        grp = class_groups.group_for_class(cls_id) if class_groups else "other"
        dets.append(
            Detection(
                cls=cls_id,
                score=score,
                x=x,
                y=y,
                w=w,
                h=h,
                name=names.get(cls_id, str(cls_id)),
                group=grp,
            )
        )
    return dets


class YoloDetector:
    """可配置多后端 YOLO 检测器（ONNX CUDA/DML/CPU 优先 + 可选 PyTorch `.pt`）。"""

    def __init__(
        self,
        weights: str | Path = "",
        meta: str | Path = "",
        imgsz: int | None = None,
        conf: float = 0.45,
        iou_same: float = 0.45,
        iou_cross: float = 0.45,
        threads: int = 4,
        class_groups: dict[str, Any] | ClassGroups | None = None,
        names: dict[int, str] | list[str] | None = None,
        backend: str = "auto",
        use_fp16: bool = True,
        use_cuda_graph: bool = False,
        output_format: str = "auto",
        infer_fn: Callable[[np.ndarray], Any] | None = None,
        warmup: bool = True,
    ) -> None:
        cv2.setNumThreads(1)
        self.weights = str(weights or "")
        self.meta_path = str(meta or "")
        self.conf = float(conf)
        self.iou_same = float(iou_same)
        self.iou_cross = float(iou_cross)
        self.threads = max(1, int(threads))
        self.use_fp16 = bool(use_fp16)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.output_format = str(output_format or "auto").lower()
        req_backend = str(backend or "auto").lower()
        self.backend_req = req_backend

        self.names: dict[int, str] = _normalize_names(names)
        meta_groups: dict[str, Any] | None = None
        meta_imgsz: int | None = None

        if self.meta_path and Path(self.meta_path).is_file():
            try:
                m = json.loads(Path(self.meta_path).read_text(encoding="utf-8-sig"))
                if not self.names and "names" in m:
                    self.names = _normalize_names(m["names"])
                if isinstance(m.get("class_groups"), dict):
                    meta_groups = m["class_groups"]
                if "imgsz" in m:
                    raw_sz = m["imgsz"]
                    meta_imgsz = int(raw_sz[0] if isinstance(raw_sz, (list, tuple)) else raw_sz)
            except Exception as exc:  # noqa: BLE001
                log.warning("读取 model_meta.json 失败 (%s): %s", self.meta_path, exc)

        self.imgsz = int(imgsz or meta_imgsz or 640)

        if isinstance(class_groups, ClassGroups):
            self.class_groups = class_groups
        else:
            merged_groups = dict(meta_groups or {})
            if isinstance(class_groups, dict):
                merged_groups.update(class_groups)
            self.class_groups = ClassGroups.from_config(self.names, merged_groups)

        self.available = False
        self.backend_name = "unavailable"
        self.last_error = ""
        self._sess: Any = None
        self._iname: str = ""
        self._pt_model: Any = None
        self._pt_device: str = "cpu"
        self._pt_half: bool = False
        self._cuda_graph: Any = None
        self._graph_static_in: Any = None
        self._graph_static_out: Any = None
        self._infer_fn = infer_fn

        if infer_fn is not None:
            self.available = True
            self.backend_name = "mock"
            if warmup:
                self._warmup()
            return

        if not self.weights or not Path(self.weights).is_file():
            self.last_error = (
                f"YOLO 权重文件不存在: {self.weights!r}。"
                "请在 config/bot_config.json 的 vision.weights_path / paths.weights 中配置有效 .onnx 或 .pt 文件。"
            )
            log.warning("%s", self.last_error)
            return

        ext = Path(self.weights).suffix.lower()
        if req_backend == "pt" or (req_backend == "auto" and ext in (".pt", ".pth", ".torchscript")):
            self._init_pt()
        else:
            self._init_onnx()

        if self.available and warmup:
            self._warmup()

    @classmethod
    def from_config(
        cls,
        cfg: dict[str, Any],
        weights_override: str = "",
        meta_override: str = "",
        infer_fn: Callable[[np.ndarray], Any] | None = None,
        root: str | Path = WORKSPACE_ROOT,
    ) -> "YoloDetector":
        """从完整配置字典构造 `YoloDetector`（相对工作区解析路径）。"""
        vis = dict(cfg.get("vision") or {})
        paths = dict(cfg.get("paths") or {})
        raw_w = weights_override or str(vis.get("weights_path") or paths.get("weights") or "")
        raw_m = meta_override or str(vis.get("meta_path") or paths.get("model_meta") or "")
        w_path = str(resolve_workspace_path(raw_w, root=root)) if raw_w else ""
        m_path = str(resolve_workspace_path(raw_m, root=root)) if raw_m else ""
        return cls(
            weights=w_path,
            meta=m_path,
            imgsz=vis.get("imgsz"),
            conf=float(vis.get("conf_threshold", 0.45)),
            iou_same=float(vis.get("iou_threshold", 0.45)),
            iou_cross=float(vis.get("iou_cross", vis.get("iou_threshold", 0.45))),
            threads=int(vis.get("threads", 4)),
            class_groups=vis.get("class_groups"),
            names=vis.get("names"),
            backend=str(vis.get("backend", "auto")),
            use_fp16=bool(vis.get("fp16", True)),
            use_cuda_graph=bool(vis.get("cuda_graph", False)),
            output_format=str(vis.get("output_format", "auto")),
            infer_fn=infer_fn,
            warmup=bool(vis.get("warmup", True)),
        )

    def _init_onnx(self) -> None:
        try:
            import onnxruntime as ort
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"onnxruntime 不可用: {type(exc).__name__}: {exc}"
            log.warning("%s", self.last_error)
            return

        req_b = getattr(self, "backend_req", "auto")
        if req_b == "dml":
            preferred = ["DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            preferred = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
        try:
            avail = list(ort.get_available_providers())
        except Exception:  # noqa: BLE001
            avail = ["CPUExecutionProvider"]

        if req_b == "cpu":
            ordered = ["CPUExecutionProvider"]
        else:
            ordered = [p for p in preferred if p in avail]
            if "CPUExecutionProvider" not in ordered:
                ordered.append("CPUExecutionProvider")

        so = ort.SessionOptions()
        so.intra_op_num_threads = self.threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        last_exc: Exception | None = None
        for prov in ordered:
            if prov == "DmlExecutionProvider":
                so_use = ort.SessionOptions()
                so_use.intra_op_num_threads = self.threads
                so_use.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                so_use.enable_mem_pattern = False
                if hasattr(ort, "ExecutionMode"):
                    so_use.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                prov_chain: list[Any] = ["DmlExecutionProvider", "CPUExecutionProvider"]
            elif prov == "CPUExecutionProvider":
                so_use = so
                prov_chain = ["CPUExecutionProvider"]
            else:
                so_use = so
                prov_chain = [prov, "CPUExecutionProvider"]
            try:
                sess = ort.InferenceSession(self.weights, so_use, providers=prov_chain)
                active = sess.get_providers()[0] if sess.get_providers() else prov
                self._sess = sess
                self._iname = sess.get_inputs()[0].name
                self.available = True
                if "CUDA" in active:
                    self.backend_name = "onnx_cuda"
                elif "Dml" in active:
                    self.backend_name = "onnx_dml"
                else:
                    self.backend_name = "onnx_cpu"
                log.info("YOLO ONNX 已加载: %s provider=%s", self.weights, active)
                return
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                continue

        self.last_error = f"ONNX 加载失败: {type(last_exc).__name__}: {last_exc}"
        log.warning("%s", self.last_error)

    def _init_pt(self) -> None:
        try:
            import torch
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"PyTorch 不可用: {type(exc).__name__}: {exc}"
            log.warning("%s", self.last_error)
            return

        has_cuda = bool(torch.cuda.is_available())
        self._pt_device = "cuda:0" if has_cuda else "cpu"
        self._pt_half = has_cuda and self.use_fp16

        # 优先尝试 TorchScript（支持 CUDA FP16 与可选固定尺寸 CUDA Graph）
        try:
            model = torch.jit.load(self.weights, map_location=self._pt_device)
            model.eval()
            if self._pt_half:
                model.half()
            if not self.names and hasattr(model, "names"):
                self.names = _normalize_names(getattr(model, "names"))
                self.class_groups = ClassGroups.from_config(self.names, None)
            self._pt_model = model
            self.available = True
            if has_cuda and self.use_cuda_graph:
                self._try_capture_cuda_graph(torch)
            else:
                self.backend_name = "pt_cuda_fp16" if self._pt_half else ("pt_cuda" if has_cuda else "pt_cpu")
            log.info("YOLO TorchScript 已加载: %s backend=%s", self.weights, self.backend_name)
            return
        except Exception:  # noqa: BLE001
            pass

        # 回退 Ultralytics YOLO `.pt`
        try:
            from ultralytics import YOLO  # type: ignore[import-untyped]

            ym = YOLO(self.weights)
            if not self.names and getattr(ym, "names", None):
                self.names = _normalize_names(ym.names)
                self.class_groups = ClassGroups.from_config(self.names, None)
            if has_cuda and getattr(ym, "model", None) is not None:
                nn_mod = ym.model.to(self._pt_device).eval()
                if self._pt_half:
                    nn_mod = nn_mod.half()
                self._pt_model = nn_mod
            else:
                self._pt_model = ym
            self.available = True
            self.backend_name = "pt_cuda_fp16" if self._pt_half else ("pt_cuda" if has_cuda else "pt_cpu")
            log.info("YOLO Ultralytics .pt 已加载: %s backend=%s", self.weights, self.backend_name)
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"PyTorch .pt 加载失败: {type(exc).__name__}: {exc}"
            log.warning("%s", self.last_error)

    def _try_capture_cuda_graph(self, torch_mod: Any) -> None:
        try:
            dtype = torch_mod.float16 if self._pt_half else torch_mod.float32
            static_in = torch_mod.zeros((1, 3, self.imgsz, self.imgsz), device="cuda:0", dtype=dtype)
            with torch_mod.no_grad():
                for _ in range(2):
                    _ = self._pt_model(static_in)
                torch_mod.cuda.synchronize()
                graph = torch_mod.cuda.CUDAGraph()
                with torch_mod.cuda.graph(graph):
                    static_out = self._pt_model(static_in)
            if isinstance(static_out, (tuple, list)):
                static_out = static_out[0]
            self._cuda_graph = graph
            self._graph_static_in = static_in
            self._graph_static_out = static_out
            self.backend_name = "pt_cuda_graph"
        except Exception as exc:  # noqa: BLE001
            log.warning("CUDA Graph 捕获回退普通推理: %s", exc)
            self._cuda_graph = None
            self.backend_name = "pt_cuda_fp16" if self._pt_half else "pt_cuda"

    def _warmup(self) -> None:
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        try:
            self.raw(dummy)
        except Exception as exc:  # noqa: BLE001
            log.warning("YOLO warmup 失败: %s", exc)

    def _run_tensor(self, blob: np.ndarray, orig_frame: np.ndarray) -> Any:
        if self._infer_fn is not None:
            return self._infer_fn(blob)
        if self._sess is not None:
            return self._sess.run(None, {self._iname: blob})[0]
        if self._pt_model is not None:
            import torch

            if self._cuda_graph is not None:
                ten = torch.from_numpy(blob).to("cuda:0")
                if self._pt_half:
                    ten = ten.half()
                self._graph_static_in.copy_(ten)
                self._cuda_graph.replay()
                return self._graph_static_out.float().cpu().numpy()

            # Ultralytics YOLO 包装对象支持直接吃 BGR numpy 图（裸 nn.Module 无 predictor）
            if hasattr(self._pt_model, "predictor"):
                res = self._pt_model.predict(
                    orig_frame,
                    imgsz=self.imgsz,
                    conf=self.conf,
                    device=self._pt_device,
                    half=self._pt_half,
                    verbose=False,
                )
                if not res:
                    return np.zeros((0, 6), dtype=np.float32)
                boxes = res[0].boxes
                if boxes is None or len(boxes) == 0:
                    return np.zeros((0, 6), dtype=np.float32)
                xyxy = boxes.xyxy.detach().cpu().numpy()
                sc = boxes.conf.detach().cpu().numpy()[:, None]
                cl = boxes.cls.detach().cpu().numpy()[:, None]
                # 已为原图 xyxy，构造特殊标记交由上层直接跳过反算
                return ("_orig_xyxy_", np.hstack([xyxy, sc, cl]))

            with torch.inference_mode():
                ten = torch.from_numpy(blob).to(self._pt_device, non_blocking=True)
                if self._pt_half:
                    ten = ten.half()
                out = self._pt_model(ten)
                if isinstance(out, (tuple, list)):
                    out = out[0]
                return out.float().cpu().numpy()
        return None

    def raw(self, frame: np.ndarray | None) -> list[Detection]:
        """执行前处理、推理并反算回原图坐标（不含去重与排除）。"""
        if not self.available or frame is None or getattr(frame, "size", 0) == 0:
            return []
        fh, fw = frame.shape[:2]
        canvas, sx, sy, pad_x, pad_y = centered_letterbox(frame, imgsz=self.imgsz)
        blob = np.ascontiguousarray(
            (canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0)[None]
        )
        out = self._run_tensor(blob, frame)
        if isinstance(out, tuple) and len(out) == 2 and out[0] == "_orig_xyxy_":
            return parse_yolo_output(
                out[1],
                conf=self.conf,
                names=self.names,
                sx=1.0,
                sy=1.0,
                pad_x=0,
                pad_y=0,
                frame_w=fw,
                frame_h=fh,
                output_format="nms",
                class_groups=self.class_groups,
            )
        return parse_yolo_output(
            out,
            conf=self.conf,
            names=self.names,
            sx=sx,
            sy=sy,
            pad_x=pad_x,
            pad_y=pad_y,
            frame_w=fw,
            frame_h=fh,
            output_format=self.output_format,
            class_groups=self.class_groups,
        )

    def dedupe(self, dets: list[Detection]) -> list[Detection]:
        """同类 IoU 抑制；主角色左/中/右候选合并为单个 `player` 检测。"""
        players = [d for d in dets if self.class_groups.is_player_class(d.cls) or d.is_player]
        others = [d for d in dets if not (self.class_groups.is_player_class(d.cls) or d.is_player)]

        kept: list[Detection] = []
        for d in sorted(others, key=lambda item: -item.score):
            if all(_iou(d, k) <= self.iou_same for k in kept if k.cls == d.cls):
                kept.append(d)

        remaining = sorted(players, key=lambda item: -item.score)
        while remaining:
            best = remaining[0]
            cluster: list[Detection] = []
            rest: list[Detection] = []
            for p in remaining:
                if p is best or _iou(p, best) > self.iou_cross:
                    cluster.append(p)
                else:
                    rest.append(p)
            pose_scores: dict[str, float] = {}
            cls_scores: dict[int, float] = {}
            for p in cluster:
                cls_scores[p.cls] = max(cls_scores.get(p.cls, 0.0), p.score)
                pose = self.class_groups.pose_for_class(p.cls)
                if pose:
                    pose_scores[pose] = max(pose_scores.get(pose, 0.0), p.score)
            best_pose = self.class_groups.pose_for_class(best.cls)
            merged = Detection(
                cls=best.cls,
                score=best.score,
                x=best.x,
                y=best.y,
                w=best.w,
                h=best.h,
                name="player",
                group=f"player_{best_pose}" if best_pose else (best.group or "player"),
                player_scores=pose_scores,
                player_cls_scores=cls_scores,
            )
            kept.append(merged)
            remaining = rest
        return kept

    @staticmethod
    def is_excluded(det: Detection, exclude: list[tuple[int, int, int, int]]) -> bool:
        """若检测框中心落在任一排除矩形 `(x, y, w, h)` 内则丢弃。"""
        cx, cy = det.cx, det.cy
        for x, y, w, h in exclude:
            if w > 0 and h > 0 and x <= cx <= x + w and y <= cy <= y + h:
                return True
        return False

    def detect(
        self,
        frame: np.ndarray | None,
        exclude: list[tuple[int, int, int, int]] | None = None,
    ) -> list[Detection]:
        """执行检测 + 去重 + HUD/小地图区域排除。"""
        dets = self.dedupe(self.raw(frame))
        if exclude:
            dets = [d for d in dets if not self.is_excluded(d, exclude)]
        return dets

    def detect_grouped(
        self,
        frame: np.ndarray | None,
        exclude: list[tuple[int, int, int, int]] | None = None,
    ) -> GroupedDetections:
        """返回按 `cw` 语义分组的检测集合。"""
        dets = self.detect(frame, exclude=exclude)
        res = GroupedDetections(all_detections=dets)
        for d in dets:
            grp = d.group or self.class_groups.group_for_class(d.cls)
            if grp == "live_mobs":
                res.live_mobs.append(d)
            elif grp == "dying_mobs":
                res.dying_mobs.append(d)
            elif grp == "drops":
                res.drops.append(d)
            elif grp.startswith("player") or d.is_player:
                res.players.append(d)
                if res.player is None or d.score > res.player.score:
                    res.player = d
            else:
                res.others.append(d)
        return res
