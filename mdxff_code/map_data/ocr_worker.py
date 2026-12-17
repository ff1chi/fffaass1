"""纯 Python 异步隔离 OCR 工作器（基于 `rapidocr_onnxruntime`）。

设计规范：
    1. 彻底移除闭源 `tuse.exe` 依赖与临时 PNG 文件中转；
    2. 保留 `preprocess_roi()` 先 `cv2.INTER_CUBIC` 放大再 `THRESH_BINARY` 二值化的顺序；
    3. 采用「投递最新 / 非阻塞取最新」队列模型，绝不阻塞 60 Hz 采集与定位循环；
    4. 支持独立后台线程（默认）与可选进程隔离模式，支持注入测试替身与 `stop()` 优雅退出。
"""
from __future__ import annotations

import logging
import multiprocessing
import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from common.config import WORKSPACE_ROOT, resolve_workspace_path
from map_data.glyph_ocr import GlyphOcr, extract_white_glyph_mask

log = logging.getLogger("bot.ocr")

DEFAULT_REC_MODEL_REL_PATH = "assets/ocr/en_PP-OCRv4_rec_infer.onnx"
DEFAULT_REC_KEYS_REL_PATH = "assets/ocr/en_dict.txt"

OCR_UPSCALE = 3.0
OCR_BINARIZE = 210
OCR_PAD_Y = 8
OCR_PAD_X = 16
OCR_BIN_PAD_Y = 12
OCR_BIN_PAD_X = 24
OCR_TITLE_TARGET_H = 48
OCR_TITLE_PAD_Y = 12
OCR_TITLE_PAD_X = 16


def _strip_border_lines(mask: np.ndarray, line_ratio: float = 0.75) -> tuple[int, int, int, int]:
    """剥除掩模四周的 1~2px 整行/整列边框线，返回有效区域 `(x0, y0, x1, y1)`（右/下开区间）。"""
    h, w = mask.shape[:2]
    y0, y1 = 0, h
    x0, x1 = 0, w
    max_y_strip = min(3, max(0, h // 4))
    max_x_strip = min(3, max(0, w // 8))

    for _ in range(max_y_strip):
        if y1 - y0 <= 4:
            break
        if float(mask[y0, x0:x1].mean()) >= line_ratio:
            y0 += 1
        else:
            break
    for _ in range(max_y_strip):
        if y1 - y0 <= 4:
            break
        if float(mask[y1 - 1, x0:x1].mean()) >= line_ratio:
            y1 -= 1
        else:
            break
    for _ in range(max_x_strip):
        if x1 - x0 <= 4:
            break
        if float(mask[y0:y1, x0].mean()) >= line_ratio:
            x0 += 1
        else:
            break
    for _ in range(max_x_strip):
        if x1 - x0 <= 4:
            break
        if float(mask[y0:y1, x1 - 1].mean()) >= line_ratio:
            x1 -= 1
        else:
            break
    return x0, y0, x1, y1


def _resize_to_target_height(
    gray: np.ndarray,
    target_h: int = OCR_TITLE_TARGET_H,
    scale: float | None = None,
) -> np.ndarray:
    """等比缩放至目标高度（默认 48px），放大时使用 INTER_CUBIC 提升小字号分辨度。"""
    h, w = gray.shape[:2]
    if h <= 0 or w <= 0:
        return gray
    if scale is not None and scale > 0:
        fx = float(scale)
    else:
        fx = max(1.0, min(6.0, float(target_h) / float(h)))
    if abs(fx - 1.0) < 1e-3:
        return gray
    new_w = max(1, int(round(w * fx)))
    new_h = max(1, int(round(h * fx)))
    interp = cv2.INTER_CUBIC if fx >= 1.0 else cv2.INTER_AREA
    return cv2.resize(gray, (new_w, new_h), interpolation=interp)


def preprocess_inverted_gray_roi(
    roi_bgr: np.ndarray | None,
    scale: float | None = None,
    target_h: int = OCR_TITLE_TARGET_H,
    pad_x: int = OCR_TITLE_PAD_X,
    pad_y: int = OCR_TITLE_PAD_Y,
) -> np.ndarray | None:
    """备选预处理：灰度反相 + 对比度拉伸 + 高度归一化 + 纯白留白（白底黑字）。"""
    if roi_bgr is None:
        return None
    if getattr(roi_bgr, "size", 0) == 0:
        return roi_bgr

    g = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY) if roi_bgr.ndim == 3 else roi_bgr.copy()
    h, w = g.shape[:2]
    if h >= 6:
        # 裁去极亮/极暗整行上下边框
        top_std = float(g[0].std())
        bot_std = float(g[-1].std())
        y0 = 1 if top_std < 6.0 else 0
        y1 = h - 1 if (bot_std < 6.0 and (h - 1 - y0) >= 4) else h
        g = g[y0:y1, :]

    inv = 255 - g
    lo = float(np.percentile(inv, 5))
    hi = float(np.percentile(inv, 95))
    if hi - lo > 12.0:
        inv = np.clip((inv.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0.0, 255.0).astype(np.uint8)

    inv = _resize_to_target_height(inv, target_h=target_h, scale=scale)
    if pad_x > 0 or pad_y > 0:
        inv = cv2.copyMakeBorder(
            inv,
            pad_y,
            pad_y,
            pad_x,
            pad_x,
            cv2.BORDER_CONSTANT,
            value=255,
        )
    if roi_bgr.ndim == 3:
        return cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)
    return inv


def preprocess_adaptive_roi(
    roi_bgr: np.ndarray | None,
    scale: float | None = None,
    pad_x: int = OCR_TITLE_PAD_X,
    pad_y: int = OCR_TITLE_PAD_Y,
) -> np.ndarray | None:
    """备选预处理：3x INTER_CUBIC 放大 + 灰度反相 + 高斯自适应阈值 + 纯白留白（白底黑字）。"""
    if roi_bgr is None:
        return None
    if getattr(roi_bgr, "size", 0) == 0:
        return roi_bgr

    g = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY) if roi_bgr.ndim == 3 else roi_bgr.copy()
    h, _w = g.shape[:2]
    if h >= 6:
        top_std = float(g[0].std())
        bot_std = float(g[-1].std())
        y0 = 1 if top_std < 6.0 else 0
        y1 = h - 1 if (bot_std < 6.0 and (h - 1 - y0) >= 4) else h
        g = g[y0:y1, :]

    use_scale = OCR_UPSCALE if (scale is None or scale <= 0) else float(scale)
    if abs(use_scale - 1.0) >= 1e-3:
        interp = cv2.INTER_CUBIC if use_scale >= 1.0 else cv2.INTER_AREA
        g = cv2.resize(g, None, fx=use_scale, fy=use_scale, interpolation=interp)

    inv = 255 - g
    bin_img = cv2.adaptiveThreshold(
        inv,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        21,
        10,
    )
    if pad_x > 0 or pad_y > 0:
        bin_img = cv2.copyMakeBorder(
            bin_img,
            pad_y,
            pad_y,
            pad_x,
            pad_x,
            cv2.BORDER_CONSTANT,
            value=255,
        )
    if roi_bgr.ndim == 3:
        return cv2.cvtColor(bin_img, cv2.COLOR_GRAY2BGR)
    return bin_img


def preprocess_title_roi(
    roi_bgr: np.ndarray | None,
    scale: float | None = None,
    target_h: int = OCR_TITLE_TARGET_H,
    pad_x: int = OCR_TITLE_PAD_X,
    pad_y: int = OCR_TITLE_PAD_Y,
) -> np.ndarray | None:
    """彩色主文字行裁剪 + 3x INTER_CUBIC 放大（保留抗锯齿与深色阴影，不做硬二值化与大白边）。"""
    del target_h, pad_x, pad_y
    if roi_bgr is None:
        return None
    if getattr(roi_bgr, "size", 0) == 0:
        return roi_bgr

    mask = extract_white_glyph_mask(roi_bgr)
    if mask is None or getattr(mask, "size", 0) == 0:
        return None
    ys, xs = np.nonzero(mask)
    if xs.size < 4:
        return None

    h, w = roi_bgr.shape[:2]
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    crop = roi_bgr[max(0, y0 - 2) : min(h, y1 + 3), max(0, x0 - 2) : min(w, x1 + 3)]
    if getattr(crop, "size", 0) == 0:
        return None

    use_scale = OCR_UPSCALE if (scale is None or scale <= 0) else float(scale)
    if abs(use_scale - 1.0) < 1e-3:
        return crop.copy()
    interp = cv2.INTER_CUBIC if use_scale >= 1.0 else cv2.INTER_AREA
    return cv2.resize(crop, None, fx=use_scale, fy=use_scale, interpolation=interp)


def _estimate_border_bg(gray: np.ndarray) -> int:
    """估计 ROI 四周背景灰度值，用于填充边距避免产生人工黑边干扰 DBNet。"""
    if gray.size == 0:
        return 0
    if gray.shape[0] < 2 or gray.shape[1] < 2:
        return int(np.median(gray))
    border = np.concatenate([gray[0, :], gray[-1, :], gray[1:-1, 0], gray[1:-1, -1]])
    return int(round(float(np.median(border))))


def preprocess_roi(
    roi_bgr: np.ndarray | None,
    scale: float | None = None,
    thresh: int | None = None,
    pad_x: int | None = None,
    pad_y: int | None = None,
) -> np.ndarray | None:
    """OCR 前预处理：先 `INTER_CUBIC` 放大再二值化，并加背景色边框防 DBNet 贴边漏字。"""
    if roi_bgr is None:
        return None
    if getattr(roi_bgr, "size", 0) == 0:
        return roi_bgr

    use_scale = OCR_UPSCALE if scale is None else float(scale)
    use_thresh = OCR_BINARIZE if thresh is None else int(thresh)
    is_binarized = bool(use_thresh and use_thresh > 0)
    default_pad_x = OCR_BIN_PAD_X if is_binarized else OCR_PAD_X
    default_pad_y = OCR_BIN_PAD_Y if is_binarized else OCR_PAD_Y
    use_pad_x = default_pad_x if pad_x is None else max(0, int(pad_x))
    use_pad_y = default_pad_y if pad_y is None else max(0, int(pad_y))

    g = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY) if roi_bgr.ndim == 3 else roi_bgr
    # 顺序不可调换：必须先 INTER_CUBIC 放大保留灰度过渡，再执行二值化
    if use_scale and use_scale != 1.0:
        g = cv2.resize(g, None, fx=use_scale, fy=use_scale, interpolation=cv2.INTER_CUBIC)
    if is_binarized:
        _, g = cv2.threshold(g, use_thresh, 255, cv2.THRESH_BINARY)
    if use_pad_x > 0 or use_pad_y > 0:
        bg_val = 0 if is_binarized else _estimate_border_bg(g)
        g = cv2.copyMakeBorder(
            g,
            use_pad_y,
            use_pad_y,
            use_pad_x,
            use_pad_x,
            cv2.BORDER_CONSTANT,
            value=bg_val,
        )
    if roi_bgr.ndim == 3:
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    return g


def _extract_text_and_score_from_rapidocr(raw_res: Any) -> tuple[str, float]:
    """解析 RapidOCR 返回结构并返回 `(拼接文本, 平均置信度)`。"""
    if raw_res is None:
        return "", 0.0
    if isinstance(raw_res, str):
        t = raw_res.strip()
        return (t, 1.0) if t else ("", 0.0)
    if isinstance(raw_res, tuple) and len(raw_res) >= 1:
        raw_res = raw_res[0]
    if not raw_res:
        return "", 0.0
    if isinstance(raw_res, str):
        t = raw_res.strip()
        return (t, 1.0) if t else ("", 0.0)

    items: list[tuple[float, float, str, float]] = []
    for entry in raw_res:
        if isinstance(entry, str):
            t = entry.strip()
            if t:
                items.append((0.0, 0.0, t, 1.0))
            continue
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            # use_det=False, use_cls=False, use_rec=True 返回 [[text, score], ...]
            if len(entry) == 2 and isinstance(entry[0], str) and not isinstance(entry[1], str):
                t = entry[0].strip()
                if t:
                    try:
                        sc = float(entry[1])
                    except Exception:  # noqa: BLE001
                        sc = 1.0
                    items.append((0.0, 0.0, t, sc))
                continue
            box, text = entry[0], entry[1]
            t = str(text or "").strip()
            if not t:
                continue
            try:
                x0 = float(box[0][0])
                y0 = float(box[0][1])
            except Exception:  # noqa: BLE001
                x0, y0 = 0.0, 0.0
            sc = 1.0
            if len(entry) >= 3:
                try:
                    sc = float(entry[2])
                except Exception:  # noqa: BLE001
                    sc = 1.0
            items.append((y0, x0, t, sc))
    if not items:
        return "", 0.0
    # 按行（近似 Y）和从左到右（X）拼接
    items.sort(key=lambda it: (round(it[0] / 8.0), it[1]))
    joined = " ".join(it[2] for it in items).strip()
    mean_score = sum(it[3] for it in items) / float(len(items))
    return joined, float(mean_score)


def _extract_text_from_rapidocr(raw_res: Any) -> str:
    """解析 RapidOCR 返回结构 `(list[[box, text, score]], elapse)`、单行 `(list[[text, score]], elapse)` 或纯字符串。"""
    text, _score = _extract_text_and_score_from_rapidocr(raw_res)
    return text


def _recognize_with_fallback(
    eng: Callable[..., Any],
    roi_bgr: np.ndarray,
    scale: float | None = None,
    use_preprocess: bool = True,
) -> str:
    """优先使用纯白字形前景图识别；若掩模提取为空或 RapidOCR 返回空，则安全回退 3x INTER_CUBIC 灰度反相/自适应阈值图重试。"""
    if not use_preprocess:
        raw = _invoke_ocr_engine(eng, roi_bgr)
        return _extract_text_from_rapidocr(raw)

    primary = preprocess_title_roi(roi_bgr, scale=scale)
    if primary is not None and getattr(primary, "size", 0) > 0:
        best_txt, _best_score = _extract_text_and_score_from_rapidocr(_invoke_ocr_engine(eng, primary))
        if best_txt:
            return best_txt

    fallback_scale = OCR_UPSCALE if (scale is None or scale <= 0) else float(scale)
    for fallback_fn in (preprocess_inverted_gray_roi, preprocess_adaptive_roi):
        alt = fallback_fn(roi_bgr, scale=fallback_scale)
        if alt is None or getattr(alt, "size", 0) == 0:
            continue
        alt_txt, _alt_score = _extract_text_and_score_from_rapidocr(_invoke_ocr_engine(eng, alt))
        if alt_txt:
            return alt_txt

    return ""


def _invoke_ocr_engine(eng: Callable[..., Any], img: np.ndarray) -> Any:
    """优先走 RapidOCR 单行直认（跳过 DBNet 检测与方向分类），兼容单参数测试替身。"""
    try:
        return eng(img, use_det=False, use_cls=False, use_rec=True)
    except TypeError:
        return eng(img)


def _resolve_rapidocr_rec_paths(
    rec_model_path: str | Path | None = None,
    rec_keys_path: str | Path | None = None,
    root: str | Path = WORKSPACE_ROOT,
) -> tuple[str | None, str | None]:
    """解析 PP-OCRv4 英文识别模型与字典路径；默认自动探测工作区资产，缺失时安全降级为 `(None, None)`。"""
    explicit_model = rec_model_path is not None and bool(str(rec_model_path).strip())
    explicit_keys = rec_keys_path is not None and bool(str(rec_keys_path).strip())

    model_p = (
        resolve_workspace_path(rec_model_path, root=root)
        if explicit_model
        else resolve_workspace_path(DEFAULT_REC_MODEL_REL_PATH, root=root)
    )
    if not model_p.is_file():
        if explicit_model:
            log.warning("指定的 RapidOCR 识别模型不存在，安全降级为默认模型: %s", model_p)
        return None, None

    keys_p = (
        resolve_workspace_path(rec_keys_path, root=root)
        if explicit_keys
        else resolve_workspace_path(DEFAULT_REC_KEYS_REL_PATH, root=root)
    )
    if keys_p.is_file():
        return str(model_p), str(keys_p)

    if not explicit_model:
        return None, None

    if explicit_keys:
        log.warning("指定的 RapidOCR 字典文件不存在，仅传入识别模型路径: %s", keys_p)
    return str(model_p), None


def _create_rapidocr_engine(
    rec_model_path: str | Path | None = None,
    rec_keys_path: str | Path | None = None,
    root: str | Path = WORKSPACE_ROOT,
):
    """在工作线程/进程内延迟构建 RapidOCR 实例，支持 PP-OCRv4 英文 ONNX 模型并限制单线程避免抢占主 UI GIL。"""
    cv2.setNumThreads(1)
    from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-untyped]

    resolved_model, resolved_keys = _resolve_rapidocr_rec_paths(
        rec_model_path=rec_model_path,
        rec_keys_path=rec_keys_path,
        root=root,
    )
    rec_kwargs: dict[str, Any] = {}
    if resolved_model is not None:
        rec_kwargs["rec_model_path"] = resolved_model
        if resolved_keys is not None:
            rec_kwargs["rec_keys_path"] = resolved_keys
        log.info(
            "RapidOCR 启用 PP-OCRv4 英文识别模型: model=%s keys=%s",
            resolved_model,
            resolved_keys or "<default>",
        )

    try:
        return RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1, **rec_kwargs)
    except TypeError:
        if rec_kwargs:
            try:
                return RapidOCR(**rec_kwargs)
            except TypeError:
                pass
        return RapidOCR()


def _process_ocr_main(
    req_q: Any,
    resp_q: Any,
    stop_ev: Any,
    scale: float | None,
    thresh: int | None,
    glyph_library_path: str | None = None,
    use_glyph_ocr: bool = False,
    rec_model_path: str | None = None,
    rec_keys_path: str | None = None,
) -> None:
    """独立子进程 OCR 循环（供 backend='process' 可选隔离模式使用）。"""
    cv2.setNumThreads(1)
    glyph_ocr: GlyphOcr | None = None
    if use_glyph_ocr:
        try:
            glyph_ocr = GlyphOcr(library_path=glyph_library_path)
        except Exception as exc:  # noqa: BLE001
            log.warning("子进程 GlyphOcr 初始化失败（回退 RapidOCR）: %s", exc)
    engine: Any = None
    engine_err = ""

    while not stop_ev.is_set():
        try:
            item = req_q.get(timeout=0.1)
        except queue.Empty:
            continue
        if item is None:
            break
        # 丢弃积压旧帧，仅处理队列里最新一块 ROI（保留字模热重载控制消息）
        need_reload = False
        if isinstance(item, tuple) and len(item) == 2 and item[0] == "__reload_glyphs__":
            need_reload = True
            item = None
        while True:
            try:
                newer = req_q.get_nowait()
                if newer is None:
                    return
                if isinstance(newer, tuple) and len(newer) == 2 and newer[0] == "__reload_glyphs__":
                    need_reload = True
                    continue
                item = newer
            except queue.Empty:
                break
        if need_reload and use_glyph_ocr:
            try:
                glyph_ocr = GlyphOcr(library_path=glyph_library_path)
            except Exception as exc:  # noqa: BLE001
                log.warning("子进程热重载 GlyphOcr 失败（保持旧库）: %s", exc)
        if item is None:
            continue
        roi, stamp = item
        try:
            if glyph_ocr is not None:
                g_txt, _g_conf, g_misses = glyph_ocr.recognize(roi)
                if g_txt and not g_misses:
                    resp_q.put((g_txt, stamp, ""))
                    continue
            if engine is None and not engine_err:
                try:
                    engine = _create_rapidocr_engine(
                        rec_model_path=rec_model_path,
                        rec_keys_path=rec_keys_path,
                    )
                except Exception as exc:  # noqa: BLE001
                    engine_err = f"RapidOCR 初始化失败: {type(exc).__name__}: {exc}"
            if engine is None:
                resp_q.put(("", stamp, engine_err or "RapidOCR 不可用"))
                continue
            txt = _recognize_with_fallback(engine, roi, scale=scale, use_preprocess=True)
            resp_q.put((txt, stamp, ""))
        except Exception as exc:  # noqa: BLE001
            resp_q.put(("", stamp, f"RapidOCR 推理失败: {type(exc).__name__}: {exc}"))


class OcrWorker:
    """纯 Python 隔离异步 OCR 工作器（以 GlyphOcr 白色点阵字模库为主，仅字库未收齐时回退 RapidOCR 候选提示）。"""

    def __init__(
        self,
        backend: str = "thread",
        ocr_engine: Callable[[np.ndarray], Any] | None = None,
        binarize: int | None = None,
        scale: float | None = None,
        use_preprocess: bool = True,
        glyph_ocr: GlyphOcr | None = None,
        glyph_library_path: str | Path | None = None,
        use_glyph_ocr: bool = False,
        rec_model_path: str | Path | None = None,
        rec_keys_path: str | Path | None = None,
        root: str | Path = WORKSPACE_ROOT,
    ) -> None:
        b = str(backend or "thread").lower()
        if b not in ("thread", "process"):
            raise ValueError(f"不支持的 OCR backend: {backend!r}（仅支持 'thread' / 'process'）")
        if b == "process" and (ocr_engine is not None or glyph_ocr is not None):
            # 自定义不可 pickle 替身自动切回线程隔离
            b = "thread"
        self.backend = b
        self._engine = ocr_engine
        self.binarize = binarize
        self.scale = scale
        self.use_preprocess = bool(use_preprocess)
        self.use_glyph_ocr = bool(use_glyph_ocr)
        self._root: Path = Path(root)
        self._rec_model_path: str | None = (
            str(rec_model_path) if rec_model_path is not None and str(rec_model_path).strip() else None
        )
        self._rec_keys_path: str | None = (
            str(rec_keys_path) if rec_keys_path is not None and str(rec_keys_path).strip() else None
        )
        self._glyph_library_path: str | None = (
            str(glyph_library_path) if glyph_library_path is not None and str(glyph_library_path).strip() else None
        )
        if glyph_ocr is not None:
            self._glyph_ocr: GlyphOcr | None = glyph_ocr
        elif self.use_glyph_ocr:
            self._glyph_ocr = GlyphOcr(library_path=self._glyph_library_path)
        else:
            self._glyph_ocr = None

        self._lock = threading.Lock()
        self._glyph_lock = threading.Lock()
        self._pending: np.ndarray | None = None
        self._pending_stamp: float = 0.0
        self._text: str = ""
        self._text_stamp: float = 0.0
        self._error: str = ""
        self._calls: int = 0
        self._generation: int = 0

        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None

        # process 模式资源
        self._proc: Any = None
        self._req_q: Any = None
        self._resp_q: Any = None
        self._proc_stop: Any = None
        self._drain_thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        if self._stop.is_set():
            return False
        if self.backend == "process":
            return self._proc is not None and self._proc.is_alive()
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> bool:
        """启动隔离 OCR 后台工作器（幂等）。"""
        cv2.setNumThreads(1)
        if self.running:
            return True
        self._stop.clear()
        if self.backend == "process":
            ctx = multiprocessing.get_context("spawn")
            self._req_q = ctx.Queue(maxsize=4)
            self._resp_q = ctx.Queue(maxsize=16)
            self._proc_stop = ctx.Event()
            self._proc = ctx.Process(
                target=_process_ocr_main,
                args=(
                    self._req_q,
                    self._resp_q,
                    self._proc_stop,
                    self.scale,
                    self.binarize,
                    self._glyph_library_path,
                    self.use_glyph_ocr,
                    self._rec_model_path,
                    self._rec_keys_path,
                ),
                name="ocr-worker-proc",
                daemon=True,
            )
            self._proc.start()
            self._drain_thread = threading.Thread(
                target=self._drain_process_responses,
                name="ocr-resp-drain",
                daemon=True,
            )
            self._drain_thread.start()
            log.info("OCR worker(process) 已启动 pid=%s", self._proc.pid)
            return True

        self._thread = threading.Thread(target=self._loop, name="ocr-worker", daemon=True)
        self._thread.start()
        log.info("OCR worker(thread, rapidocr_onnxruntime) 已启动")
        return True

    def stop(self) -> None:
        """优雅停止后台工作器并释放线程/进程句柄。"""
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._proc_stop is not None:
            self._proc_stop.set()
        if self._req_q is not None:
            try:
                self._req_q.put_nowait(None)
            except Exception:  # noqa: BLE001
                pass
        if self._proc is not None:
            self._proc.join(timeout=2.0)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=1.0)
            self._proc = None
        if self._drain_thread is not None:
            self._drain_thread.join(timeout=1.0)
            self._drain_thread = None

    def clear_result(self) -> None:
        """换图时清空在途与已缓存 OCR 结果，并递增世代号阻断旧结果回写。"""
        with self._lock:
            self._generation += 1
            self._pending = None
            self._pending_stamp = 0.0
            self._text = ""
            self._text_stamp = 0.0
            self._error = ""

    def submit(self, roi_bgr: np.ndarray | None) -> None:
        """非阻塞投递最新 ROI；积压的旧请求会被覆盖丢弃。"""
        if roi_bgr is None or getattr(roi_bgr, "size", 0) == 0:
            return
        stamp = time.monotonic()
        roi_copy = roi_bgr.copy()
        if self.backend == "process" and self._req_q is not None:
            while True:
                try:
                    self._req_q.put_nowait((roi_copy, stamp))
                    break
                except queue.Full:
                    try:
                        self._req_q.get_nowait()
                    except queue.Empty:
                        break
            return

        with self._lock:
            self._pending = roi_copy
            self._pending_stamp = stamp
        self._wake.set()

    def latest(self) -> tuple[str, float]:
        """非阻塞获取最新识别文本与时间戳 `(text, stamp)`。"""
        if self.backend == "process" and self._resp_q is not None:
            self._drain_once()
        with self._lock:
            return self._text, self._text_stamp

    @property
    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "backend": self.backend,
                "running": self.running,
                "calls": self._calls,
                "text": self._text,
                "text_age_s": (time.monotonic() - self._text_stamp) if self._text_stamp else 0.0,
                "error": self._error,
                "pending": self._pending is not None,
            }

    def _ensure_engine(self) -> Callable[[np.ndarray], Any] | None:
        if self._engine is not None:
            return self._engine
        try:
            self._engine = _create_rapidocr_engine(
                rec_model_path=self._rec_model_path,
                rec_keys_path=self._rec_keys_path,
                root=self._root,
            )
            return self._engine
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._error = f"RapidOCR 加载失败: {type(exc).__name__}: {exc}"
            log.warning("%s", self._error)
            return None

    def collect_title_glyphs(
        self,
        roi_bgr: np.ndarray | None,
        exact_text: str,
        save: bool = True,
    ) -> tuple[bool, int, str]:
        """将已确认地图名的标题 ROI 收入白色点阵字模库并立即热生效（无需重启）。"""
        if not self.use_glyph_ocr or not self.use_preprocess or self._glyph_ocr is None:
            return False, 0, "glyph_ocr_disabled"
        if roi_bgr is None or getattr(roi_bgr, "size", 0) == 0:
            return False, 0, "empty_roi"
        clean_text = (exact_text or "").strip()
        if not clean_text:
            return False, 0, "empty_exact_text"
        with self._glyph_lock:
            ok, added, msg = self._glyph_ocr.collect_from_title(
                roi_bgr,
                clean_text,
                save=save,
            )
            char_cnt = self._glyph_ocr.library.char_count
            tpl_cnt = self._glyph_ocr.library.template_count
        if ok and added > 0:
            log.info(
                "白色字模库已自动收录 %d 个新字模 (%s)，当前共 %d 字符/%d 模板",
                added,
                clean_text,
                char_cnt,
                tpl_cnt,
            )
            if self.backend == "process" and self._req_q is not None:
                try:
                    self._req_q.put_nowait(("__reload_glyphs__", 0.0))
                except Exception:  # noqa: BLE001
                    pass
        return ok, added, msg

    def _recognize_sync(self, roi_bgr: np.ndarray) -> tuple[str, str]:
        if self.use_glyph_ocr and self.use_preprocess and self._glyph_ocr is not None:
            try:
                with self._glyph_lock:
                    g_txt, _g_conf, g_misses = self._glyph_ocr.recognize(roi_bgr)
                if g_txt and not g_misses:
                    return g_txt, ""
            except Exception as exc:  # noqa: BLE001
                log.debug("GlyphOcr 识别异常（回退 RapidOCR）: %s", exc)

        eng = self._ensure_engine()
        if eng is None:
            with self._lock:
                return "", self._error or "OCR 引擎不可用"
        try:
            txt = _recognize_with_fallback(
                eng,
                roi_bgr,
                scale=self.scale,
                use_preprocess=self.use_preprocess,
            )
            return txt, ""
        except Exception as exc:  # noqa: BLE001
            return "", f"OCR 推理异常: {type(exc).__name__}: {exc}"

    def _loop(self) -> None:
        cv2.setNumThreads(1)
        while not self._stop.is_set():
            if not self._wake.wait(0.1):
                continue
            self._wake.clear()
            with self._lock:
                roi = self._pending
                stamp = self._pending_stamp
                gen = self._generation
                self._pending = None
            if roi is None:
                continue
            text, err = self._recognize_sync(roi)
            with self._lock:
                self._calls += 1
                if gen != self._generation:
                    continue
                if err:
                    self._error = err
                else:
                    self._error = ""
                    if text:
                        self._text = text
                        self._text_stamp = stamp

    def _drain_once(self) -> None:
        if self._resp_q is None:
            return
        while True:
            try:
                text, stamp, err = self._resp_q.get_nowait()
            except queue.Empty:
                break
            with self._lock:
                self._calls += 1
                if err:
                    self._error = err
                else:
                    self._error = ""
                    if text:
                        self._text = text
                        self._text_stamp = stamp

    def _drain_process_responses(self) -> None:
        while not self._stop.is_set():
            self._drain_once()
            time.sleep(0.01)


class SyncOcr:
    """同步 OCR 包装（仅限离线工具与校准脚本使用，禁止在 60Hz 主循环调用）。"""

    def __init__(
        self,
        ocr_engine: Callable[[np.ndarray], Any] | None = None,
        binarize: int | None = None,
        scale: float | None = None,
        use_preprocess: bool = True,
        glyph_ocr: GlyphOcr | None = None,
        glyph_library_path: str | Path | None = None,
        use_glyph_ocr: bool = False,
        rec_model_path: str | Path | None = None,
        rec_keys_path: str | Path | None = None,
        root: str | Path = WORKSPACE_ROOT,
    ) -> None:
        self.worker = OcrWorker(
            backend="thread",
            ocr_engine=ocr_engine,
            binarize=binarize,
            scale=scale,
            use_preprocess=use_preprocess,
            glyph_ocr=glyph_ocr,
            glyph_library_path=glyph_library_path,
            use_glyph_ocr=use_glyph_ocr,
            rec_model_path=rec_model_path,
            rec_keys_path=rec_keys_path,
            root=root,
        )

    def collect_title_glyphs(
        self,
        roi_bgr: np.ndarray | None,
        exact_text: str,
        save: bool = True,
    ) -> tuple[bool, int, str]:
        """收集已确认地图名的标题白字字模并立即热更新同步包装器内部字库。"""
        return self.worker.collect_title_glyphs(roi_bgr, exact_text, save=save)

    def recognize(self, roi_bgr: np.ndarray | None) -> str:
        if roi_bgr is None or getattr(roi_bgr, "size", 0) == 0:
            return ""
        text, _err = self.worker._recognize_sync(roi_bgr)
        return text
