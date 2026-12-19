"""Local object detection, returning editable regions in the original RGB image."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from . import Roi


_MODEL_ERROR = "不兼容的 YOLO 检测模型"


def _decode(output: np.ndarray) -> np.ndarray:
    """Convert YOLOv8/11 Detect or an end-to-end export to xyxy, score, class."""
    if output.ndim == 3 and output.shape[0] == 1:
        output = output[0]
    if output.ndim != 2:
        raise RuntimeError(_MODEL_ERROR)
    if output.shape[1] == 6:  # [N, 6], including exports with embedded NMS
        return output.astype(np.float64)
    if output.shape[1] == 5 and output.shape[0] != 5:  # transposed single-class model
        output = output.T
    if output.shape[0] < 5:
        raise RuntimeError(_MODEL_ERROR)
    # [4 + classes, N], with centre coordinates and class probabilities.
    rows = output.T.astype(np.float32, copy=False)
    centre, half = rows[:, :2], rows[:, 2:4] / 2
    classes = rows[:, 4:].argmax(axis=1)
    scores = rows[np.arange(len(rows)), 4 + classes]
    return np.column_stack((centre - half, centre + half, scores, classes))


def _onnx_boxes(image: np.ndarray, path: Path) -> np.ndarray:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("缺少 onnxruntime") from exc
    try:
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise RuntimeError("ONNX 模型加载失败") from exc
    inputs = session.get_inputs()
    task = session.get_modelmeta().custom_metadata_map.get("task", "detect")
    if len(inputs) != 1 or len(session.get_outputs()) != 1 or task != "detect":
        raise RuntimeError(_MODEL_ERROR)
    spec = inputs[0]
    dtype = {"tensor(float)": np.float32, "tensor(float16)": np.float16}.get(spec.type)
    if (dtype is None or len(spec.shape) != 4
            or any(isinstance(d, int) and d != n for d, n in zip(spec.shape[:2], (1, 3)))):
        raise RuntimeError(_MODEL_ERROR)

    # Letterbox without stretching long, narrow roots. Keep the actual rounded
    # dimensions and asymmetric padding so inverse mapping is pixel accurate.
    height, width = image.shape[:2]
    h, w = (d if isinstance(d, int) and d > 0 else 640 for d in spec.shape[2:])
    scale = min(w / width, h / height)
    rw, rh = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (w - rw) // 2, (h - rh) // 2
    padded = np.full((h, w, 3), 114, np.uint8)
    padded[top:top + rh, left:left + rw] = cv2.resize(image, (rw, rh))
    tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=dtype)
    tensor /= 255
    boxes = _decode(session.run(None, {spec.name: tensor})[0])
    boxes[:, :4] -= (left, top, left, top)
    boxes[:, :4] *= (width, height, width, height)
    boxes[:, :4] /= (rw, rh, rw, rh)
    return boxes


def _pt_boxes(image: np.ndarray, path: Path, confidence: float, iou: float) -> np.ndarray:
    # Opt out of network checks and dependency installation on first import.
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("缺少 ultralytics") from exc
    try:
        model = YOLO(str(path))
    except Exception as exc:
        raise RuntimeError(_MODEL_ERROR) from exc
    if model.task != "detect":
        raise RuntimeError(_MODEL_ERROR)
    # Ultralytics treats ndarray inputs as BGR and returns original coordinates.
    result = model.predict(
        source=np.ascontiguousarray(image[:, :, ::-1]), conf=confidence, iou=iou,
        verbose=False, save=False,
    )[0]
    return result.boxes.data.cpu().numpy()


def detect_roots(
    image_rgb: np.ndarray, model_path: str | Path, confidence: float = 0.25, iou: float = 0.45
) -> list[Roi]:
    """Run a Faster R-CNN, ONNX or trusted Ultralytics detector."""
    path = Path(model_path)
    if not path.is_file() or path.suffix.lower() not in {".onnx", ".pt", ".pth"}:
        raise RuntimeError("请选择有效的本地检测权重。")
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8 or not image_rgb.size:
        raise RuntimeError("无效的 RGB 图像")
    if not (0 <= confidence <= 1 and 0 <= iou <= 1):
        raise RuntimeError("置信度或 IoU 阈值超出范围")
    if path.suffix.lower() == ".pth":
        from plant_phenotype.detection.predict import Detector
        return Detector(path, confidence, iou).predict(image_rgb)
    if path.suffix.lower() == ".onnx":
        rows = _onnx_boxes(image_rgb, path)
    else:
        rows = _pt_boxes(image_rgb, path, confidence, iou)

    h, w = image_rgb.shape[:2]
    rows = rows[np.isfinite(rows).all(axis=1) & (rows[:, 4] >= confidence) & (rows[:, 4] <= 1)]
    rows = rows[(rows[:, 5] >= 0) & (rows[:, 5] == np.floor(rows[:, 5]))]
    np.clip(rows[:, :4], 0, (w, h, w, h), out=rows[:, :4])
    rows = rows[(rows[:, 2] > rows[:, 0]) & (rows[:, 3] > rows[:, 1])]
    regions = []
    for cls in np.unique(rows[:, 5]):
        group = rows[rows[:, 5] == cls]
        xywh = group[:, :4].copy()
        xywh[:, 2:] -= xywh[:, :2]
        keep = cv2.dnn.NMSBoxes(xywh.tolist(), group[:, 4].tolist(), 0.0, iou)
        for index in np.asarray(keep).ravel():
            x1, y1, x2, y2, score, _ = group[index]
            regions.append(Roi(int(x1), int(y1), int(np.ceil(x2)), int(np.ceil(y2)), float(score), int(cls)))
    return sorted(regions, key=lambda region: region.score, reverse=True)
