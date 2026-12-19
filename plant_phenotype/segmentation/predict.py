# -*- coding: utf-8 -*-
"""批量预测：进程内调用，支持 run_batch_prediction 供 segmentation/runner 使用。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Callable, List, Tuple

import cv2
import numpy as np
from PIL import Image
import torch

from plant_phenotype.datasets import mask_io
from plant_phenotype.datasets.schema import LabelClass, default_color
from plant_phenotype.image_io import DEFAULT_IMAGE_EXTENSIONS, load_image_uint8_rgb
from plant_phenotype.models.build_model import build_model_from_config
from plant_phenotype.models.outputs import segmentation_logits


def _load_image_uint8_rgb(path: str) -> np.ndarray:
    return load_image_uint8_rgb(path)


def list_input_images(folder: Path) -> list[Path]:
    """Use the same source list for folder prediction, preview navigation and import."""
    return sorted(
        (p for p in folder.iterdir() if p.suffix.lower() in DEFAULT_IMAGE_EXTENSIONS
         and not p.stem.lower().endswith("_mask") and p.is_file()),
        key=lambda p: p.name,
    )


def validate_overrides(
    threshold: float | None,
    remove_small_objects: int | None,
    *,
    hysteresis_low: float | None = None,
) -> None:
    if threshold is not None and (type(threshold) not in (int, float) or not 0 <= threshold <= 1):
        raise ValueError("分割阈值须在 0 到 1 之间。")
    if remove_small_objects is not None and (type(remove_small_objects) is not int or remove_small_objects < 0):
        raise ValueError("最小连通域面积须为非负整数。")
    if hysteresis_low is not None and (type(hysteresis_low) not in (int, float) or not 0 <= hysteresis_low <= 1):
        raise ValueError("滞后低阈值须在 0 到 1 之间。")


def advanced_prediction_options(
    cfg: dict,
    *,
    sliding_window: bool | None = None,
    overlap: float | None = None,
    tta: bool | None = None,
    hysteresis_low: float | None = None,
    save_prob: bool | None = None,
) -> dict:
    """解析滑窗、TTA、滞后阈值、概率图保存与归一化方式，兼容旧权重默认值。"""
    predict_cfg = cfg.get("predict", {}) or {}
    data_cfg = cfg.get("data", {}) or {}
    sw = bool(predict_cfg.get("sliding_window", True)) if sliding_window is None else bool(sliding_window)
    ov = float(predict_cfg.get("overlap", 0.25)) if overlap is None else float(overlap)
    ov = max(0.0, min(0.75, ov))
    use_tta = bool(predict_cfg.get("tta", False)) if tta is None else bool(tta)
    raw_hyst = predict_cfg.get("hysteresis_low", None) if hysteresis_low is None else hysteresis_low
    hyst = float(raw_hyst) if raw_hyst is not None and float(raw_hyst) > 0 else None
    sp = bool(predict_cfg.get("save_prob", False)) if save_prob is None else bool(save_prob)
    norm = str(data_cfg.get("normalize", "legacy") or "legacy").lower().strip()
    return {
        "sliding_window": sw,
        "overlap": ov,
        "tta": use_tta,
        "hysteresis_low": hyst,
        "save_prob": sp,
        "normalize": norm,
    }


def prediction_parameters(cfg: dict, threshold: float | None = None,
                          remove_small_objects: int | None = None) -> tuple[tuple[int, int], float, int]:
    """Resolve both preview and batch settings without modifying cached checkpoints."""
    predict_cfg = cfg.get("predict", {})
    if threshold is None:
        # Older multiclass checkpoints inherited an unused binary threshold.
        if int(cfg.get("model", {}).get("classes", 1)) > 1:
            threshold = predict_cfg.get("min_confidence", 0.0)
        else:
            threshold = predict_cfg.get("threshold", 0.5)
    if remove_small_objects is None:
        remove_small_objects = predict_cfg.get("remove_small_objects", 0)
    validate_overrides(threshold, remove_small_objects)
    size = cfg.get("train", {}).get("patch_size", [512, 512])
    if isinstance(size, (int, float)):
        size = (size, size)
    if not isinstance(size, (list, tuple)) or len(size) < 2:
        size = (512, 512)
    return (max(1, int(size[0])), max(1, int(size[1]))), float(threshold), remove_small_objects


def checkpoint_defaults(path: Path) -> tuple[float, int]:
    """Inspect configuration only, without allocating the model or loading its weights into RAM."""
    ckpt = torch.load(path, map_location="meta", weights_only=True, mmap=True)
    _, threshold, area = prediction_parameters(ckpt["config"])
    return threshold, area


class ModelHolder:
    """One inference session per task, with a shared checkpoint cache."""

    _cache: dict[tuple[str, str, int], tuple] = {}
    _cuda_disabled = False

    def __init__(self, checkpoint_path: str, no_cuda: bool, cancel: Callable[[], bool] | None,
                 log: Callable[[str], None]):
        self.path = checkpoint_path
        self.cancel = cancel
        self.log = log
        self.device = torch.device("cpu")
        self.model = None
        _check_cancel(cancel)
        try:
            if not no_cuda and self._cuda_disabled:
                self.log("CUDA 不可用，本次分割使用 CPU。")
            elif not no_cuda:
                self.device = torch.device("cuda")
                if not torch.cuda.is_available():
                    self.device = torch.device("cpu")
            self.model, self.cfg = self.get(self.path, self.device)
        except RuntimeError as exc:
            self._handle_device_error(exc)
        if self.model is None:
            self.model, self.cfg = self.get(self.path, self.device)

    def _handle_device_error(self, exc: RuntimeError) -> None:
        message = str(exc).lower()
        if self.device.type != "cuda" or not any(token in message for token in (
            "cuda error:", "cuda out of memory", "cudnn_status_", "cublas_status_",
            "cuda driver error", "cuda error code",
        )):
            raise exc
        # Illegal access and device assertions invalidate the CUDA context across
        # tasks. Never move a broken model back to CPU or call empty_cache here.
        if any(token in message for token in (
            "illegal memory access", "device-side assert", "unspecified launch failure",
            "misaligned address", "illegal instruction",
        )):
            ModelHolder._cuda_disabled = True
        ModelHolder._cache = {k: v for k, v in self._cache.items() if k[1] != str(self.device)}
        self.model = None
        self.device = torch.device("cpu")
        _check_cancel(self.cancel)
        self.log(str(exc).splitlines()[0])
        self.log("GPU 推理失败，已切换到 CPU。")

    def predict(self, image_path: str, *args, **kwargs):
        try:
            return run_prediction(self.model, image_path, self.device, *args, cancel=self.cancel, **kwargs)
        except RuntimeError as exc:
            self._handle_device_error(exc)
        # Leave the exception handler first to release its traceback and tile buffers.
        self.model, _ = self.get(self.path, self.device)
        return run_prediction(self.model, image_path, self.device, *args, cancel=self.cancel, **kwargs)

    @classmethod
    def get(cls, checkpoint_path: str, device: torch.device):
        path = Path(checkpoint_path).resolve()
        device_key = str(device)
        key = (str(path), device_key, path.stat().st_mtime_ns)
        if key not in cls._cache:
            # Keep only the active checkpoint per device when switching models.
            cls._cache = {k: v for k, v in cls._cache.items() if k[1] != device_key}
            cls._cache[key] = load_model_and_config(checkpoint_path, device)
        return cls._cache[key]

    @classmethod
    def clear(cls) -> None:
        cls._cache.clear()


def load_model_and_config(checkpoint_path: str, device: torch.device):
    """从 checkpoint 加载模型和配置。"""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config")
    if cfg is None:
        raise ValueError("Checkpoint 中缺少 config，请使用本项目保存的 best_model.pth")
    model = build_model_from_config(cfg["model"], initialize_encoder=False)
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device)
    model.eval()
    return model, cfg


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _normalize_image_array(image: np.ndarray, normalize: str = "legacy") -> np.ndarray:
    """将 RGB 图像归一化为 float32 HWC 数组；旧权重默认沿用 (x/255-0.5)/0.5。"""
    if normalize == "imagenet":
        mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
        std = np.asarray(IMAGENET_STD, dtype=np.float32)
        if image.dtype == np.uint8:
            base = np.arange(256, dtype=np.float32) / 255.0
            out = np.empty(image.shape, dtype=np.float32)
            for c in range(3):
                table = (base - mean[c]) / std[c]
                out[:, :, c] = cv2.LUT(image[:, :, c], table)
            return out
        x = image.astype(np.float32) / 255.0
        return (x - mean) / std
    if image.dtype == np.uint8:
        # Evaluate the same float32 operations once per intensity.
        table = (np.arange(256, dtype=np.float32) / 255.0 - 0.5) / 0.5
        return cv2.LUT(image, table)
    x = image.astype(np.float32)
    x /= 255.0
    x -= 0.5
    x /= 0.5
    return x


def preprocess_image(image: np.ndarray, patch_size: tuple, *, normalize: str = "legacy") -> tuple:
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError(f"图像尺寸无效 (h={h}, w={w})，无法预测。请检查图像文件是否损坏或为空。")
    orig_h, orig_w = h, w
    ph, pw = patch_size
    if ph <= 0 or pw <= 0:
        raise ValueError(f"patch_size 须为正数，当前为 {patch_size}。")
    new_h = ((h + ph - 1) // ph) * ph
    new_w = ((w + pw - 1) // pw) * pw
    if new_h <= 0 or new_w <= 0:
        raise ValueError(f"对齐后尺寸无效 (new_h={new_h}, new_w={new_w})，无法 resize。")
    if (new_h, new_w) != (h, w):
        dsize = (int(new_w), int(new_h))
        if dsize[0] <= 0 or dsize[1] <= 0:
            raise ValueError(f"preprocess_image: 无效 dsize {dsize} (new_w={new_w}, new_h={new_h})")
        try:
            image = cv2.resize(image, dsize, interpolation=cv2.INTER_LINEAR)
        except cv2.error as e:
            raise RuntimeError(f"preprocess_image resize 失败: dsize={dsize}, image.shape={image.shape}") from e
    x = _normalize_image_array(image, normalize=normalize)
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
    return x, (orig_h, orig_w), (new_h, new_w)


def _window_starts(length: int, window: int, overlap: float) -> list[int]:
    if length <= window:
        return [0]
    stride = max(1, int(round(window * (1.0 - overlap))))
    starts = list(range(0, length - window + 1, stride))
    if starts[-1] != length - window:
        starts.append(length - window)
    return starts


def _blend_window(ph: int, pw: int) -> np.ndarray:
    """平滑 2D 余弦融合权重，消除重叠滑窗边界接缝。"""
    def _axis(n: int) -> np.ndarray:
        if n <= 1:
            return np.ones(1, dtype=np.float32)
        t = np.linspace(0.0, np.pi, n, dtype=np.float32)
        return 0.05 + 0.95 * (np.sin(t) ** 2)
    return np.outer(_axis(ph), _axis(pw)).astype(np.float32)


def _forward_logits_sliding(
    model: torch.nn.Module,
    x_chw: torch.Tensor,
    device: torch.device,
    patch_size: tuple[int, int],
    *,
    overlap: float = 0.25,
    cancel: Callable[[], bool] | None = None,
) -> np.ndarray:
    """对单张 (3, H, W) 张量按原尺度做重叠滑窗前向推理，返回 (C, H, W) float32 logits。"""
    _, h, w = x_chw.shape
    ph, pw = int(patch_size[0]), int(patch_size[1])
    pad_h = max(0, ph - h)
    pad_w = max(0, pw - w)
    if pad_h > 0 or pad_w > 0:
        mode = "reflect" if h > pad_h and w > pad_w else "replicate"
        x_in = torch.nn.functional.pad(x_chw.unsqueeze(0), (0, pad_w, 0, pad_h), mode=mode)[0]
    else:
        x_in = x_chw
    _, hp, wp = x_in.shape
    ys = _window_starts(hp, ph, overlap)
    xs = _window_starts(wp, pw, overlap)

    if len(ys) == 1 and len(xs) == 1:
        _check_cancel(cancel)
        tile = x_in.unsqueeze(0).to(device)
        with torch.inference_mode():
            out = segmentation_logits(model(tile))[0].detach().cpu().float().numpy()
        return out[:, :h, :w]

    win = _blend_window(ph, pw)
    acc: np.ndarray | None = None
    weight_acc = np.zeros((hp, wp), dtype=np.float32)
    for y in ys:
        for x in xs:
            _check_cancel(cancel)
            tile = x_in[:, y:y + ph, x:x + pw].contiguous().unsqueeze(0).to(device)
            with torch.inference_mode():
                logits_tile = segmentation_logits(model(tile))[0].detach().cpu().float().numpy()
            if acc is None:
                acc = np.zeros((logits_tile.shape[0], hp, wp), dtype=np.float32)
            acc[:, y:y + ph, x:x + pw] += logits_tile * win[None, :, :]
            weight_acc[y:y + ph, x:x + pw] += win
    assert acc is not None
    acc /= np.maximum(weight_acc[None, :, :], 1e-6)
    return acc[:, :h, :w]


def _logits_to_probs(logits: np.ndarray) -> np.ndarray:
    if logits.shape[0] == 1:
        with np.errstate(over="ignore"):
            return (1.0 / (1.0 + np.exp(-logits[0].astype(np.float32, copy=False))))[None, :, :]
    shifted = logits.astype(np.float32, copy=False) - logits.max(axis=0, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.maximum(exp.sum(axis=0, keepdims=True), 1e-8)


def predict_logits_sliding_window(
    model: torch.nn.Module,
    image: np.ndarray,
    device: torch.device,
    patch_size: tuple[int, int],
    *,
    overlap: float = 0.25,
    tta: bool = False,
    normalize: str = "legacy",
    cancel: Callable[[], bool] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """原尺度重叠滑窗预测，可选水平/垂直翻转 TTA；返回 (logits CHW, 可选 TTA 概率标准差 HW)。"""
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError(f"图像尺寸无效 (h={h}, w={w})，无法预测。请检查图像文件是否损坏或为空。")
    ph, pw = int(patch_size[0]), int(patch_size[1])
    if ph <= 0 or pw <= 0:
        raise ValueError(f"patch_size 须为正数，当前为 {patch_size}。")
    norm_arr = _normalize_image_array(image, normalize=normalize)
    base_tensor = torch.from_numpy(norm_arr).permute(2, 0, 1).contiguous().float()
    if not tta:
        logits = _forward_logits_sliding(model, base_tensor, device, (ph, pw), overlap=overlap, cancel=cancel)
        return logits, None

    views = [
        (base_tensor, lambda a: a),
        (torch.flip(base_tensor, dims=[2]), lambda a: a[:, :, ::-1]),
        (torch.flip(base_tensor, dims=[1]), lambda a: a[:, ::-1, :]),
    ]
    logits_sum: np.ndarray | None = None
    prob_views: list[np.ndarray] = []
    for view_tensor, unflip in views:
        _check_cancel(cancel)
        out = unflip(_forward_logits_sliding(model, view_tensor, device, (ph, pw), overlap=overlap, cancel=cancel))
        logits_sum = out.copy() if logits_sum is None else logits_sum + out
        probs = _logits_to_probs(out)
        prob_views.append(probs[0] if probs.shape[0] == 1 else probs.max(axis=0))
    assert logits_sum is not None
    mean_logits = np.ascontiguousarray(logits_sum / float(len(views)))
    tta_std = np.std(np.stack(prob_views, axis=0), axis=0).astype(np.float32)
    return mean_logits, tta_std


def compute_uncertainty(
    logits: np.ndarray,
    tta_std: np.ndarray | None = None,
    *,
    top_fraction: float = 0.05,
) -> tuple[float, np.ndarray]:
    """基于归一化香农熵（可选融合 TTA 分歧度）计算整图不确定性分值 [0, 1] 与逐像素不确定图。"""
    if logits.ndim == 4 and logits.shape[0] == 1:
        logits = logits[0]
    if logits.ndim == 2:
        logits = logits[None]
    eps = 1e-7
    if logits.shape[0] == 1:
        p = np.clip(_logits_to_probs(logits)[0], eps, 1.0 - eps)
        entropy = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p)).astype(np.float32)
    else:
        probs = np.clip(_logits_to_probs(logits), eps, 1.0)
        denom = float(np.log(logits.shape[0]))
        entropy = (-np.sum(probs * np.log(probs), axis=0) / max(denom, eps)).astype(np.float32)
    if tta_std is not None and tta_std.shape == entropy.shape:
        u_map = np.clip(0.7 * entropy + 0.3 * np.clip(tta_std * 2.0, 0.0, 1.0), 0.0, 1.0)
    else:
        u_map = np.clip(entropy, 0.0, 1.0)
    flat = u_map.ravel()
    if flat.size == 0:
        return 0.0, u_map
    k = max(1, min(flat.size, max(16, int(round(flat.size * top_fraction)))))
    if k >= flat.size:
        score = float(flat.mean())
    else:
        top_vals = np.partition(flat, flat.size - k)[flat.size - k:]
        score = float(top_vals.mean())
    return float(np.clip(score, 0.0, 1.0)), u_map


def logits_to_prob_uint8(logits: np.ndarray) -> np.ndarray:
    """生成单通道 uint8 概率/置信度图（二值：前景概率 0-255；多类：最大类别置信度 0-255）。"""
    if logits.ndim == 4 and logits.shape[0] == 1:
        logits = logits[0]
    if logits.ndim == 2:
        logits = logits[None]
    probs = _logits_to_probs(logits)
    scalar = probs[0] if probs.shape[0] == 1 else probs.max(axis=0)
    return np.clip(np.rint(scalar * 255.0), 0, 255).astype(np.uint8)


def prediction_classes(cfg: dict) -> list[LabelClass]:
    """Foreground channels in checkpoint order. A single-logit model uses 0/255."""
    model = cfg.get("model", {})
    channels = int(model.get("classes", 1))
    if channels == 1:
        return []
    labels = model.get("label_classes")
    if labels is None:
        return [LabelClass(i, str(i), default_color(i)) for i in range(1, channels)]
    classes = [LabelClass.from_dict(c) for c in labels]
    ids = {c.id for c in classes}
    if len(classes) != channels - 1 or len(ids) != len(classes) or any(i < 1 or i > 65535 for i in ids):
        raise ValueError("权重中的类别表与模型输出通道不匹配。")
    return classes


def _binary_mask(scores: np.ndarray, threshold: float) -> np.ndarray:
    mask = np.empty(scores.shape, np.uint8)
    # Preserve the sigmoid's rounding at the threshold without allocating
    # full-resolution probability maps or modifying the model output.
    rows = max(1, 524288 // max(1, scores.shape[1]))
    with np.errstate(over="ignore"):
        for start in range(0, len(scores), rows):
            block = scores[start:start + rows]
            probs = 1.0 / (1.0 + np.exp(-block))
            np.greater(probs, threshold, out=mask[start:start + rows])
    return mask


def _remove_small(mask: np.ndarray, minimum: int) -> np.ndarray:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = (stats[:, cv2.CC_STAT_AREA] >= minimum).astype(np.uint8)
    keep[0] = 0
    return keep[labels]


def _hysteresis_binary(scores: np.ndarray, high_threshold: float, low_threshold: float) -> np.ndarray:
    """双阈值滞后连接：保留与高置信根系种子连通的低阈值细根，抑制孤立噪点。"""
    strong = _binary_mask(scores, high_threshold)
    weak = _binary_mask(scores, low_threshold)
    if not strong.any() or not weak.any():
        return strong
    n_labels, labels = cv2.connectedComponents(weak, connectivity=8)
    keep = np.zeros(n_labels, dtype=np.uint8)
    keep[np.unique(labels[strong > 0])] = 1
    keep[0] = 0
    return keep[labels]


def postprocess(logits: np.ndarray, orig_size: tuple, pred_size: tuple, threshold: float | None = None,
                remove_small: int = 0, *, class_ids: list[int] | None = None,
                hysteresis_low: float | None = None) -> np.ndarray:
    """Return a binary 0/255 mask or an indexed class map at original resolution."""
    if logits.ndim == 4 and logits.shape[0] == 1:
        logits = logits[0]
    if logits.ndim == 2:
        logits = logits[None]
    if logits.ndim != 3 or not len(logits):
        raise ValueError(f"单张预测输出尺寸无效: {logits.shape}")
    channels = len(logits)
    if class_ids is not None and len(class_ids) != channels - 1:
        raise ValueError("权重中的类别表与模型输出通道不匹配。")
    if channels == 1:
        high = 0.5 if threshold is None else float(threshold)
        if hysteresis_low is not None and 0.0 < float(hysteresis_low) < high:
            mask = _hysteresis_binary(logits[0], high, float(hysteresis_low))
        else:
            mask = _binary_mask(logits[0], high)
        if remove_small > 1 and mask.size:
            mask = _remove_small(mask, remove_small)
        mask *= 255
    else:
        # Argmax is invariant under softmax. Adjacent classes are separate objects.
        ids = class_ids if class_ids is not None else list(range(1, channels))
        lookup = mask_io.to_storage_dtype(np.asarray([0, *ids]))
        mask = lookup[logits.argmax(axis=0)]
        if threshold is not None and threshold > 0:
            # Maximum softmax probability, in blocks to bound temporary memory.
            rows = max(1, 1048576 // max(1, channels * mask.shape[1]))
            for start in range(0, len(mask), rows):
                scores = logits[:, start:start + rows].astype(np.float32, copy=False)
                relative = scores - scores.max(axis=0)
                confidence = 1.0 / np.exp(relative, out=relative).sum(axis=0)
                mask[start:start + rows][confidence <= threshold] = 0
        if remove_small > 1 and mask.size:
            for label in np.unique(mask):
                if label:
                    selected = (mask == label).astype(np.uint8)
                    keep = _remove_small(selected, remove_small)
                    mask[selected != keep] = 0
    orig_h, orig_w = int(orig_size[0]), int(orig_size[1])
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"原始尺寸无效 (orig_w={orig_w}, orig_h={orig_h})，无法 resize mask。")
    if mask.size == 0 or mask.shape[0] <= 0 or mask.shape[1] <= 0:
        mask = np.zeros((orig_h, orig_w), dtype=mask.dtype)
    elif mask.shape != (orig_h, orig_w):
        dsize = (orig_w, orig_h)
        if dsize[0] <= 0 or dsize[1] <= 0:
            raise ValueError(f"postprocess: 无效 dsize {dsize}")
        try:
            mask = cv2.resize(mask, dsize, interpolation=cv2.INTER_NEAREST)
        except cv2.error as e:
            raise RuntimeError(
                f"postprocess resize 失败: dsize={dsize}, mask.shape={mask.shape}, orig_size={orig_size}"
            ) from e
    return np.ascontiguousarray(mask)


def _check_cancel(cancel: Callable[[], bool] | None) -> None:
    if cancel and cancel():
        raise RuntimeError("cancelled")


def run_prediction(
    model: torch.nn.Module,
    image_path: str,
    device: torch.device,
    patch_size: tuple,
    threshold: float,
    remove_small: int,
    cancel: Callable[[], bool] | None = None,
    *,
    image: np.ndarray | None = None,
    class_ids: list[int] | None = None,
    sliding_window: bool = True,
    overlap: float = 0.25,
    tta: bool = False,
    hysteresis_low: float | None = None,
    normalize: str = "legacy",
    return_details: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, float]:
    """单张图像预测，返回二值或类别编号掩码（return_details=True 时同时返回概率图与不确定性分值）。"""
    _check_cancel(cancel)
    if image is None:
        image = _load_image_uint8_rgb(image_path)
    _check_cancel(cancel)
    if image.size == 0 or image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ValueError(f"图像为空或尺寸为 0，无法预测: {image_path}")
    orig_size = (int(image.shape[0]), int(image.shape[1]))
    tta_std = None
    if sliding_window:
        logits, tta_std = predict_logits_sliding_window(
            model, image, device, patch_size,
            overlap=overlap, tta=tta, normalize=normalize, cancel=cancel,
        )
        pred_size = orig_size
    else:
        x, orig_size, pred_size = preprocess_image(image, patch_size, normalize=normalize)
        _check_cancel(cancel)
        x = x.to(device)
        with torch.inference_mode():
            logits = segmentation_logits(model(x))[0].detach().cpu().float().numpy()
        del x
    del image
    _check_cancel(cancel)
    mask = postprocess(
        logits, orig_size, pred_size, threshold, remove_small,
        class_ids=class_ids, hysteresis_low=hysteresis_low,
    )
    if return_details:
        uncertainty, _ = compute_uncertainty(logits, tta_std)
        prob_u8 = logits_to_prob_uint8(logits)
        if prob_u8.shape != orig_size:
            prob_u8 = cv2.resize(prob_u8, (orig_size[1], orig_size[0]), interpolation=cv2.INTER_LINEAR)
        return mask, prob_u8, uncertainty
    return mask


def run_batch_prediction(
    checkpoint_path: str,
    image_dir: str,
    output_dir: str,
    no_cuda: bool = False,
    line_callback: Optional[Callable[[str], None]] = None,
    image_files: Optional[List[str]] = None,
    cancel: Callable[[], bool] | None = None,
    *,
    threshold: float | None = None,
    remove_small_objects: int | None = None,
    tta: bool | None = None,
    hysteresis_low: float | None = None,
    save_prob: bool | None = None,
    sliding_window: bool | None = None,
    overlap: float | None = None,
) -> Tuple[int, List[str]]:
    """
    进程内批量预测。结果写入 output_dir/masks/（同步生成 uncertainty.json，可选写入 output_dir/probs/）。
    image_files 给出时只预测这些文件（可分布在不同目录，主名需唯一），忽略 image_dir 的内容。
    返回 (成功数, 失败文件名列表)。
    """
    def log(msg: str) -> None:
        if line_callback:
            line_callback(msg)
        else:
            print(msg)

    _check_cancel(cancel)
    session = ModelHolder(checkpoint_path, no_cuda, cancel, log)
    cfg = session.cfg
    classes = prediction_classes(cfg)
    class_ids = [c.id for c in classes]
    _check_cancel(cancel)
    patch_size, threshold, remove_small = prediction_parameters(cfg, threshold, remove_small_objects)
    adv = advanced_prediction_options(
        cfg, sliding_window=sliding_window, overlap=overlap,
        tta=tta, hysteresis_low=hysteresis_low, save_prob=save_prob,
    )
    validate_overrides(threshold, remove_small, hysteresis_low=adv["hysteresis_low"])

    output_dir_p = Path(output_dir)
    if image_files is not None:
        image_paths = [Path(f) for f in image_files]
    else:
        image_dir_p = Path(image_dir)
        if not image_dir_p.is_dir():
            raise FileNotFoundError(f"图像目录不存在: {image_dir}")
        image_paths = list_input_images(image_dir_p)
    if len({p.stem.lower() for p in image_paths}) != len(image_paths):
        raise ValueError("存在同主名图像，分割掩码会重名，请先区分图像文件名。")
    masks_dir = output_dir_p / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    probs_dir = output_dir_p / "probs"
    if adv["save_prob"]:
        probs_dir.mkdir(parents=True, exist_ok=True)

    if not image_paths:
        log(f"未在 {image_dir} 下找到图像文件")
        return 0, []

    log(f"共 {len(image_paths)} 张图像，输出目录: {output_dir}")
    success_count = 0
    failed: List[str] = []
    uncertainties: dict[str, float] = {}

    for image_path in image_paths:
        _check_cancel(cancel)
        name = image_path.name
        stem = image_path.stem
        mask_out_path = masks_dir / f"{stem}_mask.png"
        try:
            mask, prob_u8, unc = session.predict(
                str(image_path), patch_size, threshold, remove_small, class_ids=class_ids,
                sliding_window=adv["sliding_window"], overlap=adv["overlap"],
                tta=adv["tta"], hysteresis_low=adv["hysteresis_low"],
                normalize=adv["normalize"], return_details=True,
            )
            _check_cancel(cancel)
            mask_io.write_label_mask(mask_out_path, mask, classes or None)
            if adv["save_prob"]:
                Image.fromarray(prob_u8, mode="L").save(probs_dir / f"{stem}_prob.png", format="PNG")
            uncertainties[stem] = round(float(unc), 6)
        except Exception as e:
            # A stop request is not a corrupt image or an inference failure.
            _check_cancel(cancel)
            if session.model is None:
                raise  # A failed CPU reload cannot be fixed by advancing to the next image.
            failed.append(name)
            log(f"  [错误] {name}: {e}")
        else:
            success_count += 1
            log(f"  {name} -> {mask_out_path.name} (不确定性 {unc:.3f})")

    if uncertainties:
        (output_dir_p / "uncertainty.json").write_text(
            json.dumps(uncertainties, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    _check_cancel(cancel)
    return success_count, failed


def main() -> None:
    parser = argparse.ArgumentParser(description="批量根系分割")
    parser.add_argument("--threshold", type=float, help="分割阈值（0–1）")
    parser.add_argument("--hysteresis-low", type=float, default=None, help="滞后低阈值（0–1，0 关闭）")
    parser.add_argument("--remove_small_objects", type=int, help="最小连通域面积，0 关闭过滤")
    parser.add_argument("--tta", action="store_true", help="启用水平/垂直翻转测试时增强")
    parser.add_argument("--save-prob", action="store_true", help="保存单通道概率图到 probs/")
    parser.add_argument("--no-sliding-window", action="store_true", help="关闭滑窗，退回整图缩放推理")
    parser.add_argument("--checkpoint", type=str, default="workspace/runs/training/best_model.pth")
    parser.add_argument("--image_dir", type=str, default="workspace/datasets/data/images")
    parser.add_argument("--output_dir", type=str, default="workspace/outputs")
    parser.add_argument("--no_cuda", action="store_true")
    args = parser.parse_args()
    run_batch_prediction(
        args.checkpoint, args.image_dir, args.output_dir,
        threshold=args.threshold, remove_small_objects=args.remove_small_objects,
        hysteresis_low=args.hysteresis_low,
        tta=True if args.tta else None,
        save_prob=True if args.save_prob else None,
        sliding_window=False if args.no_sliding_window else None,
        no_cuda=args.no_cuda, line_callback=print,
    )


if __name__ == "__main__":
    main()
