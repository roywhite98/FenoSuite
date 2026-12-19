# -*- coding: utf-8 -*-
"""封装批量预测与单张预览。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Callable, List, Tuple

import cv2
import numpy as np

from plant_phenotype.datasets import mask_io
from plant_phenotype.datasets.schema import LabelClass
from plant_phenotype.image_io import load_image_uint8_rgb

from plant_phenotype.segmentation.predict import (
    run_batch_prediction as _run_batch_prediction,
    ModelHolder,
    advanced_prediction_options,
    prediction_classes,
    prediction_parameters,
    _check_cancel,
)


def _load_image_rgb_uint8(path: str) -> np.ndarray:
    return load_image_uint8_rgb(path)


def overlay_mask_on_image(
    image_rgb: np.ndarray, mask: np.ndarray, color: Tuple[int, int, int] = (0, 255, 0), alpha: float = 0.45,
    classes: list[LabelClass] | None = None,
) -> np.ndarray:
    """按类别颜色半透明叠加。旧二值模型沿用指定的单色。"""
    if classes:
        return mask_io.overlay(image_rgb, mask, classes, alpha)
    c = np.array(color, dtype=np.float32)
    opacity = np.float32(alpha)
    weight = np.float32(1) - opacity
    if image_rgb.dtype == np.uint8:
        levels = np.arange(256, dtype=np.float32)[:, None, None]
        table = np.clip(levels * weight + c * opacity, 0, 255).astype(np.uint8)
        out = cv2.LUT(image_rgb, table)
        cv2.copyTo(image_rgb, (mask <= 0).view(np.uint8), out)
        return out
    out = image_rgb.astype(np.float32)
    foreground = mask > 0
    out[foreground] = out[foreground] * weight + c * opacity
    return np.clip(out, 0, 255).astype(np.uint8)


def run_single_preview(
    checkpoint_path: str,
    image_path: str,
    no_cuda: bool = False,
    cancel: Callable[[], bool] | None = None,
    *, include_classes: bool = False,
    threshold: float | None = None,
    remove_small_objects: int | None = None,
    tta: bool | None = None,
    hysteresis_low: float | None = None,
    sliding_window: bool | None = None,
    overlap: float | None = None,
    line_callback: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, list[LabelClass]]:
    """单张图像预测，可将前景类别表连同原图和掩码一起返回。"""
    session = ModelHolder(checkpoint_path, no_cuda, cancel, line_callback or print)
    cfg = session.cfg
    classes = prediction_classes(cfg)
    patch_size, threshold, remove_small = prediction_parameters(cfg, threshold, remove_small_objects)
    adv = advanced_prediction_options(
        cfg, sliding_window=sliding_window, overlap=overlap,
        tta=tta, hysteresis_low=hysteresis_low,
    )
    _check_cancel(cancel)
    img_rgb = _load_image_rgb_uint8(image_path)
    mask = session.predict(
        image_path, patch_size, threshold, remove_small,
        image=img_rgb, class_ids=[c.id for c in classes],
        sliding_window=adv["sliding_window"], overlap=adv["overlap"],
        tta=adv["tta"], hysteresis_low=adv["hysteresis_low"],
        normalize=adv["normalize"],
    )
    _check_cancel(cancel)
    if include_classes:
        return img_rgb, mask, classes
    return img_rgb, mask


def run_batch_prediction(
    checkpoint_path: str,
    image_dir: str,
    output_dir: str,
    segment_task_root: Optional[Path] = None,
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
) -> tuple[int, List[str]]:
    """
    对 image_dir 下所有图片（或 image_files 指定的文件）做语义分割，结果写入 output_dir/masks/。
    在当前进程中调用预测逻辑。
    返回 (成功数, 失败文件名列表)。
    """
    # segment_task_root 已废弃，保留参数兼容
    return _run_batch_prediction(
        threshold=threshold,
        remove_small_objects=remove_small_objects,
        tta=tta,
        hysteresis_low=hysteresis_low,
        save_prob=save_prob,
        sliding_window=sliding_window,
        overlap=overlap,
        checkpoint_path=checkpoint_path,
        image_dir=image_dir,
        output_dir=output_dir,
        no_cuda=no_cuda,
        line_callback=line_callback,
        image_files=image_files,
        cancel=cancel,
    )
