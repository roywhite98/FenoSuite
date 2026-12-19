# -*- coding: utf-8 -*-
"""图像分割对外门面（预览 / 批量 / 叠加）。"""
from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import numpy as np
from plant_phenotype.datasets.schema import LabelClass

from plant_phenotype.segmentation.runner import (
    overlay_mask_on_image as _overlay_mask_on_image,
    run_batch_prediction as _run_batch_prediction,
    run_single_preview as _run_single_preview,
)


class SegmentationFacade:
    def preview(
        self,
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
        return _run_single_preview(
            checkpoint_path, image_path, no_cuda, cancel=cancel, line_callback=line_callback,
            include_classes=include_classes, threshold=threshold,
            remove_small_objects=remove_small_objects, tta=tta,
            hysteresis_low=hysteresis_low, sliding_window=sliding_window, overlap=overlap,
        )

    def batch_predict(
        self,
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
    ) -> Tuple[int, List]:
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

    def overlay_mask(
        self,
        image_rgb: np.ndarray,
        mask: np.ndarray,
        color: Tuple[int, int, int] = (0, 255, 0),
        alpha: float = 0.45,
        classes: list[LabelClass] | None = None,
    ) -> np.ndarray:
        return _overlay_mask_on_image(image_rgb, mask, color=color, alpha=alpha, classes=classes)


_default_facade = SegmentationFacade()


def get_facade() -> SegmentationFacade:
    return _default_facade
