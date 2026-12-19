# -*- coding: utf-8 -*-
"""去噪与小连通域剔除、连通域提取（来自 rootmask）。"""
import cv2
import numpy as np
from typing import Tuple, Optional


def get_component_at_pixel(
    mask: np.ndarray,
    row: int,
    col: int,
) -> Optional[np.ndarray]:
    """
    取包含像素 (row, col) 的 8 连通域的二值 mask，与原图同尺寸。
    """
    if mask.size == 0:
        return None
    h, w = mask.shape
    if not (0 <= row < h and 0 <= col < w):
        return None
    if not (mask[row, col] > 0):
        return None
    binary = np.ascontiguousarray(mask > 0).view(np.uint8)
    cv2.floodFill(binary, None, (col, row), 255, flags=8)
    np.equal(binary, 255, out=binary)
    binary *= 255
    return binary


def denoise_and_remove_small_components(
    mask: np.ndarray,
    morph_kernel_size: int = 3,
    min_component_area: int = 50,
    morph_open: bool = False,
) -> np.ndarray:
    """
    形态学去噪后剔除小连通域。
    """
    mask = np.ascontiguousarray(mask > 0).view(np.uint8)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (morph_kernel_size, morph_kernel_size)
    )
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    if morph_open:
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

    if min_component_area <= 1:
        return cleaned * 255
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    # Map all labels in one pass, independent of the number of surviving roots.
    keep = (stats[:, cv2.CC_STAT_AREA] >= min_component_area).astype(np.uint8)
    keep[0] = 0
    keep *= 255
    return keep[labels]
