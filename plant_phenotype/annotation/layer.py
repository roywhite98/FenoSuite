"""标注层：与图像同尺寸的 RGBA 图层，支持笔刷/橡皮/油漆桶。"""
from __future__ import annotations

import cv2
import numpy as np
from collections import deque
from enum import Enum
from typing import Tuple, Optional

from plant_phenotype.datasets.mask_io import label_ids, palette_rgba


class BrushShape(Enum):
    CIRCLE = "circle"
    SQUARE = "square"


def _circle_mask(radius: int) -> np.ndarray:
    """半径 radius 的圆形 mask，True 为内部。"""
    d = 2 * radius + 1
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return (x * x + y * y <= radius * radius).astype(np.uint8)


def _square_mask(size: int) -> np.ndarray:
    """边长 size 的方形 mask。"""
    return np.ones((size, size), dtype=np.uint8)


def _otsu_threshold(gray: np.ndarray) -> int:
    """大津法求二值化阈值，gray 为 uint8 灰度图。"""
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 128
    sum_total = np.dot(np.arange(256), hist)
    best_var = 0.0
    best_t = 0
    w0 = 0.0
    sum0 = 0.0
    for t in range(256):
        w0 += hist[t]
        if w0 <= 0:
            continue
        w1 = total - w0
        if w1 <= 0:
            break
        sum0 += t * hist[t]
        u0 = sum0 / w0
        u1 = (sum_total - sum0) / w1
        var_between = w0 * w1 * (u0 - u1) ** 2
        if var_between > best_var:
            best_var = var_between
            best_t = t
    return best_t


def _gray(image: np.ndarray, dtype=np.uint8) -> np.ndarray:
    """Keep the integer luminance rounding used by existing annotations."""
    if image.ndim == 2:
        return image.astype(dtype, copy=False)
    gray = np.empty(image.shape[:2], dtype=dtype)
    rows = max(1, 524288 // image.shape[1])
    for start in range(0, len(image), rows):
        block = image[start:start + rows]
        acc = np.int32 if dtype == np.int32 else np.uint32
        gray[start:start + rows] = (
            block[:, :, 0].astype(acc) * 299
            + block[:, :, 1].astype(acc) * 587
            + block[:, :, 2].astype(acc) * 114
        ) // 1000
    return gray


def _limited_fill(component, x, y, limit):
    """Keep the original left/right/up/down BFS order when a fill is capped."""
    padded = np.pad(component.view(np.uint8), 1)
    stride = padded.shape[1]
    pixels = memoryview(padded).cast('B')
    seed = (y + 1) * stride + x + 1
    queue = deque([seed])
    pixels[seed] = 2
    count = 1
    while queue and count < limit:
        pos = queue.popleft()
        for neighbor in (pos - 1, pos + 1, pos - stride, pos + stride):
            if pixels[neighbor] == 1:
                pixels[neighbor] = 2
                queue.append(neighbor)
                count += 1
    return padded[1:-1, 1:-1] == 2


def otsu_threshold_for_image(image: np.ndarray) -> int:
    """根据图像（H,W）或（H,W,3）计算大津阈值，供 UI 设置阈值滑块。"""
    if image is None or image.size == 0:
        return 128
    return _otsu_threshold(_gray(image))


class AnnotationLayer:
    """与图像同尺寸的标注层，未标注为透明(0)，标注处为给定颜色+不透明。"""

    def __init__(self, width: int, height: int, color: Tuple[int, int, int] = (0, 255, 0)):
        self.width = width
        self.height = height
        self.color = color
        # 空层不分配 RGBA；常见的 8 位类别层只保留一份可编辑编号图。
        self._data: Optional[np.ndarray] = None
        self.class_colors = {}
        self.active_class = 1
        self._labels = None
        self._palette = None

    def set_classes(self, colors: dict[int, tuple[int, int, int]], index=None) -> None:
        """类别编号独立于显示颜色。只更新调色板时保留已有像素。"""
        if not colors or min(colors) < 1 or max(colors) > 65535:
            raise ValueError("前景类别编号应在 1 到 65535 之间")
        last = int(max(colors))
        dtype = np.uint8 if last <= 255 else np.uint16
        lut = np.zeros((256 if last <= 255 else 65536, 4), np.uint8)
        for cid, rgb in colors.items():
            lut[cid] = (*rgb, 255)
        if index is None:
            index = self._labels
        if index is None:
            labels = np.zeros((self.height, self.width), dtype)
            if self._data is not None:
                labels[self._data[:, :, 3] != 0] = next(iter(colors))
        elif index is self._labels and self.class_colors.keys() <= colors.keys():
            # 仅补充类别或改色时，已有编号仍有效，无需再次扫描像素。
            labels = index.astype(dtype, copy=False)
        else:
            if index.shape != (self.height, self.width) or index.dtype.kind not in "ui":
                raise ValueError("需要与原图尺寸一致的整数类别编号图。")
            if index.size and ((index.dtype.kind == "i" and index.min() < 0) or index.max() > last):
                raise ValueError("掩码含未定义的类别编号")
            if len(colors) != last and any(i and i not in colors for i in label_ids(index)):
                raise ValueError("掩码含未定义的类别编号")
            # 调色板变化可复用自己的数组，外部输入（包括预取缓存）必须隔离。
            labels = index.astype(dtype, order="C", copy=index is not self._labels)
        self._labels = labels
        self._palette = lut
        self._data = None
        self.class_colors = dict(colors)
        self.select_class(self.active_class if self.active_class in colors else next(iter(colors)))

    def select_class(self, class_id: int) -> None:
        self.color = self.class_colors[class_id]
        self.active_class = class_id

    def get_class_mask(self) -> np.ndarray:
        if self._labels is None:
            return self.get_foreground_mask().view(np.uint8)
        return self._labels.copy()

    def clear(self) -> None:
        if self._data is not None:
            self._data.fill(0)
        if self._labels is not None:
            self._labels.fill(0)

    def copy(self) -> AnnotationLayer:
        other = AnnotationLayer(self.width, self.height, self.color)
        other.replace_with(self)
        return other

    def get_foreground_mask(self) -> np.ndarray:
        if self._labels is not None:
            return self._labels != 0
        if self._data is None:
            return np.zeros((self.height, self.width), bool)
        return self._data[:, :, 3] > 0

    def get_mask_rgb(self) -> np.ndarray:
        if self._labels is not None:
            return self._palette[:, :3][self._labels]
        if self._data is None:
            return np.zeros((self.height, self.width, 3), np.uint8)
        return self._data[:, :, :3].copy()

    def _clamp(self, x: int, y: int) -> Tuple[int, int]:
        return (max(0, min(self.width - 1, x)), max(0, min(self.height - 1, y)))

    def _get_kernel(self, brush_size: int, shape: BrushShape) -> np.ndarray:
        radius = brush_size // 2
        if shape == BrushShape.CIRCLE:
            return _circle_mask(radius)
        return _square_mask(2 * radius + 1)

    def _apply_stamp_with_kernel(
        self, cx: int, cy: int, kernel: np.ndarray, is_erase: bool
    ) -> None:
        kh, kw = kernel.shape
        x0 = cx - kw // 2
        y0 = cy - kh // 2
        x1 = x0 + kw
        y1 = y0 + kh
        dx0 = max(0, -x0)
        dy0 = max(0, -y0)
        x0 = max(0, x0)
        y0 = max(0, y0)
        x1 = min(self.width, x1)
        y1 = min(self.height, y1)
        kx0 = dx0
        ky0 = dy0
        kx1 = kx0 + (x1 - x0)
        ky1 = ky0 + (y1 - y0)
        if x0 >= x1 or y0 >= y1:
            return
        k = kernel[ky0:ky1, kx0:kx1]
        self._paint(np.s_[y0:y1, x0:x1], k.view(bool), is_erase)

    def _paint(self, rect, mask, is_erase):
        if self._labels is not None:
            self._labels[rect][mask] = 0 if is_erase else self.active_class
            if self._data is None:
                return
        if self._data is None:
            if is_erase:
                return
            self._data = np.zeros((self.height, self.width, 4), np.uint8)
        target = self._data[rect]
        # A single masked write updates all four channels together.
        value = 0 if is_erase else np.array((*self.color, 255), np.uint8).view(np.uint32)[0]
        target.view(np.uint32)[..., 0][mask] = value

    def _fill_component(self, region, x, y, is_erase, max_pixels):
        # inRange returns 0/255. Mark only the seed's four-connected region.
        region[y, x] = 255
        area, _, _, (left, top, width, height) = cv2.floodFill(region, None, (x, y), 1, flags=4)
        rect = np.s_[top:top + height, left:left + width]
        selected = region[rect] == 1
        if area > max_pixels:
            selected = _limited_fill(selected, x - left, y - top, max_pixels)
            dx, dy, width, height = cv2.boundingRect(selected.view(np.uint8))
            left += dx
            top += dy
            rect = np.s_[top:top + height, left:left + width]
            selected = selected[dy:dy + height, dx:dx + width]
        self._paint(rect, selected, is_erase)
        return left, top, width, height

    def stroke(
        self,
        from_xy: Tuple[int, int],
        to_xy: Tuple[int, int],
        brush_size: int,
        shape: BrushShape,
        is_erase: bool,
    ) -> None:
        x0, y0 = from_xy
        x1, y1 = to_xy
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        kernel = self._get_kernel(brush_size, shape)
        for i in range(steps + 1):
            t = i / steps
            x = int(round(x0 + t * (x1 - x0)))
            y = int(round(y0 + t * (y1 - y0)))
            self._apply_stamp_with_kernel(x, y, kernel, is_erase)

    def single_stamp(
        self,
        x: int,
        y: int,
        brush_size: int,
        shape: BrushShape,
        is_erase: bool,
    ) -> None:
        kernel = self._get_kernel(brush_size, shape)
        self._apply_stamp_with_kernel(x, y, kernel, is_erase)

    def fill_at(
        self,
        x: int,
        y: int,
        is_erase: bool,
        base_image: Optional[np.ndarray] = None,
        tolerance: int = 32,
        max_pixels: int = 2_000_000,
    ) -> Optional[tuple[int, int, int, int]]:
        x, y = self._clamp(x, y)
        if base_image is None or base_image.shape[:2] != (self.height, self.width):
            return
        ref = base_image if base_image.ndim == 2 else base_image[:, :, :3]
        if ref.dtype != np.uint8:
            ref = ref.astype(np.int32)
        seed = np.atleast_1d(ref[y, x]).astype(np.int64)
        low, high = (seed - tolerance).tolist(), (seed + tolerance).tolist()
        region = cv2.inRange(ref, tuple(low), tuple(high))
        return self._fill_component(region, x, y, is_erase, max_pixels)

    def fill_at_otsu(
        self,
        x: int,
        y: int,
        is_erase: bool,
        base_image: Optional[np.ndarray] = None,
        threshold: int = 128,
        max_pixels: int = 2_000_000,
    ) -> Optional[tuple[int, int, int, int]]:
        """基于阈值的填充：先对底图二值化（阈值为 0–255，可由大津法得到），再从点击处连通填充。"""
        x, y = self._clamp(x, y)
        threshold = max(0, min(255, threshold))
        if base_image is None or base_image.shape[:2] != (self.height, self.width):
            return
        gray = _gray(base_image)
        # Equality belongs to both ranges, including clicks below the threshold.
        low, high = (threshold, 255) if gray[y, x] >= threshold else (0, threshold)
        region = cv2.inRange(gray, int(low), int(high))
        return self._fill_component(region, x, y, is_erase, max_pixels)

    def fill_at_region_growing(
        self,
        x: int,
        y: int,
        is_erase: bool,
        base_image: Optional[np.ndarray] = None,
        tolerance: int = 32,
        max_pixels: int = 2_000_000,
    ) -> Optional[tuple[int, int, int, int]]:
        """区域增长法填充：从种子点出发，将灰度与种子点差值在 tolerance 内的连通像素填入。"""
        x, y = self._clamp(x, y)
        tolerance = max(0, min(255, tolerance))
        if base_image is None or base_image.shape[:2] != (self.height, self.width):
            return
        gray = _gray(base_image, np.int32)
        seed = int(gray[y, x])
        region = cv2.inRange(gray, int(seed - tolerance), int(seed + tolerance))
        return self._fill_component(region, x, y, is_erase, max_pixels)

    def apply_mask(self, mask: np.ndarray, is_erase: bool = False) -> None:
        if mask.shape[:2] != (self.height, self.width):
            return
        if mask.ndim == 2:
            self._paint(..., mask.astype(bool, copy=False), is_erase)
        elif mask.ndim == 3:
            self._paint(..., mask.any(axis=-1), is_erase)

    def replace_with(self, other: AnnotationLayer) -> None:
        if other.width != self.width or other.height != self.height:
            raise ValueError("size mismatch")
        self._data = other._data.copy() if other._labels is None and other._data is not None else None
        self._labels = None if other._labels is None else other._labels.copy()
        self._palette = other._palette
        self.class_colors = other.class_colors.copy()
        self.active_class = other.active_class
        self.color = other.color

    def get_display_data(self) -> Optional[np.ndarray]:
        """只读显示缓冲区。返回二维索引图、RGBA 图或空层。"""
        if self._labels is None:
            return self._data
        if self._labels.dtype == np.uint8:
            return self._labels
        # Qt 没有 16 位索引图。首次显示时展开一次，后续仅更新编辑区域。
        return self.get_data_readonly()

    def get_rgba(self) -> np.ndarray:
        if self._data is not None:
            return self._data.copy()
        if self._labels is None:
            return np.zeros((self.height, self.width, 4), np.uint8)
        return palette_rgba(self._labels, self._palette)

    def get_data_readonly(self) -> np.ndarray:
        if self._data is None:
            self._data = self.get_rgba()
        return self._data
