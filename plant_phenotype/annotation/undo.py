"""标注层操作的撤销/重做栈。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import zlib

import cv2
import numpy as np

from .layer import AnnotationLayer


_BLOCK_PIXELS = 262144  # 8 的倍数，仅最后一块可能需要补位。


def _pack_labels(labels: np.ndarray, colors: dict) -> np.ndarray:
    """背景为 0，按类别顺序编码为 1、2、3，类别 ID 和显示颜色互不影响。"""
    if len(colors) > 3:
        return np.frombuffer(zlib.compress(labels, level=1), np.uint8)
    if len(colors) == 1 and labels.dtype == np.uint8:
        return np.packbits(labels)

    ids = tuple(colors)
    pixels = labels.reshape(-1)
    compressor = zlib.compressobj(level=1) if len(ids) > 1 else None
    encoded = bytearray()
    for start in range(0, pixels.size, _BLOCK_PIXELS):
        block = pixels[start:start + _BLOCK_PIXELS]
        # 三个前景类别加背景恰好占两位，第三类的高、低位都为 1。
        third = block == ids[2] if len(ids) == 3 else None
        for cid in ids[:2]:
            plane = block == cid
            if third is not None:
                plane |= third
            packed = np.packbits(plane)
            encoded.extend(compressor.compress(packed) if compressor else packed)
    if compressor:
        encoded.extend(compressor.flush())
    return np.frombuffer(encoded, np.uint8)


def _restore_labels(layer: AnnotationLayer, data: np.ndarray) -> None:
    """解码到新图层的独立编号图，避免生成整幅临时标签或 RGBA 图。"""
    pixels = layer._labels.reshape(-1)
    ids = tuple(layer.class_colors)
    if len(ids) > 3:
        pixels[:] = np.frombuffer(zlib.decompress(data), pixels.dtype)
        return
    planes = min(2, len(ids))
    packed = data if planes == 1 else np.frombuffer(zlib.decompress(data), np.uint8)
    lut = np.zeros(256, pixels.dtype)
    lut[1:len(ids) + 1] = ids
    for start in range(0, pixels.size, _BLOCK_PIXELS):
        block = pixels[start:start + _BLOCK_PIXELS]
        offset = start // 8 * planes
        size = (block.size + 7) // 8 * planes
        bits = packed[offset:offset + size].reshape(planes, -1)
        codes = np.unpackbits(bits, axis=1, count=block.size)
        if planes == 2:
            codes[1] <<= 1
            codes[0] |= codes[1]
        cv2.LUT(codes[:1], lut, dst=block.reshape(1, -1))


@dataclass
class _Snapshot:
    width: int
    height: int
    color: tuple
    data: np.ndarray
    colors: dict | None = None
    active_class: int = 1

    @classmethod
    def capture(cls, layer: AnnotationLayer):
        if layer.class_colors:
            data = _pack_labels(layer._labels, layer.class_colors)
            return cls(layer.width, layer.height, layer.color, data,
                       layer.class_colors.copy(), layer.active_class)
        rgba = layer.get_data_readonly()
        pixels = rgba.view(np.uint32).reshape(-1)
        ink = np.array((*layer.color, 255), np.uint8).view(np.uint32)[0]
        # Binary annotations need only one bit per pixel. Preserve unusual
        # layers (e.g. a different brush color before replace_with) verbatim.
        data = np.empty((pixels.size + 7) // 8, np.uint8)
        chunk = _BLOCK_PIXELS
        for start in range(0, pixels.size, chunk):
            block = pixels[start:start + chunk]
            marked = block != 0
            if np.any(marked & (block != ink)):
                data = rgba.copy()
                break
            data[start // 8:(start + chunk) // 8] = np.packbits(marked)
        return cls(layer.width, layer.height, tuple(layer.color), data)

    def restore(self) -> AnnotationLayer:
        layer = AnnotationLayer(self.width, self.height, self.color)
        if self.colors:
            layer.set_classes(self.colors)
            _restore_labels(layer, self.data)
            layer.select_class(self.active_class)
        elif self.data.ndim == 1:
            mask = np.unpackbits(self.data, count=self.width * self.height)
            layer.apply_mask(mask.view(bool).reshape(self.height, self.width))
        else:
            layer._data = self.data
        return layer


class UndoStack:
    def __init__(self, max_size: int = 50):
        self._undo_stack: list = []
        self._redo_stack: list = []
        self._max_size = max_size

    def push(self, state: AnnotationLayer) -> None:
        self._redo_stack.clear()
        self._undo_stack.append(_Snapshot.capture(state))
        if len(self._undo_stack) > self._max_size:
            self._undo_stack.pop(0)

    def undo(self, current: AnnotationLayer) -> Optional[AnnotationLayer]:
        if not self._undo_stack:
            return None
        self._redo_stack.append(_Snapshot.capture(current))
        return self._undo_stack.pop().restore()

    def redo(self, current: AnnotationLayer) -> Optional[AnnotationLayer]:
        if not self._redo_stack:
            return None
        self._undo_stack.append(_Snapshot.capture(current))
        return self._redo_stack.pop().restore()

    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def clear(self) -> None:
        self._undo_stack.clear()
        self._redo_stack.clear()
