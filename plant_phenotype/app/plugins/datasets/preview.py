"""Dataset previews: a cached overview and a higher resolution visible region on zoom."""
from __future__ import annotations

import hashlib
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from PyQt6.QtCore import QRectF, QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap, QTransform
from PyQt6.QtWidgets import QGraphicsPixmapItem

from plant_phenotype.datasets import mask_io
from plant_phenotype.datasets.paths import workspace_root
from plant_phenotype.gui.image_loading import ImageCache, file_key, image_size
from plant_phenotype.gui.segmentation_preview import PreviewCanvasView

EDGE = 1024
DISK_LIMIT = 256 * 1024**2


@dataclass
class Preview:
    sample_id: str
    size: tuple[int, int]
    rgb: np.ndarray
    overlay: np.ndarray | None
    mask_size: tuple[int, int] | None
    labels: list[int]
    region: tuple | None


def _read_scaled(path, size, box, factor):
    left, top, right, bottom = box
    with Image.open(path) as image:
        # Pillow uses the JPEG decoder's reduced IDCT (1/2, 1/4 or 1/8).
        # Keep coordinates on the original, unrotated pixel grid.
        if image.format == "JPEG" and factor > 1:
            w, h = image.size
            image.draft(None, (max(1, w // factor), max(1, h // factor)))
            scale = next(f for f in (1, 2, 4, 8) if (math.ceil(w / f), math.ceil(h / f)) == image.size)
            box = (left / scale, top / scale, right / scale, bottom / scale)
        rgb = mask_io.display_rgb(image)
        if size == rgb.size and box == (0, 0, *size):
            return np.asarray(rgb)
        return np.asarray(rgb.resize(size, Image.Resampling.BILINEAR, box=box, reducing_gap=2))


def _overlay(index, classes, size, box):
    # Nearest-neighbour on class IDs, never interpolation between label values.
    if index.dtype not in (np.uint8, np.uint16):
        index = mask_io.to_storage_dtype(index)
    if index.shape[::-1] != size or box != (0, 0, *size):
        index = np.asarray(Image.fromarray(index).resize(size, Image.Resampling.NEAREST, box=box))
    lut = np.empty((1 << (8 * index.itemsize), 4), dtype=np.uint8)
    lut[:] = (255, 0, 255, 255)
    for cls in classes:
        if 0 < cls.id < len(lut):
            lut[cls.id] = (*cls.color, 255)
    lut[0] = 0
    return mask_io.palette_rgba(index, lut)


class PreviewReader:
    def __init__(self, directory=None):
        self.directory = directory or workspace_root() / "tmp" / "image-previews"
        self.cache = ImageCache(96 * 1024**2)

    def _overview(self, key, path, size, box, factor):
        # Uncompressed thumbnails keep cold-cache write latency low. Only
        # reduced previews are persisted, no source edits or mask files.
        name = hashlib.blake2b(repr((key, size)).encode(), digest_size=16).hexdigest()
        target = self.directory / f"thumb-{name}.bmp"
        try:
            with Image.open(target) as thumb:
                if thumb.size == size and thumb.mode == "RGB":
                    return np.asarray(thumb)
        except (OSError, ValueError, Image.DecompressionBombError):
            pass
        array = _read_scaled(path, size, box, factor)
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as out:
                temp = Path(out.name)
            try:
                Image.fromarray(array).save(temp, format="BMP")
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
            with os.scandir(self.directory) as entries:
                files = [(e.stat(), Path(e.path)) for e in entries
                         if e.name.startswith("thumb-") and e.name.endswith(".bmp")
                         and len(e.name) == 42 and e.is_file(follow_symlinks=False)]
            files.sort(key=lambda pair: pair[0].st_mtime_ns, reverse=True)
            total = 0
            for i, (stat, entry) in enumerate(files):
                total += stat.st_size
                if total > DISK_LIMIT or i >= 512:
                    entry.unlink(missing_ok=True)
        except OSError:
            # Read-only or full workspace: previews still work in memory.
            pass
        return array

    def pixels(self, path, region=None):
        key = file_key(path)
        w, h = image_size(key)
        if region is None:
            ratio = min(1.0, EDGE / max(w, h))
            size = (max(1, round(w * ratio)), max(1, round(h * ratio)))
            box = (0, 0, w, h)
            factor = max(1, int(1 / ratio))
        else:
            box, factor = region
            size = (math.ceil((box[2] - box[0]) / factor), math.ceil((box[3] - box[1]) / factor))

        def decode():
            if region is None and size != (w, h):
                return self._overview(key, path, size, box, factor)
            if region and factor == 1 and w * h * 3 <= self.cache.limit // 2:
                # Reuse the native pixels across short pans. A contiguous crop
                # must not retain a reference to an evicted full-size frame.
                original = self.cache.rgb(path)
                x, y, right, bottom = box
                return original[y:bottom, x:right].copy()
            return _read_scaled(path, size, box, factor)

        return (w, h), self.cache.read((key, region), decode), box

    def read(self, ds, sample, region=None):
        original, rgb, box = self.pixels(ds.abs(sample.image), region)
        index = self.cache.mask(ds, sample)
        mask_size = index.shape[::-1] if index is not None else None
        overlay = None
        if mask_size == original:
            overlay = _overlay(index, ds.meta.classes, rgb.shape[1::-1], box)
        labels = mask_io.label_ids(index) if index is not None and not region else []
        return Preview(sample.id, original, rgb, overlay, mask_size, labels, region)


class PreviewCanvas(PreviewCanvasView):
    """Keep a complete overview under the detail layer while panning."""

    detailRequested = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self._layers = []
        self._detail = None
        self._base_scale = 1.0
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(75)
        self._timer.timeout.connect(self._request_detail)
        self.horizontalScrollBar().valueChanged.connect(self._schedule)
        self.verticalScrollBar().valueChanged.connect(self._schedule)

    def _schedule(self):
        if self._layers:
            self._timer.start()

    def wheelEvent(self, event):
        super().wheelEvent(event)
        self._schedule()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._schedule()

    def clear(self):
        self._timer.stop()
        self._layers.clear()
        self._detail = None
        super().clear()

    def _request_detail(self):
        scale = self.transform().m11() * self.devicePixelRatioF()
        if scale <= self._base_scale * 1.05 or self._base_scale >= 1:
            return
        # Snap to power-of-two levels and read an extra margin for short pans.
        level = 2 ** max(0, math.floor(math.log2(1 / scale)))
        visible = self.mapToScene(self.viewport().rect()).boundingRect().intersected(self.sceneRect())
        if visible.isEmpty():
            return
        if self._detail and self._detail[1] <= level:
            left, top, right, bottom = self._detail[0]
            if QRectF(left, top, right - left, bottom - top).contains(visible):
                return
        step = level * 128
        box = (max(0, math.floor(visible.left() / step - 1) * step),
               max(0, math.floor(visible.top() / step - 1) * step),
               min(int(self.sceneRect().width()), math.ceil(visible.right() / step + 1) * step),
               min(int(self.sceneRect().height()), math.ceil(visible.bottom() / step + 1) * step))
        self.detailRequested.emit((box, level))

    def show_frame(self, frame: Preview):
        if frame.region is None:
            self.clear()
            w, h = frame.size
            self.scene().setSceneRect(QRectF(0, 0, w, h))
            self._base_scale = max(frame.rgb.shape[:2]) / max(w, h)
            left, top, right, bottom = 0, 0, w, h
        else:
            self._detail = frame.region
            left, top, right, bottom = frame.region[0]
            if len(self._layers) > 1:
                for item in self._layers.pop():
                    self.scene().removeItem(item)
        layer = []
        for pixels, fmt in ((frame.rgb, QImage.Format.Format_RGB888),
                            (frame.overlay, QImage.Format.Format_RGBA8888)):
            if pixels is None:
                continue
            h, w = pixels.shape[:2]
            qimg = QImage(pixels.data, w, h, pixels.strides[0], fmt)
            item = self.scene().addPixmap(QPixmap.fromImage(qimg))
            item.setShapeMode(QGraphicsPixmapItem.ShapeMode.BoundingRectShape)
            item.setPos(left, top)
            item.setTransform(QTransform.fromScale((right - left) / w, (bottom - top) / h))
            if pixels is frame.rgb:
                item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
            layer.append(item)
        self._layers.append(layer)
        if frame.region is None:
            self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._schedule()

    def set_mask_opacity(self, alpha):
        for layer in self._layers:
            if len(layer) == 2:
                layer[1].setOpacity(alpha)
