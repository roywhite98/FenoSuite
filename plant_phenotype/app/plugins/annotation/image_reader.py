"""Full-resolution annotation reads. All filesystem and decoding work can run off the UI thread."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from plant_phenotype.annotation import class_mask
from plant_phenotype.datasets import mask_io
from plant_phenotype.datasets.schema import DATASET_FILE, IMAGES_DIR, SPLITS, LabelClass
from plant_phenotype.datasets.store import DatasetStore
from plant_phenotype.gui.image_loading import ImageCache, file_key, image_size


@dataclass
class AnnotationImage:
    path: Path
    rgb: np.ndarray
    classes: list[LabelClass]
    sample_ref: tuple[str, str] | None = None
    folder_tile: tuple[Path, str] | None = None
    index: np.ndarray | None = None
    name: str = ""
    read_only: bool = False
    instance: bool = False
    unknown: tuple[int, ...] = ()
    size_mismatch: bool = False
    error: str = ""


def _mask_path(image: Path, output: Path | None, suffix: str):
    stem = image.stem.removesuffix("_mask")
    parent = image.parent
    candidates = [parent / f"{stem}{suffix}.png"]
    for masks in (parent.parent / "masks", parent / "masks"):
        candidates.extend((masks / f"{stem}.png", masks / f"{stem}{suffix}.png"))
    if output is not None:
        candidates.extend((output / f"{stem}{suffix}.png", output / f"{stem}.png"))
    return next((p for p in candidates if p.is_file()), None)


def _tile_root(image: Path):
    if image.parent.name.lower() == IMAGES_DIR:
        root = image.parent.parent
        if root.name.lower() in SPLITS and not (root / DATASET_FILE).is_file():
            root = root.parent
        if (root / "meta.json").is_file() and (root / DATASET_FILE).is_file():
            return root
    return None


class AnnotationReader:
    def __init__(self, store, extensions, mask_suffix):
        self.store = store
        self.cache = ImageCache(192 * 1024**2)
        self.extensions = {ext.lower() for ext in extensions}
        self.mask_suffix = mask_suffix
        self._directory = None
        self._tile_store = None

    def _sample(self, ref):
        ds = self.store.snapshot(ref[0])
        sample = ds.sample(ref[1])
        if sample is None:
            raise FileNotFoundError(ref[1])
        return ds, sample

    def read(self, path, ref, local_classes, output):
        ds = None
        if ref:
            ds, sample = self._sample(ref)
            path = ds.abs(sample.image)
        rgb = self.cache.rgb(path)
        h, w = rgb.shape[:2]
        frame = AnnotationImage(path, rgb, local_classes, ref, name=path.name)
        try:
            if ds is None:
                root = _tile_root(path)
                if root is None:
                    mask = _mask_path(path, output, self.mask_suffix)
                    if mask:
                        frame.index, frame.classes = class_mask.read_mask(mask, (w, h), local_classes)
                    return frame
                store = self._tile_store
                if store is None or store.root != root.parent:
                    self._tile_store = store = DatasetStore(root.parent)
                ds = store.snapshot(root.name)
                sample = ds.sample_for_image(path.relative_to(root).as_posix())
                if sample is None:
                    raise FileNotFoundError(path.name)
                frame.folder_tile = (root, sample.id)
            frame.name = f"[{ds.name}] {sample.image_name}"
            frame.classes = ds.meta.foreground_classes
            frame.instance = ds.meta.task_type == "instance"
            frame.read_only = ds.meta.task_type != "semantic" or bool(sample.instances)
            index = self.cache.mask(ds, sample)
            if index is not None:
                if index.shape != (h, w):
                    frame.size_mismatch = frame.read_only = True
                    return frame
                unknown = set(mask_io.label_ids(index)) - ds.meta.class_ids - {0}
                if unknown:
                    frame.unknown = tuple(sorted(unknown))
                    frame.read_only = True
                frame.index = index
        except Exception as exc:
            frame.read_only = True
            frame.error = str(exc)
        return frame

    def nearby_files(self, path, direction):
        try:
            yield from (p for p in self.neighbours(path, direction) if p)
        except OSError:
            return

    def plan_prefetch(self, targets):
        """Spend the budget in navigation order. Large frames may fit only one way."""
        remaining = self.cache.limit
        for target in targets:
            ds = sample = None
            try:
                if isinstance(target, tuple):
                    ds, sample = self._sample(target)
                    path = ds.abs(sample.image)
                else:
                    path = target
                w, h = image_size(file_key(path))
            except (OSError, ValueError):
                continue
            # Allow two bytes per mask pixel even for 16-bit class IDs.
            cost = w * h * (5 if sample and sample.mask else 3)
            if cost <= remaining:
                remaining -= cost
                yield path, ds, sample

    def prefetch(self, item):
        path, ds, sample = item
        self.cache.rgb(path)
        if sample and sample.mask:
            self.cache.mask(ds, sample)

    def neighbours(self, image: Path, direction: int):
        parent = image.parent
        stamp = (parent, parent.stat().st_mtime_ns)
        directory = self._directory
        if directory is None or directory[0] != stamp:
            with os.scandir(parent) as entries:
                names = sorted((e.name for e in entries
                                if os.path.splitext(e.name)[1].lower() in self.extensions and e.is_file()),
                               key=str.lower)
            paths = [parent / name for name in names]
            self._directory = directory = (stamp, paths, {p: i for i, p in enumerate(paths)})
        _, paths, positions = directory
        i = positions.get(image)
        if i is None:
            return []
        return [paths[j] if 0 <= j < len(paths) else None for j in (i + direction, i - direction)]
