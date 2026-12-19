"""Standalone PNG annotations with optional embedded class names and colors."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from plant_phenotype.datasets import mask_io
from plant_phenotype.datasets.schema import LabelClass, default_color


def read_mask(path: Path, size: tuple[int, int], classes: list[LabelClass]):
    metadata = mask_io.read_mask_classes(path)
    index = mask_io.read_raw_mask(path)
    if metadata:
        classes = metadata
    elif index.ndim == 3:
        colors = sorted(set(mask_io.unique_keys(index)) - {"#000000"})
        if len(colors) <= 1:
            index = index.any(axis=2).astype(np.uint8)
        else:
            classes = [LabelClass(i, str(i), mask_io.parse_color_key(key))
                       for i, key in enumerate(colors, 1)]
            mapping = {key: i for i, key in enumerate(colors, 1)}
            index, _ = mask_io.apply_mapping(index, {"#000000": 0, **mapping})
    else:
        ids = set(mask_io.label_ids(index)) - {0}
        if ids == {255}:
            # Historical foreground files use 255, not class ID 255.
            index = (index > 0).astype(np.uint8)
        else:
            missing = ids - {c.id for c in classes}
            classes = classes + [LabelClass(i, str(i), default_color(i)) for i in sorted(missing)]
    if index.shape != (size[1], size[0]):
        image = Image.fromarray(mask_io.to_storage_dtype(index))
        index = np.asarray(image.resize(size, Image.Resampling.NEAREST))
    return index, classes


def write_mask(path: Path, index: np.ndarray, classes: list[LabelClass]) -> None:
    if len(classes) == 1 and classes[0].id == 1:
        mask_io.write_binary_mask(path, index)
        return
    mask_io.write_label_mask(path, index, classes)
