"""Prepare ground-truth boxes from indexed datasets, paired masks or YOLO labels."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import random

import cv2
import numpy as np
import torch
import yaml

from plant_phenotype.datasets.mask_io import read_image_size
from plant_phenotype.datasets.pairing import discover_pairs, split_of
from plant_phenotype.datasets.schema import LabelClass, default_color
from plant_phenotype.datasets.store import DatasetStore
from plant_phenotype.datasets.training_source import is_dataset_dir
from plant_phenotype.image_io import DEFAULT_IMAGE_EXTENSIONS, load_image_uint8_rgb
from plant_phenotype.training.dataset import MaskEncoding


@dataclass
class Sample:
    image: Path
    size: tuple[int, int]
    boxes: list
    split: str | None = None


def mask_boxes(mask, class_id, mode, minimum):
    """Return [class_id, x1, y1, x2, y2] with exclusive bottom/right edges."""
    binary = np.ascontiguousarray(mask, dtype=np.uint8)
    if mode == "whole":
        if cv2.countNonZero(binary) < minimum:
            return []
        x, y, w, h = cv2.boundingRect(binary)
        return [[class_id, x, y, x + w, y + h]]
    if mode != "components":
        raise ValueError("box_mode must be whole or components")
    stats = cv2.connectedComponentsWithStats(binary, connectivity=8)[2]
    return [[class_id, x, y, x + w, y + h] for x, y, w, h, area in stats[1:].tolist() if area >= minimum]


def _from_masks(image, masks, split, mode, minimum):
    size = read_image_size(image)
    boxes = []
    for cid, mask in masks:
        if mask.shape != size[::-1]:
            raise ValueError(f"图像与掩码尺寸不一致: {image}")
        boxes.extend(mask_boxes(mask, cid, mode, minimum))
    return Sample(image, size, boxes, split)


def _indexed(root, mode, minimum, check):
    dataset = DatasetStore(root.parent).load_from_path(root)
    classes = sorted(dataset.meta.foreground_classes, key=lambda c: c.id)
    samples = []
    for entry in dataset.samples:
        check()
        if entry.status != "annotated" or entry.exclude_from_training or entry.split == "test":
            continue
        image = dataset.abs(entry.image)
        if dataset.meta.task_type == "instance":
            records = dataset.instance_masks(entry)
            if len(records) != len(entry.instances):
                raise ValueError(f"实例掩码缺失: {image}")
            masks = ((rec.class_id, mask) for rec, mask in records)
            samples.append(_from_masks(image, masks, entry.split, "whole", 1))
        else:
            labels = dataset.load_index_mask(entry)
            if labels is None:
                raise ValueError(f"掩码缺失: {image}")
            masks = ((int(cid), labels == cid) for cid in np.unique(labels) if cid)
            samples.append(_from_masks(image, masks, entry.split, mode, minimum))
    return classes, samples, "instance" if dataset.meta.task_type == "instance" else mode


def _paired(root, mode, minimum, check):
    found = discover_pairs(root)
    if found.conflicts:
        raise ValueError("\n".join(found.conflicts[:5]))
    pairs = [p for p in found.pairs if p.mask and p.split != "test"]
    encoding = MaskEncoding.from_masks(str(p.mask) for p in pairs)
    samples = []
    for pair in pairs:
        check()
        labels = encoding.read(str(pair.mask))
        masks = ((c.id, labels == i) for i, c in enumerate(encoding.classes, 1))
        samples.append(_from_masks(pair.image, masks, pair.split, mode, minimum))
    return encoding.classes, samples


def _yolo(root, check):
    names = {}
    for path in (root / "data.yaml", root / "dataset.yaml"):
        if path.is_file():
            raw = yaml.safe_load(path.read_text(encoding="utf-8-sig")).get("names", {})
            names = {int(k): str(v) for k, v in (enumerate(raw) if isinstance(raw, list) else raw.items())}
            break
    samples, seen = [], set()
    for image in sorted(root.rglob("*")):
        if not image.is_file() or image.suffix.lower() not in DEFAULT_IMAGE_EXTENSIONS:
            continue
        parts = list(image.relative_to(root).parts)
        if "images" not in parts[:-1]:
            continue
        check()
        split = split_of(image, root)
        if split == "test":
            continue
        parts[parts.index("images")] = "labels"
        label = root.joinpath(*parts).with_suffix(".txt")
        if not label.is_file():
            # Only an explicit empty file denotes a verified negative.
            continue
        w, h = read_image_size(image)
        boxes = []
        for number, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            try:
                key, *coords = line.split()
                cid = int(key)
                cx, cy, bw, bh = map(float, coords)
                if (cid < 0 or (names and cid not in names) or not 0 <= cx <= 1 or not 0 <= cy <= 1
                        or not 0 < bw <= 1 or not 0 < bh <= 1):
                    raise ValueError
            except ValueError:
                raise ValueError(f"YOLO 标注无效: {label}:{number}") from None
            boxes.append([cid, max(0., cx - bw / 2) * w, max(0., cy - bh / 2) * h,
                          min(1., cx + bw / 2) * w, min(1., cy + bh / 2) * h])
            seen.add(cid)
        samples.append(Sample(image, (w, h), boxes, split))
    classes = [LabelClass(i, names.get(i, str(i)), default_color(i + 1)) for i in sorted(names or seen)]
    return classes, samples


def prepare_data(data, check=lambda: None):
    root = Path(data["root_dir"]).resolve()
    mode, minimum = data.get("box_mode", "whole"), int(data.get("min_area", 1))
    if minimum < 1:
        raise ValueError("min_area must be positive")
    if is_dataset_dir(root):
        classes, samples, source = _indexed(root, mode, minimum, check)
    elif (root / "labels").is_dir() or any((d / "labels").is_dir() for d in root.iterdir() if d.is_dir()):
        classes, samples = _yolo(root, check)
        source = "YOLO"
    else:
        classes, samples = _paired(root, mode, minimum, check)
        source = mode
    ids = {c.id for c in classes}
    if any(box[0] not in ids for sample in samples for box in sample.boxes):
        raise ValueError("标注存在未定义的类别编号。")
    train = [s for s in samples if s.split != "val"]
    val = [s for s in samples if s.split == "val"]
    if not train or len(samples) < 2:
        raise ValueError("至少需要两张人工标注的图像，请检查训练集、验证集或 YOLO labels 目录。")
    if not val:
        random.Random(42).shuffle(train)
        n = min(len(train) - 1, math.ceil(len(train) * 0.2))
        # Ensure a positive example in each partition when possible.
        val, train = train[:n], train[n:]
        for dest, other in ((train, val), (val, train)):
            if not any(s.boxes for s in dest):
                for i, sample in enumerate(other):
                    if sample.boxes:
                        dest[0], other[i] = sample, dest[0]
                        break
    if not any(s.boxes for s in train) or not any(s.boxes for s in val):
        raise ValueError("训练集和验证集各需至少一个目标框，请检查标注和最小面积。")
    return classes, train, val, source


def image_tensor(rgb):
    return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div_(255.)


def training_item(sample, mapping, flip=False):
    rgb = load_image_uint8_rgb(str(sample.image))
    if rgb.shape[:2] != sample.size[::-1]:
        raise ValueError(f"图像尺寸已更改: {sample.image}")
    boxes = torch.tensor([b[1:] for b in sample.boxes], dtype=torch.float32).reshape(-1, 4)
    labels = torch.tensor([mapping[b[0]] for b in sample.boxes], dtype=torch.int64)
    if flip:
        rgb = rgb[:, ::-1]
        boxes[:, [0, 2]] = sample.size[0] - boxes[:, [2, 0]]
    return image_tensor(rgb), {"boxes": boxes, "labels": labels}
