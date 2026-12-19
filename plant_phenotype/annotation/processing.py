"""图像预处理。切块输出可直接训练、标注和拼接的语义数据集。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from plant_phenotype.annotation.config import (
    DEFAULT_TILE_SIZE,
    DEFAULT_MIN_FOREGROUND_RATIO,
    MASK_SUFFIX,
)
from plant_phenotype.datasets import mask_io
from plant_phenotype.datasets.importer import scan_mask_values, suggest_mapping
from plant_phenotype.datasets.pairing import PairCandidate, PairingRules, SPLIT_ALIASES, discover_pairs
from plant_phenotype.datasets.schema import (
    DATASET_FILE, IMAGES_DIR, SPLITS, DatasetMeta, LabelClass, default_classes,
)
from plant_phenotype.datasets.store import Dataset, DatasetStore, now_iso

__all__ = ["to_png_and_binarize", "tile_and_filter", "run_preprocessing_on_dir"]


def _ensure_png_path(image_path: Path, out_dir: Path) -> Path:
    stem = image_path.stem
    out_path = out_dir / f"{stem}.png"
    img = Image.open(image_path).convert("RGB")
    img.save(out_path, "PNG")
    return out_path


def binarize_mask(mask: np.ndarray) -> np.ndarray:
    if mask.ndim == 3:
        is_black = (mask[:, :, 0] == 0) & (mask[:, :, 1] == 0) & (mask[:, :, 2] == 0)
        out = np.zeros_like(mask)
    else:
        is_black = mask == 0
        out = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    out[~is_black] = 255
    return out


def to_png_and_binarize(
    image_path: Path,
    mask_array: np.ndarray,
    out_dir: Path,
) -> Tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = _ensure_png_path(Path(image_path), out_dir)
    stem = png_path.stem
    mask_path = out_dir / f"{stem}{MASK_SUFFIX}.png"
    if mask_array.ndim == 2:
        mask_array = np.stack([mask_array] * 3, axis=-1)
    bin_mask = binarize_mask(mask_array)
    Image.fromarray(bin_mask).save(mask_path)
    return png_path, mask_path


def _resize_to_multiple(img: np.ndarray, tile_size: int) -> np.ndarray:
    h, w = img.shape[:2]
    nw = ((w + tile_size - 1) // tile_size) * tile_size
    nh = ((h + tile_size - 1) // tile_size) * tile_size
    if (nw, nh) == (w, h):
        return img
    pil = Image.fromarray(img)
    pil = pil.resize((nw, nh), Image.Resampling.LANCZOS)
    return np.array(pil)


def _source_dataset(source: Path) -> Dataset | None:
    """A selected images/ or train/ folder may itself be part of an indexed dataset."""
    root = source
    if root.name.lower() == IMAGES_DIR and not (root / DATASET_FILE).is_file():
        root = root.parent
    if root.name.lower() in SPLITS and not (root / DATASET_FILE).is_file():
        root = root.parent
    if not (root / DATASET_FILE).is_file():
        return None
    ds = DatasetStore(root.parent).load_from_path(root)
    if ds.meta.task_type != "semantic":
        raise ValueError("请先将实例数据集转换为语义数据集再切块。")
    return ds


def _directory_pairs(source: Path) -> list[PairCandidate]:
    """Use the importer's pairing rules, scoped to the selected folder and dataset splits."""
    pairs = []
    roots = [source]
    if source.name.lower() != IMAGES_DIR:
        roots.extend(p for p in sorted(source.iterdir()) if p.is_dir() and p.name.lower() in SPLIT_ALIASES)
    for root in roots:
        images = root if root.name.lower() == IMAGES_DIR else root / IMAGES_DIR
        split = SPLIT_ALIASES.get(images.parent.name.lower())
        if images.is_dir():
            # Supports images/train + masks/train as well as train/images + train/masks.
            nested_splits = any(p.name.lower() in SPLIT_ALIASES and p.is_dir() for p in images.iterdir())
            result = discover_pairs(images, PairingRules(layout="split_dir", recursive=nested_splits))
        else:
            result = discover_pairs(root, PairingRules(layout="same_dir", recursive=False))
        for pair in result.pairs:
            if pair.image.stem.lower().endswith(MASK_SUFFIX):
                continue
            # A previous output folder inside images/ must never become the next input.
            if images.is_dir() and pair.image.parent != images and not (
                pair.image.parent.parent == images and pair.image.parent.name.lower() in SPLIT_ALIASES
            ):
                continue
            if pair.mask is None:
                local = pair.image.with_name(f"{pair.image.stem}{MASK_SUFFIX}.png")
                if local.is_file():
                    pair.mask = local
            pair.split = pair.split or split
            pairs.append(pair)
    return pairs


def _external_labels(pairs: list[PairCandidate]) -> tuple[dict[str, int], list[LabelClass]]:
    masks = [p.mask for p in pairs if p.mask is not None]
    scan = scan_mask_values(masks)
    if scan.errors:
        raise ValueError(f"掩码读取失败: {scan.errors[0]}")
    mapping, classes = suggest_mapping(scan)
    declared = {}
    for path in masks:
        for label in mask_io.read_mask_classes(path):
            if label.id in declared and declared[label.id].name != label.name:
                raise ValueError(f"掩码类别 {label.id} 名称不一致: {path}")
            declared[label.id] = label
    if 255 in declared and scan.kind == "binary":
        mapping["255"] = 255
    if declared:
        classes = [c for c in classes if c.id == 0 or c.id in mapping.values()]
    by_id = {c.id: c for c in classes}
    by_id.update(declared)
    return mapping, list(by_id.values())


def _cut_image(pair: PairCandidate, prefix: str, ds: Dataset, tile_size: int, min_ratio: float,
               mapping: dict[str, int] | None, status: str) -> dict:
    with Image.open(pair.image) as source:
        original_size = list(source.size)
        img = _resize_to_multiple(np.asarray(source.convert("RGB")), tile_size)
    height, width = img.shape[:2]
    mask = None
    if pair.mask is not None:
        mask = mask_io.read_raw_mask(pair.mask)
        if mapping is not None:
            if mask.ndim == 2 and any(mask_io.is_color_key(k) for k in mapping):
                mask = np.repeat(mask[:, :, None], 3, axis=2)
            if mask.ndim == 3:
                mask, unknown = mask_io.apply_mapping(mask, mapping)
                if unknown:
                    raise ValueError(f"掩码含未映射的类别: {pair.mask} {list(unknown)}")
            elif mapping.get("255") == 1:
                mask[mask == 255] = 1
        if mask.ndim != 2 or set(np.unique(mask)) - ds.meta.class_ids:
            raise ValueError(f"掩码类别与数据集不一致: {pair.mask}")
        if mask.shape != (height, width):
            mask = np.asarray(Image.fromarray(mask_io.to_storage_dtype(mask)).resize(
                (width, height), Image.Resampling.NEAREST))

    cols, rows = width // tile_size, height // tile_size
    images_dir = ds.images_dir_for(pair.split)
    images_dir.mkdir(parents=True, exist_ok=True)
    ds.masks_dir_for(pair.split).mkdir(parents=True, exist_ok=True)
    excluded = []
    for r in range(rows):
        for c in range(cols):
            region = np.s_[r * tile_size:(r + 1) * tile_size, c * tile_size:(c + 1) * tile_size]
            path = images_dir / f"{prefix}_{r}_{c}.png"
            Image.fromarray(img[region]).save(path)
            sample = ds.register_image(path.name, pair.split, tile_size, tile_size, str(pair.image))
            if mask is not None:
                patch = mask[region]
                ds.set_semantic_mask(sample, patch, status=status)
                if np.count_nonzero(patch) / patch.size < min_ratio:
                    excluded.append([r, c])
                    sample.exclude_from_training = True
    return {
        "source": pair.image.name, "split": pair.split, "original_size": original_size,
        "tile_size": tile_size, "grid_size": [cols, rows], "resized_size": [width, height],
        "excluded_tiles": excluded, "has_mask": mask is not None,
    }


def _write_tiles(pairs: list[PairCandidate], source: Path, output: Path, tile_size: int,
                 min_ratio: float, original: Dataset | None = None) -> dict[str, dict]:
    if tile_size <= 0 or not 0 <= min_ratio <= 1:
        raise ValueError("切块大小须为正整数，前景比例须在 0 到 1 之间。")
    if not pairs:
        return {}
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"切块输出目录非空，请选择空目录以免覆盖标注: {output}")
    if original is not None:
        classes = original.meta.classes
        mapping = None  # Stored masks already contain class IDs, including a possible ID 255.
        statuses = {original.abs(s.image): s.status for s in original.samples}
    else:
        mapping, classes = _external_labels(pairs)
        statuses = {}
    meta = DatasetMeta(
        id=output.name, name=output.name, created_at=now_iso(),
        classes=classes or default_classes(), value_mapping={str(c.id): c.id for c in classes},
        provenance={"kind": "tiles", "source": str(source), "tile_size": tile_size,
                    "min_foreground_ratio": min_ratio},
    )
    ds = Dataset(output, meta, [], 1)
    ds.images_dir.mkdir(parents=True, exist_ok=True)
    ds.masks_dir.mkdir(exist_ok=True)
    sources = {}
    used = set()
    for pair in pairs:
        # Stems are unique across all splits, so moving a sample never overwrites another one.
        prefix = pair.image.stem
        i = 1
        while prefix.lower() in used:
            prefix = f"{pair.image.stem}_{i}"
            i += 1
        used.add(prefix.lower())
        sources[prefix] = _cut_image(pair, prefix, ds, tile_size, min_ratio, mapping,
                                     statuses.get(pair.image, "annotated"))
    ds.add_history("tile", f"{len(pairs)} 张原图，{len(ds.samples)} 个切块")
    with (output / "meta.json").open("w", encoding="utf-8") as f:
        json.dump({"sources": sources}, f, ensure_ascii=False, indent=2)
    ds.save()
    return sources


def tile_and_filter(
    image_path: Path,
    mask_path: Optional[Path],
    tiles_base_dir: Path,
    tile_size: int = DEFAULT_TILE_SIZE,
    min_foreground_ratio: float = DEFAULT_MIN_FOREGROUND_RATIO,
) -> dict:
    image_path = Path(image_path)
    pair = PairCandidate(image_path, Path(mask_path) if mask_path is not None else None)
    sources = _write_tiles([pair], image_path.parent, Path(tiles_base_dir), tile_size, min_foreground_ratio)
    return sources[image_path.stem]


def run_preprocessing_on_dir(
    annotated_dir: Path,
    tiles_base_dir: Path,
    tile_size: int = DEFAULT_TILE_SIZE,
    min_foreground_ratio: float = DEFAULT_MIN_FOREGROUND_RATIO,
) -> int:
    source = Path(annotated_dir).resolve()
    original = _source_dataset(source)
    if original is not None:
        pairs = [PairCandidate(original.abs(s.image), original.abs(s.mask) if s.mask else None,
                               split=s.split) for s in original.samples
                 if original.abs(s.image).is_relative_to(source)]
    else:
        pairs = _directory_pairs(source)
    return len(_write_tiles(pairs, source, Path(tiles_base_dir), tile_size, min_foreground_ratio, original))
