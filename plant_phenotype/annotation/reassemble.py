"""从切块目录按 meta.json 拼接并还原边缘。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
from PIL import Image

from plant_phenotype.datasets import mask_io
from plant_phenotype.datasets.store import DatasetStore

__all__ = ["reassemble_from_tiles", "tile_sources"]


def load_meta(tile_dir: Path) -> dict:
    with open(tile_dir / "meta.json", "r", encoding="utf-8") as f:
        return json.load(f)


def tile_sources(tile_dir: Path) -> list[str]:
    """New datasets contain multiple sources. Old per-image directories need no selector."""
    return list(load_meta(Path(tile_dir)).get("sources", {}))


def reassemble_from_tiles(
    tile_dir: Path,
    output_image_path: Optional[Path] = None,
    output_mask_path: Optional[Path] = None,
    use_predicted_mask: bool = False,
    source: str | None = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Restore tiles, preferring saved annotations over preprocessed masks.

    ``use_predicted_mask`` selects masks from the ``masks/`` subdirectory,
    matching the batch prediction output layout. Missing selected masks remain
    background instead of silently mixing predictions with annotations. If no
    predicted tile is found, raise ``FileNotFoundError``.
    """
    tile_dir = Path(tile_dir)
    meta = load_meta(tile_dir)
    indexed = "sources" in meta
    if indexed:
        sources = meta["sources"]
        if source is None and len(sources) == 1:
            source = next(iter(sources))
        if source not in sources:
            raise ValueError("请选择要拼接还原的原图。")
        meta = sources[source]
        ds = DatasetStore(tile_dir.parent).load_from_path(tile_dir)
        # The user may have moved individual tiles between train/val/test since tiling.
        samples = {s.stem: s for s in ds.samples}
        classes = None if use_predicted_mask else ds.meta.foreground_classes
    ts = meta["tile_size"]
    cols, rows = meta["grid_size"][0], meta["grid_size"][1]
    resized_size = meta["resized_size"]
    original_size = meta["original_size"]
    w_resized, h_resized = resized_size[0], resized_size[1]
    w_orig, h_orig = original_size[0], original_size[1]
    need_restore = (w_resized != w_orig) or (h_resized != h_orig)

    img_canvas = np.zeros((h_resized, w_resized, 3), dtype=np.uint8)
    mask_canvas = (np.zeros((h_resized, w_resized), dtype=np.uint16) if indexed else
                   np.zeros((h_resized, w_resized, 3), dtype=np.uint8))
    mask_dir = tile_dir / "masks" if use_predicted_mask else tile_dir
    loaded_masks = 0
    for r in range(rows):
        for c in range(cols):
            y0, y1 = r * ts, (r + 1) * ts
            x0, x1 = c * ts, (c + 1) * ts
            if indexed:
                stem = f"{source}_{r}_{c}"
                sample = samples.get(stem)
                if sample is None or not ds.abs(sample.image).is_file():
                    raise FileNotFoundError(f"找不到原图切块: {stem}.png")
                img_path = ds.abs(sample.image)
                if use_predicted_mask:
                    candidates = (mask_dir / f"{stem}_mask.png",
                                  ds.masks_dir_for(sample.split) / f"{stem}_mask.png")
                else:
                    candidates = (ds.abs(sample.mask or ds.mask_rel_for(sample)),)
            else:
                img_path = tile_dir / f"img_{r}_{c}.png"
                candidates = (mask_dir / f"img_{r}_{c}_mask.png", mask_dir / f"mask_{r}_{c}.png")
            mask_path = next((p for p in candidates if p.is_file()), None)
            if img_path.exists():
                with Image.open(img_path) as image:
                    img_canvas[y0:y1, x0:x1] = np.array(image.convert("RGB"))
            if mask_path is not None:
                if indexed:
                    m = mask_io.read_label_mask(mask_path)
                    if use_predicted_mask and classes is None:
                        classes = mask_io.read_mask_classes(mask_path) or None
                else:
                    with Image.open(mask_path) as mask:
                        m = np.array(mask)
                    if m.ndim == 2:
                        m = np.stack([m] * 3, axis=-1)
                mask_canvas[y0:y1, x0:x1] = m
                loaded_masks += 1

    if use_predicted_mask and loaded_masks == 0:
        raise FileNotFoundError(f"未找到预测切块掩码: {mask_dir}")

    out_img = img_canvas
    out_mask = mask_io.to_storage_dtype(mask_canvas) if indexed else mask_canvas
    if need_restore:
        out_img = _restore_edges(out_img, w_resized, h_resized, w_orig, h_orig)
        out_mask = _restore_edges(
            out_mask, w_resized, h_resized, w_orig, h_orig,
            resample=Image.Resampling.NEAREST,
        )

    if output_image_path:
        Image.fromarray(out_img).save(output_image_path)
    if output_mask_path:
        if indexed:
            mask_io.write_label_mask(output_mask_path, out_mask, classes)
        else:
            Image.fromarray(out_mask).save(output_mask_path)
    return out_img, out_mask


def _restore_edges(
    img: np.ndarray,
    w_resized: int,
    h_resized: int,
    w_orig: int,
    h_orig: int,
    *,
    resample: Image.Resampling = Image.Resampling.LANCZOS,
) -> np.ndarray:
    if (w_resized, h_resized) == (w_orig, h_orig):
        return img
    pil = Image.fromarray(img)
    pil = pil.resize((w_orig, h_orig), resample)
    return np.array(pil)
