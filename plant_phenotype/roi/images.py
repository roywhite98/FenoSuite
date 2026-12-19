"""Read once and crop the same source pixels used for the ROI preview."""
from __future__ import annotations

import json
from dataclasses import asdict
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, PngImagePlugin

from plant_phenotype.datasets.mask_io import preview_mask_rgb

from . import Roi


def read_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.copy()


def preview_rgb(image: Image.Image, *, mask: bool = False) -> np.ndarray:
    if mask and image.mode in ("1", "L", "P", "I", "I;16", "I;16B"):
        return preview_mask_rgb(np.asarray(image))
    if image.mode.startswith("I;16"):
        return np.repeat((np.asarray(image) >> 8).astype(np.uint8)[..., None], 3, axis=2)
    if image.mode in ("I", "F"):
        values = np.asarray(image, dtype=np.float64)
        finite = np.isfinite(values)
        grey = np.zeros(values.shape, dtype=np.uint8)
        if finite.any():
            pixels = values[finite]
            lo, hi = pixels.min(), pixels.max()
            if hi > lo:
                grey[finite] = np.rint((pixels - lo) * (255.0 / (hi - lo)))
        return np.repeat(grey[..., None], 3, axis=2)
    return np.asarray(image if image.mode == "RGB" else image.convert("RGB"))


def _save_crop(image: Image.Image, box: Roi, directory: Path, stem: str) -> str:
    crop = image.crop(box.box)
    if crop.mode == "I;16B":
        crop = Image.fromarray(np.asarray(crop, dtype=np.uint16))
    elif crop.mode in ("I", "F", "CMYK"):
        # PNG cannot store these samples without changing their numerical values.
        crop.save(directory / f"{stem}.tif")
        return f"{stem}.tif"
    info = PngImagePlugin.PngInfo()
    classes = image.info.get("plant_phenotype_classes")
    if classes:
        info.add_itxt("plant_phenotype_classes", classes)
    crop.save(directory / f"{stem}.png", pnginfo=info)
    return f"{stem}.png"


def export_rois(
    directory: Path,
    source: Path,
    image: Image.Image,
    rois: list[Roi],
    mask: Image.Image | None = None,
    *,
    progress=None,
    cancel=None,
) -> Path:
    """Stage a complete set of crops before publishing it in a new directory."""
    if not rois or any(not (0 <= r.x1 < r.x2 <= image.width and 0 <= r.y1 < r.y2 <= image.height)
                       for r in rois):
        raise RuntimeError("无效的 ROI")
    if mask is not None and mask.size != image.size:
        raise RuntimeError("原图尺寸须与掩码一致")
    directory.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=directory, prefix=".roi-") as temp:
        stage = Path(temp) / "crops"
        stage.mkdir()
        records = []
        for i, roi in enumerate(rois, 1):
            if cancel:
                cancel()
            stem = f"{source.stem}_roi_{i:03d}"
            entry = dict(asdict(roi), image=_save_crop(image, roi, stage, stem))
            if mask is not None:
                entry["mask"] = _save_crop(mask, roi, stage, f"{stem}_mask")
            records.append(entry)
            if progress:
                progress(i, len(rois))
        manifest = {
            "source": source.name, "width": image.width, "height": image.height,
            "coordinates": "xyxy_pixels_right_bottom_exclusive", "rois": records,
        }
        (stage / "rois.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        if cancel:
            cancel()
        for i in count(1):
            target = directory / (f"{source.stem}_roi" if i == 1 else f"{source.stem}_roi_{i}")
            if not target.exists():
                stage.rename(target)
                return target
