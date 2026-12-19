"""Deterministic raster evidence for vector roots, with no root identities."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import cv2
import numpy as np
from skimage.morphology import skeletonize

from .models import VectorAnalysisConfig


def load_mask(path):
    image = cv2.imdecode(np.fromfile(Path(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f'无法读取根系掩码: {path}')
    return image


def mask_digest(mask):
    """Hash original normalized binary data, before configured filtering."""
    data = np.asarray(mask)
    if data.ndim == 3 and data.shape[2] in (3, 4):
        data = np.max(data[:, :, :3], axis=2)
    if data.ndim != 2 or not data.size or not np.isfinite(data).all():
        raise ValueError('无效掩码')
    binary = np.ascontiguousarray(data > 0)
    digest = sha256(str(binary.shape).encode('ascii'))
    digest.update(binary)
    return digest.hexdigest()


@dataclass
class RasterFeatures:
    mask: np.ndarray
    skeleton: np.ndarray
    diameter: np.ndarray
    cos2: np.ndarray
    sin2: np.ndarray
    coherence: np.ndarray
    field_valid: np.ndarray
    diagnostics: list[str]


def _direction_strip(binary, diameter, start, stop, scales, config, outputs, check_cancel):
    # One extra row for Sobel beyond the largest box radius. Only true image
    # edges may use OpenCV's reflected border inside the output strip.
    halo = scales[-1] // 2 + 1
    top = max(0, start - halo)
    source = binary[top:stop + halo]
    if not source.any():
        return
    core = slice(start - top, stop - top)
    gx = cv2.Sobel(source, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(source, cv2.CV_32F, 0, 1, ksize=3)
    xy = gx * gy
    gx *= gx
    gy *= gy
    cos2, sin2, coherence, valid = (a[start:stop] for a in outputs)
    required = diameter[start:stop] + 2
    pending = np.ones(required.shape, bool)
    for scale in scales:
        if check_cancel:
            check_cancel()
        # Use the first window covering both boundaries, falling back to
        # the largest. Only thick roots need the later windows.
        choose = pending if scale == scales[-1] else pending & (required <= scale)
        if not choose.any():
            continue
        # Initialize the whole strip on the first pass. Overwrite only
        # pixels that require larger windows on subsequent passes.
        indices = np.nonzero(choose) if scale != scales[0] else np.s_[:]
        jxx, jxy, jyy = (
            cv2.boxFilter(a, -1, (scale, scale), normalize=True)[core][indices]
            for a in (gx, xy, gy)
        )
        energy = jxx + jyy
        delta = jxx - jyy
        jxy *= 2
        separation = np.hypot(delta, jxy)
        strong = energy > config.energy_min
        quality = np.divide(separation, energy, out=np.zeros_like(energy), where=strong)
        # The dominant gradient is normal to the root, so negate both
        # doubled-angle components to obtain the tangent.
        defined = separation > config.energy_min
        cos2[indices] = np.divide(-delta, separation, out=np.zeros_like(energy), where=defined)
        sin2[indices] = np.divide(-jxy, separation, out=np.zeros_like(energy), where=defined)
        coherence[indices] = quality
        valid[indices] = strong & (quality >= config.coherence_min)
        pending[choose] = False
        if not pending.any():
            break


def extract_features(mask, config: VectorAnalysisConfig, check_cancel=None) -> RasterFeatures:
    data = np.asarray(mask)
    if data.ndim == 3 and data.shape[2] in (3, 4):
        data = np.max(data[:, :, :3], axis=2)
    if data.ndim != 2 or not data.size:
        raise ValueError('根系掩码必须是非空二维图像')
    if not np.isfinite(data).all():
        raise ValueError('掩码含有非有限数值')
    binary = np.ascontiguousarray(data > 0).view(np.uint8)
    notes = []
    if config.min_component_area:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        keep = stats[:, cv2.CC_STAT_AREA] >= config.min_component_area
        keep[0] = False
        removed = int(np.count_nonzero(~keep[1:]))
        binary = keep[labels].view(np.uint8)
        del labels
        if removed:
            notes.append(f'按面积参数过滤了 {removed} 个连通域')
    if check_cancel:
        check_cancel()
    # Padding makes roots touching an image edge measurable, including full masks.
    diameter = 2.0 * cv2.distanceTransform(np.pad(binary, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    skel = skeletonize(binary.view(bool))
    cos2 = np.zeros(binary.shape, np.float32)
    sin2 = np.zeros(binary.shape, np.float32)
    coherence = np.zeros(binary.shape, np.float32)
    valid = np.zeros(binary.shape, bool)
    scales = sorted(set(config.field_scales))
    outputs = (cos2, sin2, coherence, valid)
    rows = max(1, 524288 // binary.shape[1])
    for start in range(0, binary.shape[0], rows):
        if check_cancel:
            check_cancel()
        _direction_strip(binary, diameter, start, min(start + rows, binary.shape[0]),
                         scales, config, outputs, check_cancel)
    valid &= binary.view(bool)
    if not binary.any():
        notes.append('掩码中没有前景根系')
    return RasterFeatures(binary, skel, diameter, cos2, sin2, coherence, valid, notes)
