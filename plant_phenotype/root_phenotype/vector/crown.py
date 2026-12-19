"""Adapt crown centerlines to editable Beta documents without rebuilding the graph."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np

from ...datasets.mask_io import load_rgb
from ..core.preprocess import denoise_and_remove_small_components
from ..crown_trace import trace_crown_roots
from .features import load_mask, mask_digest
from .models import (
    BaseMark,
    RootDocument,
    RootNode,
    SourceRef,
    VectorAnalysisConfig,
    VectorAnalysisResult,
    VectorRoot,
    validate_document,
)
from .vectorize import simplify_nodes


def preprocess_crown_mask(mask, settings):
    """Use identical raster evidence for preview, tracing and lateral analysis."""
    if not settings.morph_kernel_size and not settings.min_component_area:
        return mask > 0
    cleaned = denoise_and_remove_small_components(
        mask, morph_kernel_size=settings.morph_kernel_size or 1,
        min_component_area=settings.min_component_area, morph_open=settings.morph_open,
    )
    return cleaned > 0


def _nodes(path, root_id, owners, diameter, config):
    # Split at changes in ownership so coincident stretches simplify identically
    # on all paths. A fused silhouette cannot measure either root's diameter.
    nodes = []
    for group, run in groupby(enumerate(path.points), key=lambda p: owners.get(p[1])):
        chunk = []
        for i, (x, y) in run:
            chunk.append(
                RootNode(
                    f"{root_id}:{i}",
                    x,
                    y,
                    diameter_px=None if group else float(diameter[y, x]),
                    diameter_source="missing" if group else "measured",
                    tags=["crown_shared"] if group else [],
                )
            )
        nodes.extend(simplify_nodes(chunk, config))
    return nodes


def trace_crown_vectors(
    mask_path,
    *,
    original_image_path=None,
    base=None,
    config=None,
    document_id=None,
    progress=None,
    check_cancel=None,
):
    """Analyze one seedling. A manual basal disk also works without a photograph."""

    def report(value, message):
        if check_cancel:
            check_cancel()
        if progress:
            progress(value, 100, message)

    settings = VectorAnalysisConfig.from_dict(config)
    report(5, "正在读取冠根追踪图像…")
    mask_path = Path(mask_path).resolve()
    raw = load_mask(mask_path)
    source_hash = mask_digest(raw)
    report(10, "正在处理冠根掩码…")
    binary = preprocess_crown_mask(raw, settings)
    if not binary.any() and raw.any():
        raise ValueError("去噪后没有剩余前景，请减小最小连通域面积或关闭去噪。")
    del raw
    h, w = binary.shape
    rgb = None
    if original_image_path:
        original_image_path = str(Path(original_image_path).resolve())
        rgb = load_rgb(original_image_path)
        if rgb.shape[:2] != binary.shape:
            raise ValueError("原图尺寸必须与掩码一致")
    if not binary.any():
        raise ValueError("掩码没有前景，请检查掩码或分析类别。")
    report(20, "正在定位茎基并追踪冠根…")
    tracing = trace_crown_roots(binary, rgb, base=base)
    if tracing.detection.base is None:
        raise ValueError("未定位到茎基，请选择对应原图或手动圈选茎基。")
    if not tracing.paths:
        raise ValueError("未找到可追踪的冠根，请检查掩码或重新圈选茎基。")

    report(75, "正在生成可编辑的冠根路径…")
    # The input mask also contains lateral roots. Its total area and perimeter
    # would not describe just these traced centerlines.
    source = SourceRef(
        width=w,
        height=h,
        mask_path=str(mask_path),
        mask_hash=source_hash,
        image_path=original_image_path,
        image_hash=sha256(rgb).hexdigest() if rgb is not None else "",
        algorithm_version="crown-trace-1",
        mm_per_pixel=settings.mm_per_pixel,
    )
    doc = RootDocument(source=source, config=settings)
    if document_id is not None:
        doc.document_id = document_id
    diameter = (
        2 * cv2.distanceTransform(np.pad(binary.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    )
    owners = defaultdict(set)
    for i, path in enumerate(tracing.paths):
        for a, b in path.shared:
            for point in path.points[a:b]:
                owners[point].add(i)

    for i, path in enumerate(tracing.paths, 1):
        if check_cancel:
            check_cancel()
        rid = f"crown-{i}"
        nodes = _nodes(path, rid, owners, diameter, settings)
        flags = list(path.origin.review) if path.origin else ["unattached"]
        if path.shared:
            flags.append("shared")
        x, y = path.tip
        clipped = x in (0, w - 1) or y in (0, h - 1)
        root = VectorRoot(
            rid,
            nodes,
            direction="base_to_tip",
            review_state="pending" if flags or clipped else "auto",
            completeness="boundary" if clipped else ("pending" if not path.origin else "complete"),
            quality_flags=flags,
        )
        # Each mark anchors one editable axis, even if multiple starts coincide.
        # An unattached shaft has no inferred base and remains unassigned.
        if path.origin:
            root.base_mark_id = f"base-{rid}"
            doc.base_marks.append(BaseMark(root.base_mark_id, *path.points[0], root_id=rid))
        doc.roots.append(root)
    validate_document(doc)
    report(100, "冠根追踪完成")
    return VectorAnalysisResult(doc)
