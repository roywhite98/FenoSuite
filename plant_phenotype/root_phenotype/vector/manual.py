"""Create an editable crown or replace the primary axis with a user-approved path."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
from math import ceil, dist
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize

from ...datasets.mask_io import load_rgb
from .crown import preprocess_crown_mask
from .crown_laterals import analyze_crown_laterals
from .dicot import _restore_manual, sort_laterals
from .features import load_mask, mask_digest
from .models import (
    BaseMark,
    RootDocument,
    RootNode,
    SourceRef,
    VectorAnalysisConfig,
    VectorRoot,
    validate_document,
)
from .vectorize import skeleton_adjacency


def manual_settings(raw, previous, config, dicot) -> tuple[VectorAnalysisConfig, str]:
    """Validate the source and resolve identical settings for preview and commit."""
    digest = mask_digest(raw)
    if previous is not None:
        if not (previous.is_dicot_trace if dicot else previous.is_crown_trace):
            raise ValueError("根系文档类型与当前绘制模式不一致。")
        old = previous.source
        if (old.height, old.width) != raw.shape or old.mask_hash != digest:
            raise ValueError("源掩码已变化，请重新加载。")
    if not isinstance(config, VectorAnalysisConfig):
        defaults = asdict(previous.config) if previous else ({"connect_gap_px": 8} if dicot else {})
        config = {**defaults, **(config or {})}
    return VectorAnalysisConfig.from_dict(config), digest


def _crown_id(doc):
    used = {r.id for r in doc.roots} | {m.id.removeprefix("base-") for m in doc.base_marks}
    number = 1
    while f"crown-{number}" in used:
        number += 1
    return f"crown-{number}"


def _axis_nodes(points, root_id, binary, guided, check_cancel):
    h, w = binary.shape
    path = []
    for x, y in points:
        x, y = float(x), float(y)
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError("节点必须位于图像范围内")
        if not path or dist(path[-1], (x, y)) > 1e-10:
            path.append((x, y))
    if len(path) < 2:
        raise ValueError("请至少点选两个不同的根节点。")

    radius = cv2.distanceTransform(np.pad(binary.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    nodes = []

    def add(x, y, locked):
        if check_cancel and len(nodes) % 512 == 0:
            check_cancel()
        width = 2 * float(radius[min(round(y), h - 1), min(round(x), w - 1)])
        nodes.append(
            RootNode(
                f"{root_id}:{len(nodes)}",
                x,
                y,
                width or None,
                "measured" if width else "missing",
                ["manual_locked"] if locked else [],
            )
        )

    add(*path[0], True)
    for i, ((x, y), (u, v)) in enumerate(zip(path, path[1:]), 1):
        length = dist((x, y), (u, v))
        if not guided:
            # Sample long strokes for width and lateral attachment without
            # turning intermediate samples into fixed drag handles.
            steps = ceil(length)
            for j in range(1, steps):
                add(x + (u - x) * j / steps, y + (v - y) * j / steps, False)
        add(u, v, not guided or i == len(path) - 1)
        if guided and length > 1.5:
            # The traced skeleton already has pixel-scale samples. A longer
            # edge is a virtual bridge, not evidence of a measured width.
            nodes[-1].tags.append("bridge_end")
            for end in nodes[-2:]:
                end.diameter_px, end.diameter_source = None, "missing"
    return nodes


def build_manual_document(
    mask_path,
    points,
    *,
    dicot=False,
    previous=None,
    config=None,
    original_image_path=None,
    guided=False,
    guide_points=(),
    check_cancel=None,
) -> RootDocument:
    """Commit one ordered path in image coordinates without changing previous.

    Guided input is a dense skeleton path. Freehand input is a polyline whose
    vertices must remain exactly where the user clicked.
    """
    if check_cancel:
        check_cancel()
    mask_path = str(Path(mask_path).resolve())
    raw = load_mask(mask_path)
    settings, digest = manual_settings(raw, previous, config, dicot)
    h, w = raw.shape
    if previous is not None and not dicot:
        doc = previous.clone()
        doc.config = settings
    else:
        doc = RootDocument(
            config=settings,
            source=SourceRef(
                width=w,
                height=h,
                mask_hash=digest,
                algorithm_version="dicot-trace-1" if dicot else "crown-trace-1",
            ),
        )
    if previous is not None:
        doc.document_id = previous.document_id
        doc.revision = previous.revision + 1
        doc.source.image_path = previous.source.image_path
        doc.source.image_hash = previous.source.image_hash
    doc.source.mask_path = mask_path
    doc.source.mm_per_pixel = settings.mm_per_pixel
    if original_image_path:
        image_path = str(Path(original_image_path).resolve())
        rgb = load_rgb(image_path)
        if rgb.shape[:2] != raw.shape:
            raise ValueError("原图尺寸必须与掩码一致")
        doc.source.image_path = image_path
        doc.source.image_hash = sha256(rgb).hexdigest()
        del rgb

    root_id = "primary" if dicot else _crown_id(doc)
    mark_id = "collar" if dicot else f"base-{root_id}"
    binary = preprocess_crown_mask(raw, settings)
    nodes = _axis_nodes(points, root_id, binary, guided, check_cancel)
    if guided:
        # Preserve the snapped prompts as edit handles, without locking the
        # hundreds of automatically sampled points between them.
        for hint in guide_points:
            node = min(nodes, key=lambda n: dist((n.x, n.y), hint))
            if "manual_locked" not in node.tags:
                node.tags.append("manual_locked")
    clipped = round(nodes[-1].x) in (0, w - 1) or round(nodes[-1].y) in (0, h - 1)
    doc.roots.append(
        VectorRoot(
            root_id,
            nodes,
            base_mark_id=mark_id,
            direction="base_to_tip",
            review_state="confirmed",
            completeness="boundary" if clipped else "complete",
            quality_flags=["manual_guided" if guided else "manual_trace"],
        )
    )
    doc.base_marks.append(BaseMark(mark_id, nodes[0].x, nodes[0].y, root_id))
    if not dicot:
        validate_document(doc)
        return doc

    if check_cancel:
        check_cancel()
    # Keep the raw-mask length distinct from the length of the edited axis.
    length = previous.dicot.get("mask_length_px") if previous else None
    if length is None:
        graph = skeleton_adjacency(skeletonize(raw > 0))
        length = sum(dist(p, q) for p, neighbours in graph.items() for q in neighbours if p < q)
        del graph
    doc.dicot = dict(mask_length_px=length, constraints={}, alternative=[])
    if previous is not None:
        _restore_manual(doc, previous)
        sort_laterals(doc)
    validate_document(doc)
    del raw, binary
    try:
        return analyze_crown_laterals(doc, check_cancel=check_cancel).document
    except ValueError as exc:
        # A manually drawn axis can lie outside the foreground. Keep the trace
        # and its edits, leaving unavailable lateral metrics unset.
        if mask_digest(load_mask(mask_path)) != digest:
            raise
        doc.diagnostics.append(f"侧根分析未完成。{exc}")
        return doc
