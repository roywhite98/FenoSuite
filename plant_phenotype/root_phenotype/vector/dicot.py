"""One directed primary axis followed by direct lateral extraction."""

from copy import deepcopy
from math import dist, hypot
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.morphology import skeletonize

from ...datasets.mask_io import load_rgb
from ..dicot_trace import primary_paths
from .crown import preprocess_crown_mask
from .crown_laterals import _automatic_lateral, analyze_crown_laterals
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


def sort_laterals(doc):
    primary = next(r for r in doc.roots if r.base_mark_id)
    positions = {n.id: i for i, n in enumerate(primary.nodes)}
    doc.roots.sort(
        key=lambda r: (
            -1
            if r is primary
            else positions[r.parent_attachment.parent_node_id]
            if r.parent_attachment
            else len(positions)
        )
    )


def _aligned(old_nodes, old_index, new_nodes, new_index):
    """Avoid transferring an attachment to a crossing strand."""

    def tangent(nodes, index):
        a = nodes[max(0, index - 5)]
        b = nodes[min(len(nodes) - 1, index + 5)]
        return b.x - a.x, b.y - a.y

    a, b = tangent(old_nodes, old_index), tangent(new_nodes, new_index)
    return a[0] * b[0] + a[1] * b[1] > 0.65 * hypot(*a) * hypot(*b)


def _restore_manual(doc, previous):
    axis = doc.roots[0]
    for key in ("deleted", "deleted_tips"):
        doc.dicot[key] = deepcopy(previous.dicot.get(key, []))
    old_axis = next(r for r in previous.roots if r.base_mark_id)
    old_index = {node.id: i for i, node in enumerate(old_axis.nodes)}
    for old in previous.roots:
        if old.base_mark_id or _automatic_lateral(old):
            continue
        child = deepcopy(old)
        if child.parent_attachment:
            first, second = child.nodes[:2]
            hits = sorted(
                (dist((first.x, first.y), (n.x, n.y)), i) for i, n in enumerate(axis.nodes)
            )
            delta, index = hits[0]
            n = axis.nodes[index]
            ambiguous = any(abs(j - index) > 6 and d <= delta + 0.75 for d, j in hits[1:])
            aligned = _aligned(
                old_axis.nodes, old_index[child.parent_attachment.parent_node_id], axis.nodes, index
            )
            if delta <= 3 and aligned and not ambiguous and (n.x, n.y) != (second.x, second.y):
                child.parent_attachment.parent_node_id = n.id
                first.x, first.y = n.x, n.y
            else:
                child.parent_attachment = None
                child.direction = "unknown"
                child.review_state = "pending"
                child.quality_flags.append("manual_unmatched")
        doc.roots.append(child)


def trace_dicot(
    mask_path,
    original_image_path=None,
    *,
    config=None,
    constraints=None,
    document_id=None,
    previous=None,
    check_cancel=None,
):
    if config is None:
        config = previous.config if previous else {"connect_gap_px": 8}
    settings = VectorAnalysisConfig.from_dict(config)
    path = str(Path(mask_path).resolve())
    raw = load_mask(path)
    digest = mask_digest(raw)
    if previous and (not previous.is_dicot_trace or previous.source.mask_hash != digest):
        raise ValueError("源掩码已变化，请重新加载。")
    rgb = load_rgb(original_image_path) if original_image_path else None
    binary = preprocess_crown_mask(raw, settings)
    if rgb is not None and rgb.shape[:2] != binary.shape:
        raise ValueError("原图尺寸必须与掩码一致")
    if constraints is None and previous:
        constraints = previous.dicot.get("constraints", {})
    axis, radius, meta = primary_paths(
        binary, rgb, settings, deepcopy(constraints or {}), check_cancel
    )
    graph = skeleton_adjacency(skeletonize(raw > 0))
    meta["mask_length_px"] = sum(dist(p, q) for p, ns in graph.items() for q in ns if p < q)
    nodes = []
    for i, (x, y) in enumerate(axis):
        node = RootNode(f"primary:{i}", x, y, 2 * float(radius[y, x]), "measured")
        if i and dist(axis[i - 1], axis[i]) > 1.5:
            for end in (nodes[-1], node):
                end.diameter_px, end.diameter_source = None, "missing"
            node.tags.append("bridge_end")
        nodes.append(node)
    root = VectorRoot(
        "primary",
        nodes,
        base_mark_id="collar",
        direction="base_to_tip",
        review_state="pending" if meta["alternative"] else "auto",
    )
    source = SourceRef(
        width=binary.shape[1],
        height=binary.shape[0],
        mask_path=path,
        image_path=str(original_image_path) if original_image_path else None,
        mask_hash=digest,
        mm_per_pixel=settings.mm_per_pixel,
        algorithm_version="dicot-trace-1",
    )
    doc = RootDocument(
        source=source,
        config=settings,
        dicot=meta,
        roots=[root],
        base_marks=[BaseMark("collar", *axis[0], root.id)],
    )
    if document_id or previous:
        doc.document_id = document_id or previous.document_id
    if previous:
        _restore_manual(doc, previous)
    validate_document(doc)
    return doc


def analyze_dicot(
    mask_path, *, previous=None, lateral_only=False, progress=None, check_cancel=None, **kwargs
):
    if progress:
        progress(1, 100, "正在追踪主根…")
    if lateral_only:
        doc = previous
        if not doc or not doc.is_dicot_trace:
            raise ValueError("请先追踪主根。")
    else:
        doc = trace_dicot(mask_path, previous=previous, check_cancel=check_cancel, **kwargs)
    config = VectorAnalysisConfig.from_dict(kwargs.get("config", doc.config))
    return analyze_crown_laterals(
        doc, min_length=config.spur_length_px, progress=progress, check_cancel=check_cancel
    ).document


def add_measurements(doc, tables):
    roots = tables["roots"]
    primary = next(r for r in doc.roots if r.base_mark_id)
    scale = doc.source.mm_per_pixel or 1.0
    unit = "mm" if doc.source.mm_per_pixel else "px"
    length = "length_" + unit
    idx = roots.index[roots.root_id == primary.id][0]
    L = roots.at[idx, length]
    attached = roots[roots.parent_root_id == primary.id]
    analyzed = doc.source.algorithm_version == "dicot-laterals-1"
    n = len(attached)
    att = tables["attachments"]
    s = sorted(att["attachment_s_" + unit]) if analyzed else []
    span = s[-1] - s[0] if len(s) > 1 else None
    xy = [(p.x, p.y) for r in doc.roots if r.base_mark_id or r.parent_attachment for p in r.nodes]
    width, depth = np.ptp(xy, axis=0) * scale
    chord = (
        dist((primary.nodes[0].x, primary.nodes[0].y), (primary.nodes[-1].x, primary.nodes[-1].y))
        * scale
    )
    bridges = sum(
        dist((a.x, a.y), (b.x, b.y))
        for a, b in zip(primary.nodes, primary.nodes[1:])
        if "bridge_end" in b.tags
    )
    summary = {
        "unit": unit,
        "primary_length": L,
        "primary_state": primary.review_state,
        "tortuosity": L / chord if chord else None,
        "width": width,
        "depth": depth,
        "assigned_length": roots.loc[roots.order.notna(), length].sum(),
        "mask_skeleton_length": doc.dicot.get("mask_length_px", float("nan")) * scale,
        "bridge_length": bridges * scale,
        "lateral_count": n if analyzed else None,
        "pending_laterals": int((attached.review_state == "pending").sum()) if analyzed else None,
        "lateral_length": attached[length].sum() if analyzed else None,
        "mean_lateral_length": attached[length].mean() if analyzed and n else None,
        "first_attachment": s[0] if s else None,
        "last_attachment": s[-1] if s else None,
        "branch_zone_length": span,
        "density_full": n / L if analyzed and L else None,
        "density_zone": n / span if span else None,
        "angle_window_px": 5,
    }
    widths = [
        p.diameter_px
        for r in doc.roots
        if r.base_mark_id or r.parent_attachment
        for p in r.nodes
        if p.diameter_source == "measured" and p.diameter_px is not None
    ]
    summary["diameter_area_volume_quality"] = (
        "missing" if not widths else "low" if np.median(widths) < 3 else "ok"
    )
    tables["dicot_summary"] = pd.DataFrame([summary])
    for key, value in summary.items():
        roots[key] = [value if i == idx else None for i in roots.index]
    roots["diameter_quality"] = [
        "missing" if pd.isna(d) else "low" if d < 3 else "ok" for d in roots.median_diameter_px
    ]
    for field in ["attachment_s_" + unit, "branch_angle_deg"]:
        roots[field] = roots.root_id.map(att.set_index("root_id")[field])
    roots["spacing_" + unit] = roots["attachment_s_" + unit].diff()
    if not analyzed:
        roots[["direct_child_count", "lateral_density_per_px", "lateral_density_per_mm"]] = None
