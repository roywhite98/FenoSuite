"""Trace one root through ordered hints, including both unmarked ends."""

from __future__ import annotations

from math import dist

import cv2
import numpy as np
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from ...datasets.mask_io import load_rgb
from ..crown import detect_crown_roots
from ..dicot_trace import _bridges, _search, _turn
from .crown import preprocess_crown_mask
from .features import load_mask
from .manual import manual_settings
from .vectorize import skeleton_adjacency


_NEED_HINTS = "请按从根基部到根尖的顺序标记至少两个不同位置。"
_NO_PATH = "提示点无法按顺序连通，请检查点选顺序或掩码断口。"
_AMBIGUOUS = "无法确定完整根路径，请在分叉附近补点或改用手绘。"


def _branch_cost(graph, radius, path, neighbor):
    # A thick fan of roots can appear straight immediately at the junction.
    # Compare tangents beyond its blended center, not the first pixel.
    fork = path[-1]
    span = max(8, round(4 * float(radius[fork[::-1]])))
    before = path[max(0, len(path) - 1 - span)]
    prev, after = fork, neighbor
    steps = 1
    while steps < span and len(graph[after]) == 2:
        a, b = graph[after]
        prev, after = after, (b if a == prev else a)
        steps += 1
    if after == fork:
        return float("inf")
    r1, r2 = float(radius[before[::-1]]), float(radius[after[::-1]])
    turn = _turn(before, fork, after)
    # Downweight very short terminal burrs, not nearby forks.
    spur = max(0, 6 - steps) / 8 if len(graph[after]) == 1 else 0.0
    return turn + 0.3 * abs(r1 - r2) / max(r1, r2) + spur


def _extend_crown(path, graph, radius, origins, check_cancel):
    """Walk outwards from the last hint, never traversing the fixed part again."""
    seen = set(path)
    toward_base = origins is not None
    if origins and seen.isdisjoint(origins):
        # At a dense crossing a local turn alone cannot identify the stem.
        # Follow the least-cost reachable exit detected on this photograph.
        route = next(_search(graph, path, origins, radius, check_cancel), None)
        if route:
            return route[0]
    while not origins or path[-1] not in origins:
        if check_cancel and len(path) % 512 == 0:
            check_cancel()
        neighbors = graph[path[-1]]
        if len(neighbors) == 1:
            break
        choices = [p for p in neighbors if p not in seen]
        if not choices:
            raise ValueError(_AMBIGUOUS)
        if len(neighbors) > 2:
            cost, step = min((_branch_cost(graph, radius, path, p), p) for p in choices)
            # At a common base the only exits may turn back down sibling roots.
            if cost >= (0.6 if toward_base else 1.0):
                break
        else:
            step = choices[0]
        path.append(step)
        seen.add(step)
    return path


def _extend_primary(path, graph, radius, stops, check_cancel):
    """Rank whole candidate axes, as a primary may cross many close laterals."""
    start = path[-1]
    if len(graph[start]) == 1 or (stops and start in stops):
        return path
    ends = {p for p, neighbors in graph.items() if len(neighbors) == 1}
    if stops:
        ends.update(stops)
    # Project along the indicated direction instead of assuming a vertical image.
    before = path[max(0, len(path) - 30)]
    dx = (start[0] - before[0]) / dist(start, before)
    dy = (start[1] - before[1]) / dist(start, before)

    def score(candidate):
        route, penalty = candidate
        x, y = route[-1]
        projection = (x - start[0]) * dx + (y - start[1]) * dy
        length = sum(
            dist(a, b) for a, b in zip(route[len(path) - 1 :], route[len(path) :])
        )
        return 0.75 * projection + 0.25 * length - penalty

    routes = _search(graph, path, ends.difference(path), radius, check_cancel)
    best = max(routes, key=score, default=None)
    if best is None:
        raise ValueError(_AMBIGUOUS)
    route = best[0]
    if stops:
        for i in range(len(path), len(route)):
            if route[i] in stops:
                return route[: i + 1]
    return route


def guided_root_path(
    mask_path,
    points,
    *,
    dicot=False,
    previous=None,
    config=None,
    original_image_path=None,
    check_cancel=None,
) -> list[tuple[int, int]]:
    """Return image coordinates from base to tip through the snapped user hints."""
    if check_cancel:
        check_cancel()
    try:
        hints = np.asarray(points, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(_NEED_HINTS) from exc
    if (
        hints.ndim != 2
        or hints.shape[1] != 2
        or len(hints) < 2
        or not np.isfinite(hints).all()
    ):
        raise ValueError(_NEED_HINTS)
    raw = load_mask(mask_path)
    settings, _ = manual_settings(raw, previous, config, dicot)
    mask = preprocess_crown_mask(raw, settings)
    del raw
    if check_cancel:
        check_cancel()
    skeleton = skeletonize(mask)
    graph = skeleton_adjacency(skeleton)
    if len(graph) < 2:
        raise ValueError("没有可追踪的根系，请检查掩码。")

    pixels = list(graph)
    tree = cKDTree(pixels)
    distance, indices = tree.query(hints)
    if (
        np.any(hints < 0)
        or np.any(hints >= mask.shape[::-1])
        or np.any(distance > settings.base_snap_distance)
    ):
        raise ValueError("提示点离根太远，请在根上点选。")
    anchors = [pixels[i] for i in indices]
    if len(set(anchors)) < 2:
        raise ValueError(_NEED_HINTS)
    if check_cancel:
        check_cancel()
    binary = mask.astype(np.uint8)
    radius = cv2.distanceTransform(np.pad(binary, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    if settings.connect_gap_px:
        count, labels = cv2.connectedComponents(binary)
        if count > 2:
            _bridges(graph, skeleton, labels, radius, settings.connect_gap_px)
        del labels
    del binary, skeleton

    path = [anchors[0]]
    for target in anchors[1:]:
        if check_cancel:
            check_cancel()
        if target == path[-1]:
            continue
        if target in path:
            raise ValueError(_NO_PATH)
        route = next(_search(graph, path, {target}, radius, check_cancel), None)
        if not route:
            raise ValueError(_NO_PATH)
        path = route[0]

    # A new crown need not share an exit with previously traced roots.
    origins = [(b.x, b.y) for b in previous.base_marks] if previous and dicot else []
    if original_image_path:
        if check_cancel:
            check_cancel()
        rgb = load_rgb(original_image_path)
        if rgb.shape[:2] != mask.shape:
            raise ValueError("原图尺寸必须与掩码一致")
        detection = detect_crown_roots(mask, rgb)
        if detection.exits:
            if dicot:
                origins.append(detection.base[:2])
            else:
                origins.extend(e.point for e in detection.exits)
    if check_cancel:
        check_cancel()
    stops = set()
    for origin in origins:
        d, i = tree.query(origin)
        if d <= settings.base_snap_distance:
            stops.add(pixels[i])
    extend = _extend_primary if dicot else _extend_crown
    path = extend(path[::-1], graph, radius, stops, check_cancel)
    return extend(path[::-1], graph, radius, None, check_cancel)
