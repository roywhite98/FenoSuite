"""Screen-space edit handles for a measured root polyline."""
from __future__ import annotations

from collections.abc import Sequence
from math import dist, floor, hypot

from .models import RootNode


_MIN_GAP = 12.0
_STRAIGHT_STEP = 54.0
_BEND_ERROR = 2.75


def _bends(points, stops):
    # Overlap two consecutive intervals so a turn right at a stop is still
    # detected. Local windows bound the work on long, jagged skeletons.
    work = list(zip(stops, stops[2:])) or [(0, len(points) - 1)]
    while work:
        start, end = work.pop()
        x, y = points[start]
        dx, dy = points[end][0] - x, points[end][1] - y
        length2 = dx * dx + dy * dy
        error, split = _BEND_ERROR, None
        for i in range(start + 1, end):
            u, v = points[i][0] - x, points[i][1] - y
            # Distance to the segment also detects a turn back along the line.
            t = min(1.0, max(0.0, (u * dx + v * dy) / length2)) if length2 else 0.0
            deviation = hypot(u - t * dx, v - t * dy)
            if deviation > error:
                error, split = deviation, i
        if split is not None:
            yield split
            work.extend(((start, split), (split, end)))


def control_indices(nodes: Sequence[RootNode], scale: float, selected_id: str | None = None) -> list[int]:
    """Pick existing node indices for display, leaving the measurement path intact.

    All spacing is in logical screen pixels. Higher-priority handles win even
    when a different section of the same root folds back across them.
    """
    if not nodes:
        return []
    points = [(node.x * scale, node.y * scale) for node in nodes]
    cells = {}
    chosen = set()

    def offer(i):
        if i in chosen:
            return
        point = points[i]
        cx, cy = floor(point[0] / _MIN_GAP), floor(point[1] / _MIN_GAP)
        for x in range(cx - 1, cx + 2):
            for y in range(cy - 1, cy + 2):
                for other in cells.get((x, y), ()):
                    if dist(point, other) < _MIN_GAP:
                        return
        cells.setdefault((cx, cy), []).append(point)
        chosen.add(i)

    locked, anchors = [], []
    stops = [0]
    length = 0.0
    for i, node in enumerate(nodes):
        if node.id == selected_id:
            offer(i)
        if "manual_locked" in node.tags:
            locked.append(i)
        if "bridge_end" in node.tags and i:
            anchors.extend((i - 1, i))
        elif "attachment" in node.tags or "junction" in node.tags:
            anchors.append(i)
        if not i:
            continue
        step = dist(points[i - 1], points[i])
        # On previously simplified roots a single edge can be tens of pixels.
        # Choose the closer of its ends when it straddles the target spacing.
        if length and length + step / 2 >= _STRAIGHT_STEP:
            stops.append(i - 1)
            length = 0.0
        length += step
        if length >= _STRAIGHT_STEP:
            stops.append(i)
            length = 0.0
    if stops[-1] != len(nodes) - 1:
        stops.append(len(nodes) - 1)

    for i in (0, len(nodes) - 1, *locked, *anchors):
        offer(i)
    for i in _bends(points, stops):
        offer(i)
    for i in stops[1:-1]:
        offer(i)
    return sorted(chosen)
