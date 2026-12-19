"""Trace individual candidate axes on the foreground skeleton of one seedling."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize

from .crown import CrownDetection, CrownExit, detect_crown_roots


@dataclass(frozen=True)
class CrownPath:
    """An 8-connected centerline from a visible exit to a mask endpoint.

    origin is None if a gap obscures the connection to the basal disk.
    Each interval in shared is a half-open range of indices into points.
    """

    origin: CrownExit | None
    points: tuple[tuple[int, int], ...]
    shared: tuple[tuple[int, int], ...]

    @property
    def tip(self) -> tuple[int, int]:
        return self.points[-1]


@dataclass(frozen=True)
class CrownTracing:
    detection: CrownDetection
    paths: tuple[CrownPath, ...]


@dataclass
class _Graph:
    xy: np.ndarray
    radius: np.ndarray
    distance: np.ndarray
    degree: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    step: np.ndarray
    weight: np.ndarray
    scale: float

    def solve(self, starts, edges, used=None):
        i, j = self.src[edges], self.dst[edges]
        cost = self.weight[edges]
        if used is not None:
            cost = cost + 3 * self.step[edges] * (used[i] & used[j])
        n = len(self.xy)
        graph = csr_matrix((cost, (i, j)), shape=(n, n))
        return dijkstra(graph, indices=starts, min_only=True, return_predecessors=True)


def _graph(mask, detection):
    binary = np.ascontiguousarray(mask != 0, dtype=np.uint8)
    y, x = np.nonzero(skeletonize(binary.astype(bool)))
    xy = np.column_stack((x, y)).astype(np.int32)
    radius = cv2.distanceTransform(binary, cv2.DIST_L2, 5)[y, x]
    cx, cy, r = detection.base
    distance = np.hypot(x - cx, y - cy)
    index = np.full(mask.shape, -1, np.int32)
    index[y, x] = np.arange(len(x))
    src, dst = [], []
    for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1)):
        xx, yy = x + dx, y + dy
        a = np.flatnonzero((xx >= 0) & (xx < mask.shape[1]) & (yy < mask.shape[0]))
        b = index[yy[a], xx[a]]
        valid = b >= 0
        if dx and dy:
            # A diagonal shortcut around a corner would create a false fork.
            valid &= (index[y[a], xx[a]] < 0) & (index[yy[a], x[a]] < 0)
        src.extend((a[valid], b[valid]))
        dst.extend((b[valid], a[valid]))
    i, j = np.concatenate(src), np.concatenate(dst)
    degree = np.bincount(i, minlength=len(x))
    step = np.hypot(x[i] - x[j], y[i] - y[j])
    # Use the basal radius as the length scale. Shrink the search region
    # for short roots. The same construction works for rotated seedlings.
    # Ignore unrelated fragments when estimating the spread. In the presence
    # of a grain, a whole root bundle may first appear below the occlusion.
    for exit_ in detection.exits:
        px, py = exit_.point
        if binary[py, px] == 1:
            cv2.floodFill(binary, None, (px, py), 2, flags=8)
    connected = distance[binary[y, x] == 2]
    reach = np.percentile(connected, 98) if len(connected) else 0.0
    if reach < 5 * r and any("grain" in e.review for e in detection.exits):
        reach = np.percentile(distance, 98)
    scale = max(3.0, min(np.clip(reach / 10, 3.3 * r, 5 * r), (reach - r) / 5))
    thickness = (radius[i] + radius[j]) * 0.5
    weight = step * (0.55 + 0.012 * scale / thickness)
    weight += 2 * np.maximum(0, distance[i] - distance[j])
    return _Graph(xy, radius, distance, degree, i, j, step, weight, scale)


def _path(prev, end):
    path = []
    while end >= 0:
        path.append(end)
        end = int(prev[end])
    return np.asarray(path[::-1], dtype=np.int32)


def _quality(graph, path):
    xy = graph.xy[path]
    step = max(2, round(0.072 * graph.scale))
    center = np.arange(step, len(path) - step, max(1, step // 3))
    u, v = xy[center] - xy[center - step], xy[center + step] - xy[center]
    cos = (u * v).sum(axis=1) / np.maximum(1, np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
    turns = np.maximum(0.90 - cos, 0).sum() / 3
    length = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
    chord = np.linalg.norm(xy[-1] - xy[0])
    width = np.minimum(graph.radius[path], max(2, 0.028 * graph.scale)).mean()
    score = (0.35 * length + 0.65 * chord) * width**0.65 / (1 + 0.15 * turns)
    return score, length, chord, turns


def _select(graph, cost, prev, sources):
    s = graph.scale
    ends = np.flatnonzero((graph.degree == 1) & np.isfinite(cost))
    viable = []
    for end in ends:
        if np.linalg.norm(graph.xy[end] - graph.xy[sources[end]]) < 0.8 * s:
            continue
        p = _path(prev, end)
        score, length, chord, turns = _quality(graph, p)
        forks = np.flatnonzero(graph.degree[p] > 2)
        terminal = len(p) - forks[-1] if len(forks) else len(p)
        if chord < 0.72 * length or length < 1.5 * s:
            continue
        if (terminal < 0.25 * s or turns > 1.5) and length < 3 * s:
            continue
        viable.append((score, p, length, terminal))

    used = np.zeros(len(graph.xy), bool)
    # Radius thresholds scale with the size of the basal region.
    for score, p, length, terminal in sorted(viable, key=lambda item: -item[0]):
        free = p[~used[p]]
        if not len(free):
            continue
        med = np.median(graph.radius[free])
        tip_radius = np.median(graph.radius[p[-max(1, int(0.25 * s)) :]])
        if tip_radius < 0.0075 * s:
            continue
        span = min(terminal, max(1, round(0.5 * s)))
        reach = np.linalg.norm(graph.xy[p[-1]] - graph.xy[p[-span]])
        # Keep a long independent shaft, or a substantial tip that emerges
        # from a merged bundle. A small side branch alone cannot qualify.
        shaft = len(free) > max(1.05 * s, 0.40 * len(p)) and med >= 0.0085 * s
        split = (
            terminal >= 0.33 * s
            and reach >= 0.28 * s
            and length > 3 * s
            and med >= 0.0079 * s
            and len(free) > 0.31 * s
        )
        if not (shaft or split):
            continue
        if (
            len(free) < 0.5 * len(p)
            and tip_radius < 0.52 * np.median(graph.radius[p])
            and not (terminal >= 0.65 * s and med >= 0.01 * s)
        ):
            continue
        used[p] = True
        yield score, p


def _angle(s, t):
    return np.arctan2(np.abs(s[..., 0] * t[..., 1] - s[..., 1] * t[..., 0]), (s * t).sum(axis=-1))


def _pair_crossings(xy, paths, scale):
    """At a short overlap, compare both pairings using tangents on either side."""
    for i in range(len(paths)):
        for j in range(i):
            src_a, a = paths[i]
            src_b, b = paths[j]
            _, ia, ib = np.intersect1d(a, b, assume_unique=True, return_indices=True)
            if not len(ia):
                continue
            order = np.argsort(ia)
            ia, ib = ia[order], ib[order]
            # The last shared run must have two distinct incoming and outgoing arms.
            breaks = np.flatnonzero((np.diff(ia) != 1) | (np.diff(ib) != 1))
            k = int(breaks[-1] + 1) if len(breaks) else 0
            lo, left = ia[k], ib[k]
            hi, right = ia[-1], ib[-1]
            room = min(lo, left, len(a) - hi - 1, len(b) - right - 1)
            if room < max(3, 0.06 * scale) or hi - lo > 0.5 * scale or right != ib.max():
                continue
            steps = np.minimum(
                room, np.maximum(3, np.rint(scale * np.array([0.06, 0.10, 0.14, 0.18])).astype(int))
            )
            u = xy[a[lo]] - xy[a[lo - steps]]
            v = xy[b[left]] - xy[b[left - steps]]
            x = xy[a[hi + steps]] - xy[a[hi]]
            y = xy[b[right + steps]] - xy[b[right]]
            gain = _angle(u, x) + _angle(v, y) - _angle(u, y) - _angle(v, x)
            if np.median(gain) > np.deg2rad(5):
                paths[i] = (src_a, np.concatenate((a[: hi + 1], b[right + 1 :])))
                paths[j] = (src_b, np.concatenate((b[: right + 1], a[hi + 1 :])))


def _drop_laterals(graph, paths, boundary):
    """At a T-junction keep the straight shaft, suppress its sharp side spur."""
    keep = np.ones(len(paths), bool)
    step = max(4, round(0.50 * graph.scale))
    for i, (_, a) in enumerate(paths):
        for j, (_, b) in enumerate(paths[:i]):
            # Use only a common prefix. A crossing with two incoming arms
            # must be paired, not classified as a side branch.
            n = min(len(a), len(b))
            diff = np.flatnonzero(a[:n] != b[:n])
            if not len(diff):
                continue
            fork = diff[0] - 1
            if fork < step or fork + step >= n or graph.distance[a[fork]] < boundary:
                continue
            point = graph.xy[a[fork]]
            u = point - graph.xy[a[fork - step]]
            v = graph.xy[[a[fork + step], b[fork + step]]] - point
            turns = _angle(u, v)
            if turns.min() < np.deg2rad(25) and turns.max() > np.deg2rad(50):
                lateral = i if turns[0] > turns[1] else j
                # A long shaft emerging from a dense tangle can initially
                # turn sharply. Retain it when it persists well beyond the junction.
                if len(paths[lateral][1]) - fork < 5 * graph.scale:
                    keep[lateral] = False
    return [p for p, ok in zip(paths, keep) if ok]


def _trace(graph, detection):
    origins = {}
    for exit_ in detection.exits:
        sep = np.hypot(graph.xy[:, 0] - exit_.point[0], graph.xy[:, 1] - exit_.point[1])
        nearest = int(sep.argmin())
        if sep[nearest] <= max(2, detection.diameter):
            origins.setdefault(nearest, exit_)
    if not origins:
        return []
    r = detection.base[2]
    # Split the search at the edge of the dense basal area. Only use
    # crossings reachable along the mask from a detected proximal exit.
    boundary = r + graph.scale
    inside = graph.distance < boundary
    allowed = graph.distance >= r - 0.5 * detection.diameter
    inner_edges = inside[graph.src] & allowed[graph.dst]
    outer_edges = ~inside[graph.src] & ~inside[graph.dst]

    def propose(anchors):
        cost, prev, _ = graph.solve(list(anchors), inner_edges)
        starts = np.flatnonzero(~inside & np.isfinite(cost))
        selected = list(_select(graph, *graph.solve(starts, outer_edges))) if len(starts) else []
        return prev, starts, selected

    prev, starts, selected = propose(origins)
    if not selected:
        # A seed may obscure every attachment. Start only at visible endpoints
        # close to that occluder, never draw the missing connection.
        near = np.zeros(len(graph.xy), bool)
        for exit_ in detection.exits:
            if "grain" in exit_.review:
                near |= (
                    np.hypot(graph.xy[:, 0] - exit_.point[0], graph.xy[:, 1] - exit_.point[1])
                    < 2.5 * r
                )
        # A small seedling can have exits beyond the nominal search circle.
        limit = max(boundary, graph.distance[list(origins)].max() + 2 * r)
        tips = np.flatnonzero(near & (graph.distance < limit) & (graph.degree == 1) & allowed)
        if not len(tips):
            return []
        origins = dict.fromkeys(tips)
        prev, starts, selected = propose(origins)
    used = np.zeros(len(graph.xy), bool)
    paths = []
    for score, p in selected:
        if used[p].any():
            _, alternate, _ = graph.solve(starts, outer_edges, used)
            q = _path(alternate, p[-1])
            if _quality(graph, q)[0] >= 0.73 * score:
                p = q
        if used[p].mean() > 0.55:
            continue
        prefix = _path(prev, p[0])
        if used[prefix].any():
            _, alternate, _ = graph.solve(list(origins), inner_edges, used)
            q = _path(alternate, p[0])
            if (
                len(q) <= 1.3 * len(prefix)
                and _quality(graph, q)[0] >= 0.90 * _quality(graph, prefix)[0]
            ):
                prefix = q
        full = np.concatenate((prefix[:-1], p))
        used[full] = True
        paths.append((origins[prefix[0]], full))
    paths = _drop_laterals(graph, paths, boundary)
    _pair_crossings(graph.xy, paths, graph.scale)
    return sorted(paths, key=lambda item: tuple(graph.xy[item[1][-1]]))


def trace_crown_roots(
    mask: np.ndarray,
    rgb: np.ndarray | None = None,
    *,
    base: tuple[float, float, float] | None = None,
) -> CrownTracing:
    """Trace the visible axes from a 2-D foreground mask and aligned RGB photo.

    Use the same (x, y, radius) base override as detect_crown_roots. A path
    can start at an uncertain exit. Several tips can share one exit or the
    same proximal skeleton. Path count is not a count of distinct origins.
    """
    detection = detect_crown_roots(mask, rgb, base=base)
    if not detection.exits:
        return CrownTracing(detection, ())
    graph = _graph(np.asarray(mask), detection)
    raw = _trace(graph, detection)
    count = np.zeros(len(graph.xy), np.int32)
    for _, p in raw:
        count[p] += 1
    paths = []
    for origin, p in raw:
        runs = np.flatnonzero(np.diff(np.r_[False, count[p] > 1, False]))
        shared = tuple((int(a), int(b)) for a, b in runs.reshape(-1, 2))
        paths.append(CrownPath(origin, tuple(map(tuple, graph.xy[p].tolist())), shared))
    return CrownTracing(detection, tuple(paths))


CROWN_COLORS = (
    (52, 218, 255),
    (255, 191, 50),
    (255, 121, 186),
    (255, 231, 53),
    (184, 150, 255),
    (255, 104, 70),
    (180, 255, 54),
    (22, 236, 193),
)


def draw_crown_paths(
    rgb: np.ndarray, tracing: CrownTracing, *, width: int | None = None
) -> np.ndarray:
    """Draw the traced axes on a copy of the RGB image. White marks shared pixels."""
    image = np.asarray(rgb)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("rgb must be an H x W x 3 uint8 array")
    if width is None:
        width = max(1, round(max(image.shape[:2]) / 500))
    if not isinstance(width, int) or width <= 0:
        raise ValueError("width must be a positive integer")
    result = image.copy()
    lines = [np.asarray(p.points, np.int32) for p in tracing.paths]
    outline = (15, 27, 34)
    for line in lines:
        cv2.polylines(result, [line], False, outline, width + 2 * max(1, width // 3), cv2.LINE_AA)
    for i, line in enumerate(lines):
        color = CROWN_COLORS[i % len(CROWN_COLORS)]
        cv2.polylines(result, [line], False, color, width, cv2.LINE_AA)
        cv2.circle(result, tuple(line[-1]), width * 2, outline, -1, cv2.LINE_AA)
        cv2.circle(result, tuple(line[-1]), max(1, round(width * 1.5)), color, -1, cv2.LINE_AA)
    for line, path in zip(lines, tracing.paths):
        for start, stop in path.shared:
            if stop - start > 1:
                cv2.polylines(
                    result, [line[start:stop]], False, (255, 255, 255), width, cv2.LINE_AA
                )
            else:
                cv2.circle(result, tuple(line[start]), width // 2, (255, 255, 255), -1)
    return result
