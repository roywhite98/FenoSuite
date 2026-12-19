"""Single collar, directed skeleton search. All coordinates are (column, row)."""

from heapq import heappop, heappush
from math import dist, ceil

import cv2
import numpy as np
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from .core.connect_roots import _endpoint_direction
from .crown import detect_crown_roots
from .vector.vectorize import skeleton_adjacency


def _bridges(graph, skeleton, labels, radius, limit):
    ends = [p for p in graph if len(graph[p]) == 1]
    if not limit or len(ends) < 2:
        return
    directions = [_endpoint_direction(skeleton, y, x) for x, y in ends]
    for i, j in sorted(cKDTree(ends).query_pairs(limit + 2 * radius.max())):
        a, b = ends[i], ends[j]
        u, v = a[::-1], b[::-1]
        if labels[u] == labels[v]:
            continue
        length = dist(a, b)
        direction = np.subtract(v, u) / length
        if min(np.dot(direction, directions[i]), -np.dot(direction, directions[j])) < 0.906:
            continue
        if max(radius[u], radius[v]) > 2.5 * min(radius[u], radius[v]):
            continue
        line = np.rint(np.linspace(u, v, ceil(length) + 1)).astype(int)
        crossed = labels[tuple(line.T)]
        if set(crossed) - {0, labels[u], labels[v]}:
            continue
        if (crossed == 0).sum() * length / ceil(length) <= limit:
            graph[a].append(b)
            graph[b].append(a)


def _turn(a, b, c):
    dot = (b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1])
    return 1 - min(1.0, dot / (dist(a, b) * dist(b, c)))


def _search(graph, prefix, targets, radius, cancel):
    """Dijkstra on directed edges. Look along each arm to suppress pixel stair steps."""
    start = prefix[-1]
    blocked = set(prefix[:-1])
    initial = (prefix[-2] if blocked else start, start)
    queue = [(0.0, initial)]
    costs, prev, found = {initial: 0.0}, {}, {}
    visits = 0
    while queue:
        visits += 1
        cost, state = heappop(queue)
        if costs[state] < cost:
            continue
        if cancel and visits % 512 == 0:
            cancel()
        a, b = state
        if b in targets and b not in found and b != start:
            found[b] = state
            if len(found) == len(targets):
                break
        for c in graph[b]:
            if c == a or c in blocked:
                continue
            length = dist(b, c)
            penalty = 2 * length if length > 1.5 else 0.0
            if len(graph[b]) > 2 and a != b:
                back = state
                for _ in range(6):
                    if back not in prev:
                        break
                    back = prev[back]
                left = back[0] if back[0] != b else a
                last, right = b, c
                for _ in range(6):
                    if len(graph[right]) != 2:
                        break
                    x, y = graph[right]
                    last, right = right, y if x == last else x
                if right == b:
                    continue
                penalty += 9 * _turn(left, b, right)
                r = float(radius[left[::-1]])
                penalty += max(0.0, r - float(radius[right[::-1]])) * (1 if r >= 2 else 0.1)
            nxt = b, c
            value = cost + length + penalty
            if value < costs.get(nxt, float("inf")):
                costs[nxt], prev[nxt] = value, state
                heappush(queue, (value, nxt))
    for state in found.values():
        if cancel:
            cancel()
        cost = costs[state]
        tail = []
        while state in prev:
            tail.append(state[1])
            state = prev[state]
        if len(set(tail)) != len(tail) or start in tail:
            continue
        tail.reverse()
        length = sum(dist(a, b) for a, b in zip([start] + tail, tail))
        yield prefix + tail, cost - length


def primary_paths(mask, rgb, config, constraints, cancel=None):
    binary = np.ascontiguousarray(mask, dtype=np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    sk = skeletonize(binary > 0)
    graph = skeleton_adjacency(sk)
    if len(graph) < 2:
        raise ValueError("没有可追踪的根系，请检查掩码。")
    radius = cv2.distanceTransform(np.pad(binary, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    main = 1 + np.argmax(stats[1:, 4])
    points = list(graph)
    tree = cKDTree(points)

    def snap(point):
        distance, index = tree.query(point)
        if distance > config.base_snap_distance:
            raise ValueError("标记离骨架太远，请在根上点选。")
        return points[index]

    base = next((p for p in points if labels[p[::-1]] == main), points[0])
    if constraints.get("base"):
        base = snap(constraints["base"])
    elif rgb is not None:
        detection = detect_crown_roots(binary, rgb)
        if detection.exits:
            d, i = tree.query(detection.base[:2])
            if d <= config.base_snap_distance and labels[points[i][::-1]] == main:
                base = points[i]
    tips = {p for p in graph if len(graph[p]) == 1}
    if cancel:
        cancel()
    _bridges(graph, sk, labels, radius, config.connect_gap_px)
    prefix = [base]
    for waypoint in constraints.get("via", []):
        target = snap(waypoint)
        if target == prefix[-1]:
            continue
        result = next(_search(graph, prefix, {target}, radius, cancel), None)
        if not result:
            raise ValueError("途经点不可达，请检查顺序或断口上限。")
        prefix = result[0]
    if constraints.get("tip"):
        tips = {snap(constraints["tip"])}
    candidates = []
    if prefix[-1] in tips and len(prefix) > 1:
        candidates.append((prefix, 0.0))
    if tips - set(prefix):
        candidates.extend(_search(graph, prefix, tips - set(prefix), radius, cancel))

    def score(item):
        path, penalty = item
        length = sum(dist(p, q) for p, q in zip(path, path[1:]))
        depth = path[-1][1] - base[1]
        return 0.55 * depth + 0.45 * length - penalty

    candidates.sort(key=score, reverse=True)
    if not candidates:
        raise ValueError("未找到连续主根，请指定根颈或根尖。")
    best = candidates[0]
    axis = best[0]
    alt = next((item for item in candidates[1:] if dist(item[0][-1], axis[-1]) > 6), None)
    uncertain = alt and score(best) - score(alt) < 0.08 * max(1, abs(score(best)))
    selected = {labels[y, x] for x, y in axis}
    fragments = [
        [list(p), list(q)]
        for p in points
        if labels[p[::-1]] not in selected
        for q in graph[p]
        if p < q and dist(p, q) < 1.5
    ]
    meta = dict(
        constraints=constraints,
        score=score(best),
        alternative=[list(p) for p in alt[0]] if uncertain else [],
        alternate_score=score(alt) if alt else None,
        fragments=fragments,
    )
    return axis, radius, meta
