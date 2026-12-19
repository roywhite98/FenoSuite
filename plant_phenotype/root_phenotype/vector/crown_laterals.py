"""Extract direct laterals from the original mask around fixed crown axes."""

from __future__ import annotations

import heapq
import math
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from .crown import preprocess_crown_mask
from .features import load_mask, mask_digest
from .models import (
    ParentAttachment,
    Port,
    RootNode,
    VectorAnalysisResult,
    VectorRoot,
    validate_document,
)
from .resolve import _pair_cost
from .vectorize import simplify_nodes, skeleton_adjacency


@dataclass
class _Branch:
    parent: str
    segment: int
    fraction: float
    position: float
    projection: tuple[float, float]
    path: list[tuple[int, int]]
    pending: bool = False
    crossing: bool = False


def _split_mask(roots, mask, radius, check_cancel):
    """Cut out variable-width crowns, then locate separate contacts on their margins."""
    samples, locations = [], []
    tube = np.zeros(mask.shape, np.uint8)
    h, w = mask.shape
    for r in roots:
        if check_cancel:
            check_cancel()
        s = 0.0
        for i, (a, b) in enumerate(zip(r.nodes, r.nodes[1:])):
            length = math.hypot(a.x - b.x, a.y - b.y)
            if "bridge_end" in b.tags:
                s += length
                continue
            steps = math.ceil(length)
            if not steps:
                continue
            for j in range(steps + int(i == len(r.nodes) - 2)):
                x, y = round(a.x + (b.x - a.x) * j / steps), round(a.y + (b.y - a.y) * j / steps)
                if not (0 <= x < w and 0 <= y < h and mask[y, x]):
                    continue
                samples.append((x, y))
                locations.append((r, i, s))
                cv2.circle(tube, (x, y), round(float(radius[y, x])), 1, -1)
            s += length
    if not samples:
        raise ValueError("冠根与掩码不重合，请检查冠根路径。")
    # One pixel of clearance removes ragged edges left by a discrete disk.
    kernel = np.ones((3, 3), np.uint8)
    tube = cv2.dilate(tube, kernel)
    residual = mask & (tube == 0)
    margin = residual & (cv2.dilate(tube, kernel) != 0)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(margin.view(np.uint8))
    contacts = []
    for i in range(1, count):
        x, y, w, h, _ = stats[i]
        ys, xs = np.nonzero(labels[y : y + h, x : x + w] == i)
        points = list(zip((xs + x).tolist(), (ys + y).tolist()))
        cx, cy = centers[i]
        points.sort(key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)
        contacts.append(points)
    return residual, contacts, cKDTree(samples), locations


def _on_mask(a, b, mask):
    x, y = a
    u, v = b
    count = max(1, math.ceil(max(abs(x - u), abs(y - v))))
    return all(
        mask[round(y + (v - y) * j / count), round(x + (u - x) * j / count)]
        for j in range(count + 1)
    )


def _parent(contact, ahead, tree, locations, mask):
    """Project a contact onto a unique on-mask parent. Avoid ambiguous shared axes."""
    x, y = contact
    dist, _ = tree.query(contact)
    hits = {}
    nearby = tree.query_ball_point(contact, 2 * dist + 2)
    for j in nearby:
        root, i, s = locations[j]
        a, b = root.nodes[i : i + 2]
        dx, dy = b.x - a.x, b.y - a.y
        length = math.hypot(dx, dy)
        t = max(0.0, min(1.0, ((x - a.x) * dx + (y - a.y) * dy) / (length * length)))
        point = (a.x + t * dx, a.y + t * dy)
        error = math.dist(point, contact)
        if root.id not in hits or error < hits[root.id][0]:
            hits[root.id] = (error, root, i, t, s + t * length, point)
    ordered = sorted(hits.values(), key=lambda v: v[0])
    distance, root, i, t, position, point = ordered[0]
    if not root.base_mark_id or (len(ordered) > 1 and ordered[1][0] < distance + 0.75):
        return None
    if (i == 0 and t == 0) or (i == len(root.nodes) - 2 and t == 1):
        return None
    # Back-project the initial tangent rather than forcing an oblique
    # lateral to cross background on a perpendicular trip to the crown.
    candidates = [(i, t, position, point)]
    for j in nearby:
        axis, k, s = locations[j]
        if axis is not root:
            continue
        a, b = root.nodes[k : k + 2]
        dx, dy = b.x - a.x, b.y - a.y
        u, v = tree.data[j]
        length = math.hypot(dx, dy)
        f = max(0.0, min(1.0, ((u - a.x) * dx + (v - a.y) * dy) / (length * length)))
        candidates.append((k, f, s + f * length, (a.x + f * dx, a.y + f * dy)))

    def score(c):
        return math.dist(c[3], contact) * (1 + 3 * (1 - _cosine(c[3], contact, ahead)))

    for i, t, position, point in sorted(candidates, key=score):
        a, b = root.nodes[i : i + 2]
        if "bridge_end" in b.tags:
            continue
        if ("crown_shared" in a.tags and t < 1) or ("crown_shared" in b.tags and t > 0):
            continue
        if (i == 0 and t == 0) or (i == len(root.nodes) - 2 and t == 1):
            continue
        if not (0 <= round(point[0]) < mask.shape[1] and 0 <= round(point[1]) < mask.shape[0]):
            continue
        if _on_mask(point, contact, mask):
            return _Branch(root.id, i, t, position, point, [contact])
    return None


def _contact_seeds(contacts, residual, graph):
    """Map crown cuts to the residual skeleton, including through-going strands."""
    seeds = {}
    for points in contacts:
        # A straight cut may have several lobes. Check the actual boundary
        # pixels instead of rejecting the whole contact if its center misses.
        middle = points[0]
        queue = deque([(middle, 0)])
        seen = {middle}
        limit = max(3, min(12, len(points) + 1))
        h, w = residual.shape
        best = None
        while queue:
            p, d = queue.popleft()
            if p in graph and graph[p]:
                visible = [q for q in points if _on_mask(q, p, residual)]
                if visible:
                    key = (len(graph[p]) != 1, d, p)
                    if best is None or key < best[0]:
                        best = (key, p, visible)
            if d == limit:
                continue
            x, y = p
            for u in range(max(0, x - 1), min(w, x + 2)):
                for v in range(max(0, y - 1), min(h, y + 2)):
                    q = (u, v)
                    if q not in seen and residual[v, u]:
                        queue.append((q, d + 1))
                        seen.add(q)
        if best:
            _, p, visible = best
            if p not in seeds or math.dist(p, visible[0]) < math.dist(p, seeds[p][0]):
                seeds[p] = visible
    return seeds


def _outward_exits(margin, graph, seeds, tree):
    """Find additional strands leaving a long cut, without following its rim."""
    exits = defaultdict(list)
    for p in sorted(margin.intersection(graph)):
        if p in seeds:
            continue
        # A nearby seed on this same piece of skeleton already covers the exit.
        nearby = {p}
        for _ in range(4):
            nearby.update({q for v in nearby for q in graph[v]})
        if not seeds.keys().isdisjoint(nearby):
            continue
        for q in graph[p]:
            if q in margin:
                continue
            arm = [p, q]
            while len(arm) < 8 and len(graph[arm[-1]]) == 2:
                arm.append(next(v for v in graph[arm[-1]] if v != arm[-2]))
            if len(arm) < 5 or any(v in margin for v in arm[1:]):
                continue
            # Suppress short burrs and paths running parallel to the crown.
            if tree.query(arm[-1])[0] >= tree.query(p)[0] + 2:
                exits[p].append(q)
    return exits


def _port(points, diameter):
    x, y = points[0]
    dx, dy = points[-1][0] - x, points[-1][1] - y
    norm = math.hypot(dx, dy) or 1
    widths = [diameter[v, u] for u, v in points[max(1, len(points) // 2) :]]
    return Port("", "", "", x, y, (dx / norm, dy / norm), float(np.median(widths)))


def _cosine(a, b, c):
    dx, dy = b[0] - a[0], b[1] - a[1]
    ex, ey = c[0] - b[0], c[1] - b[1]
    return (dx * ex + dy * ey) / (math.hypot(dx, dy) * math.hypot(ex, ey) or 1)


def _walk(start, graph, seeds, check_cancel, first=None):
    """Walk from a tip to the crown, or outwards from a crown to a junction."""
    costs = {}
    work = [(0.0, [start] if first is None else [start, first])]
    while work:
        cost, path = heapq.heappop(work)
        if check_cancel and len(costs) % 128 == 0:
            check_cancel()
        seen = set(path)
        while True:
            p = path[-1]
            # Evaluate bends over several pixels on either side, including past
            # short fused junctions. A one-pixel step is too noisy for angles.
            n = len(path) - 1
            if n >= 6 and len(graph[p]) != 2 and _cosine(path[-7], path[-4], p) < 0:
                break
            if n >= 10 and (n % 3 == 0 or len(graph[p]) == 1):
                span = min(n // 2, 10)
                a, b = path[-1 - 2 * span], path[-1 - span]
                turn = _cosine(a, b, p)
                if turn < 0.55:
                    break
                cost += (1 - turn) ** 2
                if cost > 1.0:
                    break
            neighbors = graph[p]
            if n >= 2 and p in seeds and first is None:
                yield cost, path[::-1]
            if n and len(neighbors) == 1:
                break
            if len(neighbors) > 2:
                # Collapse routes arriving from the same direction at a junction.
                key = (p, path[-2], path[max(0, n - 8)])
                if cost >= costs.get(key, math.inf):
                    break
                costs[key] = cost
                if first is not None and n >= 3:
                    yield cost, path.copy()
            choices = [q for q in neighbors if q not in seen]
            if len(choices) != 1 or len(neighbors) > 2:
                for q in choices:
                    heapq.heappush(work, (cost, path + [q]))
                break
            path.append(choices[0])
            seen.add(choices[0])


def _route_score(branch, cost, path, graph, diameter):
    """Compare mean curvature, crown takeoff and local continuity across forks."""
    start = path[0]
    outward = path[min(len(path) - 1, 10)]
    turn = 1 - _cosine(branch.projection, start, outward)
    changes = []
    for k in range(5, len(path) - 5):
        if len(graph[path[k]]) > 2:
            a, b = path[k - 5], path[k + 5]
            # Width at the fork itself is inflated by the crossing.
            w1, w2 = float(diameter[a[1], a[0]]), float(diameter[b[1], b[0]])
            bend = 1 - _cosine(a, path[k], b)
            changes.append(0.08 * bend**2 + 0.01 * abs(w1 - w2) / max(w1, w2))
    return cost / max(1, len(path) // 3) + 0.25 * turn**2 + sum(changes) / max(1, len(changes))


def _bidirectional(
    graph, contacts, residual, tree, locations, mask, diameter, reserved, roots, check_cancel
):
    seeds = _contact_seeds(contacts, residual, graph)
    margin = {p for points in contacts for p in points}
    exits = _outward_exits(margin, graph, seeds, tree)
    seeds.update({p: [p] for p in exits})
    reverse = defaultdict(list)
    # Start from all free tips. A route reaching an internal contact records
    # the incoming edge, so two laterals can leave a fused base separately.
    for tip, neighbors in graph.items():
        if len(neighbors) != 1 or tip in seeds or tip in margin or tip in reserved:
            continue
        for cost, path in _walk(tip, graph, seeds, check_cancel):
            reverse[path[0], path[1]].append((cost, path))

    candidates = defaultdict(list)
    choices = []
    for start, points in seeds.items():
        used = set()
        for first in exits.get(start, graph[start]):
            ends = reverse[start, first]
            junctions = list(_walk(start, graph, seeds, check_cancel, first))
            if not ends and not junctions:
                continue
            # Choose a representative tangent from the first several pixels,
            # looking past short spurs right at the crown.
            probe = max((path for _, path in ends or junctions), key=len)
            ahead = probe[min(10, len(probe) - 1)]
            contacts_here = points
            if len(graph[start]) > 1:
                contacts_here = sorted(points, key=lambda p: math.dist(p, first))
            for contact in contacts_here:
                if contact in used:
                    continue
                branch = _parent(contact, ahead, tree, locations, mask)
                if branch:
                    break
            else:
                continue
            used.add(contact)
            if f"lateral-{contact[0]}-{contact[1]}" in roots:
                continue

            ends = sorted((_route_score(branch, c, p, graph, diameter), p) for c, p in ends)
            junctions.sort(key=lambda pair: -len(pair[1]))
            probe = (ends or junctions)[0][1]
            branch.path = probe if contact == start else [contact] + probe
            choices.append((branch, ends, junctions))
            candidates[branch.parent].append(branch)
    for branches in candidates.values():
        _resolve_contacts(branches, diameter)
    return candidates, choices


def _through_root(path, graph, diameter, config):
    """Check whether two other arms pass through this possible overlap."""
    p = path[-1]
    arms = []
    for q in graph[p]:
        if q == path[-2]:
            continue
        arm = [p, q]
        while len(arm) < 10 and len(graph[arm[-1]]) == 2:
            nxt = next(v for v in graph[arm[-1]] if v != arm[-2])
            if nxt in arm:
                break
            arm.append(nxt)
        if len(arm) >= 4:
            arms.append(_port(arm, diameter))
    return any(
        _pair_cost(a, b)[0] <= config.max_pair_cost for i, a in enumerate(arms) for b in arms[:i]
    )


def _match_tips(routes, count):
    # Every contact can also choose its own expensive dummy tip. This maximizes
    # the number of distinct tips, then minimizes total bending cost.
    if not routes:
        return set()
    columns = {}
    rows, cols, costs = [], [], []
    # Sparse matrix construction would sum the costs of walks sharing a tip.
    best = {}
    for cost, i, path in routes:
        key = (i, path[-1])
        best[key] = min(cost, best.get(key, math.inf))
    for (i, tip), cost in best.items():
        rows.append(i)
        cols.append(columns.setdefault(tip, len(columns)))
        costs.append(1 + cost)
    rows.extend(range(count))
    cols.extend(range(len(columns), len(columns) + count))
    costs.extend([3 * count] * count)
    matches = min_weight_full_bipartite_matching(
        csr_matrix((costs, (rows, cols)), shape=(count, count + len(columns)))
    )
    points = list(columns)
    return {(int(i), points[col]) for i, col in zip(*matches) if col < len(points)}


def _allocate(branches, graph, diameter, config):
    """Assign free tips before considering any overlap termination."""
    owners = defaultdict(set)
    tips = set()
    assigned = set()

    def conflict(path):
        run = 0
        for p in path:
            run = run + 1 if p in owners else 0
            # A short common run with distinct exits is typical of an X crossing.
            if run > 12:
                return True
        return False

    def assign(i, path, pending):
        branch = branches[i][0]
        contact = branch.path[0]
        branch.path = path[path.index(contact) :] if contact in path else [contact] + path
        branch.pending = pending
        assigned.add(i)
        for p in branch.path:
            owners[p].add(i)

    routes = sorted(
        (cost, i, path)
        for i, (branch, ends, _) in enumerate(branches)
        if not branch.crossing
        for cost, path in ends
    )
    preferred = _match_tips(routes, len(branches))
    routes.sort(key=lambda r: (r[1], r[2][-1]) not in preferred)
    for _, i, path in routes:
        if i in assigned or path[-1] in tips or conflict(path):
            continue
        assign(i, path, False)
        tips.add(path[-1])
    through = set(owners) - tips
    for i, (branch, _, junctions) in enumerate(branches):
        if i in assigned or branch.crossing:
            continue
        for _, path in junctions:
            if conflict(path):
                continue
            if path[-1] in through or _through_root(path, graph, diameter, config):
                assign(i, path, True)
                break
    for i, (branch, _, _) in enumerate(branches):
        if i not in assigned:
            branch.path = []
    return owners


def _smooth(branch, mask, shared):
    """Sample a Gaussian-smoothed curve, keeping junctions and ends on the mask."""
    xy = np.array([branch.projection] + branch.path, dtype=float)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    grid = np.linspace(0, arc[-1], math.ceil(arc[-1]) + 1)
    samples = np.column_stack([np.interp(grid, arc, v) for v in xy.T])
    # Odd reflection continues the end tangents and fixes both endpoints.
    padded = np.pad(samples, ((10, 10), (0, 0)), mode="reflect", reflect_type="odd")
    smoothed = gaussian_filter1d(padded, 2.5, axis=0)[10:-10]
    curve = np.column_stack([np.interp(arc, grid, v) for v in smoothed.T])
    curve[0], curve[-1] = xy[0], xy[-1]
    x, y = np.rint(curve).astype(int).T
    h, w = mask.shape
    valid = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    valid[valid] = mask[y[valid], x[valid]]
    valid[1:] &= [p not in shared for p in branch.path]
    curve[~valid] = xy[~valid]
    # Keep the raw mask path wherever smoothing would cut a corner.
    i = 1
    while i < len(curve):
        if _on_mask(curve[i - 1], curve[i], mask):
            i += 1
        else:
            if np.array_equal(curve[i - 1 : i + 1], xy[i - 1 : i + 1]):
                return None
            curve[i - 1 : i + 1] = xy[i - 1 : i + 1]
            i = max(1, i - 1)
    return curve


def _simplify_on_mask(nodes, config, mask):
    """Refuse a vector shortcut that leaves a thin strand."""
    reduced = simplify_nodes(nodes, config)
    indices = {node.id: i for i, node in enumerate(nodes)}
    result = [nodes[0]]
    for a, b in zip(reduced, reduced[1:]):
        if _on_mask((a.x, a.y), (b.x, b.y), mask):
            result.append(b)
        else:
            result.extend(nodes[indices[a.id] + 1 : indices[b.id] + 1])
    return result


def _resolve_contacts(branches, diameter):
    """Do not convert a strand passing across a crown into two lateral roots."""
    branches.sort(key=lambda b: b.position)
    for j, a in enumerate(branches):
        for k in range(j + 1, len(branches)):
            b = branches[k]
            if b.position - a.position > 2:
                break
            if (
                np.dot(_port(a.path[:10], diameter).tangent, _port(b.path[:10], diameter).tangent)
                < -0.9
            ):
                a.crossing = b.crossing = True


def _anchor(parent, branch, inserted):
    """Split a straight vector edge at its projection without moving any existing node."""
    # Keep interpolated widths as Python floats, including before a JSON round trip.
    i, t = branch.segment, float(branch.fraction)
    point = branch.path[0]
    a, b = parent.nodes[i : i + 2]
    if t <= 1e-6:
        node = a
    elif t >= 1 - 1e-6:
        node = b
    else:
        key = (i, t)
        if key not in inserted:
            width = None
            if a.diameter_px is not None and b.diameter_px is not None:
                width = (1 - t) * a.diameter_px + t * b.diameter_px
            node_id = f"{parent.id}:attach:{point[0]}_{point[1]}"
            while any(n.id == node_id for n in parent.nodes):
                node_id += "-new"
            inserted[key] = RootNode(
                node_id,
                a.x + t * (b.x - a.x),
                a.y + t * (b.y - a.y),
                width,
                "measured" if width is not None else "missing",
            )
        node = inserted[key]
    if "attachment" not in node.tags:
        node.tags.append("attachment")
    return node


def _automatic_lateral(root):
    return (
        root.id.startswith("lateral-")
        and root.review_state != "confirmed"
        and not any(f.startswith("manual_") for f in root.quality_flags)
        and not any("manual_locked" in n.tags for n in root.nodes)
    )


def _prepare_axes(doc):
    # Recompute automatic children only. Keep edits and explicit confirmations.
    parents = {r.parent_attachment.parent_root_id for r in doc.roots if r.parent_attachment}
    doc.roots = [r for r in doc.roots if r.id in parents or not _automatic_lateral(r)]
    roots = {r.id: r for r in doc.roots}
    axes = [r for r in doc.roots if not r.parent_attachment and not r.id.startswith("lateral-")]
    # Undo automatically inserted collinear anchors when their children are
    # recomputed. Otherwise re-sampling split edges changes the painted tube.
    retained = {
        (r.parent_attachment.parent_root_id, r.parent_attachment.parent_node_id)
        for r in doc.roots
        if r.parent_attachment
    }
    for axis in axes:
        keep = [axis.nodes[0]]
        for a, n, b in zip(axis.nodes, axis.nodes[1:], axis.nodes[2:]):
            if (axis.id, n.id) not in retained and "manual_locked" not in n.tags:
                if "attachment" in n.tags:
                    n.tags.remove("attachment")
                if (
                    n.id.startswith(axis.id + ":attach:")
                    and abs(
                        math.hypot(n.x - a.x, n.y - a.y)
                        + math.hypot(n.x - b.x, n.y - b.y)
                        - math.hypot(a.x - b.x, a.y - b.y)
                    )
                    < 1e-8
                ):
                    continue
            keep.append(n)
        axis.nodes = keep + [axis.nodes[-1]]
    return ([r for r in axes if r.base_mark_id] if doc.is_dicot_trace else axes), roots


def _unassigned_segments(graph, attached, tree, diameter, mask, config, roots):
    """Keep a visible shaft between two tracked laterals without bridging a gap."""
    for start, parents in attached.items():
        if len(graph.get(start, ())) < 3:
            continue
        distance, index = tree.query(start)
        ax, ay = map(int, tree.data[index])
        if distance > max(6, 2 * diameter[ay, ax]):
            continue
        for nxt in graph[start]:
            if nxt in attached:
                continue
            path = [start, nxt]
            while len(graph[path[-1]]) == 2 and path[-1] not in attached:
                path.append(next(p for p in graph[path[-1]] if p != path[-2]))
            end = path[-1]
            if end not in attached or parents & attached[end] or len(graph[end]) < 3:
                continue
            if (tree.query(end)[0], end) <= (distance, start) or len(path) < max(12, 2 * distance):
                continue
            if _cosine((ax, ay), start, path[10]) < 0.75:
                continue
            if any(
                _cosine(path[i - 5], path[i], path[i + 5]) < 0.65 for i in range(5, len(path) - 5)
            ):
                continue
            if sum(math.dist(a, b) for a, b in zip(path, path[1:])) < config.spur_length_px:
                continue
            rid = f"lateral-gap-{start[0]}-{start[1]}-{nxt[0]}-{nxt[1]}"
            if rid in roots:
                continue
            nodes = []
            for k, (x, y) in enumerate(path):
                junction = k in (0, len(path) - 1)
                nodes.append(
                    RootNode(
                        f"{rid}:{k}",
                        x,
                        y,
                        None if junction else float(diameter[y, x]),
                        "missing" if junction else "measured",
                    )
                )
            yield VectorRoot(
                rid,
                _simplify_on_mask(nodes, config, mask),
                quality_flags=["unattached", "overlap_end"],
                completeness="pending",
            )


def analyze_crown_laterals(document, *, min_length=None, progress=None, check_cancel=None):
    """Attach second-order roots using only the mask belonging to the current trace."""

    def report(value, message):
        if check_cancel:
            check_cancel()
        if progress:
            progress(value, 100, message.replace("冠根","主根") if document.is_dicot_trace else message)

    if not (document.is_crown_trace or document.is_dicot_trace) or not any(r.base_mark_id for r in document.roots):
        raise ValueError("请先追踪冠根。")
    report(5, "正在读取冠根掩码…")
    source = document.source
    invalid_mask = ("源掩码已变化，请重新加载。" if document.is_dicot_trace
                    else "冠根掩码缺失或已更改，请重新追踪。")
    if not source.mask_path or not Path(source.mask_path).is_file():
        raise ValueError(invalid_mask)
    raw = load_mask(source.mask_path)
    if mask_digest(raw) != source.mask_hash or raw.shape != (source.height, source.width):
        raise ValueError(invalid_mask)
    binary = preprocess_crown_mask(raw, document.config)
    del raw
    doc = document.clone()
    doc.source.algorithm_version = "dicot-laterals-1" if document.is_dicot_trace else "crown-laterals-1"
    if min_length is not None:
        doc.config.spur_length_px = float(min_length)
    validate_document(doc)
    axes, roots = _prepare_axes(doc)
    report(15, "正在分离冠根掩码…")
    radius = cv2.distanceTransform(np.pad(binary.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    diameter = 2 * radius
    residual, contacts, tree, locations = _split_mask(axes, binary, radius, check_cancel)
    report(30, "正在提取侧根骨架…")
    graph = skeleton_adjacency(skeletonize(residual))
    report(50, "正在匹配冠根分支…")
    h, w = binary.shape
    reserved = {
        (round(r.nodes[-1].x), round(r.nodes[-1].y)) for r in doc.roots if r.parent_attachment
    }
    if doc.is_dicot_trace:
        reserved.update((round(x),round(y)) for x,y in doc.dicot.get("deleted_tips", []))
        reserved.update((round(r.nodes[-1].x),round(r.nodes[-1].y)) for r in doc.roots if not r.base_mark_id)
        roots.update(dict.fromkeys(doc.dicot.get("deleted", [])))
    candidates, choices = _bidirectional(
        graph, contacts, residual, tree, locations, binary, diameter, reserved, roots, check_cancel
    )
    report(80, "正在建立主侧根关系…")
    owners = _allocate(choices, graph, diameter, doc.config)
    shared = {p for p, ids in owners.items() if len(ids) > 1}
    attached = defaultdict(set)
    for rid, branches in candidates.items():
        if check_cancel:
            check_cancel()
        parent = roots[rid]
        inserted = {}
        for branch in branches:
            path = branch.path
            if len(path) < 3:
                continue
            curve = _smooth(branch, binary, shared)
            if (
                curve is None
                or np.linalg.norm(np.diff(curve, axis=0), axis=1).sum() < doc.config.spur_length_px
            ):
                continue
            x, y = path[0]
            child_id = f"lateral-{x}-{y}"
            for p in path:
                attached[p].add(child_id)
            anchor = _anchor(parent, branch, inserted)
            nodes = [RootNode(f"{child_id}:0", anchor.x, anchor.y, None, "missing", ["attachment"])]
            for k, (x, y) in enumerate(path, 1):
                mixed = len(graph.get((x, y), ())) > 2 or (x, y) in shared
                nodes.append(
                    RootNode(
                        f"{child_id}:{k}",
                        float(curve[k, 0]),
                        float(curve[k, 1]),
                        None if mixed else float(diameter[y, x]),
                        "missing" if mixed else "measured",
                    )
                )
            clipped = x in (0, w - 1) or y in (0, h - 1)
            doc.roots.append(
                VectorRoot(
                    child_id,
                    _simplify_on_mask(nodes, doc.config, binary),
                    ParentAttachment(rid, anchor.id),
                    direction="base_to_tip",
                    review_state="pending" if branch.pending or clipped else "auto",
                    quality_flags=["overlap_end"] if branch.pending else [],
                    completeness="pending"
                    if branch.pending
                    else ("boundary" if clipped else "complete"),
                )
            )
        for (i, _), node in sorted(inserted.items(), reverse=True):
            parent.nodes.insert(i + 1, node)
    doc.roots.extend(
        _unassigned_segments(graph, attached, tree, diameter, binary, doc.config, roots)
    )
    if doc.is_dicot_trace:
        from .dicot import sort_laterals
        sort_laterals(doc)
    validate_document(doc)
    report(100, "主侧根分析完成")
    return VectorAnalysisResult(doc)
