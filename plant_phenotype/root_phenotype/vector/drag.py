"""Local control-point deformation, shared by live preview and the edit transaction."""
from __future__ import annotations

from collections import defaultdict
from itertools import chain
from math import hypot

from .controls import control_indices


def _side(nodes, pivot, step, handles, minimum):
    """Return weights from the dragged sample out to a stationary boundary."""
    samples = []
    radius = None
    length = 0.0
    for i in range(pivot + step, len(nodes) if step > 0 else -1, step):
        node, prev = nodes[i], nodes[i - step]
        length += hypot(node.x - prev.x, node.y - prev.y)
        samples.append((i, length))
        # Keep the endpoints of both the root and any virtual gap fixed.
        if (i == 0 or i == len(nodes) - 1 or "manual_locked" in node.tags
                or "bridge_end" in node.tags or "bridge_end" in nodes[i + 1].tags):
            radius = min(length, radius) if radius is not None else length
            break
        if radius is None and i in handles:
            radius = max(length, minimum)
        if radius is not None and length >= radius:
            break

    for i, distance in samples:
        t = min(1.0, distance / radius)
        # Cubic smoothstep has zero slope at the handle and the fixed boundary.
        yield i, (1 - t) ** 2 * (1 + 2 * t)


class ControlDrag:
    """Evaluate displacements from the original geometry, never from the last frame."""

    def __init__(self, document, root_id, node_id, scale):
        self.document = document
        self.root = document.root_by_id(root_id)
        self.index = next(i for i, n in enumerate(self.root.nodes) if n.id == node_id)
        self.node = self.root.nodes[self.index]
        self.scale = scale
        self._handles = {}
        self._children = defaultdict(list)
        for root in document.roots:
            link = root.parent_attachment
            if link:
                self._children[link.parent_root_id, link.parent_node_id].append(root)

    def _weights(self, distance):
        pending = [(self.root, self.index, 1.0)]
        while pending:
            root, pivot, strength = pending.pop()
            nodes = root.nodes
            if root.id not in self._handles:
                self._handles[root.id] = set(control_indices(nodes, self.scale, nodes[pivot].id))
            handles = self._handles[root.id]
            # At high zoom even adjacent pixels can be handles. Widen the falloff
            # for large moves instead of stretching a single edge into a spike.
            minimum = max(4.0, 2.5 * distance * strength)
            left = list(_side(nodes, pivot, -1, handles, minimum))
            right = _side(nodes, pivot, 1, handles, minimum)
            samples = chain(reversed(left), [(pivot, 1.0)], right)
            weights = [(i, w * strength) for i, w in samples]
            yield root, weights
            for i, weight in weights:
                if weight:
                    for child in self._children.get((root.id, nodes[i].id), ()):
                        pending.append((child, 0, weight))

    def positions(self, x, y):
        """Return ordered (index, x, y) spans, including their fixed ends for drawing."""
        if not (self.document.is_crown_trace or self.document.is_dicot_trace):
            nodes = self.root.nodes
            return {self.root.id: [
                (i, x, y) if i == self.index else (i, nodes[i].x, nodes[i].y)
                for i in range(max(0, self.index - 1), min(len(nodes), self.index + 2))
            ]}
        dx, dy = x - self.node.x, y - self.node.y
        distance = hypot(dx, dy)
        spans = list(self._weights(distance))
        # A nearby locked point, tip or image edge can leave too little room
        # for the full drag. Limit the whole displacement to avoid a fold or
        # collapsing several samples onto the same boundary pixel.
        limit = 1.0
        width, height = self.document.source.width, self.document.source.height
        for root, weights in spans:
            previous = None
            for i, weight in weights:
                node = root.nodes[i]
                if weight:
                    for pos, delta, bound in ((node.x, dx * weight, width), (node.y, dy * weight, height)):
                        if delta < 0:
                            limit = min(limit, -pos / delta)
                        elif delta > 0:
                            limit = min(limit, (bound - 1 - pos) / delta)
                if previous is not None:
                    # A relative displacement shorter than the original edge
                    # cannot reverse it, even right next to a fixed endpoint.
                    change = abs(previous_weight - weight) * distance
                    if change:
                        length = hypot(node.x - previous.x, node.y - previous.y)
                        limit = min(limit, 0.9 * length / change)
                previous, previous_weight = node, weight

        if limit <= 0 or distance == 0:
            return {}
        dx *= limit
        dy *= limit
        return {
            root.id: [(i, root.nodes[i].x + dx * w, root.nodes[i].y + dy * w) for i, w in weights]
            for root, weights in spans
        }
