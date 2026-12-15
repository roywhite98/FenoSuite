"""Find proximal crown-root candidates in a single seedling, in image (x, y) coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from skimage.segmentation import watershed


@dataclass(frozen=True)
class CrownExit:
    """First visible centerline point and number of 2, 4, 6, 8, 10 diameter rings reached."""

    point: tuple[int, int]
    rings: int
    review: tuple[str, ...]


@dataclass(frozen=True)
class CrownDetection:
    """Estimated basal disk (x, y, radius), local diameter in pixels, and candidate exits."""

    base: tuple[float, float, float] | None
    diameter: float
    exits: tuple[CrownExit, ...]
    status: Literal["ok", "empty_mask", "base_not_found", "no_exits"]

    @property
    def candidates(self) -> tuple[CrownExit, ...]:
        """Independent exits with continuous support and no review flags."""
        return tuple(e for e in self.exits if not e.review)


def _shoot_base(mask, green):
    """The end of the main shoot facing the root mass defines the basal disk."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(green)
    if n == 1:
        return None, None
    i = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    x, y, w, h, area = stats[i]
    if area < max(20, mask.size * 0.0001):
        return None, None
    sy, sx = np.nonzero(labels[y : y + h, x : x + w] == i)
    points = np.column_stack((sx + x, sy + y))
    values, axes = np.linalg.eigh(np.cov(points.T))
    if values[1] < 4 * values[0]:
        return None, None
    axis = axes[:, 1]
    moments = cv2.moments(mask, binaryImage=True)
    center = np.array([moments["m10"], moments["m01"]]) / moments["m00"]
    if (center - points.mean(axis=0)) @ axis < 0:
        axis = -axis
    along = points @ axis
    width = float(area) / max(float(np.ptp(along)), 1.0)
    end = points[along >= along.max() - 0.5 * width]
    cx, cy = np.median(end, axis=0)
    return (float(cx), float(cy), max(3.0, 1.25 * width)), axis


def _disk(radius):
    size = 2 * max(1, round(radius)) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _grain(hsv, distance, radius):
    """Find a broad amber occluder adjacent to the shoot, ignoring narrow yellow roots."""
    warm = cv2.inRange(hsv, (6, 110, 85), (25, 255, 255))
    warm[distance > 6 * radius] = 0
    smooth = cv2.morphologyEx(warm, cv2.MORPH_CLOSE, _disk(0.14 * radius))
    broad = cv2.morphologyEx(smooth, cv2.MORPH_OPEN, _disk(0.24 * radius))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(broad)
    if n > 1:
        ids = np.unique(labels[distance < 1.5 * radius])
        ids = ids[ids != 0]
        if ids.size:
            i = ids[np.argmax(stats[ids, cv2.CC_STAT_AREA])]
            if stats[i, cv2.CC_STAT_AREA] >= radius**2:
                grain = ndi.binary_fill_holes(labels == i)
                return cv2.erode(grain.astype(np.uint8), _disk(0.08 * radius)) > 0
    return np.zeros_like(distance, dtype=bool)


_NEIGHBORS = np.ones((3, 3), dtype=bool)


def _markers(skeleton, radial, depth, has_grain):
    """Use the disk first. Only disconnected grain-edge strands get extra markers."""
    outside = skeleton & (radial > 0)
    seeds, direct = ndi.label(outside & (radial <= 1), _NEIGHBORS)
    if has_grain:
        # Masked roots can be visible across the surface of the grain. Suppress
        # a second marker where such a root leaves the grain's outline.
        local, _ = ndi.label(outside & (depth <= 2), _NEIGHBORS)
        linked = np.unique(local[seeds > 0])
        edge = outside & (depth > 0) & (depth <= 1) & ~np.isin(local, linked)
        extra, _ = ndi.label(edge, _NEIGHBORS)
        seeds[edge] = direct + extra[edge]
    return seeds, direct


def _exits(skeleton, radial, to_grain, pale, widths, diameter, offset):
    # All distances here are in estimated root diameters. Each skeleton pixel
    # is reserved for its closest marker along the connected centerline.
    depth = radial if to_grain is None else np.minimum(radial, to_grain)
    seeds, direct = _markers(skeleton, radial, depth, to_grain is not None)
    if not seeds.any():
        return ()
    inside = skeleton & (radial > 0) & (depth <= 10.5)
    owner = watershed(
        np.zeros_like(seeds, dtype=np.uint8), seeds, connectivity=_NEIGHBORS, mask=inside
    )

    # A line grazing the edge of the disk must not create two crown roots.
    collar, _ = ndi.label(skeleton & (radial <= 1), _NEIGHBORS)
    supported = set(collar[skeleton & (radial < -0.5)])
    # Mark both sides of a close encounter even if only one front wins a tie.
    neighbors = ndi.maximum_filter(owner, size=3)
    proximal = np.where(owner > direct, depth, radial) < 6
    contact = (owner > 0) & (owner != neighbors) & proximal
    joined = set(owner[contact]) | set(neighbors[contact])
    result = []
    for label, window in enumerate(ndi.find_objects(owner), 1):
        if window is None:
            continue
        hidden = label > direct
        distance = depth if hidden else radial
        occupied = (owner[window] == label) & (distance[window] > 0)
        ys, xs = np.nonzero(occupied)
        ys += window[0].start
        xs += window[1].start
        depths = distance[ys, xs]
        first = depths.argmin()
        y, x = ys[first], xs[first]
        extent = depths.max()
        gap = depths[first] * diameter > 1.5
        if not hidden and collar[y, x] not in supported:
            # Without inward support, only allow a segment pointing outwards.
            near = depths < 2
            reach = np.hypot(xs[near] - x, ys[near] - y).max()
            if reach > 3.5 * diameter:
                continue
            gap = True

        if extent - depths[first] < 2 or ((gap or hidden) and extent < 4):
            continue
        proximal = depths < 3
        width = np.median(widths[ys[proximal], xs[proximal]])
        if width < 0.28 * diameter:
            continue

        review = []
        # The mask can run along the grain rim as if it were a continuous
        # root. Keep the strand but flag the ambiguous origin.
        close = depths <= 6
        if to_grain is not None:
            # A sustained pale stripe is still visible on the face of the grain.
            near_grain = np.median(to_grain[ys[close], xs[close]]) < 0.75
            visible = np.mean(pale[ys[close], xs[close]]) >= 0.8
            if hidden or (near_grain and not visible):
                review.append("grain")
        if gap:
            review.append("gap")
        if extent < 6:
            review.append("short")
        # A wide or persistently split segment may hide multiple roots.
        split = all(
            ndi.label(occupied & (np.abs(distance[window] - r) < 0.5), _NEIGHBORS)[1] > 1
            for r in (3, 5)
        )
        if label in joined or split or width > 1.9 * diameter:
            review.append("bundle")
        point = int(x + offset[0]), int(y + offset[1])
        result.append(CrownExit(point, min(int(extent // 2), 5), tuple(review)))
    return tuple(sorted(result, key=lambda e: e.point))


def _refine_base(base, axis, grain, left, top, shape):
    cx, cy, radius = base
    height, width = shape
    # A pale sheath can separate the end of the green region from the node.
    thickness = cv2.distanceTransform(grain.astype(np.uint8), cv2.DIST_L2, 5)
    gy, gx = np.nonzero(thickness >= 0.45 * thickness.max())
    along = (gx + left - cx) * axis[0] + (gy + top - cy) * axis[1]
    shift = np.clip(np.percentile(along, 5) - 0.5 * radius, 0, 2.5 * radius)
    cx = float(np.clip(cx + shift * axis[0], 0, width - 1))
    cy = float(np.clip(cy + shift * axis[1], 0, height - 1))
    return cx, cy, radius


def _detect_local(binary, hsv, green, base, axis):
    """Work locally around the shoot. Leave enough room for the grain and ten rings."""
    cx, cy, radius = base
    margin = int(np.ceil(10 * radius)) + 24
    left, top = max(0, int(cx) - margin), max(0, int(cy) - margin)
    crop = np.s_[top : int(cy) + margin + 1, left : int(cx) + margin + 1]
    roots = binary[crop]
    y, x = np.ogrid[: roots.shape[0], : roots.shape[1]]
    distance = np.hypot(x + left - cx, y + top - cy).astype(np.float32)
    to_grain = pale = None
    if hsv is not None:
        local = hsv[crop]
        shoot = cv2.dilate(green[crop], _disk(0.08 * radius))
        glare = cv2.inRange(local, (0, 0, 190), (179, 30, 255))
        glare = cv2.morphologyEx(glare, cv2.MORPH_OPEN, _disk(0.1 * radius))
        roots[(shoot > 0) | (glare > 0)] = 0
        grain = _grain(local, distance, radius)
        if grain.any():
            if axis is not None:
                base = _refine_base(base, axis, grain, left, top, binary.shape)
                cx, cy, _ = base
                distance = np.hypot(x + left - cx, y + top - cy).astype(np.float32)
            to_grain = cv2.distanceTransform((~grain).astype(np.uint8), cv2.DIST_L2, 5)
            pale = (local[..., 1] < 110) & (local[..., 2] > 150)
    radial = distance - radius
    depth = radial if to_grain is None else np.minimum(radial, to_grain)

    skeleton = skeletonize(roots.astype(bool))
    widths = 2 * cv2.distanceTransform(roots, cv2.DIST_L2, 5)
    near = widths[skeleton & (depth > 0) & (depth <= 2.5 * radius)]
    if not near.size:
        return CrownDetection(base, 0.0, (), "no_exits")
    diameter = float(np.clip(np.percentile(near, 70), 2, max(2, 0.32 * radius)))
    if axis is not None:
        along = (x + left - cx) * axis[0] + (y + top - cy) * axis[1]
        # Exclude the upstream shoot corridor, including edges of the sheath.
        skeleton[along < -0.65 * distance] = False
    radial /= diameter
    if to_grain is not None:
        to_grain /= diameter
    exits = _exits(skeleton, radial, to_grain, pale, widths, diameter, (left, top))
    return CrownDetection(base, diameter, exits, "ok" if exits else "no_exits")


def detect_crown_roots(
    mask: np.ndarray,
    rgb: np.ndarray | None = None,
    *,
    base: tuple[float, float, float] | None = None,
) -> CrownDetection:
    """Locate root exits near a green shoot or a supplied (x, y, radius) disk in pixels.

    Pass a 2-D nonzero-foreground mask and an aligned uint8 RGB photograph.
    With a known base the photo is optional. Only proximal evidence is used.
    An empty review tuple indicates a sustained independent candidate. Exits
    beside a grain, across a gap, short, or possibly bundled require review.
    A missing base returns "base_not_found". It does not imply zero crown roots.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2 or not mask.size or mask.dtype.kind not in "buif":
        raise ValueError("mask must be a non-empty 2-D numeric array")
    if mask.dtype.kind == "f" and not np.isfinite(mask).all():
        raise ValueError("mask must be finite")
    height, width = mask.shape
    if rgb is not None:
        rgb = np.asarray(rgb)
        if rgb.shape != (height, width, 3) or rgb.dtype != np.uint8:
            raise ValueError("rgb must be an aligned H x W x 3 uint8 array")
    if base is not None:
        disk = np.asarray(base, dtype=float)
        if (
            disk.shape != (3,)
            or not np.isfinite(disk).all()
            or not (
                0 <= disk[0] < width and 0 <= disk[1] < height and 0 < disk[2] <= max(mask.shape)
            )
        ):
            raise ValueError("base must contain an in-frame center and a positive radius")
        base = tuple(map(float, disk))

    binary = (mask != 0).astype(np.uint8)
    if not binary.any():
        return CrownDetection(base, 0.0, (), "empty_mask")
    hsv = green = axis = None
    if rgb is not None:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        green = cv2.inRange(hsv, (28, 100, 65), (86, 255, 255))
        if base is None:
            base, axis = _shoot_base(binary, green)
    if base is None:
        return CrownDetection(None, 0.0, (), "base_not_found")

    return _detect_local(binary, hsv, green, base, axis)
