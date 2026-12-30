"""Wall / floor / ceiling labelling from plane orientation and relative height.

Lives in world_ir so that both plane detection (reconstruction) and WorldIR promotion can use it. A plane is any object
with ``normal``, ``centroid``, ``bounds_min`` and ``bounds_max``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

WORLD_UP = (0.0, 0.0, 1.0)

#: A plane counts as a WALL when its normal is nearly perpendicular to up.
#: Mirrors perception.architecture.classify.WALL_MAX_UP_DOT.
WALL_MAX_UP_DOT = 0.35

#: A plane counts as horizontal (floor/ceiling candidate) when its normal is
#: nearly parallel to up. Mirrors perception.architecture.classify.HORIZONTAL_MIN_UP_DOT.
HORIZONTAL_MIN_UP_DOT = 0.85

#: Two walls are treated as opposing room boundaries when their normals are
#: (anti-)parallel. Plane-normal sign is arbitrary (least-squares refit), so
#: we match on |dot| rather than a signed dot.
WALL_PARALLEL_DOT = 0.85


def _up_dot(normal: tuple[
float, float, float], up: np.ndarray) -> float:
    return abs(float(np.asarray(normal, dtype=float) @ up))


def classify_orientations(
    planes: list[
Any], up: tuple[
float, float, float] = WORLD_UP,
) -> list[
str]:
    """Label each plane ``wall`` / ``floor`` / ``ceiling`` /
    ``support_surface`` / ``unknown`` from orientation + relative height.

    Horizontal planes are resolved to floor (lowest) / ceiling (highest) /
    support_surface (between). Against no walls a lone horizontal plane is
    ``unknown`` (never guessed).
    """
    up = np.asarray(up, dtype=float)
    up = up / np.linalg.norm(up)

    label_of: dict[int, str] = {}
    horizontal: list[
Any] = []
    for p in planes:
        ud = _up_dot(p.normal, up)
        if ud <= WALL_MAX_UP_DOT:
            label_of[id(p)] = "wall"
        elif ud >= HORIZONTAL_MIN_UP_DOT:
            label_of[id(p)] = None  # resolved below
            horizontal.append(p)
        else:
            label_of[id(p)] = "unknown"

    if len(horizontal) >= 2:
        heights = [float(p.centroid @ up) for p in horizontal]
        lo_i = int(np.argmin(heights))
        hi_i = int(np.argmax(heights))
        for i, p in enumerate(horizontal):
            if i == lo_i and heights[i] < heights[hi_i]:
                label_of[id(p)] = "floor"
            elif i == hi_i and heights[i] > heights[lo_i]:
                label_of[id(p)] = "ceiling"
            else:
                label_of[id(p)] = "support_surface"
    elif len(horizontal) == 1:
        p = horizontal[0]
        h = float(p.centroid @ up)
        wall_planes = [q for q in planes if label_of.get(id(q)) == "wall"]
        if wall_planes:
            wall_lo = min(float(q.bounds_min[2]) for q in wall_planes)
            wall_hi = max(float(q.bounds_max[2]) for q in wall_planes)
            label_of[id(p)] = "floor" if abs(h - wall_lo) <= abs(h - wall_hi) else "ceiling"
        else:
            label_of[id(p)] = "unknown"

    return [label_of.get(id(p), "unknown") for p in planes]
