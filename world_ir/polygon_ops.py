"""Pure 2-D polygon operations shared by the layers that may not import each other.

``reconstruction`` meshes room shells and ``perception`` lays rooms out; both need to triangulate a plan polygon, and
neither may import the other (tests/test_import_boundaries.py), so the geometry lives here, in the shared ``world_ir``
layer. No WorldIR types, no I/O: just arithmetic on coordinate sequences.
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple


def signed_area(poly: Sequence[Sequence[float]]) -> float:
    """Shoelace area of a plan polygon; positive when the vertices run counter-clockwise."""
    return 0.5 * sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1]
                     for i in range(len(poly)))


def is_simple(poly: Sequence[Sequence[float]]) -> bool:
    """True only for a non-self-intersecting polygon with distinct vertices and non-zero area.

    A bowtie such as [(0,0),(2,2),(0,2),(2,0)] has zero signed area and crossing
    edges; without this check ear clipping silently triangulates it. The orientation
    tolerance is scale-relative (orient has units length^2), so large UTM/site
    coordinates are not misclassified by an absolute 1e-12 threshold.
    """
    n = len(poly)
    if n < 3 or any(len(p) != 2 for p in poly):
        return False
    raw = [(float(p[0]), float(p[1])) for p in poly]
    if any(not (math.isfinite(x) and math.isfinite(y)) for x, y in raw):
        return False
    # Repeated vertices make the boundary non-simple (adjacent duplicate = zero-length edge).
    if len(set(raw)) != n:
        return False
    # Recentre before scale estimation: at UTM coordinates (~1e7) an origin-based
    # tolerance would swamp a metre-scale room polygon.
    cx = sum(x for x, _ in raw) / n
    cy = sum(y for _, y in raw) / n
    pts = [(x - cx, y - cy) for x, y in raw]
    span = max(max(abs(x) for x, _ in pts), max(abs(y) for _, y in pts), 1.0)
    eps = 1e-12 * span * span
    if abs(signed_area(pts)) <= eps:
        return False

    def orient(a, b, c) -> float:
        return (pts[b][0] - pts[a][0]) * (pts[c][1] - pts[a][1]) - (pts[b][1] - pts[a][1]) * (pts[c][0] - pts[a][0])

    def segments_cross(a, b, c, d) -> bool:
        o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
        if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
                (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)):
            return True
        # Collinear overlap / touching at an interior point (compare actual coordinates).
        for ia, ib, ir in ((a, b, c), (a, b, d), (c, d, a), (c, d, b)):
            p, q, r = pts[ia], pts[ib], pts[ir]
            if abs(orient(ia, ib, ir)) <= eps and (
                    min(p[0], q[0]) - eps <= r[0] <= max(p[0], q[0]) + eps
                    and min(p[1], q[1]) - eps <= r[1] <= max(p[1], q[1]) + eps):
                return True
        return False

    for i in range(n):
        a, b = i, (i + 1) % n
        for j in range(i + 1, n):
            if j == i or j == (i + 1) % n or (j + 1) % n == i:
                continue  # adjacent edges meet at a shared vertex
            c, d = j, (j + 1) % n
            if segments_cross(a, b, c, d):
                return False
    return True


def ear_clip(poly: Sequence[Sequence[float]]) -> List[Tuple[int, int, int]]:
    """Counter-clockwise triangles (vertex index triples) of a simple polygon; [] when it is not simple."""
    n = len(poly)
    if n < 3 or not is_simple(poly):
        return []
    idx = list(range(n))
    if signed_area(poly) < 0:
        idx.reverse()

    def orient(o, a, b):
        return (poly[a][0] - poly[o][0]) * (poly[b][1] - poly[o][1]) - (poly[a][1] - poly[o][1]) * (poly[b][0] - poly[o][0])

    cx = sum(float(p[0]) for p in poly) / n
    cy = sum(float(p[1]) for p in poly) / n
    span = max(max(abs(float(p[0]) - cx) for p in poly), max(abs(float(p[1]) - cy) for p in poly), 1.0)
    eps = 1e-12 * span * span
    out: List[Tuple[int, int, int]] = []
    guard = 0
    while len(idx) > 3 and guard < n * n:
        guard += 1
        for k in range(len(idx)):
            a, b, c = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            if orient(a, b, c) <= eps:
                continue
            if any(p not in (a, b, c) and orient(a, b, p) >= -eps and orient(b, c, p) >= -eps and orient(c, a, p) >= -eps
                   for p in idx):
                continue
            out.append((a, b, c))
            idx.pop(k)
            break
        else:
            return []
    if len(idx) == 3:
        out.append((idx[0], idx[1], idx[2]))
    return out
