"""Oriented plan-view geometry for spatial relationship decisions.

Axis-aligned boxes are a SUPERSET of a rotated or L-shaped footprint, so they can prove two things are far
apart but can never prove they touch or overlap: two rooms whose boxes overlap may be separated by a corridor
corner. Every footprint therefore says how trustworthy it is:

  exact=True   the polygon IS the footprint (a declared `footprint_polygon_xyz_m`, or a `wall_slab` oriented
               rectangle): intersection/overlap conclusions are allowed.
  exact=False  the polygon only BOUNDS the footprint (convex hull of a payload, or the axis-aligned box):
               "farther than X" conclusions are valid (distance to a superset is a lower bound), "overlaps"
               conclusions are not and must be reported as unproven.

Pure arithmetic plus reading entity/geometry records; no I/O except an optional ArtifactStore read for payload hulls.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

from world_ir.compose import _area, _clip_area
from world_ir.polygon_ops import ear_clip

Pt = Tuple[float, float]
Poly = List[Pt]


@dataclass(frozen=True)
class Footprint:
    polygon: Tuple[Pt, ...]
    zlo: Optional[float]
    zhi: Optional[float]
    basis: str  # declared_footprint | wall_slab | payload_hull | aabb
    exact: bool
    holes: Tuple[Tuple[Pt, ...], ...] = ()   # courtyards / shafts inside `polygon` (declared footprints only)
    frame: str = ""                          # "" = not recorded (treated as compatible, never as a match)
    units: str = ""
    metric_status: str = ""


def convex_hull(points: Sequence[Pt]) -> Poly:
    """Counter-clockwise hull (Andrew monotone chain); collinear/duplicate input yields < 3 points."""
    pts = sorted(set((float(x), float(y)) for x, y in points))
    if len(pts) < 3:
        return pts
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])  # noqa: E731
    lower: Poly = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: Poly = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def polygon_area(poly: Sequence[Pt]) -> float:
    return abs(_area(list(poly))) if len(poly) >= 3 else 0.0


def intersection_area(a: Sequence[Pt], b: Sequence[Pt]) -> float:
    """Area of a ∩ b for simple polygons (convex or not). 0.0 when either is degenerate or not simple."""
    if len(a) < 3 or len(b) < 3:
        return 0.0
    # Recentre on the pair's own centroid: at coordinates ~1e7 (UTM, site frames) the shoelace terms are ~1e14 and
    # lose every digit of a metre-scale overlap; relative to a local origin they do not.
    ox = sum(p[0] for p in a) / len(a) / 2 + sum(p[0] for p in b) / len(b) / 2
    oy = sum(p[1] for p in a) / len(a) / 2 + sum(p[1] for p in b) / len(b) / 2
    a = [(p[0] - ox, p[1] - oy) for p in a]
    b = [(p[0] - ox, p[1] - oy) for p in b]
    tris_a = ear_clip([tuple(p) for p in a])
    tris = ear_clip([tuple(p) for p in b])
    if not tris_a or not tris:
        return 0.0
    return sum(_clip_area(list(a), [tuple(b[i]) for i in t]) for t in tris)


def _point_in_polygon(p: Pt, poly: Sequence[Pt]) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (y1 > p[1]) != (y2 > p[1]) and p[0] < (x2 - x1) * (p[1] - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _point_segment(p: Pt, a: Pt, b: Pt) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    L = dx * dx + dy * dy
    t = 0.0 if L == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L))
    return math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy))


def point_polygon_distance(p: Pt, poly: Sequence[Pt]) -> float:
    if len(poly) >= 3 and _point_in_polygon(p, poly):
        return 0.0
    n = len(poly)
    if n == 0:
        return math.inf
    if n == 1:
        return math.hypot(p[0] - poly[0][0], p[1] - poly[0][1])
    return min(_point_segment(p, poly[i], poly[(i + 1) % n]) for i in range(n))


def polygon_distance(a: Sequence[Pt], b: Sequence[Pt]) -> float:
    """Shortest distance between two plan polygons; 0 when they touch, overlap or one contains the other."""
    if not a or not b:
        return math.inf
    # Overlap needs overlapping extents and, almost always, a vertex inside the other polygon: test those cheaply before
    # paying for triangulation + clipping (identical result; the clip stays the arbiter when they could cross).
    ax, ay, bx, by = [p[0] for p in a], [p[1] for p in a], [p[0] for p in b], [p[1] for p in b]
    if not (min(ax) > max(bx) or min(bx) > max(ax) or min(ay) > max(by) or min(by) > max(ay)):
        if any(_point_in_polygon(p, b) for p in a) or any(_point_in_polygon(p, a) for p in b) or intersection_area(a, b) > 0.0:
            return 0.0
    # Disjoint simple polygons: the minimum is attained at a vertex of one against an edge of the other.
    return min(min(point_polygon_distance(p, b) for p in a), min(point_polygon_distance(p, a) for p in b))


def max_outside_distance(outer: Sequence[Pt], inner: Sequence[Pt]) -> float:
    """How far the farthest vertex of `inner` lies outside `outer` (0 when every vertex is inside/on it)."""
    return max((point_polygon_distance(p, outer) for p in inner), default=0.0)


def _num3(v) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == 3 and all(isinstance(c, (int, float)) and math.isfinite(c) for c in v)


def _horizontal(v_axis: int) -> Tuple[int, int]:
    return tuple(i for i in range(3) if i != v_axis)  # type: ignore[return-value]


def _aabb_of(world, entity):
    lo = hi = None
    for gid in entity.geometry_ids:
        g = world.geometries.get(gid)
        if g is None or g.bounds_min is None or g.bounds_max is None:
            continue
        gl, gh = (g.bounds_min.x, g.bounds_min.y, g.bounds_min.z), (g.bounds_max.x, g.bounds_max.y, g.bounds_max.z)
        if not all(math.isfinite(c) for c in gl + gh) or any(h < l for h, l in zip(gh, gl)):
            continue
        lo = gl if lo is None else tuple(min(a, b) for a, b in zip(lo, gl))
        hi = gh if hi is None else tuple(max(a, b) for a, b in zip(hi, gh))
    return None if lo is None else (lo, hi)


def _payload_points(world, entity, store):
    from world_ir.geometry_data import (
        _MAGIC,
        _MESH_MAGIC,
        MeshData,
        PointCloudData,
        payload_is_observations,
    )

    pts = []
    for gid in entity.geometry_ids:
        g = world.geometries.get(gid)
        if g is None or not g.data_uri or payload_is_observations(g):
            continue
        try:
            data = store.get(g.data_uri)
            if data[:8] == _MESH_MAGIC:
                pts.extend(MeshData.from_bytes(data).vertices)
            elif data[:8] == _MAGIC:
                pts.extend(PointCloudData.from_bytes(data).points)
        except Exception:
            continue  # an unreadable payload is reported by geometry_quality; fall back to the next basis
    return [p for p in pts if all(math.isfinite(c) for c in p)]


def footprint_of(world, entity, v_axis: int, store=None) -> Optional[Footprint]:
    """The entity's plan footprint and how far it can be trusted, or None when it has no usable geometry."""
    h = _horizontal(v_axis)
    box = _aabb_of(world, entity)
    zlo, zhi = (box[0][v_axis], box[1][v_axis]) if box else (None, None)
    cp = entity.custom_properties if isinstance(entity.custom_properties, dict) else {}
    meta = _geometry_meta(world, entity)

    poly = cp.get("footprint_polygon_xyz_m")
    if isinstance(poly, list) and len(poly) >= 3 and all(_num3(p) for p in poly):
        ring = tuple((float(p[h[0]]), float(p[h[1]])) for p in poly)
        zs = [float(p[v_axis]) for p in poly]
        raw_holes = cp.get("footprint_holes_xyz_m") or []
        holes = tuple(tuple((float(p[h[0]]), float(p[h[1]])) for p in hole) for hole in raw_holes
                      if isinstance(hole, list) and len(hole) >= 3 and all(_num3(p) for p in hole))
        return Footprint(ring, zlo if zlo is not None else min(zs), zhi if zhi is not None else max(zs),
                         "declared_footprint", True, holes, *meta)

    slab = cp.get("wall_slab")
    if isinstance(slab, dict) and _num3(slab.get("start_xyz_m")) and _num3(slab.get("end_xyz_m")):
        a, b = slab["start_xyz_m"], slab["end_xyz_m"]
        dx, dy = b[h[0]] - a[h[0]], b[h[1]] - a[h[1]]
        n = math.hypot(dx, dy)
        if n > 0:
            t = max(float(slab.get("thickness_m") or 0.1), 0.01) / 2.0
            ox, oy = -dy / n * t, dx / n * t
            ring = ((a[h[0]] + ox, a[h[1]] + oy), (b[h[0]] + ox, b[h[1]] + oy), (b[h[0]] - ox, b[h[1]] - oy), (a[h[0]] - ox, a[h[1]] - oy))
            return Footprint(ring, zlo, zhi, "wall_slab", True, (), *meta)

    if store is not None:
        pts = _payload_points(world, entity, store)
        hull = convex_hull([(p[h[0]], p[h[1]]) for p in pts]) if pts else []
        if len(hull) >= 3:
            return Footprint(tuple(hull), zlo, zhi, "payload_hull", False, (), *meta)

    if box is None:
        return None
    (lx, ly), (ux, uy) = (box[0][h[0]], box[0][h[1]]), (box[1][h[0]], box[1][h[1]])
    return Footprint(((lx, ly), (ux, ly), (ux, uy), (lx, uy)), zlo, zhi, "aabb", False, (), *meta)


def _geometry_meta(world, entity) -> Tuple[str, str, str]:
    """(frame, units, metric_status) shared by the entity's geometries; 'mixed' when its geometries disagree, ''
    when none states it. Never defaulted to world/meter/metric: unknown stays unknown."""
    vals: List[List[str]] = [[], [], []]
    for gid in entity.geometry_ids:
        g = world.geometries.get(gid)
        if g is not None:
            for slot, v in zip(vals, (g.frame, g.units, g.metric_status)):
                if v:
                    slot.append(v)
    out = tuple("" if not s else (s[0] if len(set(s)) == 1 else "mixed") for s in vals)
    return (out[0], out[1], out[2])


def vertical_gap(a: Footprint, b: Footprint) -> float:
    """Gap between the two z ranges (0 when they overlap; 0 when either is unknown -- never invents separation)."""
    if a.zlo is None or a.zhi is None or b.zlo is None or b.zhi is None:
        return 0.0
    return max(0.0, max(a.zlo, b.zlo) - min(a.zhi, b.zhi))


def vertical_overlap(a: Footprint, b: Footprint) -> Optional[float]:
    """Height over which the two z ranges overlap; None when either range is unknown (callers must not assume)."""
    if a.zlo is None or a.zhi is None or b.zlo is None or b.zhi is None:
        return None
    return max(0.0, min(a.zhi, b.zhi) - max(a.zlo, b.zlo))


def separation_lower_bound(a: Footprint, b: Footprint) -> float:
    """3-D distance that is guaranteed to be <= the true separation (footprints only ever over-cover)."""
    return math.hypot(polygon_distance(a.polygon, b.polygon), vertical_gap(a, b))


# ------------------------------------------------------------------------------------------------------------------
# Validity and tolerance

def _orient(a: Pt, b: Pt, c: Pt) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def polygon_problems(poly: Sequence[Pt], tol: float = 1e-9) -> List[str]:
    """Why a ring is not a usable simple polygon, in order of severity; [] when it is. `tol` is relative to the
    ring's own extent, so it behaves the same at 1e-3 m and at 1e7 m. Collinear-overlap self-contact is not
    detected (only proper edge crossings)."""
    pts = [(float(x), float(y)) for x, y in poly]
    if any(not math.isfinite(c) for p in pts for c in p):
        return ["non_finite"]
    if not pts:
        return ["too_few_vertices"]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    scale = max(max(xs) - min(xs), max(ys) - min(ys))
    if scale <= 0:
        return ["zero_area"]
    ring: List[Pt] = []
    dup = False
    for p in pts:
        if ring and math.hypot(p[0] - ring[-1][0], p[1] - ring[-1][1]) <= tol * scale:
            dup = True
            continue
        ring.append(p)
    if len(ring) > 1 and math.hypot(ring[0][0] - ring[-1][0], ring[0][1] - ring[-1][1]) <= tol * scale:
        ring.pop()
        dup = True
    out = ["duplicate_vertices"] if dup else []
    if len(ring) < 3:
        return out + ["too_few_vertices"]
    n, eps = len(ring), tol * scale * scale
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            a, b, c, d = ring[i], ring[(i + 1) % n], ring[j], ring[(j + 1) % n]
            o1, o2, o3, o4 = _orient(c, d, a), _orient(c, d, b), _orient(a, b, c), _orient(a, b, d)
            if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and ((o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)):
                # checked BEFORE the area: a symmetric bowtie's signed area cancels to ~0 and would read as 'zero_area'
                return out + ["self_intersection"]
    if abs(_area(ring)) <= 1e-12 * scale * scale:
        return out + ["zero_area"]
    return out


def comparable(a: Footprint, b: Footprint) -> Optional[str]:
    """Why two footprints cannot be compared geometrically, or None. A field that is not recorded ('') is not a
    mismatch (older worlds), but a recorded disagreement, 'mixed' frames, an unknown scale or metric-vs-relative
    always is: comparing them would silently reinterpret units."""
    for what, x, y in (("coordinate frames", a.frame, b.frame), ("units", a.units, b.units)):
        if "mixed" in (x, y):
            return f"mixed {what} within one entity"
        if x and y and x != y:
            return f"different {what} ({x!r} vs {y!r})"
    s = {a.metric_status, b.metric_status}
    if {"metric", "relative"} <= s:
        return "metric and relative-scale geometry are not comparable"
    if "unknown" in s:
        return "scale of one footprint is unknown"
    return None


# ------------------------------------------------------------------------------------------------------------------
# Regions: polygons with holes and multipolygons

@dataclass(frozen=True)
class Region:
    """A planar region = union of (outer ring, holes) parts. Valid when each hole lies inside its outer ring, holes
    do not overlap each other and parts do not overlap (see `region_problems`); the area formulas rely on that."""
    parts: Tuple[Tuple[Tuple[Pt, ...], Tuple[Tuple[Pt, ...], ...]], ...]

    @staticmethod
    def of(outer: Sequence[Pt], holes: Sequence[Sequence[Pt]] = ()) -> "Region":
        return Region(((tuple(outer), tuple(tuple(h) for h in holes)),))

    @staticmethod
    def from_footprint(fp: Footprint) -> "Region":
        return Region.of(fp.polygon, fp.holes)


def region_area(r: Region) -> float:
    return sum(polygon_area(o) - sum(polygon_area(h) for h in hs) for o, hs in r.parts)


def region_problems(r: Region, tol: float = 1e-9) -> List[str]:
    out: List[str] = []
    for k, (outer, holes) in enumerate(r.parts):
        out += [f"part {k} outer: {p}" for p in polygon_problems(outer, tol)]
        for m, h in enumerate(holes):
            out += [f"part {k} hole {m}: {p}" for p in polygon_problems(h, tol)]
            if not all(point_polygon_distance(v, outer) == 0.0 for v in h):
                out.append(f"part {k} hole {m}: not inside its outer ring")
            for m2 in range(m + 1, len(holes)):
                if intersection_area(h, holes[m2]) > 0:
                    out.append(f"part {k}: holes {m} and {m2} overlap")
    for i, (oa, _) in enumerate(r.parts):
        for j in range(i + 1, len(r.parts)):
            if intersection_area(oa, r.parts[j][0]) > 0:
                out.append(f"parts {i} and {j} overlap")
    return out


def region_intersection_area(a: Region, b: Region) -> float:
    """|A ∩ B| by inclusion-exclusion over holes (valid because holes lie inside their outers and are disjoint)."""
    total = 0.0
    for oa, ha in a.parts:
        for ob, hb in b.parts:
            t = intersection_area(oa, ob)
            t -= sum(intersection_area(h, ob) for h in ha)
            t -= sum(intersection_area(oa, h) for h in hb)
            t += sum(intersection_area(x, y) for x in ha for y in hb)
            total += max(0.0, t)
    return total


def point_in_region(p: Pt, r: Region) -> bool:
    return any(len(o) >= 3 and _point_in_polygon(p, o) and not any(_point_in_polygon(p, h) for h in hs) for o, hs in r.parts)


def _ring_boundary_distance(p: Pt, ring: Sequence[Pt]) -> float:
    n = len(ring)
    return math.inf if n == 0 else (math.hypot(p[0] - ring[0][0], p[1] - ring[0][1]) if n == 1
                                    else min(_point_segment(p, ring[i], ring[(i + 1) % n]) for i in range(n)))


def point_region_distance(p: Pt, r: Region) -> float:
    if point_in_region(p, r):
        return 0.0
    return min((_ring_boundary_distance(p, ring) for o, hs in r.parts for ring in (o, *hs)), default=math.inf)


def region_distance(a: Region, b: Region) -> float:
    """Shortest distance between two regions: 0 when they overlap, touch, or one contains a vertex of the other."""
    if region_intersection_area(a, b) > 0.0:
        return 0.0
    va = [v for o, hs in a.parts for ring in (o, *hs) for v in ring]
    vb = [v for o, hs in b.parts for ring in (o, *hs) for v in ring]
    if not va or not vb:
        return math.inf
    return min(min(point_region_distance(v, b) for v in va), min(point_region_distance(v, a) for v in vb))


# ------------------------------------------------------------------------------------------------------------------
# 3-D: point-to-surface distance, plane sections, oriented bounds, extruded overlap volume

Vec = Tuple[float, float, float]


def _sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def triangle_closest_point(p: Vec, a: Vec, b: Vec, c: Vec) -> Vec:
    """Closest point on triangle abc to p (Ericson, Real-Time Collision Detection 5.1.5); handles degenerate
    triangles by falling back to the nearest vertex/edge."""
    ab, ac, ap = _sub(b, a), _sub(c, a), _sub(p, a)
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    if d1 <= 0 and d2 <= 0:
        return a
    bp = _sub(p, b)
    d3, d4 = _dot(ab, bp), _dot(ac, bp)
    if d3 >= 0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0 and d1 - d3 != 0:
        v = d1 / (d1 - d3)
        return (a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2])
    cp = _sub(p, c)
    d5, d6 = _dot(ab, cp), _dot(ac, cp)
    if d6 >= 0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0 and d2 - d6 != 0:
        w = d2 / (d2 - d6)
        return (a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2])
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0 and ((d4 - d3) + (d5 - d6)) != 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return (b[0] + w * (c[0] - b[0]), b[1] + w * (c[1] - b[1]), b[2] + w * (c[2] - b[2]))
    denom = va + vb + vc
    if denom == 0:
        return a
    v, w = vb / denom, vc / denom
    return (a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w)


def point_mesh_distance(p: Vec, vertices: Sequence[Vec], faces: Sequence[Tuple[int, int, int]]) -> float:
    """Distance from p to the surface (not the volume) of a triangle mesh; inf for an empty mesh."""
    best = math.inf
    for i, j, k in faces:
        q = triangle_closest_point(p, vertices[i], vertices[j], vertices[k])
        best = min(best, math.sqrt(_dot(_sub(p, q), _sub(p, q))))
    return best


def mesh_plane_segments(vertices: Sequence[Vec], faces: Sequence[Tuple[int, int, int]], normal: Vec, offset: float,
                        eps: float = 1e-12) -> List[Tuple[Vec, Vec]]:
    """Segments where the mesh surface crosses the plane normal·x = offset (a floor/ceiling/wall section).
    Triangles lying entirely in the plane are skipped (their section is an area, not a curve)."""
    out: List[Tuple[Vec, Vec]] = []
    for i, j, k in faces:
        tri = (vertices[i], vertices[j], vertices[k])
        d = [_dot(normal, v) - offset for v in tri]
        if all(abs(x) <= eps for x in d):
            continue
        pts: List[Vec] = []
        for (u, du), (v, dv) in (((tri[0], d[0]), (tri[1], d[1])), ((tri[1], d[1]), (tri[2], d[2])), ((tri[2], d[2]), (tri[0], d[0]))):
            if abs(du) <= eps:
                pts.append(u)
            if (du < -eps and dv > eps) or (du > eps and dv < -eps):
                t = du / (du - dv)
                pts.append((u[0] + t * (v[0] - u[0]), u[1] + t * (v[1] - u[1]), u[2] + t * (v[2] - u[2])))
        uniq = list(dict.fromkeys(pts))
        if len(uniq) >= 2:
            out.append((uniq[0], uniq[1]))
    return out


@dataclass(frozen=True)
class OBB:
    center: Vec
    axes: Tuple[Vec, Vec, Vec]      # orthonormal, right-handed
    half_extents: Vec


def obb_from_points(points: Sequence[Vec]) -> Optional[OBB]:
    """PCA-oriented bounding box of a point set (not guaranteed minimum volume); None for < 4 finite points or a
    rank-deficient set where the axes are not defined."""
    import numpy as np

    pts = np.array([p for p in points if all(math.isfinite(c) for c in p)], dtype=float)
    if len(pts) < 4:
        return None
    centred = pts - pts.mean(axis=0)
    vals, vecs = np.linalg.eigh(np.cov(centred.T))
    if vals[0] <= 1e-18 * max(vals[-1], 1e-300):
        return None
    if np.linalg.det(vecs) < 0:
        vecs[:, 0] = -vecs[:, 0]
    local = centred @ vecs
    lo, hi = local.min(axis=0), local.max(axis=0)
    centre = pts.mean(axis=0) + vecs @ ((lo + hi) / 2)
    axes = tuple(tuple(float(c) for c in vecs[:, i]) for i in range(3))
    return OBB(tuple(float(c) for c in centre), axes, tuple(float(c) for c in (hi - lo) / 2))  # type: ignore[arg-type]


def obb_intersect(a: OBB, b: OBB, eps: float = 1e-9) -> bool:
    """Exact boolean OBB-OBB overlap by the separating-axis test (15 axes). True also for touching boxes."""
    cross = lambda u, v: (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])  # noqa: E731
    t = _sub(b.center, a.center)
    axes = list(a.axes) + list(b.axes) + [cross(x, y) for x in a.axes for y in b.axes]
    for ax in axes:
        n = math.sqrt(_dot(ax, ax))
        if n <= eps:
            continue
        ax = (ax[0] / n, ax[1] / n, ax[2] / n)
        ra = sum(h * abs(_dot(ax, u)) for h, u in zip(a.half_extents, a.axes))
        rb = sum(h * abs(_dot(ax, u)) for h, u in zip(b.half_extents, b.axes))
        if abs(_dot(t, ax)) > ra + rb + eps:
            return False
    return True


def prism_overlap_volume(a: Footprint, b: Footprint) -> Optional[float]:
    """Overlap volume of two EXTRUDED footprints (plan overlap x shared height). None unless both footprints are
    exact and both z ranges are known: a bound's volume would be a bound, not a measurement."""
    if not (a.exact and b.exact):
        return None
    h = vertical_overlap(a, b)
    if h is None:
        return None
    return region_intersection_area(Region.from_footprint(a), Region.from_footprint(b)) * h


# ------------------------------------------------------------------------------------------------------------------
# Relationship evidence: a verdict never claims more than the geometry can prove

class RelationEvidence(str, Enum):
    CONFIRMED = "CONFIRMED"   # exact geometry proves it
    CANDIDATE = "CANDIDATE"   # bounds are compatible with it but cannot prove it; must not be promoted silently
    UNKNOWN = "UNKNOWN"       # cannot be judged (frame/unit/scale conflict, invalid geometry)
    REJECTED = "REJECTED"     # geometry proves it false (even a bound excludes it)


@dataclass(frozen=True)
class RelationVerdict:
    evidence: RelationEvidence
    basis: str
    measured: Dict[str, float] = field(default_factory=dict)


_MIN_SHARED_HEIGHT_M = 0.1


def _precheck(a: Footprint, b: Footprint) -> Optional[RelationVerdict]:
    why = comparable(a, b)
    if why:
        return RelationVerdict(RelationEvidence.UNKNOWN, why)
    for name, f in (("first", a), ("second", b)):
        bad = polygon_problems(f.polygon)
        if bad:
            return RelationVerdict(RelationEvidence.UNKNOWN, f"{name} footprint invalid: {', '.join(bad)}")
    return None


def judge_overlap(a: Footprint, b: Footprint, min_fraction: float = 0.15, ignore_vertical: bool = False) -> RelationVerdict:
    """Do the two overlap? `ignore_vertical=True` judges the PLAN footprints only (stacked storeys overlap in plan,
    which is what ABOVE/BELOW need); the default also requires shared height, as a physical overlap does."""
    pre = _precheck(a, b)
    if pre:
        return pre
    vo = None if ignore_vertical else vertical_overlap(a, b)
    if vo is not None and vo < _MIN_SHARED_HEIGHT_M:
        return RelationVerdict(RelationEvidence.REJECTED, "separated vertically", {"vertical_overlap_m": vo})
    smaller = min(polygon_area(a.polygon), polygon_area(b.polygon))
    if not (a.exact and b.exact):
        sep = polygon_distance(a.polygon, b.polygon)
        if sep > 0:
            return RelationVerdict(RelationEvidence.REJECTED, "bounds are disjoint", {"separation_m": sep})
        frac = intersection_area(a.polygon, b.polygon) / smaller if smaller > 0 else 0.0
        return RelationVerdict(RelationEvidence.CANDIDATE, f"bounds overlap but footprints are {a.basis}/{b.basis}",
                               {"bound_overlap_fraction": frac})
    ra, rb = Region.from_footprint(a), Region.from_footprint(b)
    inter = region_intersection_area(ra, rb)
    frac = inter / min(region_area(ra), region_area(rb)) if min(region_area(ra), region_area(rb)) > 0 else 0.0
    measured = {"overlap_area": inter, "overlap_fraction": frac}
    vol = prism_overlap_volume(a, b)
    if vol is not None:
        measured["overlap_volume"] = vol
    if frac > min_fraction:
        return RelationVerdict(RelationEvidence.CONFIRMED, "exact footprints overlap", measured)
    return RelationVerdict(RelationEvidence.REJECTED, "exact footprints do not overlap significantly", measured)


def judge_adjacency(a: Footprint, b: Footprint, touch_tol: float = 0.15, max_gap: float = 1.0) -> RelationVerdict:
    pre = _precheck(a, b)
    if pre:
        return pre
    lower = separation_lower_bound(a, b)
    if lower > max_gap:
        return RelationVerdict(RelationEvidence.REJECTED, "proven farther apart than the adjacency limit", {"separation_lower_bound_m": lower})
    if not (a.exact and b.exact):
        return RelationVerdict(RelationEvidence.CANDIDATE, f"bounds allow adjacency but footprints are {a.basis}/{b.basis}",
                               {"separation_lower_bound_m": lower})
    vg = vertical_gap(a, b)
    gap = region_distance(Region.from_footprint(a), Region.from_footprint(b))
    measured = {"plan_gap_m": gap, "vertical_gap_m": vg}
    if vg > touch_tol:
        return RelationVerdict(RelationEvidence.REJECTED, "separated vertically", measured)
    return RelationVerdict(RelationEvidence.CONFIRMED if gap <= touch_tol else RelationEvidence.REJECTED,
                           "exact footprints touch" if gap <= touch_tol else "exact footprints do not touch", measured)


def judge_containment(outer: Footprint, inner: Footprint, min_fraction: float = 0.98) -> RelationVerdict:
    """Is `inner` inside `outer` in plan? A superset outer can only reject; a superset inner can only confirm."""
    pre = _precheck(outer, inner)
    if pre:
        return pre
    ro, ri = Region.from_footprint(outer), Region.from_footprint(inner)
    area = region_area(ri)
    frac = region_intersection_area(ro, ri) / area if area > 0 else 0.0
    measured = {"inner_fraction_inside": frac}
    if outer.exact and inner.exact:
        return RelationVerdict(RelationEvidence.CONFIRMED if frac >= min_fraction else RelationEvidence.REJECTED,
                               "exact footprints" + (" contain it" if frac >= min_fraction else " do not contain it"), measured)
    if outer.exact and not inner.exact:        # inner bound inside exact outer => true inner inside
        if frac >= min_fraction:
            return RelationVerdict(RelationEvidence.CONFIRMED, "the inner bound lies inside the exact outer footprint", measured)
        return (RelationVerdict(RelationEvidence.REJECTED, "inner bound is disjoint from the exact outer footprint", measured)
                if frac == 0 else RelationVerdict(RelationEvidence.CANDIDATE, "inner bound only partly inside; true shape unknown", measured))
    if frac < min_fraction and inner.exact:    # outer is a superset and still does not contain the exact inner
        return RelationVerdict(RelationEvidence.REJECTED, "inner extends beyond even a bound of the outer footprint", measured)
    return RelationVerdict(RelationEvidence.CANDIDATE, f"bounds allow containment but footprints are {outer.basis}/{inner.basis}", measured)
