"""Room layout solver: a regularised, closed wall loop from the measured footprint (plan task S2) plus the pure
geometry the solid-wall promotion needs (slab meshes, view coverage).

Input is what ``room_semantics.refine_interior_semantics`` measured: the footprint polygon in plan coordinates (a, b),
the per-edge wall heights, and (optionally) the reconstructed wall points. Output is one ordered wall list.

Rules (Decision 023 -- nothing is invented, everything estimated is labelled):

* Edges within ``SNAP_TOL_DEG`` of the dominant Manhattan direction are snapped to it; edges that disagree are KEPT
  non-Manhattan (``snapped=False``), never forced.
* Adjacent collinear edges are merged -- unless their measured heights differ (a step in the wall top is a fact).
* A wall is OBSERVED only when reconstructed points actually cover it (``observed_fraction``); a run of the footprint
  that no point supports is a segment inferred to CLOSE the loop: ``provenance="INFERRED"``, low confidence, and the
  unsupported spans are listed (``unobserved_spans_m``) so an absent surface is never read as an opening.
* Thickness: no pipeline stage sees both faces of a wall, so it is the labelled default ``DEFAULT_THICKNESS_M``
  (``thickness_basis="default_unmeasured"``). The footprint edge is the face the cameras saw (the inner face); the slab
  extends outward from it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from perception.architecture.arc_walls import ArcRun, find_arc_runs
from perception.architecture.layout_evidence import LAYOUT_BASIS_CONFIDENCE, layout_support
from perception.architecture.non_rectangular import (
    classify_room_shape,
    dominant_directions,
    regularise_canted_angles,
)

# Shared with reconstruction (which may not import perception); re-exported here for existing callers.
from world_ir.polygon_ops import ear_clip  # noqa: F401
from world_ir.polygon_ops import signed_area as _signed_area

#: edges within this angle of a dominant direction are snapped to it
SNAP_TOL_DEG = 8.0
#: adjacent parallel edges closer than this (perpendicular offset) are one wall
MERGE_OFFSET_M = 0.10
#: a regularised corner may move at most this far from the measured vertex, otherwise the measured vertex is kept
MAX_CORNER_SHIFT_M = 0.75
#: labelled default (no pipeline stage observes both faces of a wall); not a measurement
DEFAULT_THICKNESS_M = 0.10
#: wall-point support is evaluated in bins of this length along the wall
SUPPORT_BIN_M = 0.25
SUPPORT_MIN_POINTS = 3
SUPPORT_BAND_M = 0.15
#: a wall with less point support than this is an inferred closing segment
OBSERVED_MIN_FRACTION = 0.5
#: an unsupported run shorter than this is noise, not a reportable span
MIN_SPAN_M = 0.5


@dataclass(frozen=True)
class LayoutWall:
    index: int
    a: Tuple[float, float]
    b: Tuple[float, float]
    height_m: float | None
    height_basis: str                      # "measured" | "none"
    thickness_m: float
    thickness_basis: str                   # "default_unmeasured"
    provenance: str                        # "OBSERVED" | "INFERRED"
    confidence: float
    observed_fraction: float | None     # None = no wall points were supplied, nothing is claimed
    unobserved_spans_m: Tuple[Tuple[float, float], ...]
    snapped: bool
    canted: bool = False
    #: Which observation made this wall OBSERVED: "points" (point cloud), "layout_image" (a projected single-image
    #: floor boundary, plan F4) or "points+layout_image"; "none" when it is an inferred closing segment.
    support_basis: str = "none"
    #: Share of the wall covered by projected layout boundaries (None = no layout evidence was supplied).
    layout_support_fraction: float | None = None
    #: The circle this wall follows (GM02); ``a`` and ``b`` lie on it and lengths/offsets run along it. None = straight.
    arc: ArcRun | None = None

    @property
    def length_m(self) -> float:
        if self.arc is not None:
            return self.arc.radius_m * abs(self.arc.sweep_rad)
        return math.hypot(self.b[0] - self.a[0], self.b[1] - self.a[1])


@dataclass
class RoomLayout:
    walls: List[LayoutWall]
    polygon: List[Tuple[float, float]]
    closed: bool
    dominant_angle_deg: float | None
    manhattan_fraction: float              # share of the outline length snapped to the dominant directions
    clockwise: bool = False
    shape_type: str | None = None
    shape_details: Dict[str, Any] | None = None
    warnings: List[str] = field(default_factory=list)

    def inward(self, wall: LayoutWall) -> Tuple[float, float]:
        """Unit plan normal pointing into the room."""
        dx, dy = wall.b[0] - wall.a[0], wall.b[1] - wall.a[1]
        n = math.hypot(dx, dy) or 1.0
        left = (-dy / n, dx / n)
        return (left[0], left[1]) if not self.clockwise else (-left[0], -left[1])

    def radial_sign(self, wall: LayoutWall) -> int:
        """For a curved wall: +1 when the wall's thickness grows away from the centre, -1 when towards it."""
        assert wall.arc is not None
        return 1 if (wall.arc.sweep_rad > 0) != self.clockwise else -1


# ---- circular walls (GM02) -------------------------------------------------------------------------------------

def arc_segments(radius_m: float, sweep_rad: float, chord_error_m: float = 0.005) -> int:
    """Straight pieces needed so that no piece is further than ``chord_error_m`` from the circle."""
    if chord_error_m >= radius_m:
        return 1
    return max(1, math.ceil(abs(sweep_rad) / (2.0 * math.acos(1.0 - chord_error_m / radius_m))))


def arc_points(center_ab, radius: float, start: float, sweep: float, segments: int | None = None) -> np.ndarray:
    """[n+1, 2] plan points along the arc. The mesh, the outlines and the exporters all use these same points."""
    t = start + np.linspace(0.0, 1.0, (segments or arc_segments(radius, sweep)) + 1) * sweep
    return np.stack([center_ab[0] + radius * np.cos(t), center_ab[1] + radius * np.sin(t)], axis=1)


def arc_coords(pts_ab, arc: ArcRun) -> Tuple[np.ndarray, np.ndarray]:
    """(distance along the arc from its start, distance from the circle) for plan points."""
    rel = np.asarray(pts_ab, float).reshape(-1, 2) - np.asarray(arc.center_ab)
    mid = arc.start_angle_rad + arc.sweep_rad / 2.0
    t = (np.arctan2(rel[:, 1], rel[:, 0]) - mid + math.pi) % (2 * math.pi) - math.pi
    s = (t * math.copysign(1.0, arc.sweep_rad) + abs(arc.sweep_rad) / 2.0) * arc.radius_m
    return s, np.abs(np.hypot(rel[:, 0], rel[:, 1]) - arc.radius_m)


def _along(polyline: np.ndarray, fraction: float) -> np.ndarray:
    """Point at ``fraction`` (0..1) of an evenly divided polyline, on its chords."""
    k = min(max(fraction, 0.0), 1.0) * (len(polyline) - 1)
    i = min(int(k), len(polyline) - 2)
    return polyline[i] + (polyline[i + 1] - polyline[i]) * (k - i)


def curved_wall_mesh(center_xyz, e1_xyz, e2_xyz, up_xyz, radius: float, start: float, sweep: float, height: float,
                     thickness: float, openings: Sequence[dict]):
    """(vertices, triangles) of a watertight curved wall. The room face is at ``radius``; a positive ``thickness`` grows
    away from the centre, a negative one towards it. ``openings`` are as for ``wall_pieces``, with offsets measured in
    metres along the room face from ``start``. Vertices between two arc points lie on the chord, so the wall base
    matches an outline drawn through ``arc_points``."""
    length = radius * abs(sweep)
    n = arc_segments(radius, sweep)
    rings = [arc_points((0.0, 0.0), r, start, sweep, n) for r in (radius, radius + thickness)]
    holes = []
    for o in openings:
        s0, s1 = max(0.0, o["offset_m"]), min(length, o["offset_m"] + o["width_m"])
        v0, v1 = max(0.0, o["sill_m"]), min(height, o["sill_m"] + o["height_m"])
        if s1 - s0 > 1e-4 and v1 - v0 > 1e-4:
            holes.append((s0, s1, v0, v1))

    def cuts(base, extra):
        out = list(base)
        out += [x for x in extra if min(abs(x - y) for y in out) > 1e-6]
        return sorted(out)

    ss = cuts([length * k / n for k in range(n + 1)], [x for h in holes for x in h[:2]])
    vs = cuts([0.0, height], [x for h in holes for x in h[2:]])
    solid = {(i, j) for i in range(len(ss) - 1) for j in range(len(vs) - 1)
             if not any(h[0] < (ss[i] + ss[i + 1]) / 2 < h[1] and h[2] < (vs[j] + vs[j + 1]) / 2 < h[3] for h in holes)}
    c, a, b, u = (np.asarray(x, float) for x in (center_xyz, e1_xyz, e2_xyz, up_xyz))
    index: Dict[Tuple[int, int, int], int] = {}
    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, int, int]] = []

    def vid(i, t, j):                       # i along the arc, t = 0 room face / 1 far face, j up
        if (i, t, j) not in index:
            x, y = _along(rings[t], ss[i] / length)
            index[(i, t, j)] = len(verts)
            verts.append(tuple(map(float, c + x * a + y * b + vs[j] * u)))
        return index[(i, t, j)]

    def quad(*corners):
        q = [vid(*k) for k in corners]
        faces.extend([(q[0], q[1], q[2]), (q[0], q[2], q[3])])

    for i, j in sorted(solid):
        k, m = i + 1, j + 1
        quad((i, 0, j), (k, 0, j), (k, 0, m), (i, 0, m))
        quad((i, 1, j), (i, 1, m), (k, 1, m), (k, 1, j))
        if (i - 1, j) not in solid:
            quad((i, 0, j), (i, 0, m), (i, 1, m), (i, 1, j))
        if (k, j) not in solid:
            quad((k, 0, j), (k, 1, j), (k, 1, m), (k, 0, m))
        if (i, j - 1) not in solid:
            quad((i, 0, j), (i, 1, j), (k, 1, j), (k, 0, j))
        if (i, m) not in solid:
            quad((i, 0, m), (k, 0, m), (k, 1, m), (i, 1, m))
    if faces:                               # the winding above is consistent; the arc's direction decides its sign
        tri = np.asarray(verts, float)[np.asarray(faces)] - c
        if np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() < 0:
            faces = [(f[0], f[2], f[1]) for f in faces]
    return verts, faces


def dominant_angle(poly: Sequence[Sequence[float]], skip: set | frozenset = frozenset()) -> Tuple[float | None, float]:
    """(angle in radians in [-pi/4, pi/4), strength 0..1) of the length-weighted dominant orthogonal direction."""
    z, tot = 0j, 0.0
    for i in range(len(poly)):
        if i in skip:                      # edges of a curve say nothing about the room's axes
            continue
        dx, dy = poly[(i + 1) % len(poly)][0] - poly[i][0], poly[(i + 1) % len(poly)][1] - poly[i][1]
        length = math.hypot(dx, dy)
        z += length * complex(math.cos(4 * math.atan2(dy, dx)), math.sin(4 * math.atan2(dy, dx)))
        tot += length
    if tot < 1e-9 or abs(z) < 1e-9:
        return None, 0.0
    ang = math.atan2(z.imag, z.real) / 4.0
    if abs(math.degrees(ang)) <= 1.0:
        ang = 0.0
    return ang, abs(z) / tot


def _intersect(p1, d1, p2, d2) -> Tuple[float, float] | None:
    det = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(det) < 1e-3:
        return None
    t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / det
    return (p1[0] + t * d1[0], p1[1] + t * d1[1])


def _support(a, b, pts_ab: np.ndarray | None, arc: ArcRun | None = None):
    """(observed_fraction, unobserved spans in metres along a->b) from wall points; (None, ()) when none supplied."""
    if pts_ab is None:
        return None, ()
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    length = float(np.linalg.norm(d)) if arc is None else arc.radius_m * abs(arc.sweep_rad)
    if length < 1e-6:
        return 0.0, ()
    if arc is None:
        u = d / length
        rel = pts_ab - a
        s = rel @ u
        off = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
    else:
        s, off = arc_coords(pts_ab, arc)
    s = s[(off < SUPPORT_BAND_M) & (s > -0.05) & (s < length + 0.05)]
    nb = max(1, int(math.ceil(length / SUPPORT_BIN_M)))
    cnt = np.bincount(np.clip((s / SUPPORT_BIN_M).astype(int), 0, nb - 1), minlength=nb)
    occ = cnt >= SUPPORT_MIN_POINTS
    spans, start = [], None
    for i in range(nb + 1):
        empty = i < nb and not occ[i]
        if empty and start is None:
            start = i
        elif not empty and start is not None:
            s0, s1 = start * SUPPORT_BIN_M, min(length, i * SUPPORT_BIN_M)
            if s1 - s0 >= MIN_SPAN_M:
                spans.append((round(s0, 3), round(s1, 3)))
            start = None
    return round(float(occ.mean()), 4), tuple(spans)


def _join(run: ArcRun, vertex, line=None) -> Tuple[float, float]:
    """Where a curved wall meets its neighbour: on the circle, and on the neighbour's line when the two cross near the
    measured vertex; otherwise the point of the circle nearest to that vertex."""
    c, v = np.asarray(run.center_ab), np.asarray(vertex, float)
    if line is not None:
        p, d = np.asarray(line["mid"]), np.asarray(line["dir"])
        half = float(d @ (p - c))
        disc = half ** 2 - (float((p - c) @ (p - c)) - run.radius_m ** 2)
        if disc >= 0:
            hits = [p + (-half + k * math.sqrt(disc)) * d for k in (-1.0, 1.0)]
            x = min(hits, key=lambda h: float(np.linalg.norm(h - v)))
            if float(np.linalg.norm(x - v)) <= SUPPORT_BAND_M:
                return float(x[0]), float(x[1])
    x = c + (v - c) / max(float(np.linalg.norm(v - c)), 1e-9) * run.radius_m
    return float(x[0]), float(x[1])


def _refit_ends(run: ArcRun, a, b) -> ArcRun:
    """``run`` with its start and sweep moved to the joined corners ``a`` and ``b`` (both on the circle)."""
    def turn(p, angle):
        return (math.atan2(p[1] - run.center_ab[1], p[0] - run.center_ab[0]) - angle + math.pi) % (2 * math.pi) - math.pi

    d0, d1 = turn(a, run.start_angle_rad), turn(b, run.start_angle_rad + run.sweep_rad)
    return replace(run, start_angle_rad=run.start_angle_rad + d0, sweep_rad=run.sweep_rad + d1 - d0)


def solve_room_layout(
    polygon_ab: Sequence[Sequence[float]],
    edge_heights_m: Sequence[float | None] | None = None,
    wall_points_ab: np.ndarray | None = None,
    *,
    snap_tol_deg: float = SNAP_TOL_DEG,
    merge_offset_m: float = MERGE_OFFSET_M,
    thickness_m: float = DEFAULT_THICKNESS_M,
    layout_edges_ab: Sequence[Sequence[Sequence[float]]] | None = None,
) -> RoomLayout:
    """Regularise ``polygon_ab`` into a closed ordered wall list. See the module docstring for the rules."""
    poly = [(float(p[0]), float(p[1])) for p in polygon_ab]
    n = len(poly)
    warnings: List[str] = []
    if n < 3:
        return RoomLayout([], poly, False, None, 0.0, warnings=["footprint has fewer than 3 vertices"])
    heights = list(edge_heights_m) if edge_heights_m is not None else [None] * n
    if len(heights) != n:
        warnings.append(f"edge heights ({len(heights)}) do not match footprint edges ({n}): heights ignored")
        heights = [None] * n
    clockwise = _signed_area(poly) < 0
    # ---- curves the wall points justify (GM01); without points there is no evidence for one ----
    runs: List[ArcRun] = []
    covered: Dict[int, ArcRun] = {}
    for run in (find_arc_runs(poly, wall_points_ab) if wall_points_ab is not None else []):
        edges_of = [(run.first_edge + k) % n for k in range((run.last_edge - run.first_edge) % n + 1)]
        if any(((k.last_edge + 1) % n == run.first_edge or (run.last_edge + 1) % n == k.first_edge)
               and (k.center_ab, k.radius_m) != (run.center_ab, run.radius_m) for k in runs):
            warnings.append(f"edges {run.first_edge}-{run.last_edge}: kept straight (two different circles meet there)")
            continue
        runs.append(run)
        covered.update((e, run) for e in edges_of)
    theta, strength = dominant_angle(poly, set(covered))
    # a curve's points must not drag the straight wall next to it off its line
    line_pts = wall_points_ab
    for run in runs:
        assert line_pts is not None  # the runs were found in these points
        s, off = arc_coords(line_pts, run)
        line_pts = line_pts[~((off < SUPPORT_BAND_M) & (s > 0) & (s < run.radius_m * abs(run.sweep_rad)))]

    # ---- one record per measured edge: line (point + unit direction), start vertex, snapped flag ----
    edges: List[Dict[str, Any]] = []
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        length = math.hypot(q[0] - p[0], q[1] - p[1])
        arc = covered.get(i)
        if arc is not None:
            if i == arc.first_edge:
                known = sorted(float(h) for e, r in covered.items() if r is arc and (h := heights[e]) is not None)
                edges.append({"arc": arc, "start": p, "len": arc.radius_m * abs(arc.sweep_rad), "snapped": False,
                              "canted": False, "h": known[(len(known) - 1) // 2] if known else None})
            continue
        if length < 1e-6:
            continue
        ang = math.atan2(q[1] - p[1], q[0] - p[0])
        snapped = False
        canted = False
        if theta is not None:
            k = round((ang - theta) / (math.pi / 2))
            if abs(math.degrees(ang - theta - k * math.pi / 2)) <= snap_tol_deg:
                ang, snapped = theta + k * math.pi / 2, True
            else:
                ang, canted = regularise_canted_angles(ang, theta)
        u_dir = np.array([math.cos(ang), math.sin(ang)], float)
        n_dir = np.array([-u_dir[1], u_dir[0]], float)
        mid_pt = np.array([(p[0] + q[0]) / 2, (p[1] + q[1]) / 2], float)
        if line_pts is not None and len(line_pts) > 0 and (snapped or canted):
            rel = line_pts - mid_pt
            s = rel @ u_dir
            off = rel @ n_dir
            inliers = (np.abs(off) < SUPPORT_BAND_M) & (s > -0.05) & (s < length + 0.05)
            if np.sum(inliers) >= SUPPORT_MIN_POINTS * 2:
                delta = float(np.median(off[inliers]))
                if abs(delta) <= merge_offset_m:
                    mid_pt = mid_pt + delta * n_dir
        edges.append({"mid": (float(mid_pt[0]), float(mid_pt[1])), "dir": (float(u_dir[0]), float(u_dir[1])),
                      "len": length, "start": p, "snapped": snapped, "canted": canted, "h": heights[i]})
    if len(edges) < (2 if runs else 3):
        return RoomLayout([], poly, False, theta and math.degrees(theta), 0.0, warnings=["fewer than 3 usable edges"])

    # ---- merge adjacent collinear edges (same line, compatible heights) ----
    def mergeable(e, f) -> bool:
        if "arc" in e or "arc" in f:
            return False
        cross = e["dir"][0] * f["dir"][1] - e["dir"][1] * f["dir"][0]
        if abs(cross) > math.sin(math.radians(2.0)) or e["dir"][0] * f["dir"][0] + e["dir"][1] * f["dir"][1] <= 0:
            return False
        off = abs((f["mid"][0] - e["mid"][0]) * e["dir"][1] - (f["mid"][1] - e["mid"][1]) * e["dir"][0])
        if off > merge_offset_m:
            return False
        return e["h"] is None or f["h"] is None or abs(e["h"] - f["h"]) <= 0.05

    changed = True
    while changed and len(edges) > 3:
        changed = False
        for i in range(len(edges)):
            e, f = edges[i], edges[(i + 1) % len(edges)]
            if mergeable(e, f):
                w = e["len"] + f["len"]
                mid = tuple((e["mid"][k] * e["len"] + f["mid"][k] * f["len"]) / w for k in (0, 1))
                merged = {"mid": mid, "dir": e["dir"], "len": w, "start": e["start"],
                          "snapped": e["snapped"] and f["snapped"],
                          "canted": e.get("canted", False) and f.get("canted", False),
                          "h": e["h"] if e["h"] is not None else f["h"]}
                j = (i + 1) % len(edges)
                if j == 0:                       # merged across the seam
                    edges = [merged] + edges[1:i]
                else:
                    edges[i:j + 1] = [merged]
                changed = True
                break

    # ---- corners = intersections of consecutive lines; keep the measured vertex when ill-conditioned or far ----
    m = len(edges)
    verts: List[Tuple[float, float]] = []
    for i in range(m):
        prev, cur = edges[i - 1], edges[i]
        if "arc" in prev or "arc" in cur:
            run = prev["arc"] if "arc" in prev else cur["arc"]
            line = None if "arc" in prev and "arc" in cur else (cur if "arc" in prev else prev)
            verts.append(_join(run, cur["start"], line))
            continue
        x = _intersect(prev["mid"], prev["dir"], cur["mid"], cur["dir"])
        v0: Tuple[float, float] = cur["start"]
        if x is None or math.hypot(x[0] - v0[0], x[1] - v0[1]) > MAX_CORNER_SHIFT_M:
            x = v0
            warnings.append(f"corner {i}: kept the measured vertex (regularised corner ill-conditioned or too far)")
        verts.append(x)

    walls: List[LayoutWall] = []
    snapped_len, tot_len = 0.0, 0.0
    for i in range(m):
        a, b = verts[i], verts[(i + 1) % m]
        e = edges[i]
        arc = _refit_ends(e["arc"], a, b) if "arc" in e else None
        length = math.hypot(b[0] - a[0], b[1] - a[1]) if arc is None else arc.radius_m * abs(arc.sweep_rad)
        if length < 1e-6:
            continue
        frac, spans = _support(a, b, wall_points_ab, arc)
        # Plan F4: a projected single-image floor boundary is a weaker, independent observation of the same wall.
        # It only ever RAISES an unsupported wall to OBSERVED (with a lower confidence cap); points remain the authority.
        lfrac = layout_support(a, b, layout_edges_ab) if layout_edges_ab and arc is None else None   # chords only
        if frac is None:
            if lfrac is not None and lfrac >= OBSERVED_MIN_FRACTION:
                prov, conf = "OBSERVED", round(LAYOUT_BASIS_CONFIDENCE - 0.1 + 0.1 * lfrac, 3)
                basis = "layout_image"
            else:
                prov, conf, basis = "INFERRED", 0.3, "none"
        elif frac >= OBSERVED_MIN_FRACTION:
            prov, conf, basis = "OBSERVED", round(0.5 + 0.45 * frac, 3), "points"
        else:
            prov, conf, basis = "INFERRED", round(0.15 + 0.3 * frac, 3), "points"
            if lfrac is not None and lfrac >= OBSERVED_MIN_FRACTION:
                prov, conf, basis = "OBSERVED", round(min(0.45, conf + 0.15 * lfrac), 3), "points+layout_image"
        h = e["h"]
        walls.append(LayoutWall(index=len(walls), a=(float(a[0]), float(a[1])), b=(float(b[0]), float(b[1])),
                                height_m=None if h is None else float(h), height_basis="measured" if h is not None else "none",
                                thickness_m=thickness_m, thickness_basis="default_unmeasured", provenance=prov,
                                confidence=conf, observed_fraction=frac, unobserved_spans_m=spans, snapped=e["snapped"],
                                canted=e.get("canted", False),
                                support_basis=basis, layout_support_fraction=lfrac, arc=arc))
        tot_len += length
        snapped_len += length if e["snapped"] else 0.0
    closed = len(walls) >= (2 if runs else 3) and all(
        math.hypot(walls[i].b[0] - walls[(i + 1) % len(walls)].a[0], walls[i].b[1] - walls[(i + 1) % len(walls)].a[1]) < 1e-6
        for i in range(len(walls)))
    outline: List[Tuple[float, float]] = []
    for w in walls:
        outline.append(w.a)
        if w.arc is not None:
            inner = arc_points(w.arc.center_ab, w.arc.radius_m, w.arc.start_angle_rad, w.arc.sweep_rad)[1:-1]
            outline += [(float(x), float(y)) for x, y in inner]
    shape_meta = classify_room_shape(outline, dominant_angle_deg=None if theta is None else round(math.degrees(theta), 3))
    return RoomLayout(walls=walls, polygon=outline, closed=closed,
                      dominant_angle_deg=None if theta is None else round(math.degrees(theta), 3),
                      manhattan_fraction=round(snapped_len / tot_len, 4) if tot_len else 0.0, clockwise=clockwise,
                      shape_type=shape_meta.get("shape_type"), shape_details=shape_meta.get("details"),
                      warnings=warnings)


# ---------------------------------------------------------------------------------------------------------------
# slab geometry (pure; world frame)
# ---------------------------------------------------------------------------------------------------------------

def wall_pieces(length: float, height: float, openings: Sequence[dict]) -> List[Tuple[float, float, float, float]]:
    """Axis-aligned (s0, s1, v0, v1) boxes that tile a wall rectangle minus its rectangular openings.

    ``openings``: dicts with ``offset_m``, ``width_m``, ``sill_m``, ``height_m`` (in-wall rectangle)."""
    holes = []
    for o in openings:
        s0, s1 = max(0.0, o["offset_m"]), min(length, o["offset_m"] + o["width_m"])
        v0, v1 = max(0.0, o["sill_m"]), min(height, o["sill_m"] + o["height_m"])
        if s1 - s0 > 1e-4 and v1 - v0 > 1e-4:
            holes.append((s0, s1, v0, v1))
    cuts = sorted({0.0, length, *[c for h in holes for c in h[:2]]})
    raw_pieces = []
    for s0, s1 in zip(cuts, cuts[1:]):
        if s1 - s0 < 1e-4:
            continue
        mid = (s0 + s1) / 2
        spans = sorted((h[2], h[3]) for h in holes if h[0] <= mid <= h[1])
        v = 0.0
        for h0, h1 in spans:
            if h0 > v + 1e-4:
                raw_pieces.append((s0, s1, v, h0))
            v = max(v, h1)
        if height > v + 1e-4:
            raw_pieces.append((s0, s1, v, height))

    if not raw_pieces:
        return []

    from collections import defaultdict
    by_span = defaultdict(list)
    for s0, s1, v0, v1 in raw_pieces:
        by_span[(round(v0, 6), round(v1, 6))].append((s0, s1, v0, v1))
    merged = []
    for (v0, v1), slist in by_span.items():
        slist.sort(key=lambda x: x[0])
        cur_s0, cur_s1 = slist[0][0], slist[0][1]
        for s0, s1, _, _ in slist[1:]:
            if abs(s0 - cur_s1) < 1e-4:
                cur_s1 = max(cur_s1, s1)
            else:
                merged.append((cur_s0, cur_s1, v0, v1))
                cur_s0, cur_s1 = s0, s1
        merged.append((cur_s0, cur_s1, v0, v1))
    return sorted(merged, key=lambda x: (x[0], x[2]))


_BOX_QUADS = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def box_mesh(corners: Sequence[Sequence[float]]):
    """(vertices, outward-wound triangles) for a convex hexahedron given as bottom quad 0-3 then top quad 4-7."""
    c = np.asarray(corners, float)
    centre = c.mean(axis=0)
    tris = []
    for q in _BOX_QUADS:
        for tri in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
            nrm = np.cross(c[tri[1]] - c[tri[0]], c[tri[2]] - c[tri[0]])
            if float(nrm @ (c[tri[0]] - centre)) < 0:
                tri = (tri[0], tri[2], tri[1])
            tris.append(tri)
    return [tuple(map(float, p)) for p in c], tris


def _merge(parts):
    verts, faces = [], []
    for v, f in parts:
        base = len(verts)
        verts += v
        faces += [(a + base, b + base, c + base) for a, b, c in f]
    return verts, faces


def wall_slab_mesh(origin_xyz, dir_xyz, out_xyz, up_xyz, length, height, thickness, openings: Sequence[dict]):
    """Triangle mesh of an extruded wall slab with its openings carved through (world frame, metres).

    ``origin_xyz`` is the wall start at floor level on the INNER face; the slab extends ``thickness`` along ``out_xyz``."""
    o, d, n, u = (np.asarray(x, float) for x in (origin_xyz, dir_xyz, out_xyz, up_xyz))
    parts = []
    for s0, s1, v0, v1 in wall_pieces(length, height, openings):
        parts.append(box_mesh([o + s * d + t * n + v * u for (s, t, v) in
                               ((s0, 0, v0), (s1, 0, v0), (s1, thickness, v0), (s0, thickness, v0),
                                (s0, 0, v1), (s1, 0, v1), (s1, thickness, v1), (s0, thickness, v1))]))
    return _merge(parts)


def polygon_slab_mesh(poly_xyz: Sequence[Sequence[float]], up_xyz, thickness: float, direction: int, plan_ab: Sequence[Sequence[float]]):
    """Prism over a planar polygon: top surface = ``poly_xyz``, extruded ``thickness`` along ``direction`` * up
    (-1 = down, a floor; +1 = up, a ceiling). ``plan_ab`` is the same polygon in plan coordinates (for triangulation)."""
    tris = ear_clip(plan_ab)
    if not tris:
        return [], []
    u = np.asarray(up_xyz, float)
    top = [np.asarray(p, float) for p in poly_xyz]
    bot = [p + direction * thickness * u for p in top]
    ccw = _signed_area(plan_ab) > 0
    verts = [tuple(map(float, p)) for p in top + bot]
    n = len(top)
    faces = []
    for a, b, c in tris:      # ear_clip is CCW in plan and (e1, e2, up) is right-handed: (a, b, c) faces +up
        room_side_up = direction < 0                         # a floor's room-facing surface faces up, a ceiling's faces down
        faces.append((a, b, c) if room_side_up else (a, c, b))
        faces.append((n + a, n + c, n + b) if room_side_up else (n + a, n + b, n + c))
    for i in range(n):
        j = (i + 1) % n
        q = (i, j, n + j, n + i)
        faces += [(q[0], q[1], q[2]), (q[0], q[2], q[3])] if ccw == (direction > 0) else [(q[0], q[2], q[1]), (q[0], q[3], q[2])]
    return verts, faces


# ---------------------------------------------------------------------------------------------------------------
# camera view coverage: which part of a wall could a camera have seen at all
# ---------------------------------------------------------------------------------------------------------------

#: ASSUMED -- the pipeline carries no intrinsics. Deliberately narrower than a phone camera so that a region is only
#: called "viewed" when it was clearly in front of a lens; occlusion is ignored (labelled in the output).
ASSUMED_HALF_FOV_DEG = 30.0
VIEW_MAX_RANGE_M = 8.0
VIEW_CELL_M = 0.25
VIEW_MODEL = {"half_fov_deg": ASSUMED_HALF_FOV_DEG, "max_range_m": VIEW_MAX_RANGE_M, "occlusion": "ignored",
              "basis": "assumed (no intrinsics in the reconstruction)"}


def quat_forward(q) -> np.ndarray:
    """World direction of the camera +Z axis for a (w, x, y, z) camera-to-world quaternion (ReconstructedCameraPose)."""
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


def wall_view_grid(origin_xyz, dir_xyz, in_xyz, up_xyz, length, height, camera_poses) -> np.ndarray:
    """bool [n_v, n_s]: True where some camera, on the room side of the wall and within range, had the cell inside its
    assumed view cone. Empty array when there are no cameras."""
    ns, nv = max(1, int(math.ceil(length / VIEW_CELL_M))), max(1, int(math.ceil(height / VIEW_CELL_M)))
    grid = np.zeros((nv, ns), bool)
    if not camera_poses:
        return grid
    o, d, i_, u = (np.asarray(x, float) for x in (origin_xyz, dir_xyz, in_xyz, up_xyz))
    s = (np.arange(ns) + 0.5) * VIEW_CELL_M
    v = (np.arange(nv) + 0.5) * VIEW_CELL_M
    cells = o + s[None, :, None] * d + v[:, None, None] * u            # [nv, ns, 3]
    cos_min = math.cos(math.radians(ASSUMED_HALF_FOV_DEG))
    for pose in camera_poses:
        p = np.asarray(pose.position, float)
        if float((p - o) @ i_) < 0.2:
            continue                                                    # behind / inside the wall plane
        rel = cells - p
        dist = np.linalg.norm(rel, axis=2)
        cosang = (rel @ quat_forward(pose.rotation)) / np.maximum(dist, 1e-9)
        grid |= (dist <= VIEW_MAX_RANGE_M) & (cosang >= cos_min)
    return grid


# ---- B10: a footprint from raw wall segments, without forcing right angles -------------------------------------

B10_SNAP_DEG = 5.0        # snap a segment to a dominant direction only within this angle
B10_CLUSTER_DEG = 2.0     # directions closer than this are one direction
B10_OFFSET_M = 0.05       # collinear: perpendicular offset below this
B10_GAP_M = 0.20          # collinear: end-to-start gap below this is one wall
B10_REACH_M = 0.30        # extend to a crossing / bridge a loose end only within this distance


@dataclass(frozen=True)
class FootprintResult:
    """``status`` is ``"closed"`` (``polygon`` is a CCW vertex tuple) or ``"partial"`` (``polygon`` is None;
    ``closure_gap_m`` is the nearest pair of loose wall ends, None if there are fewer than two). For a closed room
    ``closure_gap_m`` is the largest gap that was bridged (0.0 when none)."""
    polygon: Tuple[Tuple[float, float], ...] | None
    status: str
    closure_gap_m: float | None


def _cluster_merge(seg: np.ndarray, peaks_deg: Sequence[float]) -> np.ndarray:
    """Snap to peaks (within B10_SNAP_DEG), cluster directions, merge collinear runs. [M,2,2] -> [K,2,2]."""
    vec = seg[:, 1] - seg[:, 0]
    L = np.linalg.norm(vec, axis=1)
    ang = np.degrees(np.arctan2(vec[:, 1], vec[:, 0])) % 180.0
    if len(peaks_deg):
        pk = np.asarray(peaks_deg, float)
        diff = (ang[:, None] - pk[None, :] + 90.0) % 180.0 - 90.0
        j = np.argmin(np.abs(diff), axis=1)
        near = np.abs(diff[np.arange(len(ang)), j]) <= B10_SNAP_DEG
        ang = np.where(near, pk[j], ang)
    order = np.argsort(ang, kind="stable")
    sa = ang[order]
    cl = np.concatenate([[0], np.cumsum(np.diff(sa) > B10_CLUSTER_DEG)])
    if cl[-1] > 0 and sa[0] + 180.0 - sa[-1] <= B10_CLUSTER_DEG:    # 0/180 wrap: last cluster joins the first
        cl[cl == cl[-1]] = 0
    label = np.empty(len(ang), int)
    label[order] = cl
    out = []
    for c in np.unique(label):
        idx = np.flatnonzero(label == c)
        a = ang[idx]
        a = np.where(a - a[0] > 90.0, a - 180.0, np.where(a - a[0] < -90.0, a + 180.0, a))
        th = math.radians(float(np.average(a, weights=L[idx])))
        d, nrm = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
        t = seg[idx] @ d                                            # [n,2] positions along the direction
        off = (seg[idx] @ nrm).mean(axis=1)
        o = np.argsort(off, kind="stable")
        grp = np.concatenate([[0], np.cumsum(np.diff(off[o]) >= B10_OFFSET_M)])
        for g in np.unique(grp):
            m = o[grp == g]
            n_mean = float(np.average(off[m], weights=L[idx][m]))
            lo, hi = t[m].min(axis=1), t[m].max(axis=1)
            s = np.argsort(lo, kind="stable")
            a0, a1 = lo[s[0]], hi[s[0]]
            for k in s[1:]:                                         # single sweep along the direction
                if lo[k] <= a1 + B10_GAP_M:
                    a1 = max(a1, hi[k])
                else:
                    out.append((a0, a1, d, nrm, n_mean))
                    a0, a1 = lo[k], hi[k]
            out.append((a0, a1, d, nrm, n_mean))
    return np.array([[a0 * d + n * nrm, a1 * d + n * nrm] for a0, a1, d, nrm, n in out])


def _extend_to_crossings(seg: np.ndarray):
    """Move each end to the nearest crossing with another wall's line within B10_REACH_M. Returns (seg, max_extension)."""
    new, gap = seg.copy(), 0.0
    d = seg[:, 1] - seg[:, 0]
    L = np.linalg.norm(d, axis=1)
    d = d / L[:, None]
    for i in range(len(seg)):
        for e in (0, 1):
            x = seg[i, e]
            u = d[i] if e == 1 else -d[i]
            den = u[0] * d[:, 1] - u[1] * d[:, 0]
            rel = seg[:, 0] - x
            ok = np.abs(den) > 1e-3
            ok[i] = False
            safe = np.where(ok, den, 1.0)
            s = (rel[:, 0] * d[:, 1] - rel[:, 1] * d[:, 0]) / safe
            tj = (rel[:, 0] * u[1] - rel[:, 1] * u[0]) / safe
            ok &= (np.abs(s) <= B10_REACH_M) & (tj >= -B10_REACH_M) & (tj <= L + B10_REACH_M)
            if ok.any():
                k = np.flatnonzero(ok)[np.argmin(np.abs(s[ok]))]
                new[i, e] = x + s[k] * u
                gap = max(gap, float(s[k]))
    return new, gap


def _point_seg_dist(p: np.ndarray, seg: np.ndarray) -> np.ndarray:
    a, b = seg[:, 0], seg[:, 1]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-18), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def clean_footprint(segments, camera_centres) -> FootprintResult:
    """Wall segments on the floor plane ([N,2,2], metres) -> the room polygon holding the most camera centres.

    Dominant directions come from a length-weighted histogram; segments snap to one only within 5 degrees, so a
    non-square corner stays non-square. Collinear segments merge, ends extend to crossings (<= 0.3 m), loose ends
    within 0.3 m are bridged, and the faces of the noded linework are polygonised. If nothing closes the result is
    ``partial`` -- the missing wall is reported, never invented.
    """
    from shapely import contains_xy, set_precision  # lazy: shapely is not a declared dependency
    from shapely.geometry import LineString
    from shapely.geometry.polygon import orient
    from shapely.ops import polygonize, unary_union

    seg = np.asarray(segments, float).reshape(-1, 2, 2)
    seg = seg[np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1) > 1e-6]
    cams = np.asarray(camera_centres, float).reshape(-1, 2)
    if len(seg) == 0:
        return FootprintResult(None, "partial", None)
    vec = seg[:, 1] - seg[:, 0]
    L = np.linalg.norm(vec, axis=1)
    peaks = dominant_directions(np.arctan2(vec[:, 1], vec[:, 0]), L)
    seg = _cluster_merge(seg, peaks)
    seg, gap = _extend_to_crossings(seg)
    ends = seg.reshape(-1, 2)
    sid = np.repeat(np.arange(len(seg)), 2)
    dd = np.linalg.norm(ends[:, None] - ends[None], axis=2)
    ii, jj = np.nonzero(np.triu((dd > 1e-6) & (dd < B10_REACH_M) & (sid[:, None] != sid[None, :])))
    bridges = np.array([[ends[i], ends[j]] for i, j in zip(ii, jj)]).reshape(-1, 2, 2)
    if len(bridges):
        gap = max(gap, float(dd[ii, jj].max()))
    # 1 micrometre grid: corners that coincide up to float error become one vertex, so polygonize sees them joined
    lines = [set_precision(LineString(s), 1e-6) for s in np.concatenate([seg, bridges])]
    noded = unary_union(lines)
    faces = list(polygonize(list(getattr(noded, "geoms", [noded]))))
    face = None
    if faces and len(cams):
        score = [(int(contains_xy(f, cams[:, 0], cams[:, 1]).sum()), f.area) for f in faces]
        best = max(range(len(faces)), key=lambda k: score[k])
        face = faces[best] if score[best][0] > 0 else None
    elif faces:
        face = max(faces, key=lambda f: f.area)
    if face is not None:
        ring = list(orient(face.simplify(0.001), 1.0).exterior.coords)[:-1]
        return FootprintResult(tuple((float(x), float(y)) for x, y in ring), "closed", gap)
    allseg = np.concatenate([seg, bridges])
    sid2 = np.concatenate([np.arange(len(seg)), np.full(len(bridges), -1)])
    loose = []
    for i in range(len(seg)):
        others = allseg[sid2 != i]
        for e in (0, 1):
            if len(others) == 0 or _point_seg_dist(seg[i, e], others).min() > 1e-3:
                loose.append((i, seg[i, e]))
    best_gap = None
    for a in range(len(loose)):
        for b in range(a + 1, len(loose)):
            if loose[a][0] != loose[b][0]:
                g = float(np.linalg.norm(loose[a][1] - loose[b][1]))
                best_gap = g if best_gap is None else min(best_gap, g)
    return FootprintResult(None, "partial", best_gap)
