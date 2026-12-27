"""Curved walls: find the runs of a RAW room footprint that the measured wall points say are circular arcs (GM01).

A curve must earn its place. A run of three or more edges that all turn the same way becomes an arc only when a circle
fits the wall points clearly better than the straight edges it would replace; otherwise the straight result stays.

Plan coordinates are (a, b). Every length here, inputs and thresholds alike, is in metres: the caller must not pass a
footprint in model units. Pass the raw footprint -- ``solve_room_layout`` straightens it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from perception.architecture.parametric import FitRefused, fit_circle

#: a wall point supports the footprint edge nearest to it, if that edge is this close
NEAR_M = 0.15
MIN_RADIUS_M = 0.3
MAX_RADIUS_M = 50.0
MIN_RUN_EDGES = 3
#: the first and last edge of a run need this many points, so an unseen edge never extends a curve
END_EDGE_MIN_POINTS = 3
#: ``fit_circle`` is pure Python; a run with more points than this is fitted on an even subsample
MAX_FIT_POINTS = 2000


@dataclass(frozen=True)
class ArcRun:
    first_edge: int          # inclusive indices into the raw footprint polygon (last < first: the run wraps round)
    last_edge: int
    center_ab: tuple[float, float]
    radius_m: float
    start_angle_rad: float   # plan angle of the first point, atan2(b, a) about the centre
    sweep_rad: float         # signed; positive = counter-clockwise
    rms_m: float
    polyline_rms_m: float    # error of the straight pieces it replaces
    n_points: int            # wall points that support the run


def find_arc_runs(polygon_ab, wall_points_ab, *, min_points: int = 60, max_rms_m: float = 0.03,
                  min_sweep_rad: float = 0.35, min_gain: float = 2.0) -> list[ArcRun]:
    """Non-overlapping circular runs of ``polygon_ab`` (a closed ring), longest first, then ordered by ``first_edge``.

    A run is accepted when the circle's RMS error is at most ``max_rms_m``, it sweeps at least ``min_sweep_rad``, its
    radius is 0.3-50 m, its vertices and both end edges agree with it, and the straight edges' RMS error is at least
    ``min_gain`` times the arc's. A curve that closes on itself is returned as up to four arcs of one circle."""
    poly = np.asarray(polygon_ab, float).reshape(-1, 2)
    n = len(poly)
    if wall_points_ab is None or n < MIN_RUN_EDGES:
        return []
    pts = np.asarray(wall_points_ab, float).reshape(-1, 2)
    if len(pts) < min_points:
        return []

    # each point belongs to its nearest edge only, so a neighbouring wall's points never enter a run's fit
    vec = np.roll(poly, -1, axis=0) - poly
    length = np.linalg.norm(vec, axis=1)
    owner = np.full(len(pts), -1)
    dist = np.full(len(pts), np.inf)
    for i in range(n):
        t = np.clip((pts - poly[i]) @ vec[i] / max(length[i] ** 2, 1e-18), 0.0, 1.0)
        d = np.linalg.norm(pts - (poly[i] + t[:, None] * vec[i]), axis=1)
        closer = d < dist
        owner[closer], dist[closer] = i, d[closer]
    owner[dist > NEAR_M] = -1
    per_edge = [np.flatnonzero(owner == i) for i in range(n)]

    # turn[i]: +1 left, -1 right, 0 none -- at the vertex where edge i-1 meets edge i
    prev = np.roll(vec, 1, axis=0)
    cross = prev[:, 0] * vec[:, 1] - prev[:, 1] * vec[:, 0]
    turn = np.where(np.abs(cross) > 1e-6 * np.roll(length, 1) * length, np.sign(cross), 0).astype(int)

    def fit(first: int, size: int) -> ArcRun | None:
        edges = [(first + k) % n for k in range(size)]
        interior = edges if size == n else edges[1:]
        if turn[edges[1]] == 0 or any(turn[e] != turn[edges[1]] for e in interior):
            return None
        if min(len(per_edge[edges[0]]), len(per_edge[edges[-1]])) < END_EDGE_MIN_POINTS:
            return None
        idx = np.concatenate([per_edge[e] for e in edges])
        if len(idx) < min_points:
            return None
        used = idx[:: max(1, math.ceil(len(idx) / MAX_FIT_POINTS))]
        try:
            circle = fit_circle([(float(a), float(b), 0.0) for a, b in pts[used]], (0.0, 0.0, 1.0))
        except FitRefused:
            return None
        centre = np.array(circle.center[:2])
        radius, rms = float(circle.radius_m), float(circle.rms_residual_m)
        if not MIN_RADIUS_M <= radius <= MAX_RADIUS_M or rms > max_rms_m:
            return None
        ring = poly[[*edges, (edges[-1] + 1) % n]] - centre
        if np.max(np.abs(np.linalg.norm(ring, axis=1) - radius)) > NEAR_M:
            return None
        angle = np.arctan2(ring[:, 1], ring[:, 0])
        sweep = float(np.sum((np.diff(angle) + math.pi) % (2 * math.pi) - math.pi))
        if not min_sweep_rad <= abs(sweep) <= 2 * math.pi + 1e-6:
            return None
        straight = float(np.sqrt(np.mean(dist[used] ** 2)))     # dist is to the point's own edge of the run
        if straight <= 1e-9 or straight < min_gain * rms:
            return None
        line_rms = _per_edge_line_rms(pts, [per_edge[e] for e in edges])
        if line_rms is not None and rms >= line_rms:
            return None
        return ArcRun(first, edges[-1], (float(centre[0]), float(centre[1])), radius, float(angle[0]), sweep,
                      rms, straight, len(idx))

    runs: list[ArcRun] = []
    taken: set[int] = set()
    for size in range(n, MIN_RUN_EDGES - 1, -1):
        found = [r for r in (fit(first, size) for first in range(1 if size == n else n)) if r]
        for run in sorted(found, key=lambda r: r.rms_m):
            edges = {(run.first_edge + k) % n for k in range(size)}
            if edges & taken:
                continue
            taken |= edges
            runs += _quarters(run, poly, per_edge) if size == n else [run]
    return sorted(runs, key=lambda r: r.first_edge)


def _per_edge_line_rms(pts: np.ndarray, edge_indices: list[np.ndarray]) -> float | None:
    """RMS distance of each edge's points to their own best-fit line.

    A noisy raw footprint inflates ``dist`` on flat facets, which can make a poor circle look better than the raw
    edges. Requiring the circle to also beat per-edge fitted lines keeps real flat facets from becoming curves.
    """
    sq = 0.0
    dof = 0
    for idx in edge_indices:
        if len(idx) < 4:
            continue
        p = pts[idx]
        d = p - p.mean(axis=0)
        _, _, vt = np.linalg.svd(d, full_matrices=False)
        err = d @ np.array([-vt[0, 1], vt[0, 0]])
        sq += float(np.dot(err, err))
        dof += len(idx) - 2
    return math.sqrt(sq / dof) if dof > 0 else None


def _quarters(run: ArcRun, poly: np.ndarray, per_edge: list) -> list[ArcRun]:
    """A closed circle cut into up to four arcs, because a wall needs two different ends. The two RMS values are the
    whole circle's; ``n_points`` is counted per arc."""
    n = len(poly)
    cuts = np.unique(np.linspace(0, n, min(4, n) + 1).round().astype(int))
    rel = poly - np.asarray(run.center_ab)
    angle = np.arctan2(rel[:, 1], rel[:, 0])
    step = (np.diff(np.append(angle, angle[0])) + math.pi) % (2 * math.pi) - math.pi
    return [ArcRun(int(i), int(j - 1), run.center_ab, run.radius_m, float(angle[i]), float(step[i:j].sum()),
                   run.rms_m, run.polyline_rms_m, sum(len(per_edge[e]) for e in range(i, j)))
            for i, j in zip(cuts, cuts[1:])]
