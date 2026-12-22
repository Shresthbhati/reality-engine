"""GM01: find curved walls in the raw room footprint. A curve must earn its place: it is used only when it fits the
measured points clearly better than the straight pieces it replaces. All lengths are metres, plan coordinates (a, b)."""

import math

import numpy as np
import pytest

from perception.architecture.arc_walls import find_arc_runs

NOISE_M = 0.005


def _points_on(chain, n, seed=7):
    """``n`` points spread by length along the open polyline ``chain`` with 5 mm Gaussian noise."""
    chain = np.asarray(chain, float)
    seg = np.diff(chain, axis=0)
    length = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(length)])
    s = (np.arange(n) + 0.5) / n * cum[-1]
    i = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    pts = chain[i] + ((s - cum[i]) / length[i])[:, None] * seg[i]
    return pts + np.random.default_rng(seed).normal(0.0, NOISE_M, pts.shape)


def _circle_points(radius, a0, a1, n, seed=7, centre=(0.0, 0.0)):
    t = a0 + (np.arange(n) + 0.5) / n * (a1 - a0)
    pts = np.stack([centre[0] + radius * np.cos(t), centre[1] + radius * np.sin(t)], axis=1)
    return pts + np.random.default_rng(seed).normal(0.0, NOISE_M, pts.shape)


def _bay(sign=1.0):
    """A 6 x 3 m room whose top wall holds a 2 m half round, 10 edges: outward (sign=1) or inward (sign=-1).

    Returns the CCW polygon and the vertex chain of the curve (polygon vertices 3..13)."""
    curve = [(2 * math.cos(t), sign * 2 * math.sin(t)) for t in np.linspace(0.0, math.pi, 11)]
    return [(-3.0, -3.0), (3.0, -3.0), (3.0, 0.0), *curve, (-3.0, 0.0)], curve


def test_half_round_bay():
    poly, _ = _bay()
    (run,) = find_arc_runs(poly, _circle_points(2.0, 0.0, math.pi, 400))
    assert run.radius_m == pytest.approx(2.0, abs=0.02)
    assert abs(run.sweep_rad) == pytest.approx(math.pi, abs=0.1)
    assert run.sweep_rad > 0
    assert run.center_ab == pytest.approx((0.0, 0.0), abs=0.02)
    assert (run.first_edge, run.last_edge) == (3, 12)
    assert run.start_angle_rad == pytest.approx(0.0, abs=0.02)
    assert run.n_points >= 390
    assert run.rms_m < run.polyline_rms_m / 2


def test_rectangle_has_no_arc():
    rect = [(0.0, 0.0), (5.0, 0.0), (5.0, 4.0), (0.0, 4.0)]
    assert find_arc_runs(rect, _points_on(rect + rect[:1], 600)) == []


def test_real_45_degree_bay_stays_flat():
    face = 1.0
    c = face * math.cos(math.pi / 4)
    faces = [(1.0 + face + 2 * c, 0.0), (1.0 + face + c, c), (1.0 + c, c), (1.0, 0.0)]
    bay = [(0.0, -3.0), (faces[0][0] + 1.0, -3.0), (faces[0][0] + 1.0, 0.0), *faces, (0.0, 0.0)]
    assert find_arc_runs(bay, _points_on(faces, 400)) == []


def test_too_few_points_is_refused():
    poly, _ = _bay()
    assert find_arc_runs(poly, _circle_points(2.0, 0.0, math.pi, 400)[::10]) == []


def test_concave_curve_is_found():
    poly, _ = _bay(sign=-1.0)
    (run,) = find_arc_runs(poly, _circle_points(2.0, 0.0, -math.pi, 400))
    assert run.radius_m == pytest.approx(2.0, abs=0.02)
    assert run.sweep_rad == pytest.approx(-math.pi, abs=0.1)


def test_curve_across_the_polygon_seam_is_one_run():
    poly, _ = _bay()
    k = 8                                            # start the ring in the middle of the curve
    (run,) = find_arc_runs(poly[k:] + poly[:k], _circle_points(2.0, 0.0, math.pi, 400))
    n = len(poly)
    assert (run.first_edge, run.last_edge) == ((3 - k) % n, (12 - k) % n)
    assert run.first_edge > run.last_edge            # wraps
    assert run.sweep_rad == pytest.approx(math.pi, abs=0.1)


def test_observed_straight_side_walls_are_not_swallowed():
    """A U shaped end: two straight walls run tangentially into the curve, so every turn has the same sign."""
    curve = [(2 * math.cos(t), 2 * math.sin(t)) for t in np.linspace(0.0, math.pi, 11)]
    poly = [(-2.0, -3.0), (2.0, -3.0), *curve, ]
    pts = np.concatenate([_circle_points(2.0, 0.0, math.pi, 400),
                          _points_on([(2.0, -3.0), (2.0, 0.0)], 200, seed=8),
                          _points_on([(-2.0, 0.0), (-2.0, -3.0)], 200, seed=9)])
    (run,) = find_arc_runs(poly, pts)
    assert (run.first_edge, run.last_edge) == (2, 11)
    assert run.sweep_rad == pytest.approx(math.pi, abs=0.1)


def test_unobserved_edge_is_not_turned_into_curve():
    """The curve stops where the points stop: a short unobserved end edge is not claimed as part of the arc."""
    poly, _ = _bay()
    seen = _circle_points(2.0, 0.0, math.radians(144), 320)      # edges 3..10 observed, 11 and 12 not
    (run,) = find_arc_runs(poly, seen)
    assert (run.first_edge, run.last_edge) == (3, 10)


def test_round_room_is_split_into_arcs():
    """A full circle has no start and end; it is returned as four arcs that share one circle."""
    poly = [(2 * math.cos(t), 2 * math.sin(t)) for t in np.linspace(0.0, 2 * math.pi, 21)[:-1]]
    runs = find_arc_runs(poly, _circle_points(2.0, 0.0, 2 * math.pi, 800))
    assert len(runs) == 4
    assert sum(r.sweep_rad for r in runs) == pytest.approx(2 * math.pi, abs=0.01)
    assert {(r.radius_m, r.center_ab) for r in runs} == {(runs[0].radius_m, runs[0].center_ab)}
    covered = sorted(e % 20 for r in runs for e in range(r.first_edge, r.first_edge + (r.last_edge - r.first_edge) % 20 + 1))
    assert covered == list(range(20))


def test_no_points_no_arc():
    poly, _ = _bay()
    assert find_arc_runs(poly, None) == []
    assert find_arc_runs(poly, np.zeros((0, 2))) == []
