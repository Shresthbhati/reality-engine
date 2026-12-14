"""Measured registration evidence: overlap / inlier / scale measurement, degenerate inputs, determinism, bounds, contract."""

from __future__ import annotations

import time
import tracemalloc

import numpy as np
import pytest

from adoption.registration import measures
from adoption.registration.errors import PointCloudError
from adoption.registration.evidence import STATUS_MEASURED, STATUS_REFUSED, measure_pair
from adoption.registration.pair_input import SessionCloud
from tests.adoption_registration_scene import (
    accepted_solver,
    apply,
    cloud,
    mat,
    refusing_solver,
    room,
    rot,
)
from worldgraph.contracts import EvidenceSource, EvidenceStatus, RegistrationEvidence

R, T = rot(), np.array([1.5, -2.0, 0.3])


def _pair(frac_src: float | None, frac_tgt: float | None, scale: float = 1.0):
    a, b = room(1), room(2)
    if frac_src is not None:
        a = a[a[:, 0] < frac_src]
    if frac_tgt is not None:
        b = b[b[:, 0] > frac_tgt]
    return a, b, apply(b, mat(R, T, scale))


def test_overlap_full_matches_ground_truth():
    a, _, tgt = _pair(None, None)
    m = measure_pair(cloud("s1", "v1", a), cloud("s2", "v2", tgt), accepted_solver(mat(R, T)))
    assert m.status == STATUS_MEASURED
    assert m.overlap.ratio == pytest.approx(1.0, abs=0.03)
    assert m.overlap.tolerance > 0 and "median NN spacing" in m.overlap.tolerance_basis


def test_overlap_half_matches_ground_truth():
    a, b, tgt = _pair(4.0, 2.0)
    truth = min(float(np.mean(a[:, 0] >= 2.0)), float(np.mean(b[:, 0] <= 4.0)))
    assert 0.35 < truth < 0.65  # the scene really is ~50% overlapping
    m = measure_pair(cloud("s1", "v1", a), cloud("s2", "v2", tgt), accepted_solver(mat(R, T)))
    assert m.overlap.ratio == pytest.approx(truth, abs=0.06)
    assert m.overlap.ratio == min(m.overlap.source_in_target, m.overlap.target_in_source)


def test_overlap_disjoint_is_zero_and_nothing_is_invented():
    a = room(1)
    far = room(2) + np.array([100.0, 0.0, 0.0])
    m = measure_pair(cloud("s1", "v1", a), cloud("s2", "v2", far), accepted_solver(np.eye(4)))
    assert m.overlap.ratio == pytest.approx(0.0, abs=0.01)
    assert m.scale.value is None and m.scale.reason  # no scale from non-overlapping clouds
    assert m.to_registration_evidence().scale_factor.value is None


@pytest.mark.parametrize("scale", [1.0, 1.37])
def test_scale_recovered_within_one_percent(scale):
    a, _, tgt = _pair(None, None, scale)
    # the stub plays a rigid solver: true rotation, centroid-matched translation, NO scale (a rigid solver has none)
    rigid = mat(R, tgt.mean(axis=0) - R @ a.mean(axis=0))
    m = measure_pair(cloud("s1", "v1", a), cloud("s2", "v2", tgt), accepted_solver(rigid))
    assert m.scale.value == pytest.approx(scale, rel=0.01)
    assert m.scale.std_error is not None and 0 < m.scale.std_error < 0.01 * scale
    assert m.scale.correspondences >= measures.MIN_CORRESPONDENCES
    assert m.overlap_pose == "sim3_refined" and m.overlap.ratio > 0.95
    assert np.asarray(m.sim3_transform)[:3, :3] == pytest.approx(scale * R, abs=0.02 * scale)


def test_transform_passthrough_matches_solver_pose():
    a, _, tgt = _pair(None, None)
    m = measure_pair(cloud("s1", "v1", a), cloud("s2", "v2", tgt), accepted_solver(mat(R, T)))
    assert np.asarray(m.transform) == pytest.approx(mat(R, T), abs=1e-9)


def test_estimate_scale_exact_on_known_correspondences():
    x = room(3, 600)
    y = apply(x, mat(rot(0.3, 0.5), [4, 5, 6], 0.62))
    idx = np.arange(len(x))
    est = measures.estimate_scale(x, y, idx, idx)
    assert est.value == pytest.approx(0.62, rel=1e-9) and est.residual_rmse < 1e-9 and est.correspondences == len(x)


def test_estimate_scale_refuses_instead_of_defaulting():
    x = room(3, 600)
    idx = np.arange(len(x))
    few = measures.estimate_scale(x, x, idx[:5], idx[:5])
    assert few.value is None and "5 correspondences" in few.reason
    plane = np.c_[np.random.default_rng(0).random((200, 2)) * 5, np.zeros(200)]
    coplanar = measures.estimate_scale(plane, plane * 1.5, np.arange(200), np.arange(200))
    assert coplanar.value is None and coplanar.conditioning < measures.MIN_EIGEN_RATIO and "coplanar" in coplanar.reason
    line = np.c_[np.linspace(0, 5, 200), np.zeros(200), np.zeros(200)]
    assert measures.estimate_scale(line, line * 2, np.arange(200), np.arange(200)).value is None


def test_identical_clouds_are_measured_honestly():
    a = room(1)
    m = measure_pair(cloud("s1", "v1", a), cloud("s2", "v2", a), accepted_solver(np.eye(4)))
    assert m.overlap.ratio == pytest.approx(1.0)
    assert m.geometric_inlier_fraction == pytest.approx(1.0)
    assert m.scale.value == pytest.approx(1.0, rel=1e-3) and m.scale.std_error is not None  # ~1.0 WITH evidence
    assert np.asarray(m.transform) == pytest.approx(np.eye(4))


def test_degenerate_geometry_is_unmeasured_not_guessed():
    line = np.c_[np.linspace(0, 5, 300), np.zeros(300), np.zeros(300)]
    m = measure_pair(cloud("s1", "v1", line), cloud("s2", "v2", line), accepted_solver(np.eye(4)))
    assert m.scale.value is None and m.scale.reason
    assert m.to_registration_evidence().scale_factor.value is None
    floor = np.c_[np.random.default_rng(1).random((800, 2)) * 5, np.zeros(800)]
    m2 = measure_pair(cloud("s1", "v1", floor), cloud("s2", "v2", floor), accepted_solver(np.eye(4)))
    assert m2.scale.value is None and "coplanar" in m2.scale.reason


def test_coincident_points_have_no_tolerance():
    same = np.tile([1.0, 2.0, 3.0], (10, 1))
    m = measure_pair(cloud("s1", "v1", same), cloud("s2", "v2", same), accepted_solver(np.eye(4)))
    assert m.status == "unmeasurable" and m.overlap is None
    assert m.to_registration_evidence().overlap_ratio.value is None


@pytest.mark.parametrize(
    "pts",
    [np.zeros((2, 3)), np.empty((0, 3)), np.array([[0, 0, np.nan]] * 5), np.array([[0, 0, np.inf]] * 5), np.zeros((5, 2)), np.zeros(5), "abc"],
)
def test_invalid_clouds_are_rejected(pts):
    with pytest.raises(PointCloudError):
        SessionCloud.create("s", "v", pts)


def test_cloud_is_immutable_copy_in_canonical_order():
    raw = room(1, 500)
    c = cloud("s", "v", raw)
    assert not c.points.flags.writeable
    raw[:] = 0
    assert c.points.any()
    with pytest.raises(ValueError):
        c.points[0, 0] = 1.0


def test_solver_refusal_produces_no_figures():
    a, _, tgt = _pair(None, None)
    m = measure_pair(cloud("s1", "v1", a), cloud("s2", "v2", tgt), refusing_solver)
    assert m.status == STATUS_REFUSED and "stub refused" in m.status_reason
    assert m.overlap is None and m.scale is None and m.geometric_inlier_fraction is None and m.transform is None
    assert m.solver.rmse is None  # solver NaN is not persisted as a number
    ev = m.to_registration_evidence()
    assert ev.status is EvidenceStatus.REFUSED and ev.confidence() is None
    assert not ev.overlap_ratio.known and not ev.scale_factor.known


def test_deterministic_and_order_independent():
    a, _, tgt = _pair(None, None)
    solver = accepted_solver(mat(R, T))
    first = measure_pair(cloud("s1", "v1", a), cloud("s2", "v2", tgt), solver).to_dict()
    again = measure_pair(cloud("s1", "v1", a), cloud("s2", "v2", tgt), solver).to_dict()
    rng = np.random.default_rng(99)
    shuffled = measure_pair(cloud("s1", "v1", a[rng.permutation(len(a))]), cloud("s2", "v2", tgt[rng.permutation(len(tgt))]), solver).to_dict()
    assert first == again == shuffled


def test_large_cloud_is_downsampled_and_bounded():
    big = np.vstack([room(1, 80000), room(2, 80000), room(3, 30000)])[:200_000]
    assert len(big) == 200_000
    src = cloud("s1", "v1", big)
    assert src.point_count == 50_000 and src.downsampled_from == 200_000
    assert np.array_equal(src.points, cloud("s1", "v1", big[::-1]).points)  # deterministic regardless of order
    tgt = cloud("s2", "v2", big)
    tracemalloc.start()
    t0 = time.perf_counter()
    m = measure_pair(src, tgt, accepted_solver(np.eye(4)))
    elapsed = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert m.source.downsampled_from == 200_000 and m.overlap.ratio > 0.99
    assert elapsed < 20, f"measure_pair took {elapsed:.1f}s"
    assert peak < 400 * 1024 * 1024, f"peak {peak / 1e6:.0f} MB"


def test_registration_evidence_contract_and_fail_closed_confidence():
    a, _, tgt = _pair(None, None, 1.37)
    rigid = mat(R, tgt.mean(axis=0) - R @ a.mean(axis=0))
    m = measure_pair(cloud("s1", "v1", a), cloud("s2", "v2", tgt), accepted_solver(rigid))
    ev = m.to_registration_evidence(transform_ref="tr-1")
    assert RegistrationEvidence.from_dict(ev.to_dict()) == ev
    for fig, method in ((ev.overlap_ratio, "geometric_overlap_v1"), (ev.scale_factor, "umeyama_sim3_v1")):
        assert fig.source is EvidenceSource.MEASURED and fig.method == method and fig.produced_by and fig.session_ids == ("s1", "s2")
    assert ev.overlap_ratio.value == m.overlap.ratio and ev.scale_factor.value == m.scale.value
    # the geometric inlier fraction exists but must NOT be relabelled as a feature-inlier ratio
    assert m.geometric_inlier_fraction is not None
    assert not ev.feature_inlier_ratio.known and ev.feature_inlier_ratio.source is None
    assert ev.confidence() is None and ev.tier() == "UNKNOWN" and ev.transform_ref == "tr-1"
