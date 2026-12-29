"""F2: metric scale from device depth (LiDAR / structured light), estimated and gated honestly.

SYNTHETIC cameras and depth: a known metres-per-model-unit ratio. Asserts the estimator and the refusal path, not a real
LiDAR capture.
"""

from __future__ import annotations

import numpy as np
import pytest

from reconstruction.backend.interface import ReconstructedCameraPose, ReconstructedPoint, ReconstructionResult
from reconstruction.calibration.camera import CameraIntrinsics, camera_from_pose
from reconstruction.depth_scale import DepthScaleEstimate, estimate_scale_from_depth, scale_from_depth

from engine.multiengine.depth_quality import evaluate_depth_quality
from engine.multiengine.depth_scale import estimate_scale_factor

W = H = 8
INTR = CameraIntrinsics(fx=60.0, fy=60.0, cx=W / 2, cy=H / 2, width=W, height=H)
POSE = ReconstructedCameraPose(evidence_id="cam", position=(0.0, 0.0, 0.0), rotation=(1.0, 0.0, 0.0, 0.0))


def _points(n=40, z=2.0):
    # a small grid in front of the camera, all at z model units
    out = []
    k = 0
    for i in range(7):
        for j in range(7):
            out.append(ReconstructedPoint(position=((i - 3) * 0.01, (j - 3) * 0.01, z), track_id=f"p{k}",
                                          source_evidence_ids=["cam"]))
            k += 1
    return out[:n]


def _depth(mult=2.0, size=(H, W)):
    return np.full(size, mult * 2.0, float)     # model z = 2 -> depth = mult * 2 metres


def test_recovers_the_known_ratio_and_applies_it():
    est = estimate_scale_from_depth([POSE], _points(), {"cam": _depth(2.0)}, INTR, stride=1)
    assert est.accepted and est.meters_per_unit == pytest.approx(2.0, rel=1e-9)
    assert est.samples >= 30 and est.ratio_spread == pytest.approx(0.0)
    result = ReconstructionResult(points=_points(), camera_poses=[POSE], registration_status="success")
    scaled = scale_from_depth(result, est)
    assert scaled.state == "metric" and scaled.meters_per_unit == pytest.approx(2.0)
    assert scaled.result.points[0].position[2] == pytest.approx(4.0)
    assert scaled.diagnostics.basis == "device_depth" and scaled.diagnostics.dimension_state == "MEASURED"
    assert "device_depth" in scaled.diagnostics.note


def test_disagreeing_depth_is_refused_never_averaged_into_a_plausible_scale():
    noisy = _depth(2.0).copy()
    noisy[4:, :] *= 3.0                       # half the frame says 6 m where the model says 4 m
    est = estimate_scale_from_depth([POSE], _points(), {"cam": noisy}, INTR, stride=1)
    assert not est.accepted and est.meters_per_unit is None
    assert "spread" in est.reason
    result = ReconstructionResult(points=_points(), camera_poses=[POSE], registration_status="success")
    with pytest.raises(ValueError, match="spread"):
        scale_from_depth(result, est)


def test_too_few_samples_and_missing_frames_are_reported():
    est = estimate_scale_from_depth([POSE], _points(n=5), {"cam": _depth()}, INTR, stride=1)
    assert not est.accepted and "need 30" in est.reason
    est2 = estimate_scale_from_depth([POSE], _points(), {}, INTR)
    assert not est2.accepted and "0 valid" in est2.reason


def test_mismatched_depth_size_or_points_behind_the_camera_are_ignored():
    est = estimate_scale_from_depth([POSE], _points(), {"cam": _depth(size=(4, 4))}, INTR, stride=1)
    assert not est.accepted                       # intrinsics/depth size mismatch: refused, not resampled
    behind = [ReconstructedPoint(position=(0, 0, -2.0), track_id=f"b{i}", source_evidence_ids=["cam"]) for i in range(40)]
    assert not estimate_scale_from_depth([POSE], behind, {"cam": _depth()}, INTR, stride=1).accepted


def test_estimate_round_trips_to_json():
    est = estimate_scale_from_depth([POSE], _points(), {"cam": _depth()}, INTR, stride=1)
    d = est.to_dict()
    assert d["method"] == "device_depth" and d["accepted"] is True and d["used_views"] == ["cam"]


# --------------------------------------------------------------------------
# engine.multiengine.depth_scale -- relative-to-metric scale anchor
# --------------------------------------------------------------------------


def _cam() -> ReconstructedCameraPose:
    return ReconstructedCameraPose(
        evidence_id="cam", position=(0.0, 0.0, 0.0), rotation=(1.0, 0.0, 0.0, 0.0),
    )


def _sparse_points(n: int, z: float) -> list:
    out = []
    for i in range(n):
        out.append(ReconstructedPoint(
            position=((i - n / 2) * 0.01, (i % 7 - 3) * 0.01, z),
            track_id=f"s{i}", source_evidence_ids=["cam"],
        ))
    return out


def _dense_points(n: int, z: float, offset: float = 0.0) -> list:
    out = []
    for i in range(n):
        out.append(((i - n / 2) * 0.01 + offset, (i % 7 - 3) * 0.01 + offset, z))
    return out


def test_estimate_scale_factor_known_scale_returns_one():
    """Sparse and dense points at the same depth → scale_factor ≈ 1.0."""
    result = estimate_scale_factor(
        _dense_points(30, 5.0), _sparse_points(30, 5.0), [_cam()])
    assert result.scale_factor == pytest.approx(1.0, rel=1e-6)
    assert result.scale_uncertainty is not None
    assert result.reason == "ok"
    assert result.quality["n_matched"] == 30


def test_estimate_scale_factor_known_scale_returns_ratio():
    """Sparse at z=5, dense at z=4.8 (spatially close, 0.2m apart) → scale_factor ≈ 5/4.8."""
    result = estimate_scale_factor(
        _dense_points(30, 4.8), _sparse_points(30, 5.0), [_cam()])
    assert result.scale_factor == pytest.approx(5.0 / 4.8, rel=1e-6)


def test_estimate_scale_factor_no_sparse_points_returns_none():
    result = estimate_scale_factor(
        _dense_points(30, 5.0), [], [_cam()])
    assert result.scale_factor is None
    assert result.scale_uncertainty is None
    assert result.reason == "no_scale_reference"


def test_estimate_scale_factor_no_dense_points_returns_none():
    result = estimate_scale_factor(
        [], _sparse_points(30, 5.0), [_cam()])
    assert result.scale_factor is None
    assert result.scale_uncertainty is None
    assert result.reason == "no_scale_reference"


def test_estimate_scale_factor_no_camera_poses_returns_none():
    result = estimate_scale_factor(
        _dense_points(30, 5.0), _sparse_points(30, 5.0), [])
    assert result.scale_factor is None
    assert result.reason == "no_scale_reference"


def test_estimate_scale_factor_inconsistent_depths_high_uncertainty():
    """Sparse at z=5, dense at same x,y with z in {4.0, 6.0} → high uncertainty."""
    sparse = _sparse_points(50, 5.0)
    z_levels = [4.0, 6.0]
    dense = [(float(p.position[0]), float(p.position[1]), z_levels[i % 2]) for i, p in enumerate(sparse)]
    result = estimate_scale_factor(dense, sparse, [_cam()], max_nearest_distance_m=1.5)
    assert result.scale_factor is not None
    assert result.scale_uncertainty > 0.1, f"uncertainty too low: {result.scale_uncertainty}"


def test_estimate_scale_factor_malformed_input_raises():
    with pytest.raises(ValueError, match="must not be None"):
        estimate_scale_factor(None, _sparse_points(5, 5.0), [_cam()])
    with pytest.raises(ValueError, match="must not be None"):
        estimate_scale_factor(_dense_points(5, 5.0), None, [_cam()])
    with pytest.raises(ValueError, match="must not be None"):
        estimate_scale_factor(_dense_points(5, 5.0), _sparse_points(5, 5.0), None)


# --------------------------------------------------------------------------
# engine.multiengine.depth_quality -- depth map quality metrics
# --------------------------------------------------------------------------


def _intrinsics(w=64, h=48):
    return CameraIntrinsics(fx=50.0, fy=50.0, cx=w / 2, cy=h / 2, width=w, height=h)


def _pose(z_cam=0.0):
    return ReconstructedCameraPose(
        evidence_id="cam", position=(0.0, 0.0, z_cam), rotation=(1.0, 0.0, 0.0, 0.0),
    )


def _build_depth_map_and_sparse(w=64, h=48, z_plane=5.0, noise=0.0, seed=0):
    """Depth map where every pixel = z_plane (+noise), sparse points on the z_plane."""
    import random
    random.seed(seed)
    intr = _intrinsics(w, h)
    pose = _pose()
    cam = camera_from_pose(intr, pose)

    depth = np.full((h, w), z_plane, dtype=float)
    if noise > 0:
        depth = depth + np.random.RandomState(seed).uniform(-noise, noise, size=(h, w))
        depth = np.maximum(depth, 0.01)

    # Sparse points on the z_plane, projecting into the image
    sparse = []
    for u in range(10, w - 10, 5):
        for v in range(10, h - 10, 5):
            world = cam.unproject(u + 0.5, v + 0.5, z_plane)
            sparse.append(ReconstructedPoint(
                position=world.as_tuple(), track_id=f"s{u}-{v}",
                source_evidence_ids=["cam"],
            ))
    return depth, sparse, intr, pose


def test_depth_quality_perfect_map_abs_rel_zero():
    depth, sparse, intr, pose = _build_depth_map_and_sparse(noise=0.0)
    res = evaluate_depth_quality(depth, sparse, [pose], intr)
    assert res.abs_rel is not None and res.abs_rel < 1e-6
    assert res.delta1 is not None and res.delta1 == pytest.approx(1.0, abs=1e-6)
    assert res.rmse is not None and res.rmse < 1e-6
    assert res.inlier_count > 0
    assert res.completeness > 0.0


def test_depth_quality_noisy_map_abs_rel_positive():
    depth, sparse, intr, pose = _build_depth_map_and_sparse(z_plane=3.0, noise=1.0, seed=1)
    res = evaluate_depth_quality(depth, sparse, [pose], intr)
    assert res.abs_rel is not None and res.abs_rel > 0.0
    assert res.delta1 is not None and res.delta1 < 1.0


def test_depth_quality_no_overlap_abs_rel_none():
    """Sparse points far outside the frustum → no overlap, abs_rel=None."""
    depth = np.full((64, 64), 5.0, dtype=float)
    intr = _intrinsics(64, 64)
    pose = _pose()
    # Sparse points far behind/to the side, never project into view
    sparse = [ReconstructedPoint(
        position=(1000.0, 1000.0, 5.0), track_id="far", source_evidence_ids=["cam"],
    )]
    res = evaluate_depth_quality(depth, sparse, [pose], intr)
    assert res.abs_rel is None
    assert res.rmse is None
    assert res.delta1 is None
    assert res.inlier_count == 0
    assert res.completeness == 0.0


def test_depth_quality_valid_pixel_ratio():
    depth, sparse, intr, pose = _build_depth_map_and_sparse(noise=0.0)
    res = evaluate_depth_quality(depth, sparse, [pose], intr)
    assert res.valid_pixel_ratio == pytest.approx(1.0)
    assert res.total_count == len(sparse)


def test_depth_quality_malformed_input_raises():
    depth = np.full((64, 64), 5.0, dtype=float)
    with pytest.raises(ValueError, match="must not be None"):
        evaluate_depth_quality(None, sparse_points=[], camera_poses=[])
    with pytest.raises(ValueError, match="must be a numpy array"):
        evaluate_depth_quality("not an array", sparse_points=[], camera_poses=[])
    with pytest.raises(ValueError, match="must be 2D"):
        evaluate_depth_quality(np.ones((4, 4, 3)), sparse_points=[], camera_poses=[])
    with pytest.raises(ValueError, match="must not be None"):
        evaluate_depth_quality(depth, sparse_points=None, camera_poses=[])
    with pytest.raises(ValueError, match="must not be None"):
        evaluate_depth_quality(depth, sparse_points=[], camera_poses=None)
