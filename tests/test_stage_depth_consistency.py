"""Stage-level cross-view depth consistency: measured verdicts, gauge honesty, no invented data."""

from __future__ import annotations

import numpy as np
import pytest

from engine.math import Quat, Vec3
from perception.depth.interface import DepthMap
from reconstruction.calibration.camera import (
    CameraExtrinsics,
    CameraIntrinsics,
    PinholeCamera,
)
from reconstruction.consistency import check_depth_consistency
from reconstruction.stage_depth_consistency import measure_cross_view_depth_consistency

W = H = 48
F = 50.0
CX = CY = 24.0


def _camera(position=(0.0, 0.0, 0.0)) -> PinholeCamera:
    return PinholeCamera(
        intrinsics=CameraIntrinsics(fx=F, fy=F, cx=CX, cy=CY, width=W, height=H),
        extrinsics=CameraExtrinsics(position=Vec3(*position), rotation=Quat(1.0, 0.0, 0.0, 0.0)),
    )


def _plane_points() -> list[tuple[float, float, float]]:
    return [(x, y, 2.0) for x in np.linspace(0.05, 0.75, 7) for y in np.linspace(-0.3, 0.3, 5)]


def test_agreeing_aligned_depth_is_consistent() -> None:
    depth = np.full((H, W), 2.0, dtype=np.float32)
    out = measure_cross_view_depth_consistency(
        {"a": depth, "b": depth.copy()}, {"a": _camera(), "b": _camera((1.0, 0.0, 0.0))}, _plane_points(),
    )
    assert out["status"] == "consistent"
    assert out["pairs_checked"] > 0
    assert out["contradiction_count"] == 0
    assert out["units"] == "sfm_units"
    assert out["views_examined"] == 2
    assert "NOT a metric-accuracy claim" in out["note"]


def test_disagreeing_depth_records_both_depths() -> None:
    a = np.full((H, W), 2.0, dtype=np.float32)
    b = np.full((H, W), 3.0, dtype=np.float32)
    out = measure_cross_view_depth_consistency(
        {"a": a, "b": b}, {"a": _camera(), "b": _camera((1.0, 0.0, 0.0))}, _plane_points(),
    )
    assert out["status"] == "contradictions"
    assert out["contradiction_count"] >= 1
    first = out["contradictions"][0]
    assert {first["evidence_a"], first["evidence_b"]} == {"a", "b"}
    assert first["depth_a"] > 0 and first["depth_b"] > 0


def test_single_view_is_insufficient_evidence_not_consistent() -> None:
    depth = np.full((H, W), 2.0, dtype=np.float32)
    out = measure_cross_view_depth_consistency({"a": depth}, {"a": _camera()}, _plane_points())
    assert out["status"] == "insufficient_evidence"
    assert out["contradiction_count"] == 0


def test_view_without_camera_is_named_and_skipped() -> None:
    depth = np.full((H, W), 2.0, dtype=np.float32)
    out = measure_cross_view_depth_consistency(
        {"a": depth, "b": depth.copy()}, {"a": _camera()}, _plane_points(),
    )
    assert out["status"] == "insufficient_evidence"
    assert "b" in out["views_skipped"]


def test_observers_gate_keeps_an_occluding_view_out_of_the_pair() -> None:
    points = _plane_points()
    far = np.full((H, W), 2.0, dtype=np.float32)
    near = np.full((H, W), 1.0, dtype=np.float32)  # an occluder in front of the surface
    out = measure_cross_view_depth_consistency(
        {"a": far, "b": near, "c": far.copy()},
        {"a": _camera(), "b": _camera((1.0, 0.0, 0.0)), "c": _camera((0.5, 0.0, 0.0))},
        points,
        observers=[["a", "c"] for _ in points],
    )
    assert out["views_gate"] == "model_co_observation"
    assert out["status"] == "consistent"
    assert out["contradiction_count"] == 0


def test_alignment_drops_depth_holes_instead_of_raising() -> None:
    from engine.multiengine.depth_scale_alignment import align_relative_depth_to_metric

    cam = _camera()
    # A tilted plane z = 2 / (1 - 0.5 * x) seen straight on: its INVERSE depth varies with pixel, as a
    # relative model's does, so the alignment fit is meaningful.
    cols, rows = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    x_ray = (cols - CX) / F
    z_pixel = 2.0 / (1.0 - 0.5 * x_ray)
    inv = (1.0 / z_pixel).astype(np.float32)
    inv[:, :6] = np.nan  # measured holes
    xyz = []
    xy = []
    for x in np.linspace(-0.4, 0.4, 8):
        for y in np.linspace(-0.3, 0.3, 6):
            z = 2.0 / (1.0 - 0.5 * x)
            xyz.append((x * z, y * z, z))
            xy.append((F * x + CX, F * y + CY))
    out = align_relative_depth_to_metric(inv, cam, xyz, xy)
    assert out.is_aligned or (out.rejection_reason or "").startswith("INSUFFICIENT_CORRESPONDENCES")


def test_relative_depth_is_still_refused_by_the_underlying_check() -> None:
    depth = DepthMap(evidence_id="a", width=W, height=H,
                     values=np.full((H, W), 2.0, dtype=np.float32), unit="relative")
    with pytest.raises(ValueError, match="requires metric depth"):
        check_depth_consistency([depth, depth], {"a": _camera()}, _plane_points())


def test_stage_accepts_the_shared_gauge_explicitly() -> None:
    depth_a = DepthMap(evidence_id="a", width=W, height=H,
                       values=np.full((H, W), 2.0, dtype=np.float32), unit="sfm_units")
    depth_b = DepthMap(evidence_id="b", width=W, height=H,
                       values=np.full((H, W), 2.0, dtype=np.float32), unit="sfm_units")
    report = check_depth_consistency(
        [depth_a, depth_b], {"a": _camera(), "b": _camera((1.0, 0.0, 0.0))}, _plane_points(),
        accepted_units=("sfm_units",),
    )
    assert report.status in {"consistent", "inconclusive"}
    assert report.units == ("sfm_units",)
