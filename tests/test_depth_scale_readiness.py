"""Unit tests for depth-scale readiness (reconstruction/scale/depth_scale_readiness.py).

Synthetic fixtures only -- no depth inference, no GPU, no model downloads.
Covers: alignable view, refused view (insufficient correspondences), missing
baseline, degenerate geometry.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from engine.math import Quat, Vec3
from reconstruction.backend.interface import ReconstructedCameraPose, ReconstructedPoint, ReconstructionResult
from reconstruction.scale.depth_scale_readiness import (
    MAX_BASELINE_ANGLE_DEG,
    MIN_BASELINE_ANGLE_DEG,
    MIN_CO_OBSERVED_POINTS,
    check_depth_scale_readiness,
)
from world_ir.camera import CameraExtrinsics, CameraIntrinsics, PinholeCamera
from world_ir.depth import DepthMap


def _camera(position, yaw_deg=0.0, pitch_deg=0.0, evidence_id="cam", w=640, h=480):
    """Camera looking along +z rotated by yaw about +y (and pitch about +x)."""
    hy = math.radians(yaw_deg) / 2.0
    hp = math.radians(pitch_deg) / 2.0
    qy = Quat(w=math.cos(hy), x=0.0, y=math.sin(hy), z=0.0).normalized()
    qp = Quat(w=math.cos(hp), x=math.sin(hp), y=0.0, z=0.0).normalized()
    quat = qy.multiply(qp).normalized()
    intr = CameraIntrinsics(fx=500.0, fy=500.0, cx=w / 2, cy=h / 2, width=w, height=h)
    return PinholeCamera(
        intrinsics=intr,
        extrinsics=CameraExtrinsics(position=Vec3(*position), rotation=quat),
    )


def _depth_map(cam, evidence_id, points, z_scale=1.0, all_valid=True):
    """Render a depth map: for each 3D point projecting into cam, write its camera-frame depth."""
    vals = [[float("nan")] * cam.intrinsics.width for _ in range(cam.intrinsics.height)]
    mask = [[False] * cam.intrinsics.width for _ in range(cam.intrinsics.height)]
    if not all_valid:
        return DepthMap(evidence_id=evidence_id, width=cam.intrinsics.width,
                        height=cam.intrinsics.height, values=vals, unit="meters", valid_mask=mask)
    for p in points:
        uv = cam.project(Vec3(float(p[0]), float(p[1]), float(p[2])))
        if uv is None:
            continue
        u, v = uv
        ui, vi = int(round(u)), int(round(v))
        intr = cam.intrinsics
        if 0 <= ui < intr.width and 0 <= vi < intr.height:
            rel = Vec3(float(p[0]), float(p[1]), float(p[2])) - cam.extrinsics.position
            z = cam.extrinsics.rotation.conjugate().rotate(rel).z
            vals[vi][ui] = z * z_scale
            mask[vi][ui] = True
    return DepthMap(evidence_id=evidence_id, width=cam.intrinsics.width,
                    height=cam.intrinsics.height, values=vals, unit="meters", valid_mask=mask)


def _pose(evidence_id, position, rotation=(1.0, 0.0, 0.0, 0.0)):
    return ReconstructedCameraPose(evidence_id=evidence_id, position=position, rotation=rotation)


def _sfm_point(track_id, position, source_ids):
    return ReconstructedPoint(position=tuple(position), track_id=track_id,
                              source_evidence_ids=list(source_ids))


# ---------------------------------------------------------------------------
# Alignable view
# ---------------------------------------------------------------------------

def test_alignable_view_enough_points_and_good_baseline():
    """Two views with many co-observed points and a wide baseline are alignable.

    Cameras at x=-1.5 and x=+1.5 both look along +Z at points at z=5 -- a
    3 m stereo baseline perpendicular to the viewing direction.
    """
    cam_a = _camera((-1.5, 0.0, 0.0), yaw_deg=0.0, evidence_id="A")
    cam_b = _camera((1.5, 0.0, 0.0), yaw_deg=0.0, evidence_id="B")

    # A grid of points at z=5, seen by both cameras.
    pts = []
    for i in range(8):
        for j in range(8):
            pts.append((i * 0.25 - 0.875, j * 0.25 - 0.875, 5.0))

    depth_a = _depth_map(cam_a, "A", pts)
    depth_b = _depth_map(cam_b, "B", pts)

    poses = [_pose("A", (-1.5, 0.0, 0.0)), _pose("B", (1.5, 0.0, 0.0))]
    sfm = [_sfm_point(f"p{k}", p, ["A", "B"]) for k, p in enumerate(pts)]

    report = check_depth_scale_readiness(
        [depth_a, depth_b], {"A": cam_a, "B": cam_b}, sfm, poses,
        measured_baseline_m=3.0, measured_baseline_view_ids=("A", "B"),
    )

    assert report.scale_anchor_available is True
    assert report.measured_baseline_m == 3.0
    assert "A" in report.alignable_views and "B" in report.alignable_views
    assert report.refused_count == 0
    assert report.alignable_count == 2

    for v in report.views:
        assert v.status == "alignable", f"{v.view_id}: {v.refusal_reason}"
        assert v.scale_alignable is True
        assert v.co_observed_points >= MIN_CO_OBSERVED_POINTS
        assert v.baseline_angle_ok is True
        assert v.has_measured_baseline is True

    # JSON-serialisable.
    import json
    json.dumps(report.to_dict())


def test_alignable_view_without_measured_baseline_still_alignable_relative():
    """A view can be alignable in relative scale without a measured baseline."""
    cam_a = _camera((-1.5, 0.0, 0.0), yaw_deg=0.0, evidence_id="A")
    cam_b = _camera((1.5, 0.0, 0.0), yaw_deg=0.0, evidence_id="B")

    pts = [(i * 0.25 - 0.875, j * 0.25 - 0.875, 5.0) for i in range(8) for j in range(8)]
    depth_a = _depth_map(cam_a, "A", pts)
    depth_b = _depth_map(cam_b, "B", pts)

    poses = [_pose("A", (-1.5, 0.0, 0.0)), _pose("B", (1.5, 0.0, 0.0))]
    sfm = [_sfm_point(f"p{k}", p, ["A", "B"]) for k, p in enumerate(pts)]

    report = check_depth_scale_readiness(
        [depth_a, depth_b], {"A": cam_a, "B": cam_b}, sfm, poses,
        measured_baseline_m=None,
    )

    assert report.scale_anchor_available is False
    assert report.measured_baseline_m is None
    assert "A" in report.alignable_views and "B" in report.alignable_views
    for v in report.views:
        assert v.has_measured_baseline is False
        assert v.scale_alignable is True  # alignable in relative scale


# ---------------------------------------------------------------------------
# Refused: insufficient correspondences
# ---------------------------------------------------------------------------

def test_refused_insufficient_co_observed_points():
    """A view with too few co-observed SfM points is refused."""
    cam_a = _camera((0.0, 0.0, 0.0), yaw_deg=0.0, evidence_id="A")
    cam_b = _camera((3.0, 0.0, 0.0), yaw_deg=20.0, evidence_id="B")

    # Only 5 points -- below the 15 minimum.
    pts = [(i * 0.5 - 1.0, j * 0.5 - 1.0, 5.0) for i in range(3) for j in range(2)]
    depth_a = _depth_map(cam_a, "A", pts)
    depth_b = _depth_map(cam_b, "B", pts)

    poses = [_pose("A", (0.0, 0.0, 0.0)), _pose("B", (3.0, 0.0, 0.0))]
    sfm = [_sfm_point(f"p{k}", p, ["A", "B"]) for k, p in enumerate(pts)]

    report = check_depth_scale_readiness(
        [depth_a, depth_b], {"A": cam_a, "B": cam_b}, sfm, poses,
        measured_baseline_m=3.0, measured_baseline_view_ids=("A", "B"),
    )

    assert report.refused_count == 2
    assert report.alignable_count == 0
    for v in report.views:
        assert v.status == "refused"
        assert "insufficient co-observed" in v.refusal_reason
        assert v.co_observed_points < MIN_CO_OBSERVED_POINTS


# ---------------------------------------------------------------------------
# Refused: missing camera pose
# ---------------------------------------------------------------------------

def test_refused_missing_camera_pose():
    """A depth map with no camera pose is refused."""
    cam_a = _camera((0.0, 0.0, 0.0), yaw_deg=0.0, evidence_id="A")

    pts = [(i * 0.5 - 1.75, j * 0.5 - 1.75, 5.0) for i in range(8) for j in range(8)]
    depth_a = _depth_map(cam_a, "A", pts)
    # depth_b has no camera.
    depth_b = DepthMap(evidence_id="B", width=640, height=480,
                       values=[[float("nan")] * 640 for _ in range(480)], unit="meters")

    poses = [_pose("A", (0.0, 0.0, 0.0))]
    sfm = [_sfm_point(f"p{k}", p, ["A"]) for k, p in enumerate(pts)]

    report = check_depth_scale_readiness(
        [depth_a, depth_b], {"A": cam_a}, sfm, poses,
        measured_baseline_m=3.0, measured_baseline_view_ids=("A", "B"),
    )

    b = [v for v in report.views if v.view_id == "B"][0]
    assert b.status == "refused"
    assert "no camera pose" in b.refusal_reason
    assert b.scale_alignable is False


# ---------------------------------------------------------------------------
# Refused: degenerate geometry (cameras at same position -> zero baseline)
# ---------------------------------------------------------------------------

def test_refused_degenerate_zero_baseline():
    """Two cameras at the same position have zero baseline angle -> refused."""
    cam_a = _camera((0.0, 0.0, 0.0), yaw_deg=0.0, evidence_id="A")
    cam_b = _camera((0.0, 0.0, 0.0), yaw_deg=30.0, evidence_id="B")

    pts = [(i * 0.5 - 1.75, j * 0.5 - 1.75, 5.0) for i in range(8) for j in range(8)]
    depth_a = _depth_map(cam_a, "A", pts)
    depth_b = _depth_map(cam_b, "B", pts)

    poses = [_pose("A", (0.0, 0.0, 0.0)), _pose("B", (0.0, 0.0, 0.0))]
    sfm = [_sfm_point(f"p{k}", p, ["A", "B"]) for k, p in enumerate(pts)]

    report = check_depth_scale_readiness(
        [depth_a, depth_b], {"A": cam_a, "B": cam_b}, sfm, poses,
        measured_baseline_m=0.0, measured_baseline_view_ids=("A", "B"),
    )

    for v in report.views:
        assert v.status == "refused"
        assert v.scale_alignable is False
        assert v.baseline_angle_deg is not None and v.baseline_angle_deg <= MIN_BASELINE_ANGLE_DEG
        assert "baseline" in (v.refusal_reason or "").lower()


# ---------------------------------------------------------------------------
# Refused: baseline angle below minimum (near-parallel rays)
# ---------------------------------------------------------------------------

def test_refused_baseline_angle_too_small():
    """Cameras looking the same direction from nearby positions: near-parallel rays."""
    cam_a = _camera((0.0, 0.0, 0.0), yaw_deg=0.0, evidence_id="A")
    cam_b = _camera((0.1, 0.0, 0.0), yaw_deg=0.0, evidence_id="B")  # tiny baseline, same look

    pts = [(i * 0.5 - 1.75, j * 0.5 - 1.75, 5.0) for i in range(8) for j in range(8)]
    depth_a = _depth_map(cam_a, "A", pts)
    depth_b = _depth_map(cam_b, "B", pts)

    poses = [_pose("A", (0.0, 0.0, 0.0)), _pose("B", (0.1, 0.0, 0.0))]
    sfm = [_sfm_point(f"p{k}", p, ["A", "B"]) for k, p in enumerate(pts)]

    report = check_depth_scale_readiness(
        [depth_a, depth_b], {"A": cam_a, "B": cam_b}, sfm, poses,
        measured_baseline_m=3.0, measured_baseline_view_ids=("A", "B"),
    )

    for v in report.views:
        assert v.status == "refused"
        assert v.scale_alignable is False
        assert v.baseline_angle_ok is False
        assert v.baseline_angle_deg < MIN_BASELINE_ANGLE_DEG


# ---------------------------------------------------------------------------
# Scale anchor: presence / absence
# ---------------------------------------------------------------------------

def test_scale_anchor_availability_reported():
    """scale_anchor_available reflects whether a measured baseline was supplied."""
    cam_a = _camera((-1.5, 0.0, 0.0), yaw_deg=0.0, evidence_id="A")
    cam_b = _camera((1.5, 0.0, 0.0), yaw_deg=0.0, evidence_id="B")

    pts = [(i * 0.25 - 0.875, j * 0.25 - 0.875, 5.0) for i in range(8) for j in range(8)]
    depth_a = _depth_map(cam_a, "A", pts)
    depth_b = _depth_map(cam_b, "B", pts)

    poses = [_pose("A", (-1.5, 0.0, 0.0)), _pose("B", (1.5, 0.0, 0.0))]
    sfm = [_sfm_point(f"p{k}", p, ["A", "B"]) for k, p in enumerate(pts)]

    # With baseline.
    r1 = check_depth_scale_readiness(
        [depth_a, depth_b], {"A": cam_a, "B": cam_b}, sfm, poses,
        measured_baseline_m=3.0, measured_baseline_view_ids=("A", "B"),
    )
    assert r1.scale_anchor_available is True
    assert r1.measured_baseline_m == 3.0

    # Without baseline.
    r2 = check_depth_scale_readiness(
        [depth_a, depth_b], {"A": cam_a, "B": cam_b}, sfm, poses,
        measured_baseline_m=None,
    )
    assert r2.scale_anchor_available is False
    assert r2.measured_baseline_m is None


# ---------------------------------------------------------------------------
# Unit conventions
# ---------------------------------------------------------------------------

def test_depth_unit_conventions_recorded():
    """Declared depth units are recorded per view."""
    cam_a = _camera((0.0, 0.0, 0.0), yaw_deg=0.0, evidence_id="A")
    cam_b = _camera((3.0, 0.0, 0.0), yaw_deg=20.0, evidence_id="B")

    pts = [(i * 0.5 - 1.75, j * 0.5 - 1.75, 5.0) for i in range(8) for j in range(8)]
    depth_a = _depth_map(cam_a, "A", pts)
    depth_a = DepthMap(evidence_id="A", width=640, height=480,
                       values=depth_a.values, unit="relative", quantity="inverse_depth",
                       valid_mask=depth_a.valid_mask)
    depth_b = _depth_map(cam_b, "B", pts)

    poses = [_pose("A", (0.0, 0.0, 0.0)), _pose("B", (3.0, 0.0, 0.0))]
    sfm = [_sfm_point(f"p{k}", p, ["A", "B"]) for k, p in enumerate(pts)]

    report = check_depth_scale_readiness(
        [depth_a, depth_b], {"A": cam_a, "B": cam_b}, sfm, poses,
        measured_baseline_m=3.0, measured_baseline_view_ids=("A", "B"),
    )

    assert report.depth_unit_conventions["A"] == "relative"
    assert report.depth_unit_conventions["B"] == "meters"


# ---------------------------------------------------------------------------
# JSON serialisability
# ---------------------------------------------------------------------------

def test_report_is_json_serialisable():
    """The full report round-trips through JSON."""
    cam_a = _camera((-1.5, 0.0, 0.0), yaw_deg=0.0, evidence_id="A")
    cam_b = _camera((1.5, 0.0, 0.0), yaw_deg=0.0, evidence_id="B")

    pts = [(i * 0.25 - 0.875, j * 0.25 - 0.875, 5.0) for i in range(8) for j in range(8)]
    depth_a = _depth_map(cam_a, "A", pts)
    depth_b = _depth_map(cam_b, "B", pts)

    poses = [_pose("A", (-1.5, 0.0, 0.0)), _pose("B", (1.5, 0.0, 0.0))]
    sfm = [_sfm_point(f"p{k}", p, ["A", "B"]) for k, p in enumerate(pts)]

    report = check_depth_scale_readiness(
        [depth_a, depth_b], {"A": cam_a, "B": cam_b}, sfm, poses,
        measured_baseline_m=3.0, measured_baseline_view_ids=("A", "B"),
    )

    import json
    s = json.dumps(report.to_dict())
    assert '"scale_anchor_available": true' in s
    assert '"alignable_count": 2' in s
    assert '"refused_count": 0' in s


# ---------------------------------------------------------------------------
# Empty inputs
# ---------------------------------------------------------------------------

def test_relative_scale_drift_detects_known_scaling_between_views():
    """A view whose depth is scaled by 1.10 yields a relative drift estimate near 0.095."""
    cam_a = _camera((-1.5, 0.0, 0.0), yaw_deg=0.0, evidence_id="A")
    cam_b = _camera((1.5, 0.0, 0.0), yaw_deg=0.0, evidence_id="B")
    pts = [(i * 0.25 - 0.875, j * 0.25 - 0.875, 5.0) for i in range(8) for j in range(8)]
    depth_a = _depth_map(cam_a, "A", pts, z_scale=1.0)
    depth_b = _depth_map(cam_b, "B", pts, z_scale=1.10)
    poses = [_pose("A", (-1.5, 0.0, 0.0)), _pose("B", (1.5, 0.0, 0.0))]
    sfm = [_sfm_point(f"p{k}", p, ["A", "B"]) for k, p in enumerate(pts)]

    report = check_depth_scale_readiness(
        [depth_a, depth_b], {"A": cam_a, "B": cam_b}, sfm, poses,
        measured_baseline_m=3.0, measured_baseline_view_ids=("A", "B"),
    )

    assert report.scale_drift_state == "estimated_relative"
    assert report.scale_drift_units == "relative_ratio_spread"
    assert report.scale_drift_estimate == pytest.approx((1.10 - 1.0) / 1.05, rel=1e-3)
    assert report.scale_drift_uncertainty is not None and report.scale_drift_uncertainty >= 0.0
    assert set(report.scale_drift_views) == {"A", "B"}


def test_relative_scale_drift_unavailable_with_fewer_than_two_usable_views():
    cam_a = _camera((-1.5, 0.0, 0.0), yaw_deg=0.0, evidence_id="A")
    cam_b = _camera((1.5, 0.0, 0.0), yaw_deg=0.0, evidence_id="B")
    pts = [(i * 0.25 - 0.875, j * 0.25 - 0.875, 5.0) for i in range(8) for j in range(8)]
    depth_a = _depth_map(cam_a, "A", pts, z_scale=1.0)
    depth_b = _depth_map(cam_b, "B", pts, z_scale=1.0)
    poses = [_pose("A", (-1.5, 0.0, 0.0)), _pose("B", (1.5, 0.0, 0.0))]
    sfm = [_sfm_point(f"p{k}", p, ["A"]) for k, p in enumerate(pts)]  # only A is co-observed

    report = check_depth_scale_readiness([depth_a, depth_b], {"A": cam_a, "B": cam_b}, sfm, poses)

    assert report.scale_drift_estimate is None
    assert report.scale_drift_state == "unavailable_insufficient_views"
    assert report.scale_drift_uncertainty is None


def test_empty_depth_maps_all_refused():
    """No depth maps means every view is refused (if any cameras given) --
    actually with no depth maps there are zero views to assess."""
    cam_a = _camera((0.0, 0.0, 0.0), yaw_deg=0.0, evidence_id="A")
    poses = [_pose("A", (0.0, 0.0, 0.0))]
    sfm = [_sfm_point("p1", (0.0, 0.0, 5.0), ["A"])]

    report = check_depth_scale_readiness([], {"A": cam_a}, sfm, poses)

    assert report.total_views == 0
    assert report.alignable_count == 0
    assert report.refused_count == 0

