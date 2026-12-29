"""CPU-only unit tests for the 3D semantic lifting scale-safety gate and lift harness.

Synthetic fixtures only: inverse-depth planes, pinhole cameras and SfM points that we
construct ourselves. No neural inference, no depth/segmentation models, no GPU.

Honesty rules exercised:
  * gauge scale is never called metres (SfM gauge = COLMAP_SFM_UNITS)
  * undeclared / unmetred scale is refused, never assumed metric
  * unalignable depth maps yield rejections not geometry
  * no silent fallback -- refused when underconstrained
"""

from __future__ import annotations

import numpy as np

from engine.math import Quat, Vec3
from reconstruction.lifting.lift_harness import Detection2D, LiftHarness
from reconstruction.lifting.scale_safety import (
    LiftView,
    ScaleSafetyChecker,
    ScaleStateClass,
)
from world_ir.camera import CameraExtrinsics, CameraIntrinsics, PinholeCamera

W, H, F = 800, 600, 800.0
CX, CY = W / 2.0, H / 2.0
OBJ = (300.0, 200.0, 500.0, 400.0)  # nearer object (z=2) inside the box, background z=3


def _inside_obj(u, v):
    return (OBJ[0] <= u) & (u <= OBJ[2]) & (OBJ[1] <= v) & (v <= OBJ[3])


def _depth_map() -> np.ndarray:
    """Inverse-depth-like relative map: 5/z + 1 (larger = nearer), no unit."""
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    z = np.where(_inside_obj(uu, vv), 2.0, 3.0)
    return (5.0 / z + 1.0).astype(np.float32)


def _noise_depth() -> np.ndarray:
    """Depth unrelated to the sparse points -- cannot be aligned."""
    return np.random.default_rng(0).uniform(1.0, 6.0, (H, W)).astype(np.float32)


def _camera(dx: float = 0.0) -> PinholeCamera:
    return PinholeCamera(
        CameraIntrinsics(fx=F, fy=F, cx=CX, cy=CY, width=W, height=H),
        CameraExtrinsics(Vec3(dx, 0.0, 0.0), Quat.identity()),
    )


def _sparse_points(dx: float = 0.0) -> list[tuple[float, float, float]]:
    """Sparse SfM points that project back onto the depth map's valid pixels."""
    pts: list[tuple[float, float, float]] = []
    for u in np.linspace(60, W - 60, 12):
        for v in np.linspace(60, H - 60, 10):
            z = 2.0 if _inside_obj(float(u), float(v)) else 3.0
            x = (u - CX) / F * z
            y = (v - CY) / F * z
            pts.append((float(x), float(y), float(z)))
    return pts


def _view(
    depth: np.ndarray,
    scale_state: str = "SFM_ALIGNED_UNMETRIC",
    scale_units: str = "COLMAP_SFM_UNITS",
    scale_source: str = "colmap_sparse_points",
    is_metric_depth: bool = False,
    pts: list[tuple[float, float, float]] | None = None,
) -> LiftView:
    return LiftView(
        source_id="synth.png",
        depth_map=depth,
        camera=_camera(),
        sparse_points_world=_sparse_points() if pts is None else pts,
        scale_state=scale_state,
        scale_units=scale_units,
        scale_source=scale_source,
        is_metric_depth=is_metric_depth,
    )


def test_liftable_view_reports_relative_gauge_scale_and_is_liftable():
    checker = ScaleSafetyChecker()
    verdict = checker.check_view(_view(_depth_map()))
    assert verdict.liftable is True
    assert verdict.rejection_reason is None
    assert verdict.scale_state_class == ScaleStateClass.RELATIVE.value
    assert verdict.scale_units == "COLMAP_SFM_UNITS"
    assert verdict.is_physically_metric is False
    assert verdict.depth_valid is True
    assert verdict.points_aligned >= checker.min_aligned_points
    assert verdict.alignment is not None
    assert verdict.alignment["is_aligned"] is True


def test_unalignable_depth_is_rejected_not_geometry():
    checker = ScaleSafetyChecker()
    verdict = checker.check_view(_view(_noise_depth()))
    assert verdict.liftable is False
    assert verdict.rejection_reason is not None
    assert "DEPTH_NOT_ALIGNABLE" in verdict.rejection_reason
    assert verdict.scale_state_class == ScaleStateClass.RELATIVE.value
    assert verdict.is_physically_metric is False
    assert verdict.points_aligned == 0 or verdict.alignment is not None


def test_undeclared_scale_is_refused_not_assumed_metric():
    checker = ScaleSafetyChecker()
    verdict = checker.check_view(_view(_depth_map(), scale_state="UNDECLARED"))
    assert verdict.liftable is False
    assert verdict.rejection_reason is not None
    assert "SCALE_REFUSED" in verdict.rejection_reason
    assert "UNDECLARED_SCALE" in verdict.rejection_reason
    assert verdict.scale_state_class == ScaleStateClass.UNKNOWN.value
    assert verdict.is_physically_metric is False


def test_no_sparse_points_is_rejected():
    checker = ScaleSafetyChecker()
    verdict = checker.check_view(_view(_depth_map(), pts=[]))
    assert verdict.liftable is False
    assert verdict.rejection_reason is not None
    assert "NO_SPARSE_POINTS" in verdict.rejection_reason
    assert verdict.scale_state_class == ScaleStateClass.RELATIVE.value
    assert verdict.points_aligned == 0


def test_report_is_json_serialisable_and_counts_match():
    checker = ScaleSafetyChecker()
    report = checker.check_all(
        [
            _view(_depth_map()),                                    # liftable
            _view(_noise_depth()),                                  # rejected: unalignable
            _view(_depth_map(), scale_state="UNDECLARED"),          # rejected: undeclared scale
            _view(_depth_map(), pts=[]),                            # rejected: no sparse points
        ]
    )
    d = report.to_dict()
    import json

    json.dumps(d)  # must not raise
    assert report.liftable_count == 1
    assert report.rejected_count == 3
    assert report.scale_state_distribution[ScaleStateClass.RELATIVE.value] == 3
    assert report.scale_state_distribution[ScaleStateClass.UNKNOWN.value] == 1
    assert "DEPTH_NOT_ALIGNABLE" in report.rejection_reasons
    assert "SCALE_REFUSED" in report.rejection_reasons
    assert "NO_SPARSE_POINTS" in report.rejection_reasons


def test_lift_harness_produces_estimated_hypotheses_with_none_confidence():
    harness = LiftHarness()
    view = _view(_depth_map())
    detections = (
        Detection2D(
            entity_id="det-1",
            class_name="chair",
            box_2d=(OBJ[0], OBJ[1], OBJ[2], OBJ[3]),
            confidence=0.9,
        ),
    )
    hypotheses, refusals, verdict = harness.lift_view(view, detections)
    assert verdict.liftable is True
    assert len(hypotheses) == 1
    h = hypotheses[0]
    assert h.entity_id == "det-1"
    assert h.class_name == "chair"
    assert h.provenance == "ESTIMATED"
    assert h.confidence is None
    assert h.scale_units == "COLMAP_SFM_UNITS"
    assert h.is_physically_metric is False
    assert h.source_id == "synth.png"
    assert h.point_count >= harness.min_points
    assert len(refusals) == 0


def test_lift_harness_records_refusals_and_never_silently_drops():
    harness = LiftHarness()
    view = _view(_noise_depth())  # unalignable depth
    detections = (
        Detection2D(entity_id="det-1", class_name="chair", box_2d=OBJ, confidence=0.9),
    )
    hypotheses, refusals, verdict = harness.lift_view(view, detections)
    assert verdict.liftable is False
    assert len(hypotheses) == 0
    assert len(refusals) == 1
    assert refusals[0]["source_id"] == "synth.png"
    assert refusals[0]["reason"] is not None


def test_lift_harness_lift_all_report_metrics():
    harness = LiftHarness()
    views = [
        _view(_depth_map()),                                            # liftable
        _view(_noise_depth()),                                          # rejected
        _view(_depth_map(), scale_state="UNDECLARED"),                  # rejected
    ]
    detections = {
        "synth.png": (Detection2D(entity_id="d1", class_name="chair", box_2d=OBJ),)
    }
    report = harness.lift_all(views, detections_by_source=detections)
    d = report.to_dict()
    import json

    json.dumps(d)  # must not raise
    assert report.views_liftable == 1
    assert report.views_rejected == 2
    assert report.provenance_distribution == {"ESTIMATED": report.hypothesis_count}
    assert all(h.confidence is None for h in report.hypotheses)
    assert all(h.provenance == "ESTIMATED" for h in report.hypotheses)
    assert report.refused_count >= 1
