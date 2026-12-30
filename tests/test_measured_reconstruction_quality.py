"""Solver-measured quality (reprojection error, track length, triangulation angle) from COLMAP text to WorldStore.

Known cameras and points: errors and tracks are chosen and viewing angles are closed-form, so expected values are exact.
"""

from __future__ import annotations

import copy
import math
from dataclasses import replace
from statistics import median

import numpy as np
import pytest

from engine.compiler import CompileOptions, compile_reconstruction_to_world
from engine.math import Quat, Vec3
from provenance import Uncertainty
from reconstruction.backend.colmap_backend import ColmapReconstructionBackend
from reconstruction.backend.interface import ReconstructedPoint
from reconstruction.calibration.transforms import RigidTransform
from reconstruction.depth_scale import DepthScaleEstimate, scale_from_depth
from reconstruction.frame import _rotate_result
from reconstruction.merge import _apply_transform_to_result
from reconstruction.orchestrator import ReconstructionOrchestrator
from reconstruction.quality_metrics import measured_point_quality, triangulation_angle_deg
from reconstruction.scale import ScaleReference, anchor_metric_scale
from tests.test_room_inference import _CAMS, _two_room_scene
from world_ir.diff import diff_worlds
from world_ir.quality_summary import quality_summary
from world_ir.similarity import Similarity, TransformReport, transform_quality_metrics
from world_ir.world_v1 import WorldIR
from worldstore.store import WorldStore


def _error(i: int) -> float:
    return -1.0 if i % 10 == 0 else 0.25 + 0.125 * (i % 7)  # every tenth: COLMAP's "not computed"


def _track(i: int) -> list[int]:
    return [1, 2, 3] if i % 2 else [1, 2]


def _parsed():
    """The two-room scene written as COLMAP text (identity rotations, so t = -C) and read by the production parser."""
    images = "".join(f"{k} 1 0 0 0 {-c[0]} {-c[1]} {-c[2]} 1 cam{k}.jpg\n10.5 20.5 1\n" for k, c in enumerate(_CAMS, 1))
    points = "".join(
        f"{i} {p.position[0]} {p.position[1]} {p.position[2]} 9 9 9 {_error(i)} " + " ".join(f"{k} {i}" for k in _track(i)) + "\n"
        for i, p in enumerate(_two_room_scene().points, 1))
    backend = ColmapReconstructionBackend.__new__(ColmapReconstructionBackend)
    return backend._parse_model_txt("0", images, points, {f"cam{k}.jpg": f"ev-{k}" for k in (1, 2, 3)}, 3)


@pytest.fixture(scope="module")
def parsed():
    return _parsed()


@pytest.fixture(scope="module")
def world(parsed):
    return compile_reconstruction_to_world(parsed, CompileOptions(seed=42))[0]


def _angle(p, a, b) -> float:
    u, v = [x - y for x, y in zip(p, a)], [x - y for x, y in zip(p, b)]
    return math.degrees(math.acos(sum(x * y for x, y in zip(u, v)) / (math.hypot(*u) * math.hypot(*v))))


def _planes(world):
    return {gid: g.quality_metrics["reconstruction_quality"] for gid, g in world.geometries.items()
            if "reconstruction_quality" in (g.quality_metrics or {})}


def test_the_parser_keeps_what_colmap_measured(parsed):
    by_id = {int(p.track_id): p for p in parsed.points}
    assert by_id[3].reprojection_error_px == _error(3) and by_id[3].track_length == 3
    assert by_id[4].track_length == 2
    # not computed is unknown: not -1, not 0 px, and not a confidence
    assert by_id[10].reprojection_error_px is None and by_id[10].uncertainty.confidence == Uncertainty().confidence
    measured = [_error(i) for i in by_id if _error(i) >= 0]
    assert parsed.registration_stats["mean_reprojection_error_px"] == pytest.approx(sum(measured) / len(measured))


def test_a_whole_number_keypoint_does_not_reassign_an_image_id():
    # image 2's 2D line starts with x = 1, the id of image 1
    images = ("1 1 0 0 0 0 0 0 1 a.jpg\n5.5 6.5 7\n"
              "2 1 0 0 0 1 0 0 1 b.jpg\n1 2 7 3 4 -1 5 6 -1 8 9 -1\n")
    backend = ColmapReconstructionBackend.__new__(ColmapReconstructionBackend)
    result = backend._parse_model_txt("0", images, "7 0 0 5 1 2 3 0.5 1 0 2 0\n", {"a.jpg": "ev-a", "b.jpg": "ev-b"}, 2)
    assert result.points[0].source_evidence_ids == ["ev-a", "ev-b"]


def test_triangulation_angle_is_exact_and_unknown_without_two_centres():
    assert triangulation_angle_deg((0, 0, 1), [(-1, 0, 0), (1, 0, 0), (0, 0, 0)]) == pytest.approx(90.0)
    assert triangulation_angle_deg((0, 0, 1), [(1, 0, 0)]) is None
    assert triangulation_angle_deg((0, 0, 1), []) is None


@pytest.mark.parametrize("step", ["rotate", "merge", "stamp", "baseline_scale", "depth_scale"])
def test_measurements_survive_every_frame_and_scale_step(parsed, step):
    calibrated = replace(parsed, points=[replace(p, uncertainty=replace(p.uncertainty, calibrated=True)) for p in parsed.points])
    R = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    h = math.sqrt(0.5)
    out = {
        "rotate": lambda r: _rotate_result(r, R),
        "merge": lambda r: _apply_transform_to_result(r, RigidTransform(
            from_frame="a", to_frame="b", rotation=Quat(h, 0.0, h, 0.0), translation=Vec3(3.0, -2.0, 7.0))),
        "stamp": lambda r: ReconstructionOrchestrator._stamp_provenance(r, "colmap"),
        "baseline_scale": lambda r: anchor_metric_scale(r, ScaleReference("ev-1", "ev-2", 4.0)).result,
        "depth_scale": lambda r: scale_from_depth(r, DepthScaleEstimate(2.5, 99, 0.01, ("ev-1",), True, "ok")).result,
    }[step](calibrated)
    want = {p.track_id: (p.reprojection_error_px, p.track_length, True) for p in parsed.points}
    assert {p.track_id: (p.reprojection_error_px, p.track_length, p.uncertainty.calibrated) for p in out.points} == want
    before, after = measured_point_quality(parsed.points, parsed.camera_poses), measured_point_quality(out.points, out.camera_poses)
    assert after == pytest.approx(before)  # pixels, degrees and counts do not depend on frame or scale


def test_each_surface_and_the_world_carry_the_measured_values(parsed, world):
    planes = _planes(world)
    assert len(planes) == 7
    centres = dict(enumerate(_CAMS, 1))
    floor = next(world.geometries[g] for g in planes if world.geometries[g].bounds_max.y < 0.01)
    ids = [i for i, p in enumerate(_two_room_scene().points, 1) if abs(p.position[1]) < 1e-9]
    q = planes[floor.id]
    points = {int(p.track_id): p.position for p in parsed.points}
    assert q["points_count"] == len(ids)
    angles = [max(_angle(points[i], centres[a], centres[b]) for a in _track(i) for b in _track(i) if a < b) for i in ids]
    assert q["triangulation_angle_median_deg"] == pytest.approx(median(angles), abs=1e-6)
    assert q["reprojection_error_median_px"] == pytest.approx(median(_error(i) for i in ids if _error(i) >= 0))
    whole = world.metadata["reconstruction_quality"]
    n = len(points)
    assert (whole["points_count"], whole["reprojection_error_measured_count"], whole["track_measured_count"]) == (n, n - n // 10, n)
    every = [max(_angle(points[i], centres[a], centres[b]) for a in _track(i) for b in _track(i) if a < b) for i in points]
    assert whole["triangulation_angle_median_deg"] == pytest.approx(median(every), abs=1e-6)
    assert whole["reprojection_error_median_px"] == pytest.approx(median(_error(i) for i in points if _error(i) >= 0))


def test_values_survive_serialization_the_store_and_versioning(tmp_path, world):
    planes, whole = _planes(world), world.metadata["reconstruction_quality"]
    assert _planes(WorldIR.from_json(world.to_json())) == planes
    store = WorldStore(tmp_path)
    store.save_version(world, parent=None, version_id="v1")
    changed = copy.deepcopy(world)
    gid = sorted(planes)[0]
    changed.geometries[gid].quality_metrics["reconstruction_quality"]["reprojection_error_median_px"] = 9.0
    v2 = store.save_version(changed, parent="v1", version_id="v2")
    assert v2.changed_geometry_ids == [gid]  # a quality-only change is a change
    assert diff_worlds(world, changed).categories()["uncertainty"] == 1
    reopened = WorldStore(tmp_path)
    assert _planes(reopened.load_version("v1")) == planes
    assert reopened.load_version("v1").metadata["reconstruction_quality"] == whole
    assert _planes(reopened.load_version("v2"))[gid]["reprojection_error_median_px"] == 9.0
    summary = quality_summary(reopened.load_version("v1"))
    assert summary["reconstruction_quality"] == whole
    assert {g["id"]: g["reconstruction_quality"] for e in summary["entities"].values() for g in e["geometry"]
            if g["reconstruction_quality"]} == planes


def test_adoption_into_another_gauge_leaves_pixels_and_degrees_alone(world):
    qm = next(g.quality_metrics for g in world.geometries.values() if g.id in _planes(world))
    sim = Similarity(scale=2.5, rotation=np.eye(3), translation=np.array([1.0, 2.0, 3.0]))
    assert transform_quality_metrics(qm, sim, "y", where="g", report=TransformReport()) == qm


def test_nothing_measured_is_absent_not_zero():
    result = _two_room_scene()  # a backend that records no errors and no tracks
    result.camera_poses.extend(_parsed().camera_poses)
    world, _ = compile_reconstruction_to_world(result, CompileOptions(seed=42))
    assert "reconstruction_quality" not in world.metadata and not _planes(world)
    assert quality_summary(world)["reconstruction_quality"] is None


def test_partly_measured_reports_none_for_the_missing_quantity(parsed):
    dense = ReconstructedPoint((0.0, 0.0, 0.0), "dense:0", ["ev-1", "ev-2", "ev-3"])
    uncomputed = next(p for p in parsed.points if p.reprojection_error_px is None)
    q = measured_point_quality([dense, uncomputed], parsed.camera_poses)
    assert q["points_count"] == 2 and q["reprojection_error_measured_count"] == 0
    assert q["reprojection_error_median_px"] is None and q["reprojection_error_p95_px"] is None
    # the dense point cites three photographs but was never triangulated from a track: no angle is made up for it
    assert q["track_measured_count"] == q["triangulation_angle_measured_count"] == 1
