"""Unit tests for world_ir.plane_integration.

Covers: valid plane -> WorldIR entity with correct fields, zero-inlier plane
rejected, SfM gauge units preserved, confidence=None when unmeasured.
"""

from __future__ import annotations

import numpy as np

from reconstruction.plane_detection import MeshPlaneFit, PlaneDetectionResult
from world_ir import WorldIR
from world_ir.plane_integration import promote_planes_to_worldir, validate_planes
from world_ir.schema_v1 import (
    EntityType,
    GeometryType,
    Provenance,
)


def _make_plane(plane_id="plane-000", inliers=8, label="wall"):
    return MeshPlaneFit(
        plane_id=plane_id,
        normal=(1.0, 0.0, 0.0),
        d=0.0,
        inlier_face_ids=list(range(inliers)),
        inlier_vertex_ids=list(range(inliers * 3)),
        face_inlier_count=inliers,
        vertex_inlier_count=inliers * 3,
        coverage_fraction=0.5,
        rms_distance=0.01,
        bounds_min=(0.0, 0.0, 0.0),
        bounds_max=(1.0, 1.0, 1.0),
        centroid=(0.5, 0.5, 0.5),
        area_estimate_gauge2=1.0,
    )


def _make_result(planes):
    return PlaneDetectionResult(
        planes=planes,
        unassigned_face_count=0,
        total_faces=100,
        total_vertices=200,
    )


def _box_vertices_faces():
    """A simple box mesh: 6 faces, 8 vertices."""
    verts = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ], dtype=float)
    faces = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [0, 3, 7], [0, 7, 4],
        [1, 2, 6], [1, 6, 5],
    ], dtype=np.int64)
    return verts, faces


def test_valid_plane_promotes_with_correct_fields():
    world = WorldIR()
    result = _make_result([_make_plane(inliers=8)])
    verts, faces = _box_vertices_faces()
    ids = promote_planes_to_worldir(world, result, verts, faces)
    assert len(ids) == 1
    eid = ids[0]
    entity = world.entities[eid]
    assert entity.provenance is Provenance.ESTIMATED
    assert entity.confidence is None
    assert entity.type == EntityType.WALL
    gid = entity.geometry_ids[0]
    geom = world.geometries[gid]
    assert geom.type is GeometryType.PLANE
    assert geom.provenance is Provenance.ESTIMATED
    assert geom.confidence is None
    assert geom.units == ""
    assert geom.metric_status == "relative"


def test_zero_inlier_plane_is_rejected():
    world = WorldIR()
    zero_plane = _make_plane(plane_id="plane-zero", inliers=0)
    result = _make_result([zero_plane])
    verts, faces = _box_vertices_faces()
    ids = promote_planes_to_worldir(world, result, verts, faces)
    assert ids == []
    assert len(world.entities) == 0


def test_sfm_gauge_units_preserved():
    world = WorldIR()
    result = _make_result([_make_plane()])
    verts, faces = _box_vertices_faces()
    promote_planes_to_worldir(world, result, verts, faces)
    geom = next(iter(world.geometries.values()))
    assert geom.units == ""
    assert geom.metric_status == "relative"
    entity = next(iter(world.entities.values()))
    assert entity.custom_properties["scale_state"] == "SFM_GAUGE"
    assert entity.custom_properties["units"] == "sfm_gauge"


def test_confidence_none_when_unmeasured():
    world = WorldIR()
    result = _make_result([_make_plane()])
    verts, faces = _box_vertices_faces()
    promote_planes_to_worldir(world, result, verts, faces)
    entity = next(iter(world.entities.values()))
    assert entity.confidence is None
    geom = next(iter(world.geometries.values()))
    assert geom.confidence is None


def test_multiple_planes_all_promoted():
    world = WorldIR()
    result = _make_result([
        _make_plane(plane_id="plane-000", inliers=8, label="wall"),
        _make_plane(plane_id="plane-001", inliers=10, label="floor"),
        _make_plane(plane_id="plane-002", inliers=6, label="ceiling"),
    ])
    verts, faces = _box_vertices_faces()
    ids = promote_planes_to_worldir(world, result, verts, faces)
    assert len(ids) == 3
    assert set(world.entities) == {"plane-000", "plane-001", "plane-002"}


def test_validate_planes_flags_zero_inliers():
    zero = _make_plane(plane_id="plane-zero", inliers=0)
    valid = _make_plane(plane_id="plane-ok", inliers=8)
    degenerate = MeshPlaneFit(
        plane_id="plane-deg",
        normal=(1.0, 0.0, 0.0),
        d=0.0,
        inlier_face_ids=list(range(8)),
        inlier_vertex_ids=[0, 1],
        face_inlier_count=8,
        vertex_inlier_count=2,
        coverage_fraction=0.5,
        rms_distance=0.01,
        bounds_min=(0.0, 0.0, 0.0),
        bounds_max=(1.0, 1.0, 1.0),
        centroid=(0.5, 0.5, 0.5),
        area_estimate_gauge2=1.0,
    )
    result = _make_result([zero, valid, degenerate])
    reasons = validate_planes(result)
    assert any("plane-zero" in r and "zero inlier" in r for r in reasons)
    assert any("plane-deg" in r for r in reasons)
    assert not any("plane-ok" in r for r in reasons)
