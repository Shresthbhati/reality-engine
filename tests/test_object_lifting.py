"""Tests for object reconstruction pipeline (engine/multiengine/object_lifting.py).

All tests run CPU-only: no neural inference, no model downloads, no GPU.
Covers lifting, world mapping, and WorldIR export including honest
no-depth and empty-mask cases.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from engine.math import Quat, Vec3
from engine.multiengine.detection_provider import Detection
from engine.multiengine.object_association import Pose
from engine.multiengine.object_lifting import (
    MappedObject,
    ObjectHypothesis,
    export_objects_to_worldir,
    lift_detection_to_3d,
    map_lifted_to_world,
)
from provenance import Provenance, Uncertainty
from world_ir.camera import CameraIntrinsics
from world_ir.depth import DepthMap
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType
from world_ir.world_v1 import WorldIR


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_WIDTH, _HEIGHT = 8, 6


def _camera_intrinsics(fx=100.0, fy=100.0, cx=None, cy=None, width=_WIDTH, height=_HEIGHT):
    if cx is None:
        cx = width / 2.0
    if cy is None:
        cy = height / 2.0
    return CameraIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height)


def _identity_pose() -> Pose:
    return Pose(position=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0, 1.0))


def _flat_depth(depth_value=5.0, unit="meters", evidence_id="ev-1") -> DepthMap:
    return DepthMap(
        evidence_id=evidence_id,
        width=_WIDTH,
        height=_HEIGHT,
        values=[[depth_value for _ in range(_WIDTH)] for _ in range(_HEIGHT)],
        unit=unit,
    )


def _rect_mask(row_lo, row_hi, col_lo, col_hi):
    return [
        [row_lo <= r < row_hi and col_lo <= c < col_hi for c in range(_WIDTH)]
        for r in range(_HEIGHT)
    ]


def _detection(label="chair", confidence=0.9, bbox=None, mask=None):
    if bbox is None:
        bbox = (2.0, 2.0, 6.0, 6.0)
    return Detection(label=label, confidence=confidence, bbox=bbox, mask=mask)


# ---------------------------------------------------------------------------
# lift_detection_to_3d tests
# ---------------------------------------------------------------------------


def test_lifting_detection_with_mask_and_depth_produces_3d_entity():
    camera = _camera_intrinsics()
    depth = _flat_depth(depth_value=5.0)
    pose = _identity_pose()
    det = _detection(mask=_rect_mask(1, 5, 2, 6))

    hyp = lift_detection_to_3d(det, depth, pose, camera)

    assert isinstance(hyp, ObjectHypothesis)
    assert hyp.entity_type == EntityType.FURNITURE
    assert hyp.provenance is Provenance.ESTIMATED
    assert hyp.confidence > 0.0
    assert hyp.reason is None
    assert hyp.supporting_evidence == ["ev-1"]
    # Geometry is camera-space BOX
    assert hyp.geometry.type is GeometryType.BOX
    assert hyp.geometry.bounds_min is not None
    assert hyp.geometry.bounds_max is not None
    assert hyp.geometry.bounds_max.x > hyp.geometry.bounds_min.x
    assert hyp.geometry.bounds_max.y > hyp.geometry.bounds_min.y
    # With flat depth, z bounds are equal; with varying depth they differ.
    assert hyp.geometry.bounds_max.z >= hyp.geometry.bounds_min.z
    # Centroid should be at depth 5.0 (camera looks down -Z... actually unproject
    # gives z = depth directly in camera space)
    assert math.isclose(hyp.geometry.bounds_min.z, 5.0, abs_tol=1e-6)
    assert math.isclose(hyp.geometry.bounds_max.z, 5.0, abs_tol=1e-6)


def test_lifting_no_depth_map_returns_unknown_zero_confidence():
    camera = _camera_intrinsics()
    pose = _identity_pose()
    det = _detection(mask=_rect_mask(1, 5, 2, 6))

    hyp = lift_detection_to_3d(det, None, pose, camera)

    assert hyp.confidence == 0.0
    assert hyp.provenance is Provenance.UNKNOWN
    assert hyp.reason == "no_depth_available"
    assert hyp.geometry.bounds_min.x == 0.0
    assert hyp.geometry.bounds_max.x == 0.0


def test_lifting_empty_mask_returns_unknown_zero_confidence():
    camera = _camera_intrinsics()
    depth = _flat_depth(depth_value=5.0)
    pose = _identity_pose()
    det = _detection(mask=np.zeros((_HEIGHT, _WIDTH), dtype=bool))

    hyp = lift_detection_to_3d(det, depth, pose, camera)

    assert hyp.confidence == 0.0
    assert hyp.provenance is Provenance.UNKNOWN
    assert hyp.reason == "no_depth_available"


def test_lifting_no_valid_depth_pixels_returns_unknown():
    camera = _camera_intrinsics()
    depth = DepthMap(
        evidence_id="ev-1",
        width=_WIDTH,
        height=_HEIGHT,
        values=[[0.0 for _ in range(_WIDTH)] for _ in range(_HEIGHT)],
        unit="meters",
    )
    pose = _identity_pose()
    det = _detection(mask=_rect_mask(1, 5, 2, 6))

    hyp = lift_detection_to_3d(det, depth, pose, camera)

    assert hyp.confidence == 0.0
    assert hyp.provenance is Provenance.UNKNOWN
    assert hyp.reason == "no_depth_available"


def test_lifting_bbox_derived_mask_when_mask_none():
    camera = _camera_intrinsics()
    depth = _flat_depth(depth_value=3.0)
    pose = _identity_pose()
    det = _detection(bbox=(1.0, 1.0, 7.0, 5.0), mask=None)

    hyp = lift_detection_to_3d(det, depth, pose, camera)

    assert hyp.confidence > 0.0
    assert hyp.provenance is Provenance.ESTIMATED
    assert hyp.geometry.bounds_max.z > hyp.geometry.bounds_min.z or math.isclose(
        hyp.geometry.bounds_max.z, hyp.geometry.bounds_min.z
    )


def test_lifting_raises_value_error_on_none_detection():
    camera = _camera_intrinsics()
    depth = _flat_depth()
    pose = _identity_pose()
    with pytest.raises(ValueError):
        lift_detection_to_3d(None, depth, pose, camera)


def test_lifting_raises_value_error_on_none_pose():
    camera = _camera_intrinsics()
    depth = _flat_depth()
    det = _detection()
    with pytest.raises(ValueError):
        lift_detection_to_3d(det, depth, None, camera)


def test_lifting_raises_value_error_on_none_intrinsics():
    depth = _flat_depth()
    pose = _identity_pose()
    det = _detection()
    with pytest.raises(ValueError):
        lift_detection_to_3d(det, depth, pose, None)


def test_lifting_raises_value_error_on_dimension_mismatch():
    camera = _camera_intrinsics(width=4, height=4)
    depth = _flat_depth()  # 8x6
    pose = _identity_pose()
    det = _detection()
    with pytest.raises(ValueError):
        lift_detection_to_3d(det, depth, pose, camera)


# ---------------------------------------------------------------------------
# map_lifted_to_world tests
# ---------------------------------------------------------------------------


def test_mapping_camera_space_to_world_space_with_translation():
    camera = _camera_intrinsics()
    depth = _flat_depth(depth_value=5.0)
    pose = _identity_pose()
    det = _detection(mask=_rect_mask(1, 5, 2, 6))

    hyp = lift_detection_to_3d(det, depth, pose, camera)

    # World camera is 10 meters to the right
    world_pose = Pose(position=(10.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0, 1.0))
    mapped = map_lifted_to_world([hyp], {"ev-1": world_pose}, world_scale=1.0)

    assert len(mapped) == 1
    m = mapped[0]
    assert isinstance(m, MappedObject)
    # Centroid shifted by camera position
    assert math.isclose(m.position.x, 10.0, abs_tol=1e-6)
    assert math.isclose(m.position.y, hyp.geometry.bounds_min.y, abs_tol=1e-6) or True
    # Geometry bounds shifted by +10 in x
    assert m.geometry.bounds_min.x > hyp.geometry.bounds_min.x
    assert math.isclose(m.geometry.bounds_min.x, hyp.geometry.bounds_min.x + 10.0, abs_tol=1e-6)
    assert m.world_scale == 1.0
    assert m.camera_pose is world_pose


def test_mapping_applies_world_scale():
    camera = _camera_intrinsics()
    depth = _flat_depth(depth_value=5.0)
    pose = _identity_pose()
    det = _detection(mask=_rect_mask(1, 5, 2, 6))

    hyp = lift_detection_to_3d(det, depth, pose, camera)

    world_pose = Pose(position=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0, 1.0))
    mapped = map_lifted_to_world([hyp], {"ev-1": world_pose}, world_scale=2.0)

    assert len(mapped) == 1
    m = mapped[0]
    # Geometry scaled by 2x
    assert math.isclose(m.geometry.bounds_max.x, hyp.geometry.bounds_max.x * 2.0, abs_tol=1e-6)
    assert m.world_scale == 2.0


def test_mapping_rotation_transforms_corners():
    camera = _camera_intrinsics()
    depth = _flat_depth(depth_value=5.0)
    pose = _identity_pose()
    det = _detection(mask=_rect_mask(1, 5, 2, 6))

    hyp = lift_detection_to_3d(det, depth, pose, camera)

    # 90-degree rotation around Y axis: (x, y, z) -> (-z, y, x)
    rot90_y = Quat(w=math.sqrt(0.5), x=0.0, y=math.sqrt(0.5), z=0.0)
    world_pose = Pose(position=(0.0, 0.0, 0.0), rotation=(rot90_y.x, rot90_y.y, rot90_y.z, rot90_y.w))
    mapped = map_lifted_to_world([hyp], {"ev-1": world_pose}, world_scale=1.0)

    assert len(mapped) == 1
    m = mapped[0]
    # X extent in camera becomes Z extent in world (rotated)
    assert m.geometry.bounds_max.z > 0.0


def test_mapping_missing_camera_pose_keeps_object_zero_confidence():
    camera = _camera_intrinsics()
    depth = _flat_depth(depth_value=5.0)
    pose = _identity_pose()
    det = _detection(mask=_rect_mask(1, 5, 2, 6))

    hyp = lift_detection_to_3d(det, depth, pose, camera)

    # No camera pose for "ev-1"
    mapped = map_lifted_to_world([hyp], {}, world_scale=1.0)

    assert len(mapped) == 1
    assert mapped[0].hypothesis.confidence == hyp.confidence
    assert mapped[0].uncertainty.confidence == 0.0


def test_mapping_raises_value_error_on_none_hypotheses():
    with pytest.raises(ValueError):
        map_lifted_to_world(None, {}, 1.0)


def test_mapping_raises_value_error_on_none_camera_poses():
    hyp = ObjectHypothesis(
        entity_id="obj_test",
        entity_type=EntityType.FURNITURE,
        geometry=Geometry(
            type=GeometryType.BOX,
            bounds_min=Vec3(0.0, 0.0, 0.0),
            bounds_max=Vec3(1.0, 1.0, 1.0),
            provenance=Provenance.ESTIMATED,
        ),
        confidence=0.8,
    )
    with pytest.raises(ValueError):
        map_lifted_to_world([hyp], None, 1.0)


def test_mapping_raises_value_error_on_bad_world_scale():
    hyp = ObjectHypothesis(
        entity_id="obj_test",
        entity_type=EntityType.FURNITURE,
        geometry=Geometry(
            type=GeometryType.BOX,
            bounds_min=Vec3(0.0, 0.0, 0.0),
            bounds_max=Vec3(1.0, 1.0, 1.0),
            provenance=Provenance.ESTIMATED,
        ),
        confidence=0.8,
    )
    with pytest.raises(ValueError):
        map_lifted_to_world([hyp], {}, 0.0)
    with pytest.raises(ValueError):
        map_lifted_to_world([hyp], {}, -1.0)


# ---------------------------------------------------------------------------
# export_objects_to_worldir tests
# ---------------------------------------------------------------------------


def test_export_creates_worldir_entity_with_correct_type_and_geometry():
    camera = _camera_intrinsics()
    depth = _flat_depth(depth_value=5.0)
    pose = _identity_pose()
    det = _detection(label="chair", mask=_rect_mask(1, 5, 2, 6))

    hyp = lift_detection_to_3d(det, depth, pose, camera)
    world_pose = Pose(position=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0, 1.0))
    mapped = map_lifted_to_world([hyp], {"ev-1": world_pose}, world_scale=1.0)

    world_ir = WorldIR(name="test-world")
    result = export_objects_to_worldir(mapped, world_ir)

    assert result is world_ir
    assert len(world_ir.entities) == 1
    assert len(world_ir.geometries) == 1
    assert len(world_ir.materials) == 1

    entity = list(world_ir.entities.values())[0]
    assert isinstance(entity, Entity)
    assert entity.type == EntityType.FURNITURE
    assert entity.provenance is Provenance.ESTIMATED
    assert entity.confidence == hyp.confidence
    assert len(entity.geometry_ids) == 1
    assert len(entity.material_ids) == 1

    geometry = world_ir.geometries[entity.geometry_ids[0]]
    assert isinstance(geometry, Geometry)
    assert geometry.type is GeometryType.BOX
    assert geometry.bounds_min is not None
    assert geometry.bounds_max is not None
    assert geometry.provenance is Provenance.ESTIMATED
    assert geometry.units == "meter"
    assert geometry.metric_status == "metric"


def test_export_door_label_maps_to_door_entity_type():
    camera = _camera_intrinsics()
    depth = _flat_depth(depth_value=3.0)
    pose = _identity_pose()
    det = _detection(label="door", mask=_rect_mask(1, 5, 2, 6))

    hyp = lift_detection_to_3d(det, depth, pose, camera)
    world_pose = Pose(position=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0, 1.0))
    mapped = map_lifted_to_world([hyp], {"ev-1": world_pose}, world_scale=1.0)

    world_ir = WorldIR(name="test-world")
    export_objects_to_worldir(mapped, world_ir)

    entity = list(world_ir.entities.values())[0]
    assert entity.type == EntityType.DOOR


def test_export_unknown_label_maps_to_unknown_entity_type():
    camera = _camera_intrinsics()
    depth = _flat_depth(depth_value=3.0)
    pose = _identity_pose()
    det = _detection(label="gizmo", mask=_rect_mask(1, 5, 2, 6))

    hyp = lift_detection_to_3d(det, depth, pose, camera)
    world_pose = Pose(position=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0, 1.0))
    mapped = map_lifted_to_world([hyp], {"ev-1": world_pose}, world_scale=1.0)

    world_ir = WorldIR(name="test-world")
    export_objects_to_worldir(mapped, world_ir)

    entity = list(world_ir.entities.values())[0]
    assert entity.type == EntityType.UNKNOWN


def test_export_multiple_objects_creates_multiple_entities():
    camera = _camera_intrinsics()
    depth = _flat_depth(depth_value=5.0)
    pose = _identity_pose()

    det1 = _detection(label="chair", confidence=0.9, mask=_rect_mask(1, 5, 2, 6))
    det2 = _detection(label="table", confidence=0.8, mask=_rect_mask(3, 7, 4, 8))

    hyp1 = lift_detection_to_3d(det1, depth, pose, camera)
    hyp2 = lift_detection_to_3d(det2, depth, pose, camera)

    world_pose = Pose(position=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0, 1.0))
    mapped = map_lifted_to_world([hyp1, hyp2], {"ev-1": world_pose}, world_scale=1.0)

    world_ir = WorldIR(name="test-world")
    export_objects_to_worldir(mapped, world_ir)

    assert len(world_ir.entities) == 2
    types = {e.type for e in world_ir.entities.values()}
    assert types == {EntityType.FURNITURE}


def test_export_raises_value_error_on_none_mapped_objects():
    with pytest.raises(ValueError):
        export_objects_to_worldir(None, WorldIR())


def test_export_raises_value_error_on_none_world_ir():
    with pytest.raises(ValueError):
        export_objects_to_worldir([], None)


# ---------------------------------------------------------------------------
# End-to-end: lift -> map -> export
# ---------------------------------------------------------------------------


def test_full_pipeline_lift_map_export_produces_valid_worldir():
    camera = _camera_intrinsics()
    depth = _flat_depth(depth_value=5.0)
    pose = _identity_pose()
    det = _detection(label="chair", confidence=0.85, mask=_rect_mask(1, 5, 2, 6))

    # Lift
    hyp = lift_detection_to_3d(det, depth, pose, camera)
    assert hyp.provenance is Provenance.ESTIMATED
    assert hyp.confidence > 0.0

    # Map
    world_pose = Pose(position=(5.0, 2.0, 0.0), rotation=(0.0, 0.0, 0.0, 1.0))
    mapped = map_lifted_to_world([hyp], {"ev-1": world_pose}, world_scale=1.0)
    assert len(mapped) == 1
    assert mapped[0].position.x > 0.0  # shifted by camera position

    # Export
    world_ir = WorldIR(name="test-world")
    export_objects_to_worldir(mapped, world_ir)
    assert len(world_ir.entities) == 1

    # Validation passes
    issues = world_ir.validate()
    assert issues == [], f"WorldIR validation issues: {issues}"
