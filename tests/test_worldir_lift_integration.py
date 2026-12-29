"""Unit tests for world_ir.lift_integration.

Covers: valid lift -> WorldIR entity, SCALE_REFUSED -> rejected,
scale state propagated correctly.
"""

from __future__ import annotations

from engine.math import Quat, Vec3
from reconstruction.lifting.lift_harness import EntityHypothesis
from reconstruction.lifting.scale_safety import ScaleStateClass, ViewVerdict
from world_ir import WorldIR
from world_ir.camera import CameraExtrinsics, CameraIntrinsics, PinholeCamera
from world_ir.lift_integration import promote_lift_to_worldir, promote_lifts_to_worldir
from world_ir.schema_v1 import (
    EntityType,
    GeometryType,
    Provenance,
)

W, H, F = 800, 600, 800.0
CX, CY = W / 2.0, H / 2.0


def _camera():
    return PinholeCamera(
        CameraIntrinsics(fx=F, fy=F, cx=CX, cy=CY, width=W, height=H),
        CameraExtrinsics(Vec3(0.0, 0.0, 0.0), Quat.identity()),
    )


def _verdict(liftable=True, rejection_reason=None,
             scale_state_class=ScaleStateClass.RELATIVE.value,
             scale_state="SFM_ALIGNED_UNMETRIC"):
    return ViewVerdict(
        source_id="synth.png",
        liftable=liftable,
        rejection_reason=rejection_reason,
        scale_state_class=scale_state_class,
        scale_state=scale_state,
        scale_units="COLMAP_SFM_UNITS",
        is_physically_metric=False,
        points_aligned=20,
        held_out_rel_rmse=None,
        depth_valid=True,
        depth_error=None,
        scale_class="relative",
        scale_reason=None,
        alignment=None,
    )


def _hypothesis(entity_id="ent-1", class_name="chair", is_refused=False,
                scale_units="COLMAP_SFM_UNITS", is_physically_metric=False,
                point_count=20, position=(1.0, 2.0, 3.0),
                dimensions=(0.5, 0.5, 0.8)):
    return EntityHypothesis(
        entity_id=entity_id,
        class_name=class_name,
        position=position,
        dimensions=dimensions,
        orientation=(1.0, 0.0, 0.0, 0.0),
        provenance="ESTIMATED",
        confidence=None,
        scale_units=scale_units,
        is_physically_metric=is_physically_metric,
        source_id="synth.png",
        point_count=point_count,
        is_refused=is_refused,
        rejection_reason=None,
    )


def test_valid_lift_promotes_with_correct_fields():
    world = WorldIR()
    hypothesis = _hypothesis(entity_id="ent-1", class_name="chair")
    verdict = _verdict()
    eid = promote_lift_to_worldir(world, hypothesis, verdict)
    assert eid == "ent-1"
    entity = world.entities[eid]
    assert entity.provenance is Provenance.ESTIMATED
    assert entity.confidence is None
    assert entity.type == EntityType.FURNITURE
    gid = entity.geometry_ids[0]
    geom = world.geometries[gid]
    assert geom.type is GeometryType.BOX
    assert geom.provenance is Provenance.ESTIMATED
    assert geom.confidence is None
    assert geom.metric_status == "relative"
    assert entity.custom_properties["scale_state"] == ScaleStateClass.RELATIVE.value


def test_scale_refused_is_rejected():
    world = WorldIR()
    hypothesis = _hypothesis(entity_id="ent-1")
    verdict = _verdict(
        liftable=False,
        rejection_reason="SCALE_REFUSED: UNDECLARED_SCALE",
        scale_state_class=ScaleStateClass.UNKNOWN.value,
    )
    eid = promote_lift_to_worldir(world, hypothesis, verdict)
    assert eid is None
    assert len(world.entities) == 0


def test_depth_not_alignable_is_rejected():
    world = WorldIR()
    hypothesis = _hypothesis(entity_id="ent-1")
    verdict = _verdict(
        liftable=False,
        rejection_reason="DEPTH_NOT_ALIGNABLE: insufficient inliers",
        scale_state_class=ScaleStateClass.RELATIVE.value,
    )
    eid = promote_lift_to_worldir(world, hypothesis, verdict)
    assert eid is None
    assert len(world.entities) == 0


def test_scale_state_propagated_correctly():
    world = WorldIR()
    hypothesis = _hypothesis(entity_id="ent-1", class_name="wall",
                             position=(0.0, 0.0, 0.0),
                             dimensions=(5.0, 0.2, 3.0))
    verdict = _verdict(scale_state_class=ScaleStateClass.RELATIVE.value)
    eid = promote_lift_to_worldir(world, hypothesis, verdict)
    assert eid is not None
    entity = world.entities[eid]
    assert entity.custom_properties["scale_state"] == ScaleStateClass.RELATIVE.value
    assert entity.custom_properties["scale_units"] == "COLMAP_SFM_UNITS"
    assert entity.custom_properties["is_physically_metric"] is False
    assert entity.confidence is None


def test_metric_lift_gets_metric_status():
    world = WorldIR()
    hypothesis = _hypothesis(entity_id="ent-1", class_name="wall",
                             is_physically_metric=True, scale_units="m")
    verdict = _verdict(scale_state_class=ScaleStateClass.METRIC.value)
    eid = promote_lift_to_worldir(world, hypothesis, verdict)
    assert eid is not None
    geom = world.geometries[world.entities[eid].geometry_ids[0]]
    assert geom.metric_status == "metric"
    assert geom.units == "m"


def test_promote_lifts_to_worldir_filters_rejected():
    world = WorldIR()
    good = _hypothesis(entity_id="ent-good", class_name="wall")
    bad = _hypothesis(entity_id="ent-bad", class_name="chair")
    good_verdict = _verdict()
    bad_verdict = _verdict(
        liftable=False,
        rejection_reason="SCALE_REFUSED: UNDECLARED_SCALE",
        scale_state_class=ScaleStateClass.UNKNOWN.value,
    )
    ids = promote_lifts_to_worldir(world, (good, bad), (good_verdict, bad_verdict))
    assert ids == ["ent-good"]
    assert "ent-bad" not in world.entities
