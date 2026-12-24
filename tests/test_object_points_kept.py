"""A multi-photo object keeps the 3D points it was lifted from (card GM04 needs them), and keeping them changes no export:
the points are what was observed, not the object's surface, so the declared box stays its shape everywhere."""
from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pytest

from perception.depth.interface import DepthMap
from tests.test_mapping_spine_perception import _FakeDetector, _empty_world, synthetic_registered_result  # noqa: F401
from world_ir.artifact_store import MemoryArtifactStore
from world_ir.geometry_data import PointCloudData


class _Evidence:
    def __init__(self, eid):
        self.evidence_id = eid
        self.source_uri = f"file://{eid}.jpg"


@pytest.fixture
def promoted(synthetic_registered_result, monkeypatch):  # noqa: F811
    """One chair seen in two photos whose depths differ by 2 cm, so the merged (consensus) box is NOT the box of the points."""
    import perception.detection.maskrcnn_backend as mb
    from engine.pipeline import vertical_slice as vs

    result, _, maps = synthetic_registered_result
    result.camera_poses[1] = dataclasses.replace(result.camera_poses[1], position=(0.0, 0.0, 0.0))
    maps[1] = DepthMap(evidence_id="IMG_B", width=64, height=64, values=[[2.02] * 64 for _ in range(64)], unit="meters")
    store = MemoryArtifactStore()
    options = vs.VerticalSliceOptions(intrinsics=(64.0, 64.0, 32.0, 32.0), image_size=(64, 64), perception_model="fake",
                                      artifact_store=store)
    monkeypatch.setattr(mb, "MaskRCNNDetector", _FakeDetector)
    world = _empty_world()
    facts = vs._perception_stage(result, world, [_Evidence("IMG_A"), _Evidence("IMG_B")], maps, options)
    assert facts["status"] == "ran" and facts["candidates_merged"] == 1, facts
    (entity,) = world.entities.values()
    return world, entity, world.geometries[entity.geometry_ids[0]], store


def _without_points(world):
    bare = copy.deepcopy(world)
    for g in bare.geometries.values():
        g.data_uri, g.data_hash, g.quality_metrics = "", "", {}
    return bare


def test_a_multi_photo_object_keeps_its_points(promoted):
    _, _, geometry, store = promoted
    assert geometry.data_uri and geometry.data_hash == store.digest_of(geometry.data_uri)
    points = np.array(PointCloudData.from_bytes(store.get(geometry.data_uri)).points)
    assert len(points) == 2 * 24 * 24  # every masked pixel of both photos
    assert sorted({round(float(z), 3) for z in points[:, 2]}) == [2.0, 2.02]


def test_exports_are_the_same_with_and_without_the_points(promoted):
    from exporters.blender.exporter import export_to_blender_script
    from exporters.gltf.exporter import export_to_gltf_with_report
    from exporters.mesh.obj import export_to_obj
    from exporters.mesh.ply import export_to_ply
    from exporters.mesh.stl import export_to_stl
    from exporters.usd.exporter import export_to_usda

    world, entity, _, store = promoted
    bare = _without_points(world)
    gltf, report = export_to_gltf_with_report(world, store)
    assert report.entities_exported == (entity.id,)
    assert gltf == export_to_gltf_with_report(bare, store)[0]
    for export in (export_to_usda, export_to_blender_script, export_to_obj, export_to_ply, export_to_stl):
        assert export(world, store) == export(bare, store), export.__name__


def test_the_points_do_not_change_validation_or_footprint(promoted):
    from world_ir.spatial_geometry import footprint_of
    from world_ir.validation import validate_world_ir

    world, entity, _, store = promoted
    assert "geometry_payload_bounds_mismatch" not in [i.code for i in validate_world_ir(world, artifact_store=store).issues]
    assert footprint_of(world, entity, 1, store) == footprint_of(world, entity, 1)


def test_version_reports_do_not_spend_their_point_budget_on_objects(promoted):
    from engine.pipeline import world_delta
    from world_ir import EntityType

    world, entity, _, store = promoted
    entity.type = EntityType.FURNITURE  # what the open-vocabulary path assigns; "unknown" entities are never reported
    kw = dict(registered_ids=[], input_ids=[], level=2, model_state="PARTIAL", points=0, camera_poses=[], world=world)
    assert world_delta.snapshot(**kw, artifact_store=store) == world_delta.snapshot(**kw, artifact_store=None)


@pytest.mark.parametrize("scale", [1.0, 1.5])
def test_adoption_moves_the_points_and_keeps_the_box(promoted, scale):
    from apps.api.adoption_registration import reframe_candidate

    world, entity, geometry, store = promoted
    before = np.array(PointCloudData.from_bytes(store.get(geometry.data_uri)).points)
    m = np.eye(4)  # a quarter turn about up, a scale and a shift
    m[:3, :3] = scale * np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    m[:3, 3] = [1.0, 2.0, 3.0]
    corners = np.array([[geometry.bounds_min.x, geometry.bounds_min.y, geometry.bounds_min.z],
                        [geometry.bounds_max.x, geometry.bounds_max.y, geometry.bounds_max.z]]) @ m[:3, :3].T + m[:3, 3]

    moved = reframe_candidate(copy.deepcopy(world), m, store)
    g = moved.geometries[geometry.id]

    after = np.array(PointCloudData.from_bytes(store.get(g.data_uri)).points)
    assert np.allclose(after, before @ m[:3, :3].T + m[:3, 3], atol=1e-5)
    assert g.data_hash == store.digest_of(g.data_uri)
    assert np.allclose([g.bounds_min.x, g.bounds_min.y, g.bounds_min.z], corners.min(axis=0))
    assert np.allclose([g.bounds_max.x, g.bounds_max.y, g.bounds_max.z], corners.max(axis=0))


def test_calibrating_a_world_moves_the_points_with_their_box():
    from engine.multiengine.world_scale import CalibrationRefused, apply_calibration
    from tests.test_world_scale import _cal
    from world_ir import Geometry, GeometryType, Vector3, WorldIR
    from world_ir.geometry_data import OBSERVED_POINTS

    store = MemoryArtifactStore()
    points = [(0.0, 0.0, 0.0), (1.0, 2.0, 3.0)]
    uri, digest = store.put(PointCloudData(points=tuple(points)).to_bytes())
    world = WorldIR(id="w", name="w")
    world.geometries["g"] = Geometry(id="g", type=GeometryType.BOX, bounds_min=Vector3(0, 0, 0), bounds_max=Vector3(1, 2, 3),
                                     data_uri=uri, data_hash=digest, quality_metrics={"payload_role": OBSERVED_POINTS})
    calibration = _cal("points")  # scales, turns and shifts

    scaled, _ = apply_calibration(world, calibration, parent_version="v0", artifacts=store)
    g = scaled.geometries["g"]
    moved = PointCloudData.from_bytes(store.get(g.data_uri)).points
    assert np.allclose(moved, calibration.transform.apply(np.array(points)))
    assert g.data_hash == store.digest_of(g.data_uri)
    assert g.quality_metrics["pre_calibration"]["data_uri"] == uri
    assert g.quality_metrics["payload_role"] == OBSERVED_POINTS
    with pytest.raises(CalibrationRefused):  # no store: refuse rather than leave the points in the old units
        apply_calibration(world, calibration, parent_version="v0")
