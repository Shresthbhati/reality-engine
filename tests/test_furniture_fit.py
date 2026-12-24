"""GM04: a multi-photo object whose 3D points fit a furniture template gets that shape; anything else keeps its box."""

from __future__ import annotations

import numpy as np
import pytest
from perception.architecture.furniture_fit import attach_furniture_fits

from provenance import Provenance
from world_ir import Entity, EntityType, Geometry, GeometryType, Vector3, WorldIR
from world_ir.artifact_store import MemoryArtifactStore
from world_ir.geometry_data import OBSERVED_POINTS, MeshData, PointCloudData
from world_ir.validation import validate_world_ir

rng = np.random.default_rng(4)


def _table_points(n=600):
    """A 1.2 x 0.8 x 0.75 m table in a local frame (x, y in plan, z up): top plus four 5 cm legs."""
    top = np.column_stack([rng.uniform(0, 1.2, n), rng.uniform(0, 0.8, n), np.full(n, 0.75)])
    legs = []
    for x0, y0 in ((0, 0), (1.15, 0), (0, 0.75), (1.15, 0.75)):
        side = np.column_stack([rng.uniform(x0, x0 + 0.05, n // 4), np.full(n // 4, y0 if y0 == 0 else 0.8),
                                rng.uniform(0, 0.70, n // 4)])
        legs.append(side)
    return np.vstack([top, *legs]) + rng.normal(0, 0.005, (n + 4 * (n // 4), 3))


def _place(local, up="y", turn_deg=30.0):
    """Turn the local frame in plan, move it, and express it in a Y-up or Z-up world."""
    t = np.radians(turn_deg)
    a = local[:, 0] * np.cos(t) - local[:, 1] * np.sin(t) + 2.0
    b = local[:, 0] * np.sin(t) + local[:, 1] * np.cos(t) - 1.0
    h = local[:, 2]
    return np.column_stack([a, h, -b] if up == "y" else [a, b, h])


def _world(points, label="dining table", up="y", scale="metric"):
    store = MemoryArtifactStore()
    cloud = PointCloudData(points=tuple(map(tuple, points.tolist())))
    uri, digest = store.put(cloud.to_bytes())
    geom = Geometry(id="geom-obj", type=GeometryType.BOX, bounds_min=Vector3(*points.min(0).tolist()),
                    bounds_max=Vector3(*points.max(0).tolist()), provenance=Provenance.INFERRED, confidence=0.8,
                    data_uri=uri, data_hash=digest, vertex_count=len(points),
                    quality_metrics={"payload_role": OBSERVED_POINTS})
    world = WorldIR(id="w", name="w")
    world.geometries[geom.id] = geom
    world.entities["obj"] = Entity(id="obj", name=label, type=EntityType.UNKNOWN, semantic_labels=[label],
                                   geometry_ids=[geom.id], provenance=Provenance.INFERRED, confidence=0.8)
    world.metadata["scale"] = {"state": scale}
    if up == "z":
        world.metadata["compiled_from"] = {"up": [0.0, 0.0, 1.0]}
    return world, store


@pytest.mark.parametrize("up", ["y", "z"])
def test_table_points_become_a_five_part_mesh(up):
    points = _place(_table_points(), up)
    world, store = _world(points, up=up)
    report = attach_furniture_fits(world, artifact_store=store)
    entity = world.entities["obj"]
    fit = entity.custom_properties["furniture_fit"]
    assert fit["status"] == "fitted" and fit["template"] == "table" and fit["parts"] == ["top", "leg_fl", "leg_fr", "leg_bl", "leg_br"]
    assert fit["rms_residual_m"] < 0.03
    assert report["fitted"] == 1 and world.metadata["furniture_fit"] == report

    mesh_geom = world.geometries[entity.geometry_ids[0]]        # exporters take the first: the shape
    assert entity.geometry_ids[1] == "geom-obj"                 # the measured box and its points stay beside it
    assert world.geometries["geom-obj"].type is GeometryType.BOX
    assert mesh_geom.type is GeometryType.MESH and mesh_geom.provenance is Provenance.ESTIMATED
    mesh = MeshData.from_bytes(store.get(mesh_geom.data_uri))
    assert len(mesh.faces) == 5 * 12
    v = np.asarray(mesh.vertices)
    assert np.allclose(v.min(0), points.min(0), atol=0.05) and np.allclose(v.max(0), points.max(0), atol=0.05)
    assert not [i for i in validate_world_ir(world).issues if i.severity.value == "error"]


def test_a_random_blob_keeps_its_box():
    blob = _place(rng.uniform((0, 0, 0), (1.2, 0.8, 0.75), (1500, 3)))
    world, store = _world(blob)
    attach_furniture_fits(world, artifact_store=store)
    entity = world.entities["obj"]
    assert entity.geometry_ids == ["geom-obj"] and list(world.geometries) == ["geom-obj"]
    assert entity.custom_properties["furniture_fit"]["status"] == "refused"
    assert "rms" in entity.custom_properties["furniture_fit"]["reason"]


def test_too_few_points_is_refused():
    world, store = _world(_place(_table_points(40)))
    attach_furniture_fits(world, artifact_store=store)
    assert world.entities["obj"].custom_properties["furniture_fit"]["status"] == "refused"
    assert world.entities["obj"].geometry_ids == ["geom-obj"]


@pytest.mark.parametrize("label", ["potted plant", "tablet", "furniture_candidate"])
def test_things_without_a_template_or_from_one_photo_are_left_alone(label):
    world, store = _world(_place(_table_points()), label=label)
    attach_furniture_fits(world, artifact_store=store)
    assert world.entities["obj"].geometry_ids == ["geom-obj"]
    assert "furniture_fit" not in world.entities["obj"].custom_properties


def test_a_world_without_metres_is_not_judged_by_metre_limits():
    world, store = _world(_place(_table_points()), scale="relative")
    report = attach_furniture_fits(world, artifact_store=store)
    assert report["available"] is False and "scale" in report["reason"]
    assert world.entities["obj"].geometry_ids == ["geom-obj"]


def test_a_broken_point_file_is_recorded_and_never_raises():
    world, store = _world(_place(_table_points()))
    world.geometries["geom-obj"].data_uri = "artifact://sha256/" + "0" * 64
    report = attach_furniture_fits(world, artifact_store=store)
    assert world.entities["obj"].custom_properties["furniture_fit"]["status"] == "error"
    assert report["errors"] == 1
