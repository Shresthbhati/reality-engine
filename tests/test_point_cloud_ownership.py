"""A dense or fused cloud must have an owner, or every job that makes one is graded partial."""

from engine.pipeline.vertical_slice import _own_point_clouds
from world_ir import Geometry, GeometryType, Vector3, WorldIR
from world_ir.validation import validate_world_ir


def test_each_unowned_cloud_gets_its_own_owner_entity():
    world = WorldIR()
    world.geometries["geom-dense"] = Geometry(id="geom-dense", type=GeometryType.POINTCLOUD)
    world.geometries["geom-other"] = Geometry(id="geom-other", type=GeometryType.POINTCLOUD)
    _own_point_clouds(world)
    _own_point_clouds(world)
    assert [e.geometry_ids for e in world.entities.values()] == [["geom-dense"], ["geom-other"]]
    assert not [i for i in validate_world_ir(world).warnings if i.code == "geometry_orphan"]


def test_overlapping_clouds_are_not_reported_as_duplicate_entities():
    world = WorldIR()
    for gid in ("geom-a", "geom-b"):
        world.geometries[gid] = Geometry(id=gid, type=GeometryType.POINTCLOUD,
                                         bounds_min=Vector3(0, 0, 0), bounds_max=Vector3(1, 1, 1))
    _own_point_clouds(world)
    assert not validate_world_ir(world).errors


def test_sparse_points_are_saved_in_sfm_units_and_owned_when_scale_is_unknown(tmp_path):
    from types import SimpleNamespace as NS

    from engine.pipeline.vertical_slice import _persist_sparse_cloud
    from world_ir.artifact_store import FileArtifactStore

    store = FileArtifactStore(tmp_path)
    points = [NS(position=(0.0, 1.0, 2.0), track_id="7", source_evidence_ids=["ev-a"]),
              NS(position=(3.0, 1.0, 0.0), track_id="depth-1", source_evidence_ids=["ev-b"]),
              NS(position=(1.0, 1.0, 1.0), track_id="plane_sweep:v:0", source_evidence_ids=["ev-c"])]
    world = WorldIR()
    _persist_sparse_cloud(NS(points=points), world, NS(artifact_store=store), "relative")
    _own_point_clouds(world)
    cloud = world.geometries["geom-sparse-pointcloud"]
    assert (cloud.vertex_count, cloud.units, cloud.metric_status, cloud.evidence_ids) == (1, "sfm_units", "relative", ["ev-a"])
    assert store.get(cloud.data_uri).startswith(b"RESPC001")
    assert "geom-sparse-pointcloud" in world.entities["entity-geom-sparse-pointcloud"].geometry_ids
    assert not validate_world_ir(world).errors


def test_points_already_stored_by_a_plane_are_not_saved_a_second_time(tmp_path):
    """A fully planar capture: the plane's inlier payload IS the sparse cloud, byte for byte."""
    from types import SimpleNamespace as NS

    from engine.pipeline.vertical_slice import _persist_sparse_cloud
    from world_ir.artifact_store import FileArtifactStore
    from world_ir.geometry_data import PointCloudData

    store = FileArtifactStore(tmp_path)
    positions = [(0.0, 1.0, 2.0), (3.0, 1.0, 0.0)]
    uri, digest = store.put(PointCloudData.from_positions(positions).to_bytes())
    world = WorldIR()
    world.geometries["geom-plane"] = Geometry(id="geom-plane", type=GeometryType.PLANE, data_uri=uri, data_hash=digest)
    points = [NS(position=p, track_id=str(i), source_evidence_ids=["ev-a"]) for i, p in enumerate(positions)]
    _persist_sparse_cloud(NS(points=points), world, NS(artifact_store=store), "relative")
    assert list(world.geometries) == ["geom-plane"]
