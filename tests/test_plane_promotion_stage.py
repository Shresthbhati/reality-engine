"""The job's plane promotion really runs: it was dead code (undefined ``np`` swallowed by ``except: pass``)."""

from __future__ import annotations

from engine.pipeline.plane_promotion import promote_mesh_planes
from world_ir.artifact_store import FileArtifactStore
from world_ir.geometry_data import MeshData
from world_ir.schema_v1 import Geometry, GeometryType
from world_ir.world_v1 import WorldIR


def _floor_mesh(n: int = 30) -> MeshData:
    verts = [(x / n, y / n, 0.0) for y in range(n + 1) for x in range(n + 1)]
    faces = []
    for y in range(n):
        for x in range(n):
            a = y * (n + 1) + x
            faces += [(a, a + 1, a + n + 2), (a, a + n + 2, a + n + 1)]
    return MeshData(vertices=verts, faces=faces)


def test_flat_mesh_yields_one_plane_entity(tmp_path):
    store = FileArtifactStore(tmp_path)
    uri, digest = store.put(_floor_mesh().to_bytes())
    world = WorldIR(id="w", name="w")
    world.geometries["g"] = Geometry(id="g", type=GeometryType.MESH, data_uri=uri, data_hash=digest)

    ids = promote_mesh_planes(world, store)

    assert len(ids) == 1
    assert world.entities[ids[0]].custom_properties["scale_state"] == "SFM_GAUGE"
    assert world.entities[ids[0]].confidence is None


def test_world_without_mesh_is_untouched(tmp_path):
    world = WorldIR(id="w", name="w")
    assert promote_mesh_planes(world, FileArtifactStore(tmp_path)) == []
    assert not world.entities
