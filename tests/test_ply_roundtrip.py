"""PLY <-> WorldIR round-trip tests.

Covers export (WorldIR -> PLY, binary and ASCII) and import (PLY -> WorldIR),
geometry/colour preservation, export determinism/reproducibility, and
explicit rejection of files with no geometry. PLY states no length unit or
frame in the file itself (see exporters/report.py FORMAT_FIDELITY row "ply");
that gap is documented in docs/CAPABILITY_MATRIX.md.
"""

from __future__ import annotations

import pytest

from exporters.mesh.ply import export_to_ply, import_ply_to_world
from world_ir.artifact_store import MemoryArtifactStore
from world_ir.geometry_data import MeshData
from world_ir.schema_v1 import (
    Entity,
    EntityType,
    Geometry,
    GeometryType,
    Material,
    Provenance,
    Vector3,
)
from world_ir.world_v1 import WorldIR


def _box_world(store: MemoryArtifactStore) -> WorldIR:
    world = WorldIR(id="w-ply-rt")
    verts = [
        (0, 0, 0), (2, 0, 0), (2, 3, 0), (0, 3, 0),
        (0, 0, 1), (2, 0, 1), (2, 3, 1), (0, 3, 1),
    ]
    faces = [
        (0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
        (0, 3, 7), (0, 7, 4), (1, 2, 6), (1, 6, 5),
    ]
    mesh = MeshData.from_arrays(verts, faces)
    uri, h = store.put(mesh.to_bytes())
    g = Geometry(
        id="g-box", type=GeometryType.MESH, vertex_count=8, triangle_count=12,
        bounds_min=Vector3(0, 0, 0), bounds_max=Vector3(2, 3, 1),
        data_uri=uri, data_hash=h, provenance=Provenance.OBSERVED,
    )
    world.geometries["g-box"] = g
    mat = Material(id="m-grey", name="grey", color_rgb=(0.8, 0.8, 0.8), provenance=Provenance.OBSERVED)
    world.materials["m-grey"] = mat
    world.entities["box-1"] = Entity(
        id="box-1", name="box-1", type=EntityType.STRUCTURE,
        geometry_ids=["g-box"], material_ids=["m-grey"], provenance=Provenance.OBSERVED,
        transform={"position": {"x": 1.0, "y": 1.5, "z": 0.5}},
        custom_properties={},
    )
    return world


def _check_roundtrip(imported: WorldIR) -> None:
    assert "ply-mesh" in imported.entities
    ent = imported.entities["ply-mesh"]
    geom = imported.geometries[ent.geometry_ids[0]]
    assert geom.type == GeometryType.MESH
    assert geom.vertex_count == 8
    assert geom.triangle_count == 12
    assert geom.bounds_min is not None and geom.bounds_max is not None
    assert abs(geom.bounds_max.x - 2.0) < 1e-6
    assert abs(geom.bounds_max.y - 3.0) < 1e-6
    assert abs(geom.bounds_max.z - 1.0) < 1e-6


def test_ply_binary_roundtrip_preserves_geometry_and_colour():
    store = MemoryArtifactStore()
    world = _box_world(store)
    data = export_to_ply(world, store, binary=True)
    assert data.startswith(b"ply\n") and b"format binary_little_endian" in data
    imported = import_ply_to_world(data, artifact_store=MemoryArtifactStore())
    _check_roundtrip(imported)
    ent = imported.entities["ply-mesh"]
    assert ent.custom_properties.get("vertex_colour_uniform") is True
    if ent.material_ids:
        mat = imported.materials[ent.material_ids[0]]
        assert all(abs(c - 0.8) < 1e-6 for c in mat.color_rgb)


def test_ply_ascii_roundtrip_preserves_geometry():
    store = MemoryArtifactStore()
    world = _box_world(store)
    data = export_to_ply(world, store, binary=False)
    assert data.startswith(b"ply\n") and b"format ascii" in data
    imported = import_ply_to_world(data, artifact_store=MemoryArtifactStore())
    _check_roundtrip(imported)


def test_ply_export_is_byte_deterministic():
    store = MemoryArtifactStore()
    world = _box_world(store)
    a = export_to_ply(world, store, binary=True)
    b = export_to_ply(world, store, binary=True)
    assert a == b  # same world + same store -> byte-identical export


def test_ply_rejects_file_without_geometry():
    with pytest.raises(ValueError, match="no vertex element"):
        import_ply_to_world(b"ply\nformat ascii 1.0\ncomment empty\nend_header\n", artifact_store=MemoryArtifactStore())
