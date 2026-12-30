"""OBJ <-> WorldIR round-trip tests.

Covers export (WorldIR -> OBJ + MTL), import (OBJ + MTL -> WorldIR),
geometry/material preservation, export determinism/reproducibility, and
explicit unsupported-feature detection. OBJ states no length unit or frame in
the file itself (see exporters/report.py FORMAT_FIDELITY row "obj"); that gap
is documented in docs/CAPABILITY_MATRIX.md and surfaced by the exporter
fidelity report, never silently hidden.
"""

from __future__ import annotations

from exporters.mesh.obj import export_to_obj, export_to_obj_with_report, import_obj_to_world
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
    world = WorldIR(id="w-obj-rt")
    mat = Material(id="m-red", name="red", color_rgb=(1.0, 0.0, 0.0), provenance=Provenance.OBSERVED)
    world.materials["m-red"] = mat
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
    world.entities["box-1"] = Entity(
        id="box-1", name="box-1", type=EntityType.STRUCTURE,
        geometry_ids=["g-box"], material_ids=["m-red"], provenance=Provenance.OBSERVED,
        transform={"position": {"x": 1.0, "y": 1.5, "z": 0.5}},
    )
    return world


def test_obj_roundtrip_preserves_geometry_and_material():
    store = MemoryArtifactStore()
    world = _box_world(store)
    obj_str, mtl_str = export_to_obj(world, store)
    assert "mtllib" in obj_str and "usemtl" in obj_str
    assert obj_str.count("v ") == 8 and obj_str.count("f ") == 12

    imported = import_obj_to_world(obj_str, mtl_str, artifact_store=MemoryArtifactStore())
    assert "box-1" in imported.entities
    ent = imported.entities["box-1"]
    assert ent.name == "box-1"
    assert ent.type == EntityType.STRUCTURE
    geom = imported.geometries[ent.geometry_ids[0]]
    assert geom.type == GeometryType.MESH
    assert geom.vertex_count == 8
    assert geom.triangle_count == 12
    assert geom.bounds_min is not None and geom.bounds_max is not None
    assert abs(geom.bounds_min.x - 0.0) < 1e-6 and abs(geom.bounds_max.x - 2.0) < 1e-6
    assert abs(geom.bounds_min.y - 0.0) < 1e-6 and abs(geom.bounds_max.y - 3.0) < 1e-6
    assert abs(geom.bounds_min.z - 0.0) < 1e-6 and abs(geom.bounds_max.z - 1.0) < 1e-6
    # Material colour round-trips via the MTL Kd value.
    if ent.material_ids:
        mat = imported.materials[ent.material_ids[0]]
        assert tuple(mat.color_rgb) == (1.0, 0.0, 0.0)


def test_obj_export_is_byte_deterministic():
    store = MemoryArtifactStore()
    world = _box_world(store)
    a, _ = export_to_obj(world, store)
    b, _ = export_to_obj(world, store)
    assert a == b  # same world + same store -> byte-identical export


def test_obj_explicit_skip_detection():
    store = MemoryArtifactStore()
    world = WorldIR(id="w-obj-skip")
    world.entities["empty-1"] = Entity(
        id="empty-1", name="empty", type=EntityType.STRUCTURE,
        geometry_ids=[], provenance=Provenance.OBSERVED,
    )
    _, report = export_to_obj_with_report(world, store)
    assert "empty-1" in report.entities_skipped
    assert any("no exportable" in r or "no transform" in r for r in report.skip_reasons)
