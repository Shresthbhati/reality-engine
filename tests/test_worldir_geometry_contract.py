"""WorldIR canonical geometry contract + spatial-compiler boundary checks.

Contract under test (docs/WORLD_IR_IMPLEMENTATION.md): `world.geometries` is a dict keyed by geometry id,
entities reference it ONLY through `geometry_ids`, payloads live in an ArtifactStore behind `data_uri`, and
one entity may carry several representations. Every check below is deterministic and uses synthetic worlds
built in-memory; nothing here claims accuracy against ground truth.
"""

from __future__ import annotations

import json
import math

import pytest

from provenance import Provenance
from world_ir.artifact_store import MemoryArtifactStore
from world_ir.completeness import assess_world_completeness
from world_ir.geometry_data import MeshData, PointCloudData
from world_ir.geometry_quality import assess_geometry, assess_mesh
from world_ir.incremental import affected_by_geometry_change
from world_ir.representations import geometry_dependents, representations_of
from world_ir.schema_v1 import (
    Entity, EntityType, Geometry, GeometryType, Relationship, RelationshipKind, Vector3,
)
from world_ir.unknown_region import add_unknown_region, is_unknown_region
from world_ir.validation import validate_world_ir
from world_ir.world_v1 import WorldIR

Z_UP = {"compiled_from": {"up": [0, 0, 1]}}


def box(gid, lo, hi, **kw):
    return Geometry(id=gid, type=GeometryType.BOX, bounds_min=Vector3(*lo), bounds_max=Vector3(*hi),
                    provenance=Provenance.INFERRED, confidence=0.6, **kw)


def ent(eid, etype, gids=(), rels=(), **kw):
    return Entity(id=eid, type=etype, name=eid, geometry_ids=list(gids), relationships=list(rels),
                  provenance=Provenance.INFERRED, confidence=0.6, **kw)


def rel(kind, target):
    return Relationship(kind, target, 0.6, Provenance.INFERRED)


def codes(report):
    return {i.code for i in report.issues}


def world(**kw):
    w = WorldIR(id="w", metadata=dict(Z_UP))
    for g in kw.get("geoms", ()):
        w.geometries[g.id] = g
    for e in kw.get("ents", ()):
        w.entities[e.id] = e
    return w


def cube_mesh(**kw):
    v = [(x, y, z) for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)]
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
         (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return MeshData(vertices=v, faces=f, **kw)


def store_mesh(store, mesh, gid="gm", **kw):
    uri, digest = store.put(mesh.to_bytes())
    lo, hi = mesh.bounds()
    return Geometry(id=gid, type=GeometryType.MESH, data_uri=uri, data_hash=digest, vertex_count=len(mesh.vertices),
                    triangle_count=len(mesh.faces), bounds_min=Vector3(*lo), bounds_max=Vector3(*hi),
                    provenance=Provenance.INFERRED, confidence=0.6, **kw)


# ---------------------------------------------------------------- canonical contract / serialization

def test_empty_world_is_valid_and_roundtrips():
    w = WorldIR(id="empty")
    assert validate_world_ir(w).is_valid()
    assert w.compute_bounds() == (None, None)
    assert WorldIR.from_json(w.to_json()).to_json() == w.to_json()
    assert assess_world_completeness(w).entity_count == 0


def test_geometries_is_a_dict_keyed_by_id_and_serializes_as_an_object():
    w = world(geoms=[box("g1", (0, 0, 0), (1, 1, 1))], ents=[ent("e1", EntityType.ROOM, ["g1"])])
    data = json.loads(w.to_json())
    assert isinstance(data["geometries"], dict) and set(data["geometries"]) == {"g1"}
    assert data["entities"]["e1"]["geometry_ids"] == ["g1"]
    back = WorldIR.from_json(w.to_json())
    assert back.geometries["g1"].bounds_max.z == 1.0
    assert all(g in back.geometries for g in back.entities["e1"].geometry_ids)


def test_dangling_geometry_reference_is_an_error():
    w = world(ents=[ent("e1", EntityType.ROOM, ["nope"])])
    assert "structural" in codes(validate_world_ir(w))


def test_partial_world_entity_without_geometry_is_valid_explicit_absence():
    w = world(ents=[ent("e1", EntityType.ROOM)])
    r = validate_world_ir(w)
    assert not any(c.startswith("geometry") for c in codes(r)) and r.is_valid()


def test_new_geometry_fields_are_omitted_when_empty_so_old_worlds_stay_byte_identical():
    d = box("g", (0, 0, 0), (1, 1, 1)).to_dict()
    assert "frame" not in d and "derived_from" not in d
    g = Geometry.from_dict({**d, "frame": "camera", "derived_from": "src"})
    assert (g.frame, g.derived_from) == ("camera", "src")
    assert Geometry.from_dict(g.to_dict()).to_dict() == g.to_dict()


# ---------------------------------------------------------------- malformed geometry

def test_non_finite_and_inverted_bounds_are_errors_and_excluded_from_world_bounds():
    w = world(geoms=[box("ok", (0, 0, 0), (1, 1, 1)),
                     box("nan", (math.nan, 0, 0), (9, 9, 9)),
                     box("inv", (5, 5, 5), (4, 4, 4))],
              ents=[ent("e", EntityType.ROOM, ["ok", "nan", "inv"])])
    c = codes(validate_world_ir(w))
    assert {"geometry_non_finite_bounds", "geometry_inverted_bounds"} <= c
    assert w.compute_bounds() == ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))


def test_orphan_geometry_and_duplicate_payload_are_reported():
    w = world(geoms=[box("a", (0, 0, 0), (1, 1, 1), data_hash="h" * 64),
                     box("b", (0, 0, 0), (1, 1, 1), data_hash="h" * 64)],
              ents=[ent("e", EntityType.ROOM, ["a"])])
    c = codes(validate_world_ir(w))
    assert "geometry_orphan" in c and "geometry_duplicate_payload" in c


# ---------------------------------------------------------------- payload quality (needs an artifact store)

def test_clean_closed_mesh_has_no_payload_issues():
    store = MemoryArtifactStore()
    g = store_mesh(store, cube_mesh())
    q = assess_geometry(g, store)
    assert (q.status, q.degenerate_triangles, q.non_manifold_edges, q.boundary_edges,
            q.inconsistent_winding_edges, q.connected_components, q.surface_closure) == ("ok", 0, 0, 0, 0, 1, 1.0)
    w = world(geoms=[g], ents=[ent("e", EntityType.ROOM, ["gm"])])
    assert not {c for c in codes(validate_world_ir(w, artifact_store=store)) if "payload" in c or "geometry_" in c}


def test_degenerate_duplicate_unreferenced_and_disconnected_are_measured():
    v = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (5, 5, 5), (6, 5, 5), (5, 6, 5), (9, 9, 9)]
    m = assess_mesh(MeshData(vertices=v, faces=[(0, 1, 2), (0, 1, 2), (3, 4, 5), (0, 0, 1)]))
    assert m["duplicate_triangles"] == 1 and m["degenerate_triangles"] == 1
    assert m["unreferenced_vertices"] == 1 and m["connected_components"] == 2 and m["boundary_edges"] > 0


def test_inconsistent_winding_is_detected():
    v = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]
    consistent = assess_mesh(MeshData(vertices=v, faces=[(0, 1, 2), (1, 3, 2)]))
    flipped = assess_mesh(MeshData(vertices=v, faces=[(0, 1, 2), (1, 2, 3)]))
    assert consistent["inconsistent_winding_edges"] == 0 and flipped["inconsistent_winding_edges"] == 1


def test_payload_failures_are_errors_and_never_skipped():
    store = MemoryArtifactStore()
    good = store_mesh(store, cube_mesh(), "good")
    tampered = Geometry(**{**good.__dict__, "id": "tampered", "data_hash": "0" * 64})
    missing = Geometry(**{**good.__dict__, "id": "missing", "data_uri": "artifact://" + "a" * 64, "data_hash": "a" * 64})
    counts = Geometry(**{**good.__dict__, "id": "counts", "vertex_count": 99})
    bounds = Geometry(**{**good.__dict__, "id": "bounds", "bounds_max": Vector3(50, 50, 50)})
    w = world(geoms=[good, tampered, missing, counts, bounds],
              ents=[ent("e", EntityType.ROOM, ["good", "tampered", "missing", "counts", "bounds"])])
    r = validate_world_ir(w, artifact_store=store)
    errs = {i.code for i in r.errors}
    assert {"geometry_payload_hash_mismatch", "geometry_payload_missing_artifact",
            "geometry_payload_count_mismatch", "geometry_payload_bounds_mismatch"} <= errs
    assert not {c for c in codes(validate_world_ir(w)) if c.startswith("geometry_payload")}  # no store -> absent, not passed


def test_non_finite_payload_vertices_are_an_error():
    store = MemoryArtifactStore()
    m = MeshData(vertices=[(0, 0, 0), (1, 0, 0), (0, math.nan, 0)], faces=[(0, 1, 2)])
    uri, digest = store.put(m.to_bytes())
    g = Geometry(id="g", type=GeometryType.MESH, data_uri=uri, data_hash=digest, provenance=Provenance.INFERRED)
    assert assess_geometry(g, store).non_finite_vertices == 1


def test_point_cloud_payload_is_measured():
    store = MemoryArtifactStore()
    uri, digest = store.put(PointCloudData.from_positions([(0, 0, 0), (1, 1, 1)]).to_bytes())
    g = Geometry(id="pc", type=GeometryType.POINTCLOUD, data_uri=uri, data_hash=digest, vertex_count=3,
                 bounds_min=Vector3(0, 0, 0), bounds_max=Vector3(1, 1, 1), provenance=Provenance.INFERRED)
    q = assess_geometry(g, store)
    assert q.status == "ok" and q.n_vertices == 2 and q.declared_count_mismatch


# ---------------------------------------------------------------- coordinate frame / units survive reload

def test_mesh_frame_and_units_survive_bytes_roundtrip():
    m = cube_mesh(units="millimeter", frame="camera")
    back = MeshData.from_bytes(m.to_bytes())
    assert (back.units, back.frame) == ("millimeter", "camera") and back.vertices == m.vertices


def test_default_mesh_bytes_are_unchanged_so_existing_artifact_hashes_hold():
    m = cube_mesh()
    assert len(m.to_bytes()) == 8 + 12 + len(m.vertices) * 24 + len(m.faces) * 12


def test_geometry_frame_roundtrips_and_unknown_frame_is_flagged():
    w = world(geoms=[box("g", (0, 0, 0), (1, 1, 1), frame="camera"), box("h", (0, 0, 0), (1, 1, 1), frame="moonbase")],
              ents=[ent("e", EntityType.ROOM, ["g", "h"])])
    assert WorldIR.from_json(w.to_json()).geometries["g"].frame == "camera"
    r = validate_world_ir(w)
    assert [i.message for i in r.issues if i.code == "geometry_unknown_frame"] == ["geometry h names unknown frame 'moonbase'"]


# ---------------------------------------------------------------- multiple representations of one entity

def multi_rep_world():
    cloud = box("cloud", (0, 0, 0), (2, 2, 2)); cloud.type = GeometryType.POINTCLOUD
    tsdf = box("tsdf", (0, 0, 0), (2, 2, 2), derived_from="cloud"); tsdf.type = GeometryType.TSDF
    mesh = box("mesh", (0, 0, 0), (2, 2, 2), derived_from="tsdf"); mesh.type = GeometryType.MESH
    lod = box("lod1", (0, 0, 0), (2, 2, 2), derived_from="mesh"); lod.type = GeometryType.MESH; lod.lod_level = 1
    splat = box("splat", (0, 0, 0), (2, 2, 2), derived_from="cloud"); splat.type = GeometryType.GAUSSIAN_SPLAT
    sem = box("sem", (0, 0, 0), (2, 2, 2))
    return world(geoms=[cloud, tsdf, mesh, lod, splat, sem],
                 ents=[ent("chair", EntityType.FURNITURE, ["cloud", "tsdf", "mesh", "lod1", "splat", "sem"]),
                       ent("twin", EntityType.STRUCTURE, ["mesh"])])


def test_one_entity_carries_several_representations_and_survives_reload():
    w = multi_rep_world()
    reps = representations_of(w, "chair")
    assert set(reps) == {"pointcloud", "tsdf", "mesh", "gaussian_splat", "box"}
    assert [g.id for g in reps["mesh"]] == ["mesh", "lod1"]
    back = WorldIR.from_json(w.to_json())
    assert back.geometries["splat"].type is GeometryType.GAUSSIAN_SPLAT and back.geometries["lod1"].derived_from == "mesh"
    assert validate_world_ir(w).is_valid()


def test_derivation_dangling_and_cycles_are_errors():
    w = multi_rep_world()
    w.geometries["cloud"].derived_from = "lod1"        # cloud <- lod1 <- mesh <- tsdf <- cloud
    w.geometries["sem"].derived_from = "ghost"
    w.geometries["splat"].derived_from = "splat"
    errs = {i.code for i in validate_world_ir(w).errors}
    assert {"geometry_derivation_cycle", "geometry_derivation_dangling"} <= errs


def test_geometry_change_invalidates_derived_representations_and_every_user():
    w = multi_rep_world()
    stale, ents = geometry_dependents(w, ["cloud"])
    assert stale == {"cloud", "tsdf", "mesh", "lod1", "splat"} and ents == {"chair", "twin"}
    w.entities["neighbour"] = ent("neighbour", EntityType.ROOM, rels=[rel(RelationshipKind.CONTAINS, "chair")])
    w.entities["far"] = ent("far", EntityType.ROOM)
    _, affected = affected_by_geometry_change(w, ["sem"])
    assert affected == {"chair", "neighbour"}          # sem is chair-only; reaches neighbour via CONTAINS, not far


# ---------------------------------------------------------------- spatial relationships

def building():
    return world(
        geoms=[box("gw", (0, 0, 0), (5, 0.2, 3)), box("gd", (1, 0, 0), (2, 0.2, 2)), box("gf", (0, 0, 0), (10, 10, 0.2)),
               box("gr", (0, 0, 0.2), (4, 4, 3))],
        ents=[ent("wall", EntityType.WALL, ["gw"]),
              ent("door", EntityType.DOOR, ["gd"], rels=[rel(RelationshipKind.PART_OF, "wall")]),
              ent("storey", EntityType.STOREY, ["gf"], rels=[rel(RelationshipKind.CONTAINS, "room")]),
              ent("room", EntityType.ROOM, ["gr"])])


def test_well_formed_building_has_no_spatial_findings():
    assert not {c for c in codes(validate_world_ir(building())) if c.startswith("spatial_")}


def test_opening_far_from_its_host_wall_is_rejected():
    w = building()
    w.geometries["gd"] = box("gd", (20, 0, 0), (21, 0.2, 2))
    r = validate_world_ir(w)
    assert "spatial_opening_not_on_host" in {i.code for i in r.errors} and not r.is_valid()


def test_adjacency_overlap_and_enclosure_claims_must_be_geometric():
    w = world(geoms=[box("a", (0, 0, 0), (1, 1, 1)), box("b", (50, 50, 0), (51, 51, 1)), box("c", (0, 0, 0), (2, 2, 2))],
              ents=[ent("a", EntityType.ROOM, ["a"], rels=[rel(RelationshipKind.ADJACENT_TO, "b"),
                                                          rel(RelationshipKind.OVERLAPS, "b"),
                                                          rel(RelationshipKind.INSIDE, "b")]),
                    ent("b", EntityType.ROOM, ["b"]), ent("c", EntityType.ROOM, ["c"])])
    c = codes(validate_world_ir(w))
    assert {"spatial_adjacency_not_touching", "spatial_overlap_not_intersecting", "spatial_inside_not_enclosed"} <= c


def test_overlapping_rooms_warn_unless_relationship_says_so():
    mk = lambda rels: world(geoms=[box("g1", (0, 0, 0), (4, 4, 3)), box("g2", (2, 2, 0), (6, 6, 3))],
                            ents=[ent("r1", EntityType.ROOM, ["g1"], rels=rels), ent("r2", EntityType.ROOM, ["g2"])])
    # box-only rooms: overlapping boxes are reported as UNPROVEN, never as a confirmed overlap
    assert codes(validate_world_ir(mk([]))) >= {"spatial_rooms_overlap_unproven"}
    assert "spatial_rooms_overlap" not in codes(validate_world_ir(mk([])))
    assert "spatial_rooms_overlap_unproven" not in codes(validate_world_ir(mk([rel(RelationshipKind.OVERLAPS, "r2")])))
    exact = mk([])
    for eid, poly in (("r1", [(0, 0), (4, 0), (4, 4), (0, 4)]), ("r2", [(2, 2), (6, 2), (6, 6), (2, 6)])):
        exact.entities[eid].custom_properties["footprint_polygon_xyz_m"] = [[x, y, 0] for x, y in poly]
    assert "spatial_rooms_overlap" in codes(validate_world_ir(exact))


def test_multiple_floors_do_not_collide_but_overlapping_storeys_do():
    two = world(geoms=[box("s0", (0, 0, 0), (10, 10, 3)), box("s1", (0, 0, 3), (10, 10, 6)),
                       box("r0", (0, 0, 0), (4, 4, 3)), box("r1", (0, 0, 3), (4, 4, 6))],
                ents=[ent("L0", EntityType.STOREY, ["s0"]), ent("L1", EntityType.STOREY, ["s1"]),
                      ent("R0", EntityType.ROOM, ["r0"]), ent("R1", EntityType.ROOM, ["r1"])])
    assert not {c for c in codes(validate_world_ir(two)) if c.startswith("spatial_")}
    two.geometries["s1"] = box("s1", (0, 0, 1), (10, 10, 4))
    assert "spatial_storeys_overlap" in codes(validate_world_ir(two))


def test_room_on_the_wrong_storey_is_flagged():
    w = world(geoms=[box("s", (0, 0, 0), (10, 10, 3)), box("r", (0, 0, 12), (4, 4, 15))],
              ents=[ent("S", EntityType.STOREY, ["s"], rels=[rel(RelationshipKind.CONTAINS, "R")]), ent("R", EntityType.ROOM, ["r"])])
    assert "spatial_room_off_storey" in codes(validate_world_ir(w))


# ---------------------------------------------------------------- unknown regions

def test_unknown_region_is_explicit_not_counted_as_coverage_and_never_claims_evidence():
    w = building()
    before = assess_world_completeness(w)
    add_unknown_region(w, "behind-door", "door closed during capture", bounds=((5, 0, 0), (8, 4, 3)))
    add_unknown_region(w, "attic", "no access")           # explicit absence of geometry
    after = assess_world_completeness(w)
    assert is_unknown_region(w.entities["attic"]) and w.entities["attic"].geometry_ids == []
    assert after.entity_count == before.entity_count and after.geometric_coverage == before.geometric_coverage
    assert any("behind-door" in g and "door closed" in g for g in after.unknown_gaps)
    assert validate_world_ir(w).is_valid()
    w.entities["attic"].provenance = Provenance.OBSERVED
    assert "unknown_region_claims_evidence" in {i.code for i in validate_world_ir(w).errors}
    with pytest.raises(ValueError):
        add_unknown_region(w, "x", "")
