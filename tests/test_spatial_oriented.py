"""Adversarial spatial cases: relationships must follow oriented footprints, never mere box overlap."""

from __future__ import annotations

import math

from provenance import Provenance
from world_ir.artifact_store import MemoryArtifactStore
from world_ir.geometry_data import MeshData
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType, Relationship, RelationshipKind, Vector3
from world_ir.spatial_geometry import (
    Footprint, convex_hull, footprint_of, intersection_area, max_outside_distance, polygon_distance, vertical_gap,
    vertical_overlap,
)
from world_ir.validation import validate_world_ir
from world_ir.world_v1 import WorldIR


def aabb(gid, poly, z=(0.0, 3.0)):
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return Geometry(id=gid, type=GeometryType.BOX, bounds_min=Vector3(min(xs), min(ys), z[0]),
                    bounds_max=Vector3(max(xs), max(ys), z[1]), provenance=Provenance.INFERRED, confidence=0.6)


def room(eid, poly, declared=True, rels=()):
    e = Entity(id=eid, type=EntityType.ROOM, name=eid, geometry_ids=[f"g-{eid}"], relationships=list(rels),
               provenance=Provenance.INFERRED, confidence=0.6)
    if declared:
        e.custom_properties["footprint_polygon_xyz_m"] = [[x, y, 0.0] for x, y in poly]
    return e, aabb(f"g-{eid}", poly)


def world_of(*pairs):
    w = WorldIR(id="w", metadata={"compiled_from": {"up": [0, 0, 1]}})
    for e, g in pairs:
        w.entities[e.id] = e
        w.geometries[g.id] = g
    return w


def codes(w, store=None):
    return {i.code for i in validate_world_ir(w, artifact_store=store).issues}


def diamond(cx, cy, r):
    return [(cx - r, cy), (cx, cy - r), (cx + r, cy), (cx, cy + r)]


# ---------------------------------------------------------------- math

def test_polygon_math_basics():
    sq = [(0, 0), (2, 0), (2, 2), (0, 2)]
    assert math.isclose(intersection_area(sq, [(1, 1), (3, 1), (3, 3), (1, 3)]), 1.0)
    assert polygon_distance(sq, [(5, 0), (6, 0), (6, 2), (5, 2)]) == 3.0
    assert polygon_distance(sq, [(0.5, 0.5), (1, 0.5), (1, 1)]) == 0.0           # containment
    assert convex_hull([(0, 0), (1, 1), (2, 0), (1, 0.2), (1, 2), (1, 0.1)]) == [(0.0, 0.0), (2.0, 0.0), (1.0, 2.0)]
    assert max_outside_distance(sq, [(1, 1), (4, 1)]) == 2.0


# ---------------------------------------------------------------- rotated / non-rectangular rooms

def test_rotated_rooms_with_overlapping_boxes_but_disjoint_footprints_do_not_overlap():
    a, b = diamond(0, 0, 2), diamond(2.8, 2.8, 2)
    w = world_of(room("A", a), room("B", b))
    ga, gb = w.geometries["g-A"], w.geometries["g-B"]
    assert ga.bounds_max.x > gb.bounds_min.x and ga.bounds_max.y > gb.bounds_min.y   # the AABBs DO overlap
    c = codes(w)
    assert "spatial_rooms_overlap" not in c and "spatial_rooms_overlap_unproven" not in c


def test_truly_overlapping_rotated_rooms_are_reported():
    assert "spatial_rooms_overlap" in codes(world_of(room("A", diamond(0, 0, 2)), room("B", diamond(1.5, 0, 2))))


def test_l_shaped_room_notch_does_not_overlap_room_in_the_notch():
    l_shape = [(0, 0), (6, 0), (6, 2), (2, 2), (2, 6), (0, 6)]
    small = [(3, 3), (5, 3), (5, 5), (3, 5)]
    assert not {"spatial_rooms_overlap", "spatial_rooms_overlap_unproven"} & codes(world_of(room("L", l_shape), room("S", small)))
    inside_arm = [(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)]
    assert "spatial_rooms_overlap" in codes(world_of(room("L", l_shape), room("S", inside_arm)))


def test_box_only_footprints_report_unproven_never_overlap():
    a, b = diamond(0, 0, 2), diamond(2, 2, 2)           # the diamonds only touch along an edge; their boxes share 25%
    assert intersection_area(a, b) == 0
    c = codes(world_of(room("A", a, declared=False), room("B", b, declared=False)))
    assert "spatial_rooms_overlap_unproven" in c and "spatial_rooms_overlap" not in c
    assert not {"spatial_rooms_overlap", "spatial_rooms_overlap_unproven"} & codes(world_of(room("A", a), room("B", b)))


def test_disconnected_rotated_rooms_claimed_adjacent_are_flagged_even_though_boxes_touch():
    a, b = diamond(0, 0, 2), diamond(2.8, 2.8, 2)   # polygon gap ~1.13 m, AABB gap 0
    ea, ga = room("A", a, rels=[Relationship(RelationshipKind.ADJACENT_TO, "B", 0.6, Provenance.INFERRED)])
    assert "spatial_adjacency_not_touching" in codes(world_of((ea, ga), room("B", b)))


def test_rooms_on_different_floors_may_share_a_footprint():
    sq = [(0, 0), (4, 0), (4, 4), (0, 4)]
    (e1, g1), (e2, g2) = room("R0", sq), room("R1", sq)
    g2.bounds_min = Vector3(0, 0, 3.5)
    g2.bounds_max = Vector3(4, 4, 6.5)
    assert "spatial_rooms_overlap" not in codes(world_of((e1, g1), (e2, g2)))


# ---------------------------------------------------------------- openings and hosts

def wall(eid, a, b, thickness=0.2):
    e = Entity(id=eid, type=EntityType.WALL, name=eid, geometry_ids=[f"g-{eid}"], provenance=Provenance.INFERRED, confidence=0.6)
    e.custom_properties["wall_slab"] = {"start_xyz_m": [a[0], a[1], 0.0], "end_xyz_m": [b[0], b[1], 0.0], "thickness_m": thickness}
    xs, ys = [a[0], b[0]], [a[1], b[1]]
    return e, aabb(f"g-{eid}", [(min(xs) - thickness, min(ys) - thickness), (max(xs) + thickness, max(ys) + thickness)])


def door(eid, x0, x1, y, host):
    g = aabb(f"g-{eid}", [(x0, y - 0.1), (x1, y + 0.1)], z=(0, 2.1))
    return (Entity(id=eid, type=EntityType.DOOR, name=eid, geometry_ids=[g.id], provenance=Provenance.INFERRED, confidence=0.6,
                   relationships=[Relationship(RelationshipKind.PART_OF, host, 0.6, Provenance.INFERRED)]), g)


def test_door_on_its_own_wall_is_clean_and_on_the_wrong_wall_is_an_error():
    walls = [wall("wA", (0, 0), (5, 0)), wall("wB", (0, 10), (5, 10))]
    assert not {c for c in codes(world_of(*walls, door("d", 1, 2, 0, "wA"))) if c.startswith("spatial_")}
    assert "spatial_opening_not_on_host" in {i.code for i in validate_world_ir(world_of(*walls, door("d", 1, 2, 0, "wB"))).errors}


def test_diagonal_wall_box_would_accept_a_door_the_oriented_wall_rejects():
    w_e, w_g = wall("diag", (0, 0), (10, 10))
    far = door("d", 8, 9, 1.0, "diag")                       # inside the diagonal wall's AABB, ~5 m from the wall itself
    assert w_g.bounds_min.x <= 8 <= w_g.bounds_max.x and w_g.bounds_min.y <= 1.0 <= w_g.bounds_max.y
    assert "spatial_opening_not_on_host" in {i.code for i in validate_world_ir(world_of((w_e, w_g), far)).errors}


def test_opening_extending_past_the_wall_end_is_warned():
    c = codes(world_of(wall("w", (0, 0), (3, 0)), door("d", 2.5, 4.5, 0, "w")))
    assert "spatial_opening_outside_host_bounds" in c and "spatial_opening_not_on_host" not in c


# ---------------------------------------------------------------- representations and corrupted artifacts

def test_payload_hull_footprint_is_a_bound_not_exact():
    store = MemoryArtifactStore()
    mesh = MeshData(vertices=[(0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0), (2, 2, 3)], faces=[(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)])
    uri, digest = store.put(mesh.to_bytes())
    g = Geometry(id="g", type=GeometryType.MESH, data_uri=uri, data_hash=digest, bounds_min=Vector3(0, 0, 0),
                 bounds_max=Vector3(4, 4, 3), provenance=Provenance.INFERRED)
    e = Entity(id="e", type=EntityType.ROOM, geometry_ids=["g"], provenance=Provenance.INFERRED)
    w = world_of((e, g))
    fp = footprint_of(w, e, 2, store)
    assert (fp.basis, fp.exact) == ("payload_hull", False)
    assert footprint_of(w, e, 2).basis == "aabb"


def test_corrupted_artifact_falls_back_to_aabb_footprint_and_is_reported():
    store = MemoryArtifactStore()
    uri, digest = store.put(b"RESMSH01garbage")
    g = Geometry(id="g", type=GeometryType.MESH, data_uri=uri, data_hash=digest, bounds_min=Vector3(0, 0, 0),
                 bounds_max=Vector3(4, 4, 3), provenance=Provenance.INFERRED)
    e = Entity(id="e", type=EntityType.ROOM, geometry_ids=["g"], provenance=Provenance.INFERRED)
    w = world_of((e, g))
    assert footprint_of(w, e, 2, store).basis == "aabb"
    assert "geometry_payload_undecodable" in codes(w, store)


def test_multiple_representations_of_one_entity_use_the_union_footprint_bound():
    store = MemoryArtifactStore()
    gs = []
    for i, m in enumerate((MeshData(vertices=[(0, 0, 0), (2, 0, 0), (0, 2, 0)], faces=[(0, 1, 2)]),
                           MeshData(vertices=[(5, 5, 0), (7, 5, 0), (5, 7, 0)], faces=[(0, 1, 2)]))):
        uri, digest = store.put(m.to_bytes())
        lo, hi = m.bounds()
        gs.append(Geometry(id=f"g{i}", type=GeometryType.MESH, data_uri=uri, data_hash=digest, bounds_min=Vector3(*lo),
                           bounds_max=Vector3(*hi), provenance=Provenance.INFERRED))
    e = Entity(id="e", type=EntityType.ROOM, geometry_ids=["g0", "g1"], provenance=Provenance.INFERRED)
    w = world_of((e, gs[0]))
    w.geometries["g1"] = gs[1]
    xs = [p[0] for p in footprint_of(w, e, 2, store).polygon]
    assert min(xs) == 0 and max(xs) == 7


# ---------------------------------------------------------------- the relationship PRODUCER must not trust boxes

def _inferred(w):
    from engine.scene_graph.geometric_relationships import infer_geometric_relationships

    return {(r.source_id, r.target_id, r.kind.value): r for r in infer_geometric_relationships(w)}


def _object(eid, x, y):
    g = Geometry(id=f"g-{eid}", type=GeometryType.BOX, bounds_min=Vector3(x - .2, y - .2, 0.0), bounds_max=Vector3(x + .2, y + .2, 0.5),
                 provenance=Provenance.INFERRED)
    return Entity(id=eid, type=EntityType.FURNITURE, geometry_ids=[g.id], provenance=Provenance.INFERRED), g


def test_object_in_the_notch_of_an_l_room_is_not_inside_it_but_in_the_arm_is():
    l_shape = [(0, 0), (6, 0), (6, 2), (2, 2), (2, 6), (0, 6)]
    w = world_of(room("L", l_shape), _object("notch", 4, 4), _object("arm", 1, 4))
    got = _inferred(w)
    assert ("notch", "L", "inside") not in got
    assert got[("arm", "L", "inside")].confidence == 0.95 and got[("arm", "L", "inside")].basis == "geometric_containment"


def test_box_only_room_still_yields_inside_but_capped_and_labelled_aabb_only():
    l_shape = [(0, 0), (6, 0), (6, 2), (2, 2), (2, 6), (0, 6)]
    w = world_of(room("L", l_shape, declared=False), _object("notch", 4, 4))
    r = _inferred(w)[("notch", "L", "inside")]
    assert r.confidence <= 0.6 and r.basis.endswith("_aabb_only")


def test_door_far_from_a_diagonal_wall_is_not_part_of_it_but_a_door_on_it_is():
    w_e, w_g = wall("diag", (0, 0), (10, 10))
    far, on = door("far", 8, 9, 1.0, "diag"), door("on", 4.9, 5.1, 5.0, "diag")
    for d in (far, on):
        d[0].relationships.clear()
    got = _inferred(world_of((w_e, w_g), far, on))
    assert ("far", "diag", "part_of") not in got
    assert got[("on", "diag", "part_of")].basis == "geometric_opening_host"


# ---------------------------------------------------------------- contract fields

def test_units_metric_status_evidence_and_version_roundtrip_and_stay_omitted_when_unset():
    g = Geometry(id="g", type=GeometryType.POINTCLOUD, units="model_unit", metric_status="relative",
                 evidence_ids=["img-1", "img-2"], created_in_version=3)
    back = Geometry.from_dict(g.to_dict())
    assert (back.units, back.metric_status, back.evidence_ids, back.created_in_version) == ("model_unit", "relative", ["img-1", "img-2"], 3)
    assert not {"units", "metric_status", "evidence_ids", "created_in_version"} & set(Geometry(id="x").to_dict())


def test_metric_claims_contradicting_relative_scale_are_errors():
    w = WorldIR(id="w", metadata={"scale": {"state": "relative"}})
    b0, b1 = Vector3(0, 0, 0), Vector3(1, 1, 1)
    w.geometries["a"] = Geometry(id="a", units="meter", metric_status="relative", bounds_min=b0, bounds_max=b1)
    w.geometries["b"] = Geometry(id="b", metric_status="metric", bounds_min=b0, bounds_max=b1)
    w.geometries["c"] = Geometry(id="c", units="model_unit", metric_status="relative", bounds_min=b0, bounds_max=b1)
    errs = {(i.code, i.message.split()[1]) for i in validate_world_ir(w).errors}
    assert ("geometry_metric_units_on_relative", "a") in errs and ("geometry_metric_in_relative_world", "a") in errs
    assert ("geometry_metric_in_relative_world", "b") in errs
    assert not any(m == "c" and c.startswith("geometry_metric") for c, m in errs)


def test_payload_units_and_frame_must_match_the_geometry_record():
    store = MemoryArtifactStore()
    m = MeshData(vertices=[(0, 0, 0), (1, 0, 0), (0, 1, 0)], faces=[(0, 1, 2)], units="millimeter", frame="camera")
    uri, digest = store.put(m.to_bytes())
    mk = lambda gid, **kw: Geometry(id=gid, type=GeometryType.MESH, data_uri=uri, data_hash=digest, bounds_min=Vector3(0, 0, 0),
                                    bounds_max=Vector3(1, 1, 0), provenance=Provenance.INFERRED, **kw)
    w = WorldIR(id="w")
    w.geometries["ok"] = mk("ok", units="millimeter", frame="camera")
    w.geometries["bad"] = mk("bad", units="meter", frame="world")
    errs = {(i.code, i.message.split()[1]) for i in validate_world_ir(w, artifact_store=store).errors}
    assert ("geometry_payload_units_mismatch", "bad") in errs and ("geometry_payload_frame_mismatch", "bad") in errs
    assert not any(n == "ok" and "payload_units" in c for c, n in errs)


def test_vertical_gap_and_overlap_treat_unknown_z_as_unknown():
    sq = ((0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0))
    unknown = Footprint(sq, None, None, "aabb", False)
    known = Footprint(sq, 0.0, 3.0, "aabb", False)
    assert vertical_gap(unknown, known) == 0.0 and vertical_overlap(unknown, known) is None
    assert vertical_gap(known, known) == 0.0 and vertical_overlap(known, known) == 3.0
