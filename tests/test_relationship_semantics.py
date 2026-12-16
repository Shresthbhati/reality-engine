"""Relationship semantics: one vocabulary over the stored kinds, evidence classes, cycles and contradictions."""

from __future__ import annotations

from provenance import Provenance
from world_ir.relationship_semantics import (
    SPECS, STORED_KINDS, classify_relationship, derive_above, derive_bounded_by, evidence_class, relationship_findings,
    spec_for, verify_relationships,
)
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType, Relationship, RelationshipKind as K, Vector3
from world_ir.spatial_geometry import RelationEvidence as E, RelationVerdict
from world_ir.validation import validate_world_ir
from world_ir.world_v1 import WorldIR

REQUESTED = {"CONTAINS", "INSIDE", "ADJACENT_TO", "CONNECTED_TO", "INTERSECTS", "OVERLAPS", "SUPPORTS", "ATTACHED_TO", "HOSTED_BY",
             "OPENING_IN", "BOUNDED_BY", "ABOVE", "BELOW", "PART_OF", "ENCLOSES", "CONNECTS"}


def world(*ents, geoms=()):
    w = WorldIR(id="w", metadata={"compiled_from": {"up": [0, 0, 1]}})
    for g in geoms:
        w.geometries[g.id] = g
    for e in ents:
        w.entities[e.id] = e
    return w


def ent(eid, t=EntityType.ROOM, rels=(), poly=None, z=(0.0, 3.0), geom=True, **cp):
    gid = f"g-{eid}"
    e = Entity(id=eid, type=t, geometry_ids=[gid] if geom else [], relationships=list(rels), provenance=Provenance.INFERRED, confidence=0.6)
    if poly:
        e.custom_properties["footprint_polygon_xyz_m"] = [[x, y, z[0]] for x, y in poly]
    e.custom_properties.update(cp)
    return e


def geom(eid, lo, hi):
    return Geometry(id=f"g-{eid}", type=GeometryType.BOX, bounds_min=Vector3(*lo), bounds_max=Vector3(*hi), provenance=Provenance.INFERRED)


def rel(kind, target, **meta):
    return Relationship(kind, target, 0.6, Provenance.INFERRED, metadata=dict(meta))


def sq(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def codes(w, kind=None):
    return {c for s, c, m in relationship_findings(w, 2) if kind is None or s == kind}


# ---------------------------------------------------------------- the vocabulary is one schema, not two

def test_every_requested_name_resolves_to_a_stored_kind_an_alias_or_a_derived_view():
    assert REQUESTED <= set(SPECS)
    for name in REQUESTED:
        s = spec_for(name)
        assert s.storage in ("stored", "alias", "derived")
        assert (s.kind is None) == (s.storage == "derived")
        assert s.required_geometry and s.required_evidence and s.frame_units and s.validation and s.invalidated_by
    assert STORED_KINDS <= set(K)                                      # nothing outside the existing RelationshipKind enum
    assert spec_for("ABOVE").storage == spec_for("BELOW").storage == spec_for("BOUNDED_BY").storage == "derived"


def test_inverse_perspectives_are_distinct_records_and_symmetry_is_declared_not_assumed():
    assert spec_for("HOSTED_BY").inverse == "HOSTS" and "HOSTS" not in SPECS            # HOSTS is a perspective, not a stored kind
    assert spec_for("CONTAINS").inverse == "INSIDE" and not spec_for("CONTAINS").symmetric
    assert spec_for("ADJACENT_TO").symmetric and spec_for("OVERLAPS").symmetric and not spec_for("SUPPORTS").symmetric
    # a door HOSTED_BY a wall without the wall recording HOSTS/CONTAINS is NOT an inconsistency
    wall = ent("wall", EntityType.WALL, poly=sq(0, 0, 5, 0.2))
    door = ent("door", EntityType.DOOR, rels=[rel(K.PART_OF, "wall", evidence_class="CONFIRMED", evidence_basis="declared")])
    assert not codes(world(wall, door, geoms=[geom("wall", (0, 0, 0), (5, .2, 3)), geom("door", (1, 0, 0), (2, .2, 2))]))


# ---------------------------------------------------------------- cycles and contradictions

def test_containment_cycles_self_references_and_mutual_containment_are_errors():
    a, b, c = (ent(x, geom=False) for x in "abc")
    a.relationships.append(rel(K.PART_OF, "b")); b.relationships.append(rel(K.PART_OF, "c")); c.relationships.append(rel(K.PART_OF, "a"))
    assert "relationship_hierarchy_cycle" in codes(world(a, b, c), "error")
    x, y = ent("x", geom=False, rels=[rel(K.CONTAINS, "y")]), ent("y", geom=False, rels=[rel(K.CONTAINS, "x")])
    assert "relationship_hierarchy_cycle" in codes(world(x, y), "error")
    s = ent("s", geom=False, rels=[rel(K.INSIDE, "s")])
    assert "relationship_self_reference" in codes(world(s), "error")
    ok = world(ent("p", geom=False), ent("q", geom=False, rels=[rel(K.PART_OF, "p")]), ent("r", geom=False, rels=[rel(K.PART_OF, "q")]))
    assert not codes(ok, "error")


def test_the_cycle_is_surfaced_by_the_world_validator_not_only_the_helper():
    a, b = ent("a", geom=False, rels=[rel(K.PART_OF, "b")]), ent("b", geom=False, rels=[rel(K.PART_OF, "a")])
    assert "relationship_hierarchy_cycle" in {i.code for i in validate_world_ir(world(a, b)).errors}


def test_evidence_records_must_be_coherent():
    a = ent("a", geom=False, rels=[rel(K.ADJACENT_TO, "b", evidence_class="CONFIRMED"),            # confirmed, no basis
                                   rel(K.OVERLAPS, "b", evidence_class="REJECTED", evidence_basis="no overlap"),
                                   rel(K.CONNECTS, "b", evidence_class="MAYBE")])
    w = world(a, ent("b", geom=False))
    found = {(s, c) for s, c, _ in relationship_findings(w, 2)}
    assert ("error", "relationship_confirmed_without_basis") in found
    assert ("warning", "relationship_rejected_but_present") in found and ("warning", "relationship_unknown_evidence_class") in found
    assert evidence_class(rel(K.CONNECTS, "b")) is None                       # legacy: unclassified, never read as CONFIRMED


def test_a_confirmed_relationship_contradicted_by_current_geometry_is_an_error_a_legacy_one_is_not():
    near = [(0, 0), (4, 0), (4, 4), (0, 4)]
    a = ent("a", poly=near, rels=[rel(K.ADJACENT_TO, "b", evidence_class="CONFIRMED", evidence_basis="exact footprints touch")])
    b = ent("b", poly=sq(4, 0, 8, 4))
    w = world(a, b, geoms=[geom("a", (0, 0, 0), (4, 4, 3)), geom("b", (4, 0, 0), (8, 4, 3))])
    assert [c["status"] for c in verify_relationships(w, 2)] == ["consistent"]
    b.custom_properties["footprint_polygon_xyz_m"] = [[x + 30, y, 0] for x, y in sq(4, 0, 8, 4)]      # a correction moved B away
    w.geometries["g-b"] = geom("b", (34, 0, 0), (38, 4, 3))
    assert "relationship_confirmed_but_geometry_rejects" in codes(w, "error")
    a.relationships[0].metadata.clear()                                                               # same claim, unclassified legacy
    assert "relationship_confirmed_but_geometry_rejects" not in codes(w)


def test_classify_relationship_returns_a_copy_and_records_the_basis_and_measurements():
    r = rel(K.ADJACENT_TO, "b")
    out = classify_relationship(r, RelationVerdict(E.CONFIRMED, "exact footprints touch", {"plan_gap_m": 0.0}))
    assert r.metadata == {} and out.metadata["evidence_class"] == "CONFIRMED" and out.metadata["measured"] == {"plan_gap_m": 0.0}
    assert evidence_class(out) is E.CONFIRMED


# ---------------------------------------------------------------- derived relations

def test_above_and_below_are_derived_from_plan_overlap_and_z_order_with_honest_evidence():
    lower = ent("lower", poly=sq(0, 0, 6, 6), z=(0.0, 3.0))
    upper = ent("upper", poly=sq(1, 1, 5, 5), z=(3.0, 6.0))
    side = ent("side", poly=sq(20, 0, 24, 4), z=(3.0, 6.0))
    w = world(lower, upper, side, geoms=[geom("lower", (0, 0, 0), (6, 6, 3)), geom("upper", (1, 1, 3), (5, 5, 6)), geom("side", (20, 0, 3), (24, 4, 6))])
    assert derive_above(w, "upper", "lower", 2).evidence is E.CONFIRMED
    assert derive_above(w, "lower", "upper", 2).evidence is E.REJECTED               # B would have to be above itself
    assert derive_above(w, "side", "lower", 2).evidence is E.REJECTED                # no plan overlap
    box_only = world(ent("u"), ent("l"), geoms=[geom("u", (1, 1, 3), (5, 5, 6)), geom("l", (0, 0, 0), (6, 6, 3))])
    assert derive_above(box_only, "u", "l", 2).evidence is E.CANDIDATE               # bounds cannot prove it


def test_bounded_by_finds_the_walls_on_the_room_boundary_and_only_those():
    room = ent("room", poly=sq(0, 0, 6, 4))
    slab = lambda eid, a, b: ent(eid, EntityType.WALL, wall_slab={"start_xyz_m": [*a, 0], "end_xyz_m": [*b, 0], "thickness_m": 0.2})
    walls = [slab("s", (0, 0), (6, 0)), slab("e", (6, 0), (6, 4)), slab("n", (6, 4), (0, 4)), slab("w", (0, 4), (0, 0)), slab("far", (30, 0), (36, 0))]
    gs = [geom("room", (0, 0, 0), (6, 4, 3))] + [geom(x.id, (-1, -1, 0), (37, 5, 3)) for x in walls]
    w = world(room, *walls, geoms=gs)
    got = dict(derive_bounded_by(w, "room", 2))
    assert set(got) == {"s", "e", "n", "w"} and all(v.evidence is E.CONFIRMED for v in got.values())


# ---------------------------------------------------------------- the producer stamps evidence honestly

def test_producer_confirms_only_when_both_footprints_are_exact():
    from engine.scene_graph.geometric_relationships import infer_geometric_relationships

    l_shape = [(0, 0), (6, 0), (6, 2), (2, 2), (2, 6), (0, 6)]

    def build(declared):
        room = ent("L", poly=l_shape if declared else None)
        obj = ent("arm", EntityType.FURNITURE)
        obj_geom = geom("arm", (0.8, 3.8, 0), (1.2, 4.2, 0.5))
        if declared:
            obj.custom_properties["footprint_polygon_xyz_m"] = [[x, y, 0] for x, y in sq(0.8, 3.8, 1.2, 4.2)]
        return world(room, obj, geoms=[geom("L", (0, 0, 0), (6, 6, 3)), obj_geom])

    got = {(r.source_id, r.target_id, r.kind.value): r for r in infer_geometric_relationships(build(True))}
    assert got[("arm", "L", "inside")].evidence_class == "CONFIRMED"
    assert got[("arm", "L", "inside")].to_relationship().metadata["evidence_class"] == "CONFIRMED"
    got = {(r.source_id, r.target_id, r.kind.value): r for r in infer_geometric_relationships(build(False))}
    assert got[("arm", "L", "inside")].evidence_class == "CANDIDATE" and got[("arm", "L", "inside")].confidence <= 0.6


# ---------------------------------------------------------------- provenance graph (synthetic adversarial cases)

def _prov_world():
    from world_ir.schema_v1 import Observation

    w = WorldIR(id="p")
    w.geometries["g-cloud"] = Geometry(id="g-cloud", type=GeometryType.POINTCLOUD, evidence_ids=["img1.jpg", "img2.jpg"], created_in_version=1,
                                       bounds_min=Vector3(0, 0, 0), bounds_max=Vector3(1, 1, 1), provenance=Provenance.RECONSTRUCTED)
    w.geometries["g-mesh"] = Geometry(id="g-mesh", type=GeometryType.MESH, derived_from="g-cloud", created_in_version=2,
                                      bounds_min=Vector3(0, 0, 0), bounds_max=Vector3(1, 1, 1), provenance=Provenance.RECONSTRUCTED)
    mk_cam = lambda n: Entity(id=f"cam-{n}", type=EntityType.SENSOR, provenance=Provenance.RECONSTRUCTED,
                              observations=[Observation(id=f"obs-{n}", sensor_type="camera_image", data_uri=f"file://data/images/{n}")])
    for n in ("img1.jpg", "img2.jpg", "img3.jpg"):
        w.entities[f"cam-{n}"] = mk_cam(n)
    wall = Entity(id="wall", type=EntityType.WALL, geometry_ids=["g-mesh"], provenance=Provenance.RECONSTRUCTED,
                  custom_properties={"reconstruction": {"session_id": "job-7", "backend": "colmap"}})
    orphan = Entity(id="orphan", type=EntityType.WALL, provenance=Provenance.INFERRED)
    door = Entity(id="door", type=EntityType.DOOR, provenance=Provenance.INFERRED, relationships=[rel(K.PART_OF, "wall")],
                  custom_properties={"derived_from_entity_ids": ["wall"]})
    for e in (wall, orphan, door):
        w.entities[e.id] = e
    w.metadata["user_corrections"] = [{"kind": "dimension", "entity_id": "wall", "property": "height_m", "value": 2.7}]
    w.metadata["user_decisions"] = [{"kind": "reclassify", "entity_id": "ghost"}]
    return w


def test_provenance_graph_answers_the_traceability_questions_from_recorded_links_only():
    from world_ir.provenance_graph import build_provenance_graph

    g = build_provenance_graph(_prov_world())
    assert g.evidence_for("wall") == ["img1.jpg", "img2.jpg"]                         # wall <- mesh <- cloud <- two images
    assert g.cameras_for("wall") == ["cam-img1.jpg", "cam-img2.jpg"] and "cam-img3.jpg" not in g.cameras_for("wall")
    assert g.jobs_for("wall") == ["job-7"] and g.versions_for("g-mesh") == ["1", "2"]
    assert g.corrections_for("wall") == ["0"]
    assert g.evidence_for("door") == ["img1.jpg", "img2.jpg"] and g.jobs_for("door") == ["job-7"]   # derived_from_entity lineage


def test_reverse_lookup_finds_every_downstream_representation_entity_and_relationship():
    from world_ir.provenance_graph import build_provenance_graph

    d = build_provenance_graph(_prov_world()).dependents_of_evidence("img1.jpg")
    assert d["geometry"] == ["g-cloud", "g-mesh"] and {"wall", "door"} <= set(d["entity"]) and d["camera"] == ["cam-img1.jpg"]
    assert "wall|part_of|door" not in d["relationship"] and d["relationship"] == ["door|part_of|wall"]


def test_incomplete_provenance_is_listed_not_invented():
    from world_ir.provenance_graph import build_provenance_graph

    g = build_provenance_graph(_prov_world())
    inc = dict(g.incomplete)
    assert "entity:orphan" in inc and "no evidence" in inc["entity:orphan"]
    assert "correction:d0" in inc                                                       # decision naming a missing entity
    assert g.evidence_for("orphan") == [] and g.jobs_for("orphan") == []               # nothing fabricated for it
    broken = _prov_world()
    broken.geometries["g-mesh"].derived_from = "g-gone"
    assert any("g-gone" in why for _, why in build_provenance_graph(broken).incomplete)


def test_derive_above_with_unknown_z_range_is_unknown():
    def slab(eid, a, b):
        return ent(eid, EntityType.WALL, wall_slab={"start_xyz_m": [*a, 0], "end_xyz_m": [*b, 0], "thickness_m": 0.2})
    w = world(slab("a", (0, 0), (4, 0)), slab("b", (0, 0), (4, 0)))
    v = derive_above(w, "a", "b", 2)
    assert v.evidence is E.UNKNOWN and "z range unavailable" in v.basis
