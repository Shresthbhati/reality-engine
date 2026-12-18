"""Evidence-recorded relationship inference on a two-storey building with exact (declared) footprints."""

from __future__ import annotations

import copy

from provenance import Provenance
from world_ir.relationship_inference import (
    InferenceConfig, apply_relations, infer_all, infer_opening_hosts, infer_room_adjacency, infer_storey_membership,
    infer_vertical_connectivity, infer_wall_room_association,
)
from world_ir.schema_v1 import Entity, EntityType as T, Geometry, GeometryType, Vector3
from world_ir.spatial_geometry import RelationEvidence as E
from world_ir.validation import validate_world_ir
from world_ir.world_v1 import WorldIR

Z = 2     # z-up


def sq(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def add(w, eid, etype, poly, z, exact=True, frame="", units="", metric="", **cp):
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    g = Geometry(id=f"g-{eid}", type=GeometryType.BOX, bounds_min=Vector3(min(xs), min(ys), z[0]), bounds_max=Vector3(max(xs), max(ys), z[1]),
                 provenance=Provenance.INFERRED, frame=frame, units=units, metric_status=metric)
    e = Entity(id=eid, type=etype, name=eid, geometry_ids=[g.id], provenance=Provenance.INFERRED, confidence=0.6)
    if exact:
        e.custom_properties["footprint_polygon_xyz_m"] = [[x, y, z[0]] for x, y in poly]
    e.custom_properties.update(cp)
    w.geometries[g.id], w.entities[eid] = g, e


def slab(a, b, t=0.3):
    return {"wall_slab": {"start_xyz_m": [*a, 0], "end_xyz_m": [*b, 0], "thickness_m": t}}


def building(**kw):
    w = WorldIR(id="b", metadata={"compiled_from": {"up": [0, 0, 1]}})
    add(w, "S0", T.STOREY, sq(0, 0, 12, 6), (0, 3), **kw)
    add(w, "S1", T.STOREY, sq(0, 0, 12, 6), (3, 6), **kw)
    add(w, "A", T.ROOM, sq(0, 0, 5, 6), (0, 3), **kw)
    add(w, "B", T.ROOM, sq(5.3, 0, 11, 6), (0, 3), **kw)
    add(w, "C", T.ROOM, sq(0, 0, 5, 6), (3, 6), **kw)
    add(w, "far", T.ROOM, sq(40, 0, 45, 6), (0, 3), **kw)
    add(w, "Wab", T.WALL, sq(5.0, 0, 5.3, 6), (0, 3), exact=False, **slab((5.15, 0), (5.15, 6)))
    add(w, "Wfar", T.WALL, sq(20, 0, 20.3, 6), (0, 3), exact=False, **slab((20.15, 0), (20.15, 6)))
    add(w, "stairs", T.STAIRS, sq(4, 1, 6, 3), (0, 6), **kw)
    return w


def pairs(rels):
    return {(r.source, r.relation, r.target): r for r in rels}


def test_room_adjacency_is_confirmed_across_a_wall_gap_and_never_between_stacked_or_distant_rooms():
    got = pairs(infer_room_adjacency(building(), Z))
    assert set(got) == {("A", "ADJACENT_TO", "B")}
    r = got[("A", "ADJACENT_TO", "B")]
    assert r.verdict.evidence is E.CONFIRMED and abs(r.verdict.measured["plan_gap_m"] - 0.3) < 1e-9
    m = r.metadata()
    assert m["algorithm"] == "room_adjacency/1" and m["thresholds"] == {"touch_tol_m": 0.5, "max_gap_m": 1.5} and m["frame"] == "unrecorded"


def test_adjacency_with_only_bounds_is_a_candidate_not_a_confirmation():
    w = building()
    for e in w.entities.values():
        e.custom_properties.pop("footprint_polygon_xyz_m", None)
    got = pairs(infer_room_adjacency(w, Z))
    assert got[("A", "ADJACENT_TO", "B")].verdict.evidence is E.CANDIDATE


def test_wall_to_room_association_is_derived_and_only_for_walls_on_the_boundary():
    got = pairs(infer_wall_room_association(building(), Z))
    assert ("A", "BOUNDED_BY", "Wab") in got and ("B", "BOUNDED_BY", "Wab") in got and not any(t == "Wfar" for _, _, t in got)
    assert got[("A", "BOUNDED_BY", "Wab")].verdict.evidence is E.CONFIRMED          # exact room + exact wall slab
    assert all(("C" != s) for s, _, _ in got)                                       # the room above does not share the wall's height


def test_storey_membership_assigns_by_elevation_and_the_slab_belongs_to_the_storey_above():
    got = pairs(infer_storey_membership(building(), Z))
    assert {(s, t) for s, _, t in got} == {("A", "S0"), ("B", "S0"), ("C", "S1")}      # "far" overlaps no storey in plan: nothing is inferred for it
    assert all(not r.ambiguous and r.verdict.evidence is E.CONFIRMED for r in got.values())


def test_a_room_that_fits_two_storeys_is_returned_ambiguous_for_both_never_chosen():
    w = building()
    w.entities["S1"].geometry_ids = ["g-S1"]
    w.geometries["g-S1"].bounds_min = Vector3(0, 0, 2.7)                            # overlapping storey bands
    w.geometries["g-S0"].bounds_max = Vector3(12, 6, 4.0)
    w.entities["S1"].custom_properties["footprint_polygon_xyz_m"] = [[x, y, 2.7] for x, y in sq(0, 0, 12, 6)]
    cs = [r for r in infer_storey_membership(w, Z) if r.source == "C"]
    assert {r.target for r in cs} == {"S0", "S1"} and all(r.ambiguous and set(r.candidates_in_group) == {"S0", "S1"} for r in cs)
    assert not [r for r in apply_relations(w, cs).entities["C"].relationships]       # not stored unless explicitly allowed
    assert len(apply_relations(w, cs, include_ambiguous=True).entities["C"].relationships) == 2


def test_vertical_connectivity_requires_stairs_spanning_both_levels_and_overlapping_both_rooms():
    got = pairs(infer_vertical_connectivity(building(), Z))
    assert {(s, t) for s, _, t in got} == {("A", "C"), ("B", "C")} and all(r.verdict.evidence is E.CONFIRMED for r in got.values())
    w = building()
    w.geometries["g-stairs"].bounds_max = Vector3(6, 3, 1.5)                         # stairs that reach only the lower floor
    w.entities["stairs"].custom_properties["footprint_polygon_xyz_m"] = [[x, y, 0] for x, y in sq(4, 1, 6, 3)]
    assert infer_vertical_connectivity(w, Z) == []


def test_opening_hosting_exact_confirms_bounds_only_candidates_and_two_touching_walls_are_ambiguous():
    w = building()
    add(w, "door", T.DOOR, sq(5.0, 2, 5.3, 3), (0, 2.1))                             # exact footprint on the wall
    assert [(r.target, r.verdict.evidence) for r in infer_opening_hosts(w, Z)] == [("Wab", E.CONFIRMED)]
    w.entities["door"].custom_properties.pop("footprint_polygon_xyz_m")
    assert infer_opening_hosts(w, Z)[0].verdict.evidence is E.CANDIDATE
    add(w, "Wab2", T.WALL, sq(5.0, 0, 5.3, 6), (0, 3), exact=False, **slab((5.15, 0), (5.15, 6)))   # a duplicate wall under the same door
    r = infer_opening_hosts(w, Z)
    assert len(r) == 2 and all(x.ambiguous for x in r) and set(r[0].candidates_in_group) == {"Wab", "Wab2"}


def test_mixed_frames_and_relative_scale_vs_metric_yield_unknown_never_a_relationship():
    w = building()
    w.geometries["g-B"].frame = "camera"
    w.geometries["g-A"].frame = "world"
    assert pairs(infer_room_adjacency(w, Z)) == {}
    cfg = InferenceConfig(include_unknown=True)
    u = pairs(infer_room_adjacency(w, Z, cfg=cfg))
    assert u[("A", "ADJACENT_TO", "B")].verdict.evidence is E.UNKNOWN and "different coordinate frames" in u[("A", "ADJACENT_TO", "B")].verdict.basis
    assert not apply_relations(w, infer_all(w, Z, cfg=cfg)).entities["A"].relationships or all(
        r.metadata["evidence_class"] != "UNKNOWN" for r in apply_relations(w, infer_all(w, Z, cfg=cfg)).entities["A"].relationships)


def test_frame_units_and_scale_are_recorded_on_every_relation_and_applied_relations_validate():
    w = building(frame="session-local", units="model_unit", metric="relative")
    rels = infer_all(w, Z)
    assert rels and all(r.frame == "session-local" and r.units == "model_unit" and r.metric_status == "relative" for r in rels)
    before = copy.deepcopy(w).to_json()
    out = apply_relations(w, rels)
    assert w.to_json() == before                                                     # inference + apply never mutate the input
    stored = [r for e in out.entities.values() for r in e.relationships]
    assert stored and all(r.metadata["evidence_class"] in ("CONFIRMED", "CANDIDATE") and r.metadata["algorithm"] and r.metadata["thresholds"] for r in stored)
    assert not any(r.kind.value == "bounded_by" for r in stored)                     # derived relations are never stored
    report = validate_world_ir(out)
    assert not [i for i in report.errors if i.code.startswith("relationship_")]
