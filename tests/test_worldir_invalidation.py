"""Directional invalidation: affected derived elements are invalidated, unrelated parts are not."""

from __future__ import annotations

import copy

from benchmarks.incremental_invalidation_benchmark import build_building
from provenance import Provenance
from world_ir.completeness import assess_world_completeness
from world_ir.incremental import affected_closure
from world_ir.invalidation import plan_geometry_change
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType, Vector3


def test_one_wall_correction_touches_the_wall_its_door_and_the_containers_above_only():
    w = build_building(floors=3, rooms_per_floor=4)
    snapshot = w.to_json()
    plan = plan_geometry_change(w, ["g-wall-1-2-0"])
    assert plan.recompute == {"wall-1-2-0", "door-1-2"}                      # the wall and the door hosted in it
    assert plan.aggregates == {"room-1-2", "storey-1", "building"}           # re-aggregated, not re-derived
    assert "wall-1-2-1" not in plan.recompute | plan.aggregates              # sibling wall untouched
    assert "room-1-1" not in plan.recompute | plan.aggregates                # neighbouring room untouched
    assert len(plan.untouched) == len(w.entities) - 5
    assert plan.completeness_stale and w.to_json() == snapshot               # pure: previous version preserved


def test_edges_touching_the_change_are_rechecked_without_recomputing_the_neighbour():
    w = build_building(floors=1, rooms_per_floor=3)
    plan = plan_geometry_change(w, ["g-room-0-1"])
    assert ("room-0-1", "room-0-0", "adjacent_to") in plan.recheck_edges
    assert ("room-0-2", "room-0-1", "adjacent_to") in plan.recheck_edges
    assert {"room-0-0", "room-0-2"}.isdisjoint(plan.recompute)


def test_legacy_closure_recomputes_the_whole_building_the_plan_does_not():
    w = build_building(floors=3, rooms_per_floor=4)
    assert len(affected_closure(w, ["wall-1-2-0"])) == len(w.entities)
    assert plan_geometry_change(w, ["g-wall-1-2-0"]).recompute_fraction < 0.1


def test_derived_representations_and_shared_geometry_invalidate_every_user():
    w = build_building(floors=1, rooms_per_floor=2)
    w.geometries["g-mesh"] = Geometry(id="g-mesh", type=GeometryType.MESH, derived_from="g-wall-0-0-0",
                                      bounds_min=Vector3(0, 0, 0), bounds_max=Vector3(1, 1, 1), provenance=Provenance.INFERRED)
    w.entities["viz"] = Entity(id="viz", type=EntityType.STRUCTURE, geometry_ids=["g-mesh"], provenance=Provenance.INFERRED)
    w.entities["wall-0-1-0"].geometry_ids.append("g-wall-0-0-0")             # a second entity shares the geometry
    plan = plan_geometry_change(w, ["g-wall-0-0-0"])
    assert {"wall-0-0-0", "wall-0-1-0", "viz"} <= plan.recompute and "g-mesh" in plan.stale_geometries


def test_rooms_derived_from_walls_are_recomputed_when_a_wall_changes():
    w = build_building(floors=1, rooms_per_floor=2)
    w.entities["room-0-0"].custom_properties["derived_from_entity_ids"] = [f"wall-0-0-{k}" for k in range(4)]
    plan = plan_geometry_change(w, ["g-wall-0-0-2"])
    assert "room-0-0" in plan.recompute and "room-0-1" not in plan.recompute


def test_unknown_geometry_and_no_change_plan_nothing():
    w = build_building(floors=1, rooms_per_floor=2)
    for ids in ([], ["no-such-geometry"]):
        plan = plan_geometry_change(w, ids)
        assert not plan.recompute and not plan.aggregates and not plan.completeness_stale
        assert len(plan.untouched) == len(w.entities)


def test_correction_leaves_the_previous_version_intact():
    v1 = build_building(floors=1, rooms_per_floor=2)
    v2 = copy.deepcopy(v1)
    v2.version = 2
    v2.geometries["g-wall-0-0-0"].bounds_max = Vector3(9, 9, 9)
    plan = plan_geometry_change(v2, ["g-wall-0-0-0"])
    assert v1.geometries["g-wall-0-0-0"].bounds_max.x == 5 and plan.recompute
    assert assess_world_completeness(v1).entity_count == assess_world_completeness(v2).entity_count


# ---------------------------------------------------------------- validation policy: persist / export / warning

def test_policy_separates_persistence_blockers_export_blockers_and_warnings():
    import math

    from world_ir.artifact_store import MemoryArtifactStore
    from world_ir.geometry_data import MeshData
    from world_ir.validation import validate_world_ir
    from world_ir.validation_policy import blocking_issues, may_export, may_persist
    from world_ir.world_v1 import WorldIR

    box = lambda gid, lo, hi: Geometry(id=gid, type=GeometryType.BOX, bounds_min=Vector3(*lo), bounds_max=Vector3(*hi),
                                       provenance=Provenance.INFERRED, confidence=0.6)
    own = lambda gid: Entity(id=f"e-{gid}", type=EntityType.STRUCTURE, geometry_ids=[gid], provenance=Provenance.INFERRED, confidence=0.6)

    def world_with(*geoms):
        w = WorldIR(id="w")
        for g in geoms:
            w.geometries[g.id] = g
            w.entities[f"e-{g.id}"] = own(g.id)
        return w

    clean = validate_world_ir(world_with(box("a", (0, 0, 0), (1, 1, 1))))
    assert may_persist(clean) and may_export(clean)

    nan = validate_world_ir(world_with(box("n", (math.nan, 0, 0), (1, 1, 1))))
    assert may_persist(nan) and not may_export(nan)                              # implausible: keep the evidence, do not export it

    dangling = WorldIR(id="d")
    dangling.entities["e"] = Entity(id="e", type=EntityType.ROOM, geometry_ids=["ghost"], provenance=Provenance.INFERRED, confidence=0.6)
    rep = validate_world_ir(dangling)
    assert not may_persist(rep) and not may_export(rep)
    assert {i.code for i in blocking_issues(rep, "persist")} == {"structural"}

    store = MemoryArtifactStore()
    uri, digest = store.put(MeshData(vertices=[(0, 0, 0), (1, 0, 0), (0, 1, 0), (9, 9, 9)], faces=[(0, 1, 2), (0, 1, 2), (0, 0, 1)]).to_bytes())
    ok = Geometry(id="m", type=GeometryType.MESH, data_uri=uri, data_hash=digest, bounds_min=Vector3(0, 0, 0), bounds_max=Vector3(9, 9, 9),
                  provenance=Provenance.INFERRED, confidence=0.6)
    rep = validate_world_ir(world_with(ok), artifact_store=store)
    warned = {i.code for i in rep.warnings}
    assert {"geometry_degenerate_triangles", "geometry_duplicate_triangles", "geometry_unreferenced_vertices"} <= warned
    assert may_persist(rep) and may_export(rep)                                  # mesh defects are reported, never blocking

    bad = Geometry(**{**ok.__dict__, "id": "bad", "data_hash": "0" * 64})
    rep = validate_world_ir(world_with(bad), artifact_store=store)
    assert not may_persist(rep) and "geometry_payload_hash_mismatch" in {i.code for i in blocking_issues(rep, "persist")}


# ---------------------------------------------------------------- staged building accounting: derived vs not derived

def test_stage_report_never_invents_missing_stages_and_flags_unevidenced_ones():
    from world_ir.building_stages import building_stage_report
    from world_ir.schema_v1 import Observation
    from world_ir.unknown_region import add_unknown_region
    from world_ir.world_v1 import WorldIR

    empty = building_stage_report(WorldIR(id="e"))
    assert all(s.status == "not_derived" and s.count == 0 for s in empty.stages) and len(empty.stages) == 10

    w = build_building(floors=1, rooms_per_floor=2)
    rep = building_stage_report(w)
    assert rep.stage("6_rooms").status == "derived_unevidenced" and rep.stage("6_rooms").unevidenced == ("room-0-0", "room-0-1")
    assert rep.stage("9_object_placements").status == "not_derived"          # nothing was supplied, nothing was made up
    assert rep.stage("7_room_connectivity").status == "derived" and rep.stage("7_room_connectivity").count == 1
    for e in w.entities.values():
        e.observations.append(Observation(id=f"obs-{e.id}", sensor_type="synthetic", confidence=0.5))
    rep = building_stage_report(w)
    assert rep.stage("6_rooms").status == "derived" and rep.stage("4_walls").status == "derived"

    add_unknown_region(w, "attic", "not captured")
    rep = building_stage_report(w)
    assert rep.unknown_regions == ("attic",) and rep.stage("6_rooms").count == 2   # an unknown region is not a derived room


# ---------------------------------------------------------------- oracle proof: no under-invalidation

def test_plan_never_under_invalidates_against_an_independent_from_scratch_oracle():
    from benchmarks.incremental_invalidation_benchmark import run_oracle

    r = run_oracle(floors=2, rooms=4, singles=60, multis=30, seed=7)
    assert r["cases"] == 90 and r["required_entities"] > 0
    assert r["missing_entities"] == 0 and r["missing_edges"] == 0, r["under_invalidation_failures"]
    assert r["planned_entities"] < r["world_entities"] * r["cases"] * 0.5      # and it is still selective


def test_the_oracle_catches_a_plan_that_forgets_aggregates_or_hosted_children():
    import copy

    from benchmarks.incremental_invalidation_benchmark import derive_state
    from world_ir.schema_v1 import Vector3

    base = build_building(floors=2, rooms_per_floor=3)
    w = copy.deepcopy(base)
    g = w.geometries["g-wall-1-1-0"]
    g.bounds_max = Vector3(g.bounds_max.x + .4, g.bounds_max.y, g.bounds_max.z)
    b, a = derive_state(base)[0], derive_state(w)[0]
    required = {e for e in a if a[e] != b[e]}
    assert required == {"wall-1-1-0", "door-1-1", "room-1-1", "storey-1", "building"}
    direct_only = {"wall-1-1-0"}                                    # a plan that stops at the geometry's own entity
    assert required - direct_only                                   # ... would be caught as under-invalidating
    plan = plan_geometry_change(w, ["g-wall-1-1-0"])
    assert required <= plan.recompute | plan.aggregates


# ---------------------------------------------------------------- typed graph, cycles, unresolved metadata, order, stale

def test_cycles_and_unresolved_dependencies_are_reported_and_planning_terminates():
    from world_ir.invalidation import plan_changes

    w = build_building(floors=1, rooms_per_floor=2)
    w.entities["wall-0-0-1"].custom_properties["derived_from_entity_ids"] = ["wall-0-0-2"]
    w.entities["wall-0-0-2"].custom_properties["derived_from_entity_ids"] = ["wall-0-0-1", "ghost-wall"]
    plan = plan_changes(w, ["g-wall-0-0-1"])
    assert ("wall-0-0-1", "wall-0-0-2") in {tuple(sorted(c)) for c in plan.cycles}
    assert ("wall-0-0-2", "ghost-wall", "derived_from_entity") in plan.unresolved
    assert {"wall-0-0-1", "wall-0-0-2"} <= plan.recompute


def test_execution_order_is_deterministic_dependencies_first_then_aggregates_deepest_first():
    from world_ir.invalidation import plan_changes

    w = build_building(floors=2, rooms_per_floor=2)
    p1, p2 = plan_changes(w, ["g-wall-1-0-0"]), plan_changes(w, ["g-wall-1-0-0"])
    assert p1.order == p2.order
    assert p1.order.index("wall-1-0-0") < p1.order.index("door-1-0") < p1.order.index("room-1-0") \
        < p1.order.index("storey-1") < p1.order.index("building")


def test_entity_corrections_and_simultaneous_changes_union_their_effects_without_touching_the_rest():
    from world_ir.invalidation import plan_changes

    w = build_building(floors=2, rooms_per_floor=3)
    a = plan_changes(w, ["g-wall-0-0-0"])
    b = plan_changes(w, ["g-wall-1-2-3"], ["room-0-1"])
    both = plan_changes(w, ["g-wall-0-0-0", "g-wall-1-2-3"], ["room-0-1"])
    assert both.recompute == a.recompute | b.recompute and both.aggregates == (a.aggregates | b.aggregates) - both.recompute
    assert "room-1-0" in both.untouched


def test_stale_derived_representations_are_detected_and_missing_stamps_are_not_called_fresh():
    from world_ir.invalidation import stale_representations

    w = build_building(floors=1, rooms_per_floor=1)
    src = w.geometries["g-wall-0-0-0"]
    src.created_in_version = 3
    w.geometries["g-lod"] = Geometry(id="g-lod", type=GeometryType.MESH, derived_from=src.id, created_in_version=2,
                                     bounds_min=Vector3(0, 0, 0), bounds_max=Vector3(1, 1, 1), provenance=Provenance.INFERRED)
    w.geometries["g-unstamped"] = Geometry(id="g-unstamped", type=GeometryType.MESH, derived_from=src.id,
                                           bounds_min=Vector3(0, 0, 0), bounds_max=Vector3(1, 1, 1), provenance=Provenance.INFERRED)
    got = {g: why for g, _, why in stale_representations(w)}
    assert got["g-lod"].startswith("stale") and got["g-unstamped"].startswith("unverifiable")


# ---------------------------------------------------------------- policy wired into real persistence / export callers

def _bad_world(kind: str):
    import math

    from world_ir.world_v1 import WorldIR

    w = WorldIR(id="w-" + kind)
    g = Geometry(id="g", type=GeometryType.BOX, bounds_min=Vector3(math.nan if kind == "nan" else 0, 0, 0), bounds_max=Vector3(1, 1, 1),
                 provenance=Provenance.INFERRED, confidence=0.6)
    w.geometries["g"] = g
    w.entities["e"] = Entity(id="e", type=EntityType.STRUCTURE, geometry_ids=["g" if kind != "dangling" else "ghost"],
                             provenance=Provenance.INFERRED, confidence=0.6)
    return w


def test_world_store_enforce_policy_blocks_integrity_failures_but_stores_implausible_worlds(tmp_path):
    import pytest

    from world_ir.validation_policy import PolicyBlockedError
    from worldstore.store import WorldStore

    store = WorldStore(tmp_path)
    with pytest.raises(PolicyBlockedError) as exc:
        store.save_version(_bad_world("dangling"), parent=None, enforce_policy=True)
    assert exc.value.stage == "persist" and "ghost" in str(exc.value)
    assert store.save_version(_bad_world("nan"), parent=None, enforce_policy=True).version_id   # implausible: still persisted
    assert store.save_version(_bad_world("dangling"), parent=None).version_id                    # default behaviour unchanged


def test_sdk_export_gate_refuses_what_validation_says_is_not_exportable():
    import pytest

    from sdk import reality
    from world_ir.validation_policy import PolicyBlockedError

    with pytest.raises(PolicyBlockedError) as exc:
        reality.export(_bad_world("nan"), "gltf", gate=True)
    assert exc.value.stage == "export" and any("non-finite" in str(i) for i in exc.value.issues)
    content, _report = reality.export(_bad_world("nan"), "gltf")                                 # opt-in: default unchanged
    assert content


def test_policy_dispositions_categories_and_informational_findings():
    from world_ir.validation import validate_world_ir
    from world_ir.validation_policy import Disposition, category_of, dispositions_of, evaluate

    d = evaluate(validate_world_ir(_bad_world("nan")))
    assert not d.may_export and not d.may_compile and d.may_persist and d.by_category["geometry"] >= 1
    issue = next(i for i in d.export_blockers if i.code == "geometry_non_finite_bounds")
    assert dispositions_of(issue) == {Disposition.BLOCK_COMPILATION, Disposition.BLOCK_EXPORT} and category_of(issue) == "geometry"
    dangling = evaluate(validate_world_ir(_bad_world("dangling")))
    assert not dangling.may_persist and dangling.by_category["schema"] >= 1
