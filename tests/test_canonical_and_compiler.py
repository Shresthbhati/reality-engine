"""Canonical hashing / schema upgrade, and the per-entity incremental derived-state engine."""

from __future__ import annotations

import copy
import json
import math
import random
from pathlib import Path

import pytest

import world_ir.canonical as C
from benchmarks.incremental_invalidation_benchmark import build_building
from world_ir.canonical import SchemaError, canonical_hash, canonical_json, element_hashes, load_world, upgrade, verify_roundtrip
from world_ir.derived_state import DEFAULT_RULES, DerivedRule, DerivedStateEngine
from world_ir.schema_v1 import Vector3
from world_ir.world_v1 import WorldIR

GOLDEN = Path(__file__).resolve().parent.parent / "datasets" / "south_building" / "runs" / "worldir" / "world.json"


# ---------------------------------------------------------------- canonical form, hashing, upgrade

def test_hash_is_deterministic_ignores_volatile_bookkeeping_and_sees_real_changes():
    w = build_building(1, 3)
    h = canonical_hash(w)
    w2 = copy.deepcopy(w)
    w2.modified_at, w2.created_at = 123.0, 456.0
    assert canonical_hash(w2) == h and canonical_hash(w2, include_volatile=True) != canonical_hash(w, include_volatile=True)
    w2.geometries["g-wall-0-0-0"].bounds_max = Vector3(9, 9, 9)
    assert canonical_hash(w2) != h
    assert canonical_json(w) == canonical_json(copy.deepcopy(w))


def test_a_non_finite_number_has_no_canonical_form_and_the_round_trip_check_says_why():
    w = build_building(1, 2)
    w.geometries["g-wall-0-0-0"].bounds_min = Vector3(math.nan, 0, 0)
    with pytest.raises(ValueError):
        canonical_hash(w)
    assert verify_roundtrip(w)[0].startswith("no canonical form")
    assert verify_roundtrip(build_building(2, 3)) == []


def test_element_hashes_change_only_for_the_element_that_changed():
    w = build_building(1, 3)
    before = element_hashes(w)
    w.geometries["g-wall-0-1-2"].bounds_max = Vector3(7, 7, 7)
    w.entities["room-0-0"].name = "renamed"
    after = element_hashes(w)
    assert {k for k in after["geometries"] if after["geometries"][k] != before["geometries"][k]} == {"g-wall-0-1-2"}
    assert {k for k in after["entities"] if after["entities"][k] != before["entities"][k]} == {"room-0-0"}


def test_upgrade_accepts_current_refuses_future_and_malformed_and_uses_registered_steps(monkeypatch):
    d = build_building(1, 1).to_dict()
    assert upgrade(d) == d and upgrade(d) is not d
    for bad in ({**d, "schema_version": 2}, {**d, "schema_version": "1"}, {**d, "schema_version": True}, {**d, "schema_version": 0}):
        with pytest.raises(SchemaError):
            upgrade(bad)
    with pytest.raises(SchemaError):
        upgrade([])
    monkeypatch.setattr(C, "CURRENT_SCHEMA", 3)
    with pytest.raises(SchemaError, match="no migration from schema 1"):
        upgrade(d)
    monkeypatch.setattr(C, "SCHEMA_MIGRATIONS", {1: lambda x: {**x, "step1": True}, 2: lambda x: {**x, "step2": True}})
    out = upgrade(d)
    assert out["schema_version"] == 3 and out["step1"] and out["step2"] and "step1" not in d


def test_load_world_takes_text_or_dict_and_the_golden_world_round_trips_canonically():
    w = build_building(1, 2)
    assert canonical_hash(load_world(w.to_json())) == canonical_hash(load_world(w.to_dict())) == canonical_hash(w)
    if GOLDEN.is_file():
        g = load_world(GOLDEN.read_text(encoding="utf-8"))
        assert verify_roundtrip(g) == []


# ---------------------------------------------------------------- derived state engine

ENGINE = DerivedStateEngine(DEFAULT_RULES)


def test_full_build_aggregates_extents_up_the_hierarchy():
    w = build_building(2, 3)
    s = ENGINE.build_full(w)
    ext = lambda e: s.values[("aggregate_extent", e)]
    assert ext("building") == [[0.0, 0.0, 0.0], [15.0, 5.0, 6.0]] and ext("storey-1")[0][2] == 3.0
    assert s.cycles == () and not s.failed and s.diagnostics["recomputed"] == len(w.entities)


def test_rebuild_after_a_correction_recomputes_a_sliver_reuses_the_rest_and_equals_the_full_build():
    w = build_building(3, 4)
    s0 = ENGINE.build_full(w)
    w.geometries["g-wall-1-2-0"].bounds_max = Vector3(w.geometries["g-wall-1-2-0"].bounds_max.x, w.geometries["g-wall-1-2-0"].bounds_max.y + 9, 3.0 + 1)
    s1 = ENGINE.rebuild(w, s0)
    assert ENGINE.check_equivalence(w, s1) == []
    d = s1.diagnostics
    assert d["recomputed"] <= 6 and d["reused_untouched"] > len(w.entities) - 10


def test_early_cutoff_stops_propagation_when_a_change_does_not_alter_the_aggregate():
    w = build_building(2, 3)
    s0 = ENGINE.build_full(w)
    g = w.geometries["g-door-0-1"]
    g.bounds_max = Vector3(g.bounds_max.x - 0.2, g.bounds_max.y, g.bounds_max.z)       # a door shrinks inside its wall/room extents
    s1 = ENGINE.rebuild(w, s0)
    assert ENGINE.check_equivalence(w, s1) == []
    assert s1.diagnostics["recomputed_keys"] == [("aggregate_extent", "door-0-1")]            # only the door's own value changed
    assert s1.diagnostics["early_cutoff"] == 4                                                 # wall, room, storey, building: re-keyed, unchanged, reused


def test_random_correction_sequences_never_leave_a_stale_value_even_with_a_lying_plan():
    from world_ir.invalidation import plan_changes

    rng = random.Random(2026)
    w = build_building(2, 4)
    state = ENGINE.build_full(w)
    gids = sorted(w.geometries)
    for step in range(40):
        for gid in rng.sample(gids, rng.randint(1, 3)):
            g = w.geometries[gid]
            g.bounds_max = Vector3(g.bounds_max.x + rng.uniform(-0.3, 0.9), g.bounds_max.y + rng.uniform(-0.3, 0.9), g.bounds_max.z)
        lying = plan_changes(w, [])                                                    # claims nothing changed
        state = ENGINE.rebuild(w, state, plan=lying if step % 2 else None)
        assert ENGINE.check_equivalence(w, state) == [], f"stale output after step {step}"


def test_added_and_removed_entities_are_handled():
    w = build_building(1, 3)
    s0 = ENGINE.build_full(w)
    gone = w.entities.pop("wall-0-1-3")
    w.geometries.pop(gone.geometry_ids[0])
    s1 = ENGINE.rebuild(w, s0)
    assert ("aggregate_extent", "wall-0-1-3") not in s1.values and ENGINE.check_equivalence(w, s1) == []


def test_a_failing_rule_keeps_the_old_value_blocks_dependents_and_recovers_on_the_next_rebuild():
    boom = {"on": False}

    def compute(world, entity, deps):
        if boom["on"] and entity.id == "wall-0-0-0":
            raise RuntimeError("meshing failed")
        return DEFAULT_RULES[0].compute(world, entity, deps)

    eng = DerivedStateEngine([DerivedRule("aggregate_extent", lambda e: True, compute)])
    w = build_building(1, 2)
    s0 = eng.build_full(w)
    g = w.geometries["g-wall-0-0-0"]
    g.bounds_max = Vector3(g.bounds_max.x + 5, g.bounds_max.y, g.bounds_max.z)
    boom["on"] = True
    s1 = eng.rebuild(w, s0)
    assert ("aggregate_extent", "wall-0-0-0") in s1.failed and "meshing failed" in s1.failed[("aggregate_extent", "wall-0-0-0")]
    assert s1.values[("aggregate_extent", "wall-0-0-0")] == s0.values[("aggregate_extent", "wall-0-0-0")]      # old value kept, flagged stale
    assert {"room-0-0", "storey-0", "building"} <= {e for _, e in s1.stale} and "door-0-0" in s1.diagnostics["blocked_entities"]
    boom["on"] = False
    s2 = eng.rebuild(w, s1)
    assert not s2.failed and not s2.stale and eng.check_equivalence(w, s2) == []


def test_cycles_are_reported_and_the_build_still_terminates():
    w = build_building(1, 2)
    w.entities["wall-0-0-1"].custom_properties["derived_from_entity_ids"] = ["wall-0-0-2"]
    w.entities["wall-0-0-2"].custom_properties["derived_from_entity_ids"] = ["wall-0-0-1"]
    s = ENGINE.build_full(w)
    assert any({"wall-0-0-1", "wall-0-0-2"} <= set(c) for c in s.cycles) and s.diagnostics["cycles"]
    assert ("aggregate_extent", "building") in s.values


def test_rule_version_is_part_of_the_key_so_changing_a_rule_recomputes_everything_it_covers():
    w = build_building(1, 2)
    r1 = DerivedRule("x", lambda e: True, lambda *_: 1, version="1")
    r2 = DerivedRule("x", lambda e: True, lambda *_: 2, version="2")
    s1 = DerivedStateEngine([r1]).build_full(w)
    s2 = DerivedStateEngine([r2]).rebuild(w, s1)
    assert s2.diagnostics["recomputed"] == len(w.entities) and set(s2.values.values()) == {2}


# ---------------------------------------------------------------- artifact store: concurrent identical put (Windows)

def test_put_tolerates_a_concurrent_writer_that_already_placed_the_identical_blob(tmp_path, monkeypatch):
    import os

    from world_ir.artifact_store import FileArtifactStore

    store = FileArtifactStore(tmp_path)
    real = os.replace

    def racing(src, dst):
        real(src, dst)                                   # the other writer's replace lands first ...
        raise PermissionError(13, "Access is denied")    # ... and ours is refused, as Windows does

    monkeypatch.setattr(os, "replace", racing)
    uri, digest = store.put(b"same bytes")
    assert store.get(uri) == b"same bytes"

    def refused(src, dst):
        raise PermissionError(13, "Access is denied")      # nothing intact at the destination: a real failure

    monkeypatch.setattr(os, "replace", refused)
    with pytest.raises(PermissionError):
        store.put(b"other bytes")
