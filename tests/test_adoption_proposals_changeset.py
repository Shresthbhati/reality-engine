"""Proposal engine core: matching + change set (parity with the legacy route, defect, ambiguity, Rule 18, scale)."""

from __future__ import annotations

import random
import time

import pytest

from adoption.proposals.changeset import compute_changeset
from adoption.proposals.entity_matching import match_entities
from world_ir.schema_v1 import Entity, EntityType
from world_ir.world_v1 import WorldIR
from worldgraph.contracts import ChangeSet

W, D = EntityType.WALL, EntityType.DOOR


def ent(eid, x=None, *, type=W, y=0.0, z=0.0, conf=None, cp=None, via="transform"):
    cp = dict(cp or {})
    tf = None
    if x is not None:
        if via == "transform":
            tf = {"position": {"x": x, "y": y, "z": z}}
        elif via == "list":
            tf = {"position": [x, y, z]}
        else:
            cp[via] = [x, y, z]
    return Entity(id=eid, type=type, transform=tf, confidence=conf, custom_properties=cp)


def world(*ents):
    return WorldIR(entities={e.id: e for e in ents})


def run(base, cand, edited=None):
    ms = match_entities(base, cand)
    return compute_changeset(base, cand, ms, edited), ms


# name, base entities, candidate entities, user_edited_ids, {base id -> candidate id} for spatial matches
PARITY = [
    ("id_dist_0", [ent("a", 0)], [ent("a", 0)], None, {}),
    ("id_dist_0.02_edge", [ent("a", 0)], [ent("a", 0.02)], None, {}),
    ("id_dist_0.03_updated", [ent("a", 0)], [ent("a", 0.03)], None, {}),
    ("id_dist_0.05_edge", [ent("a", 0)], [ent("a", 0.05)], None, {}),
    ("id_dist_0.06_clash", [ent("a", 0)], [ent("a", 0.06)], None, {}),
    ("id_no_position_either", [ent("a")], [ent("a")], None, {}),
    ("id_no_position_candidate", [ent("a", 1)], [ent("a")], None, {}),
    ("id_user_edit_set_close", [ent("a", 0)], [ent("a", 0.01)], {"a"}, {}),
    ("id_user_edit_set_far", [ent("a", 0)], [ent("a", 0.03)], {"a"}, {}),
    ("id_user_edit_flag_far", [ent("a", 0, cp={"is_manual_edit": True})], [ent("a", 0.04)], None, {}),
    ("id_user_edit_manual_flag", [ent("a", 0, cp={"manual_edit": True})], [ent("a", 0.021)], None, {}),
    ("id_partial_coverage_close", [ent("a", 0)], [ent("a", 0, cp={"coverage_state": "PARTIALLY_OBSERVED"})], None, {}),
    ("id_partial_flag_updated_band", [ent("a", 0)], [ent("a", 0.03, cp={"partially_observed": True})], None, {}),
    ("id_partial_uncertain_flag", [ent("a", 0)], [ent("a", 0.0, cp={"uncertain": True})], None, {}),
    ("id_partial_low_confidence", [ent("a", 0)], [ent("a", 0, conf=0.3)], None, {}),
    ("id_confidence_at_threshold_not_partial", [ent("a", 0)], [ent("a", 0, conf=0.5)], None, {}),
    ("id_partial_but_far_is_conflict", [ent("a", 0)], [ent("a", 0.08, conf=0.1)], None, {}),
    ("new_no_neighbour", [ent("a", 0)], [ent("n", 5)], None, {}),
    ("new_empty_base", [], [ent("n", 0)], None, {}),
    ("new_other_type_nearby", [ent("a", 0, type=D)], [ent("n", 0.01, type=W)], None, {}),
    ("new_no_position", [ent("a", 0)], [ent("n")], None, {}),
    ("new_beyond_0.15", [ent("a", 0)], [ent("n", 0.16)], None, {}),
    ("new_partial_is_uncertain", [ent("a", 0)], [ent("n", 9, conf=0.2)], None, {}),
    ("spatial_matched", [ent("a", 0)], [ent("n", 0.01)], None, {"a": "n"}),
    ("spatial_matched_0.02_edge", [ent("a", 0)], [ent("n", 0.02)], None, {"a": "n"}),
    ("spatial_updated", [ent("a", 0)], [ent("n", 0.03)], None, {"a": "n"}),
    ("spatial_updated_0.05_edge", [ent("a", 0)], [ent("n", 0.05)], None, {"a": "n"}),
    ("spatial_ambiguous_proximity", [ent("a", 0)], [ent("n", 0.10)], None, {}),
    ("spatial_user_edit_close", [ent("a", 0)], [ent("n", 0.01)], {"a"}, {}),
    ("spatial_user_edit_updated_band", [ent("a", 0, cp={"is_manual_edit": True})], [ent("n", 0.04)], None, {}),
    ("spatial_partial_close_uncertain", [ent("a", 0)], [ent("n", 0.01, conf=0.4)], None, {}),
    ("spatial_partial_updated_band_quirk", [ent("a", 0)], [ent("n", 0.03, conf=0.4)], None, {"a": "n"}),
    ("spatial_position_m_property", [ent("a", 0, via="position_m")], [ent("n", 0.01, via="position_m")], None, {"a": "n"}),
    ("spatial_list_transform", [ent("a", 0, via="list")], [ent("n", 0.03, via="list")], None, {"a": "n"}),
    ("spatial_mixed_position_sources", [ent("a", 0, via="start_xyz_m")], [ent("n", 0.01, via="list")], None, {"a": "n"}),
    (
        "mixed_world",
        [ent("a", 0), ent("b", 10), ent("c", 20), ent("d", 30, type=D), ent("e", 40)],
        [ent("a", 0.01), ent("b", 10.04), ent("x", 20.01), ent("y", 30.5, type=D), ent("z", 99), ent("e", 40.2)],
        {"e"},
        {"c": "x"},
    ),
]


@pytest.mark.parametrize("name,base,cand,edited,b2c", PARITY, ids=[p[0] for p in PARITY])
def test_parity_with_legacy_change_set(name, base, cand, edited, b2c):
    from apps.api.routes_adoptions import _compute_change_set

    base_w, cand_w = world(*base), world(*cand)
    legacy, _ = _compute_change_set(base_w, cand_w, set(edited) if edited else None)
    new, _ = run(base_w, cand_w, set(edited) if edited else None)
    expected = {k: sorted(b2c.get(i, i) for i in getattr(legacy, k)) for k in ("matched", "new", "updated", "uncertain", "conflicting")}
    assert new.legacy_dict() == expected


def test_parity_table_is_big_enough():
    assert len(PARITY) >= 25


def test_spatial_updates_are_listed_under_the_candidate_id_so_commit_can_find_them():
    """Legacy defect: it listed the BASE id, commit looks ids up in the CANDIDATE world, the update was dropped."""
    from apps.api.routes_adoptions import _compute_change_set

    base_w, cand_w = world(ent("base-1", 0), ent("base-2", 5)), world(ent("cand-1", 0.03), ent("cand-2", 5.01))
    legacy, _ = _compute_change_set(base_w, cand_w)
    assert [i for i in legacy.updated + legacy.matched if i not in cand_w.entities] == ["base-1", "base-2"]  # the defect

    cs, ms = run(base_w, cand_w)
    assert (cs.updated, cs.matched) == (("cand-1",), ("cand-2",))
    assert all(i in cand_w.entities for i in cs.updated + cs.matched)
    pairs = {m.candidate_id: (m.base_id, round(m.distance_m, 3)) for m in ms}
    assert pairs == {"cand-1": ("base-1", 0.03), "cand-2": ("base-2", 0.01)}


def test_equidistant_bases_are_ambiguous_and_never_silently_picked():
    base_w, cand_w = world(ent("a", 0), ent("b", 0.04)), world(ent("n", 0.02))
    cs, ms = run(base_w, cand_w)
    (m,) = ms
    assert m.ambiguous and m.base_id is None and m.runner_up_distance_m is not None
    assert cs.ambiguous == cs.conflicting == ("n",) and not (cs.matched or cs.updated or cs.new)
    assert dict(cs.conflict_reasons) == {"n": "ambiguous_match"}


def test_a_clear_nearest_is_not_ambiguous():
    cs, ms = run(world(ent("a", 0), ent("b", 0.05)), world(ent("n", 0.005)))
    assert ms[0].base_id == "a" and not ms[0].ambiguous and cs.matched == ("n",)


def test_two_candidates_racing_for_one_base_nearer_wins_other_is_contended():
    base_w, cand_w = world(ent("a", 0)), world(ent("far", 0.015), ent("near", 0.01))
    cs, ms = run(base_w, cand_w)
    by = {m.candidate_id: m for m in ms}
    assert by["near"].base_id == "a" and not by["near"].contended
    assert by["far"].base_id is None and by["far"].contended
    assert cs.matched == ("near",) and cs.conflicting == ("far",)
    assert dict(cs.conflict_reasons) == {"far": "contended"}


def test_an_id_match_beats_a_spatial_claimant_on_the_same_base():
    base_w, cand_w = world(ent("a", 0)), world(ent("a", 0.019), ent("n", 0.0))
    cs, ms = run(base_w, cand_w)
    assert {m.candidate_id: m.contended for m in ms} == {"a": False, "n": True}
    assert cs.matched == ("a",) and cs.conflicting == ("n",)


def _random_case(rng, n_base=40, n_cand=40):
    types = [W, D, EntityType.COLUMN]
    base = [ent(f"b{i}", rng.uniform(0, 2), type=rng.choice(types), y=rng.uniform(0, 2)) for i in range(n_base)]
    cand = []
    for i in range(n_cand):
        src = rng.choice(base)
        same_id = rng.random() < 0.4
        x = src.transform["position"]["x"] + rng.choice([0.0, 0.01, 0.03, 0.06, 0.1, 0.5]) * rng.choice([-1, 1])
        cand.append(ent(src.id if same_id else f"c{i}", x, type=src.type if rng.random() < 0.8 else rng.choice(types),
                        y=src.transform["position"]["y"], conf=rng.choice([None, None, 0.3])))
    # candidate ids must be unique
    return base, list({c.id: c for c in cand}.values())


@pytest.mark.parametrize("seed", range(8))
def test_result_is_independent_of_input_order(seed):
    rng = random.Random(seed)
    base, cand = _random_case(rng)
    edited = {b.id for b in rng.sample(base, 8)}
    ref, _ = run(world(*base), world(*cand), edited)
    for _ in range(3):
        b2, c2 = base[:], cand[:]
        rng.shuffle(b2)
        rng.shuffle(c2)
        again, _ = run(world(*b2), world(*c2), edited)
        assert again == ref


@pytest.mark.parametrize("seed", range(8))
def test_rule_18_and_partition_invariants(seed):
    rng = random.Random(100 + seed)
    base, cand = _random_case(rng)
    edited = {b.id for b in rng.sample(base, 15)}
    base_w, cand_w = world(*base), world(*cand)
    cs, ms = run(base_w, cand_w, edited)
    states = [cs.matched, cs.new, cs.updated, cs.uncertain, cs.conflicting]
    flat = [i for s in states for i in s]
    assert sorted(flat) == sorted(cand_w.entities) and len(flat) == len(set(flat))  # exactly one state each
    assert set(cs.ambiguous) <= set(cs.conflicting)
    for m in ms:
        if m.base_id in edited and (m.distance_m or 0.0) > 0.02:  # a manual edit is never overwritten silently
            assert m.candidate_id in cs.conflicting
    # an updated candidate is never paired with a user-edited base entity
    assert all(next(m for m in ms if m.candidate_id == c).base_id not in edited for c in cs.updated)


def test_summary_contract_and_dict_shapes():
    cs, _ = run(world(ent("a", 0)), world(ent("a", 0.03), ent("n", 9)))
    assert cs.summary() == {"total_candidate_entities": 2, "matched_count": 0, "new_count": 1, "updated_count": 1,
                            "uncertain_count": 0, "conflicting_count": 0, "ambiguous_count": 0}
    assert set(cs.legacy_dict()) == {"matched", "new", "updated", "uncertain", "conflicting"}
    assert set(cs.to_dict()) >= set(cs.legacy_dict()) | {"ambiguous", "matches", "conflict_reasons"}
    c = cs.to_contract()
    assert isinstance(c, ChangeSet) and c.updated == ("a",) and c.new == ("n",)
    cs2, _ = run(world(ent("a", 0)), world(ent("a", 0.08)))
    assert cs2.to_contract().conflicting[0].kind == "geometric_clash"


def test_a_candidate_without_a_match_record_is_refused():
    with pytest.raises(ValueError, match="no match record"):
        compute_changeset(world(), world(ent("n", 0)), ())


def test_scale_5000_by_5000_matches_fast_without_pairwise_loops():
    rng = random.Random(7)
    types = [W, D, EntityType.COLUMN, EntityType.BEAM, EntityType.WINDOW]
    base = [ent(f"b{i}", rng.uniform(0, 200), type=types[i % 5], y=rng.uniform(0, 200), z=rng.uniform(0, 30)) for i in range(5000)]
    cand = []
    for i, b in enumerate(base):
        p = b.transform["position"]
        # half keep the id (id match), half are new ids placed 1 cm off (spatial match)
        cand.append(ent(b.id if i % 2 else f"c{i}", p["x"] + 0.01, type=b.type, y=p["y"], z=p["z"]))
    base_w, cand_w = world(*base), world(*cand)
    t0 = time.perf_counter()
    cs, ms = run(base_w, cand_w)
    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0, f"matching 5000x5000 took {elapsed:.1f}s"
    assert len(ms) == 5000 and len(cs.matched) + len(cs.conflicting) + len(cs.updated) + len(cs.new) == 5000
    assert sum(m.method == "spatial" for m in ms) > 2000
