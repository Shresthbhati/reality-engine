"""Conflict engine: detect -> resolve -> apply, Rule 18 invariants, determinism, ancestor modes, scale."""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from adoption.conflicts.apply import apply_plan
from adoption.conflicts.detect import EntityConflict, detect_conflicts, resolve_ancestor
from adoption.conflicts.policies import POLICIES
from adoption.conflicts.resolve import (
    IncompletePlanError,
    Resolution,
    ResolutionError,
    applicable_actions,
    build_merge_plan,
)
from adoption.errors import http_status_for
from adoption.proposals.changeset import is_user_edit
from adoption.proposals.entity_matching import match_entities
from worldgraph.dag import VersionDag, VersionNode


@dataclass
class T:
    id: str
    type: str = "wall"
    name: str = ""
    transform: dict | None = None
    custom_properties: dict = field(default_factory=dict)
    confidence: float | None = None
    provenance: str = "RECONSTRUCTED"


@dataclass
class W:
    entities: dict


def ent(eid, x=0.0, **kw):
    return T(eid, transform={"position": [x, 0.0, 0.0]}, **kw)


def world(*ents):
    return W({e.id: e for e in ents})


def run(anc, head, cand, ids=None, res=(), policy="never_silent"):
    rep = detect_conflicts(anc, head, cand, match_entities(head, cand), ids)
    return rep, build_merge_plan(rep, res, policy)


def kinds(rep):
    return {c.entity_id: c.kind for c in rep.conflicts}


# ---- spatial match: the answer to "how do matched candidates apply at commit" ----


def test_spatial_match_replaces_base_entity_instead_of_duplicating():
    head, cand = world(ent("base-1", 1.0, name="old")), world(ent("cand-9", 1.01, name="new"))
    rep, plan = run(None, head, cand)
    assert rep.ancestor_mode == "none" and not rep.conflicts
    (op,) = plan.ops
    assert (op.kind, op.target_id, op.source_id, op.fields, op.origin) == ("replace", "base-1", "cand-9", ("name",), "auto")
    res = apply_plan(head.entities, cand.entities, plan)
    assert set(res.entities) == {"base-1"}  # no duplicate, candidate id absent
    assert res.entities["base-1"].id == "base-1" and res.entities["base-1"].name == "new"


def test_unpaired_candidate_is_added_under_its_own_id():
    head, cand = world(ent("a", 0.0)), world(ent("a", 0.0), ent("n", 50.0, name="fresh"))
    _, plan = run(None, head, cand)
    assert [(o.kind, o.target_id) for o in plan.ops] == [("add", "n")]
    assert set(apply_plan(head.entities, cand.entities, plan).entities) == {"a", "n"}


# ---- Rule 18 ----


def test_user_edited_spatial_match_is_a_conflict_and_needs_explicit_accept():
    head = world(ent("b", 1.0, name="mine", custom_properties={"is_manual_edit": True}))
    cand = world(ent("c", 1.01, name="theirs"))
    rep, plan = run(None, head, cand)
    assert kinds(rep) == {"b": "edit_vs_reconstruction"} and rep.conflicts[0].protected and not rep.auto
    assert not plan.is_complete
    with pytest.raises(IncompletePlanError):
        apply_plan(head.entities, cand.entities, plan)
    for pol in ("never_silent", "prefer_theirs"):  # neither may take theirs for a user edit
        assert not run(None, head, cand, policy=pol)[1].is_complete
    _, plan = run(None, head, cand, res=[Resolution("b", "accept_reconstruction")])
    out = apply_plan(head.entities, cand.entities, plan).entities
    assert set(out) == {"b"} and out["b"].name == "theirs"
    _, plan = run(None, head, cand, res=[Resolution("b", "keep_edit")])
    res = apply_plan(head.entities, cand.entities, plan)
    assert res.entities["b"].name == "mine" and res.report.preserved_user_edits == ("b",)


def test_user_edited_entity_gets_no_automatic_theirs_only_change_even_with_ancestor():
    anc = world(ent("e", 0.0, name="a"))
    head = world(ent("e", 0.0, name="a", custom_properties={"is_manual_edit": True}))
    cand = world(ent("e", 0.0, name="b"))
    rep, plan = run(anc, head, cand)
    (c,) = rep.conflicts
    assert c.kind == "edit_vs_reconstruction" and [f.field for f in c.fields] == ["name"] and not plan.is_complete
    _, plan = run(anc, head, cand, res=[Resolution("e", "merge_fields", {"name": "theirs"})])
    out = apply_plan(head.entities, cand.entities, plan).entities["e"]
    assert out.name == "b" and out.custom_properties == {"is_manual_edit": True}


# ---- delete vs modify, removals, add-add, type change ----


def _anc2():
    return world(ent("e1", 0.0, name="a"), ent("e2", 5.0, name="a"))


def test_delete_vs_modify_theirs_deleted():
    head = world(ent("e1", 0.0, name="mine"), ent("e2", 5.0, name="a"))
    cand = world(ent("e2", 5.0, name="a"))
    rep, plan = run(_anc2(), head, cand)
    assert rep.ancestor_mode == "merge_base" and kinds(rep) == {"e1": "delete_vs_modify"} and rep.conflicts[0].side == "theirs_deleted"
    assert plan.unresolved == (("e1", "delete_vs_modify"),)
    for pol in POLICIES:
        assert not run(_anc2(), head, cand, policy=pol)[1].is_complete  # no policy decides it
    keep = apply_plan(head.entities, cand.entities, run(_anc2(), head, cand, res=[Resolution("e1", "keep_edit")])[1])
    assert keep.entities["e1"].name == "mine" and keep.report.counts["keep"] == 1
    drop = apply_plan(head.entities, cand.entities, run(_anc2(), head, cand, res=[Resolution("e1", "drop")])[1])
    assert set(drop.entities) == {"e2"} and drop.report.counts["remove"] == 1


def test_delete_vs_modify_ours_deleted():
    head = world(ent("e2", 5.0, name="a"))
    cand = world(ent("e1", 0.0, name="theirs-edit"), ent("e2", 5.0, name="a"))
    rep, _ = run(_anc2(), head, cand)
    assert kinds(rep) == {"e1": "delete_vs_modify"} and rep.conflicts[0].side == "ours_deleted"
    accept = apply_plan(head.entities, cand.entities, run(_anc2(), head, cand, res=[Resolution("e1", "accept")])[1])
    assert accept.entities["e1"].name == "theirs-edit"
    drop = apply_plan(head.entities, cand.entities, run(_anc2(), head, cand, res=[Resolution("e1", "drop")])[1])
    assert set(drop.entities) == {"e2"}
    untouched = world(ent("e1", 0.0, name="a"), ent("e2", 5.0, name="a"))  # theirs did not modify: our deletion stands
    assert run(_anc2(), head, untouched)[0].conflicts == ()


def test_removal_is_proposed_never_automatic():
    head, cand = _anc2(), world(ent("e2", 5.0, name="a"))
    rep, plan = run(_anc2(), head, cand)
    assert kinds(rep) == {"e1": "removal_proposed"} and not plan.is_complete
    assert not run(_anc2(), head, cand, policy="prefer_theirs")[1].is_complete
    assert run(_anc2(), head, cand, policy="prefer_ours")[1].is_complete
    _, plan = run(_anc2(), head, cand, res=[Resolution("e1", "drop")])
    assert apply_plan(head.entities, cand.entities, plan).entities.keys() == {"e2"}


def test_no_ancestor_never_proposes_removal():
    head, cand = world(ent("a", 0.0), ent("b", 9.0)), world(ent("a", 0.0))
    rep, plan = run(None, head, cand)
    assert rep.conflicts == () and plan.ops == () and set(apply_plan(head.entities, cand.entities, plan).entities) == {"a", "b"}


def test_add_add_ambiguous_needs_a_decision():
    head = world(ent("b1", 1.000), ent("b2", 1.002))
    cand = world(ent("c1", 1.001, name="x"))
    rep, plan = run(None, head, cand)
    assert kinds(rep) == {"c1": "add_add_ambiguous"} and not plan.is_complete
    acc = run(None, head, cand, policy="prefer_theirs")[1]
    assert acc.is_complete and acc.ops[0].origin == "policy:prefer_theirs"
    assert set(apply_plan(head.entities, cand.entities, acc).entities) == {"b1", "b2", "c1"}
    ours = run(None, head, cand, policy="prefer_ours")[1]
    assert set(apply_plan(head.entities, cand.entities, ours).entities) == {"b1", "b2"}
    exp = run(None, head, cand, res=[Resolution("c1", "accept")])[1]
    assert exp.ops[0].origin == "resolution"


def test_type_change_is_a_conflict_even_when_otherwise_matched():
    anc, head, cand = world(ent("e", 0.0, type="wall")), world(ent("e", 0.0, type="door")), world(ent("e", 0.0, type="window"))
    rep, _ = run(anc, head, cand)
    assert kinds(rep) == {"e": "type_changed"} and rep.conflicts[0].severity == "high"
    head, cand = world(ent("e", 0.0, type="wall", name="a")), world(ent("e", 0.0, type="door", name="b"))
    rep, plan = run(None, head, cand)  # trust never covers type
    (c,) = rep.conflicts
    assert c.kind == "type_changed" and c.clean_take == ("name",) and not plan.is_complete
    _, plan = run(None, head, cand, policy="prefer_theirs")
    assert plan.ops[0].fields == ("name", "type")
    _, plan = run(None, head, cand, policy="prefer_ours")
    assert plan.ops[0].kind == "keep"


def test_both_modified_default_stays_unresolved_and_merge_fields_works():
    anc = world(ent("e", 0.0, name="a", confidence=0.5))
    head = world(ent("e", 0.0, name="mine", confidence=0.9))
    cand = world(ent("e", 0.0, name="theirs", confidence=0.5))
    rep, plan = run(anc, head, cand)
    assert kinds(rep) == {"e": "both_modified"} and not plan.is_complete
    for pol in POLICIES:
        assert not run(anc, head, cand, policy=pol)[1].is_complete
    _, plan = run(anc, head, cand, res=[Resolution("e", "merge_fields", {"name": "theirs"})])
    assert apply_plan(head.entities, cand.entities, plan).entities["e"].name == "theirs"
    _, plan = run(anc, head, cand, res=[Resolution("e", "merge_fields", {"name": "ours"})])
    assert plan.ops[0].kind == "keep"


@pytest.mark.parametrize("pol", sorted(POLICIES))
@pytest.mark.parametrize("kind", ["both_modified", "edit_vs_reconstruction", "type_changed", "delete_vs_modify", "add_add_ambiguous", "removal_proposed"])
@pytest.mark.parametrize("protected", [False, True])
def test_policy_invariants(pol, kind, protected):
    side = "theirs_deleted" if kind in ("delete_vs_modify", "removal_proposed") else ""
    c = EntityConflict("x", "y", kind, "high", side=side, protected=protected)
    action = POLICIES[pol](c)
    if kind in ("both_modified", "delete_vs_modify"):
        assert action is None
    if action is not None:
        assert action in applicable_actions(c)
        assert action != "drop" or kind == "add_add_ambiguous"  # a policy never removes a HEAD entity
    if pol == "prefer_theirs" and protected:
        assert action is None
    if pol == "never_silent":
        assert action is None


# ---- validation ----


def _conflicted():
    anc = world(ent("e", 0.0, name="a"), ent("g", 9.0, name="a"))
    head = world(ent("e", 0.0, name="mine"), ent("g", 9.0, name="gone"))
    cand = world(ent("e", 0.0, name="theirs"))
    return detect_conflicts(anc, head, cand, match_entities(head, cand))


@pytest.mark.parametrize(
    "res",
    [
        Resolution("nope", "keep_edit"),  # unknown entity
        Resolution("e", "accept"),  # not applicable to both_modified
        Resolution("e", "drop"),
        Resolution("g", "accept_reconstruction"),  # not applicable to delete_vs_modify
        Resolution("g", "merge_fields", {"name": "ours"}),  # merge_fields on a non-field conflict
        Resolution("e", "merge_fields", {"confidence": "ours"}),  # names a non-conflicting field
        Resolution("e", "merge_fields", {}),  # does not cover the conflicting field
        Resolution("e", "merge_fields", {"name": "both"}),
        Resolution("e", "keep_edit", {"name": "ours"}),
        Resolution("e", "teleport"),
    ],
)
def test_invalid_resolutions_are_422(res):
    with pytest.raises(ResolutionError) as ei:
        build_merge_plan(_conflicted(), [res])
    assert http_status_for(ei.value) == 422 and ei.value.code == "invalid_resolution"


def test_duplicate_resolution_and_unknown_policy_rejected():
    with pytest.raises(ResolutionError):
        build_merge_plan(_conflicted(), [Resolution("e", "keep_edit"), Resolution("e", "accept_reconstruction")])
    with pytest.raises(ResolutionError):
        build_merge_plan(_conflicted(), policy="coin_flip")


def test_incomplete_plan_refuses_to_apply_and_is_422():
    plan = build_merge_plan(_conflicted(), [Resolution("e", "keep_edit")])
    assert plan.unresolved == (("g", "delete_vs_modify"),)
    with pytest.raises(IncompletePlanError) as ei:
        apply_plan({}, {}, plan)
    assert http_status_for(ei.value) == 422 and ei.value.unresolved == plan.unresolved


# ---- determinism, immutability, idempotence ----


def _shuffled(d, rnd):
    items = list(d.items())
    rnd.shuffle(items)
    return dict(items)


def test_shuffled_input_order_gives_identical_report_and_plan_bytes():
    anc, head, cand, ids = _scenario(random.Random(7))
    base_rep = detect_conflicts(anc, head, cand, match_entities(head, cand), ids)
    res = _pick_resolutions(base_rep, random.Random(3))
    base_plan = build_merge_plan(base_rep, res)
    for seed in range(5):
        rnd = random.Random(seed)
        a, h, c = (W(_shuffled(w.entities, rnd)) if w else None for w in (anc, head, cand))
        matches = list(match_entities(h, c))
        rnd.shuffle(matches)
        rep = detect_conflicts(a, h, c, matches, ids)
        rnd.shuffle(res_l := list(res))
        plan = build_merge_plan(rep, res_l)
        assert rep.to_json() == base_rep.to_json() and plan.to_json() == base_plan.to_json()


def test_apply_never_mutates_inputs_and_is_idempotent():
    for seed in range(40):
        anc, head, cand, ids = _scenario(random.Random(seed))
        rep = detect_conflicts(anc, head, cand, match_entities(head, cand), ids)
        plan = build_merge_plan(rep, _pick_resolutions(rep, random.Random(seed), full=True))
        assert plan.is_complete
        h0, c0 = copy.deepcopy(head.entities), copy.deepcopy(cand.entities)
        first = apply_plan(head.entities, cand.entities, plan)
        assert head.entities == h0 and cand.entities == c0
        again = apply_plan(first.entities, cand.entities, plan)
        assert again.entities == first.entities
        assert apply_plan(head.entities, cand.entities, plan).entities == first.entities  # deterministic
        for k, v in first.entities.items():
            assert all(v is not x for x in (head.entities.get(k), cand.entities.get(k)))


# ---- ancestor modes with a real VersionDag ----


def test_three_way_keeps_the_correction_and_takes_the_candidate_change_where_no_ancestor_conflicts():
    v1 = world(ent("e1", 0.0, name="wall-a"), ent("e2", 5.0, name="door-a", confidence=0.5), ent("e3", 10.0, name="x"))
    v2 = copy.deepcopy(v1)
    v2.entities["e1"].name = "corrected"
    v2.entities["e1"].custom_properties = {"is_manual_edit": True}
    c1 = copy.deepcopy(v1)  # branched from V1: it never saw the correction
    c1.entities["e2"].name, c1.entities["e2"].confidence = "door-b", 0.8
    dag = VersionDag([VersionNode("V1", "w", (), 1), VersionNode("V2", "w", ("V1",), 2), VersionNode("C1", "w", ("V1",), 3)])
    worlds = {"V1": v1, "V2": v2, "C1": c1}
    anc = resolve_ancestor(dag, "V2", "C1", worlds.__getitem__)
    assert anc is v1
    rep, plan = run(anc, v2, c1)
    assert rep.ancestor_mode == "merge_base" and not rep.conflicts and plan.is_complete
    out = apply_plan(v2.entities, c1.entities, plan).entities
    assert out["e1"].name == "corrected" and out["e1"].custom_properties == {"is_manual_edit": True}  # correction kept
    assert (out["e2"].name, out["e2"].confidence) == ("door-b", 0.8)  # candidate's non-overlapping change taken
    rep0, plan0 = run(None, v2, c1)  # same inputs, no ancestor
    assert rep0.ancestor_mode == "none" and kinds(rep0) == {"e1": "edit_vs_reconstruction"} and not plan0.is_complete


def test_resolve_ancestor_returns_none_for_unrelated_worlds():
    dag = VersionDag(
        [VersionNode("V1", "w", (), 1), VersionNode("V2", "w", ("V1",), 2), VersionNode("X1", "x", (), 3)],
        allow_multiple_roots=True,
    )
    assert resolve_ancestor(dag, "V2", "X1", lambda v: pytest.fail("must not load")) is None


# ---- real world_ir entities ----


def test_real_world_ir_entities_end_to_end():
    from provenance import Provenance
    from world_ir.schema_v1 import Entity, EntityType

    def real(eid, x, name, **kw):
        return Entity(id=eid, type=EntityType.BUILDING, name=name, transform={"position": [x, 0.0, 0.0]}, provenance=Provenance.RECONSTRUCTED, **kw)

    head = SimpleNamespace(entities={"e1": real("e1", 1.0, "a")})
    cand = SimpleNamespace(entities={"c1": real("c1", 1.01, "b", confidence=0.8)})
    rep, plan = run(None, head, cand)
    assert '"ancestor_mode":"none"' in rep.to_json() and plan.to_json()
    res = apply_plan(head.entities, cand.entities, plan)
    e = res.entities["e1"]
    assert (e.id, e.name, e.confidence, e.type) == ("e1", "b", 0.8, EntityType.BUILDING) and e is not head.entities["e1"]
    assert head.entities["e1"].name == "a"


# ---- scale ----


def test_5000_entities_three_way_under_5_seconds():
    rnd = random.Random(1)
    n = 5000
    base = {f"e{i}": ent(f"e{i}", i * 1.0, name="a", confidence=0.9) for i in range(n)}
    head, cand = copy.deepcopy(base), {}
    for i in range(n):
        e = copy.deepcopy(base[f"e{i}"])
        r = rnd.random()
        if r < 0.05:
            continue
        if r < 0.10:
            e.id, e.transform = f"r{i}", {"position": [i * 1.0 + 0.01, 0.0, 0.0]}
        elif r < 0.30:
            e.name = "b"
        cand[e.id] = e
    for i in range(250):
        cand[f"n{i}"] = ent(f"n{i}", 100000.0 + i * 3, name="new")
    for i in range(0, n, 20):
        head[f"e{i}"].custom_properties = {"is_manual_edit": True}
    anc, head, cand = W(base), W(head), W(cand)
    t0 = time.perf_counter()
    rep = detect_conflicts(anc, head, cand, match_entities(head, cand))
    plan = build_merge_plan(rep, [Resolution(c.entity_id, sorted(applicable_actions(c))[0]) for c in rep.conflicts])
    res = apply_plan(head.entities, cand.entities, plan)
    elapsed = time.perf_counter() - t0
    assert plan.is_complete and res.entities
    assert rep.auto and rep.conflicts
    assert elapsed < 5.0, f"{elapsed:.2f}s"


# ---- randomized Rule 18 / completeness / uniqueness invariants ----

_TYPES = ("wall", "door", "window")


def _mutate(rnd, ents, *, edits, rename, prefix):
    out = {}
    for eid, e in sorted(ents.items()):
        if rnd.random() < 0.12:
            continue
        n = copy.deepcopy(e)
        if rnd.random() < 0.35:
            n.name = rnd.choice("abcd")
        if rnd.random() < 0.15:
            n.type = rnd.choice(_TYPES)
        if rnd.random() < 0.15:
            n.confidence = rnd.choice((None, 0.9, 0.7))
        if rnd.random() < 0.15:
            n.custom_properties = {**n.custom_properties, "k": rnd.randint(0, 2)}
        if rnd.random() < 0.2:
            n.transform = {"position": [n.transform["position"][0] + rnd.choice((0.01, 0.1)), 0.0, 0.0]}
        if edits and rnd.random() < 0.25:
            n.custom_properties = {**n.custom_properties, "is_manual_edit": True}
        if rename and rnd.random() < 0.15:
            n.id = prefix + eid
        out[n.id] = n
    for i in range(rnd.randint(0, 3)):
        nid = f"{prefix}new{i}"
        out[nid] = ent(nid, (1000 if rename else 2000) + i * 3.0, name=rnd.choice("abcd"))
    return out


def _scenario(rnd):
    base = {f"e{i}": ent(f"e{i}", i * 3.0, type=rnd.choice(_TYPES), name=rnd.choice("abc"), confidence=rnd.choice((None, 0.9))) for i in range(rnd.randint(1, 10))}
    if rnd.random() < 0.5:
        anc = W(base)
        head = W(_mutate(rnd, base, edits=True, rename=False, prefix="h-"))
        cand = W(_mutate(rnd, base, edits=False, rename=True, prefix="c-"))
    else:
        anc = None
        head = W(_mutate(rnd, base, edits=True, rename=False, prefix="h-"))
        cand = W(_mutate(rnd, head.entities, edits=False, rename=True, prefix="c-"))
    ids = {k for k in head.entities if rnd.random() < 0.1}
    return anc, head, cand, ids


def _pick_resolutions(rep, rnd, full=False):
    out = []
    for c in rep.conflicts:
        if not full and rnd.random() > 0.6:
            continue
        action = rnd.choice(sorted(applicable_actions(c)))
        choices = {f.field: rnd.choice(("ours", "theirs")) for f in c.fields} if action == "merge_fields" else None
        out.append(Resolution(c.entity_id, action, choices))
    return out


@settings(max_examples=250, deadline=None, suppress_health_check=list(HealthCheck))
@given(st.integers(min_value=0, max_value=2**31 - 1))
def test_rule18_and_plan_invariants(seed):
    rnd = random.Random(seed)
    anc, head, cand, ids = _scenario(rnd)
    rep = detect_conflicts(anc, head, cand, match_entities(head, cand), ids)
    full = rnd.random() < 0.5
    given_res = _pick_resolutions(rep, rnd, full)
    policy = rnd.choice(sorted(POLICIES))
    plan = build_merge_plan(rep, given_res, policy)
    res_by_id = {r.entity_id: r for r in given_res}
    by_id = {c.entity_id: c for c in rep.conflicts}
    targets = [o.target_id for o in plan.ops]
    assert len(set(targets)) == len(targets)  # no entity ends in two ops
    resolved = {o.target_id for o in plan.ops if o.origin != "auto"}
    unresolved = {i for i, _ in plan.unresolved}
    assert resolved | unresolved == set(by_id) and not resolved & unresolved
    assert all(o.target_id in res_by_id for o in plan.ops if o.origin == "resolution")
    for o in plan.ops:
        if o.origin.startswith("policy:"):
            assert by_id[o.target_id].kind not in ("both_modified", "delete_vs_modify") and o.kind != "remove"
        if o.kind == "remove":
            assert o.origin == "resolution" and res_by_id[o.target_id].action == "drop"  # nothing deleted implicitly
        if o.kind == "replace" and o.target_id in head.entities and is_user_edit(head.entities[o.target_id], ids):
            assert o.origin == "resolution" and res_by_id[o.target_id].action in ("accept_reconstruction", "merge_fields")
    if not plan.is_complete:
        with pytest.raises(IncompletePlanError):
            apply_plan(head.entities, cand.entities, plan)
        return
    out = apply_plan(head.entities, cand.entities, plan).entities
    changed = {o.target_id for o in plan.ops if o.kind in ("replace", "remove")}
    for eid, e in head.entities.items():
        if is_user_edit(e, ids) and eid not in changed:
            assert out[eid] == e  # a user edit is untouched unless an explicit resolution changed it
        if eid not in changed:
            assert eid in out
    removed = {o.target_id for o in plan.ops if o.kind == "remove"}
    added = {o.target_id for o in plan.ops if o.kind == "add"}
    assert set(out) == (set(head.entities) - removed) | added
    assert all(cid not in out for cid in cand.entities if cid not in head.entities and cid not in added)
