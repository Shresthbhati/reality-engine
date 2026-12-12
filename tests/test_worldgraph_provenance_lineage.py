"""Entity lineage + evidence trace on hand-built DAGs, the G4 failure shape, properties and scale."""

from __future__ import annotations

import random
import time

import pytest

from worldgraph.contracts import CandidateSource
from worldgraph.dag import VersionDag, VersionNode
from worldgraph.provenance import (
    AdoptionProvenance,
    EntityVersion,
    EvidenceTrace,
    ProvenanceError,
    evidence_for,
    stamp_entity,
    trace_entity,
)

S1, S2 = "S1", "S2"
INDEX = {S1: ["photo-1a", "photo-1b"], S2: ["photo-2a"]}


def ent(prov="RECONSTRUCTED", **props):
    return {"id": "e", "provenance": prov, "custom_properties": props}


def V(vid, parents=(), entity=None, sessions=()):
    return EntityVersion(vid, tuple(parents), entity, tuple(sessions))


def kinds(lin):
    return [(s.version_id, s.change, s.label) for s in lin.steps]


# ---------------------------------------------------------------- structure: introduced / changed / removed / merge

def test_linear_chain_introduced_changed_removed_with_labels():
    lin = trace_entity("e", [
        V("r", entity=None, sessions=[S1]),
        V("a", ["r"], ent(x=1), [S1]),
        V("b", ["a"], ent(x=1), [S1]),            # untouched: not a step
        V("c", ["b"], ent(x=2), [S1]),
        V("d", ["c"], None, [S1]),
    ], correction_version_ids={"c"})
    assert kinds(lin) == [("a", "introduced", "reconstruction"), ("c", "changed", "correction"), ("d", "removed", "reconstruction")]
    assert not lin.present_at_head and lin.head == "d" and lin.gaps == ()


def test_merge_node_only_a_step_when_it_differs_from_every_parent():
    base = [V("r", sessions=[S1]), V("a", ["r"], ent(x=1), [S1]), V("l", ["a"], ent(x=2), [S1]), V("rt", ["a"], ent(x=1), [S1])]
    same_as_left = trace_entity("e", [*base, V("m", ["l", "rt"], ent(x=2), [S1])])
    assert kinds(same_as_left) == [("a", "introduced", "reconstruction"), ("l", "changed", "reconstruction")]
    resolved = trace_entity("e", [*base, V("m", ["l", "rt"], ent(x=3), [S1])])
    assert kinds(resolved)[-1] == ("m", "changed", "reconstruction") and resolved.head == "m"


def test_only_the_ancestry_of_the_requested_head_is_traced():
    rows = [V("r", sessions=[S1]), V("a", ["r"], ent(x=1), [S1]), V("side", ["a"], ent(x=9), [S1]), V("head", ["a"], ent(x=1), [S1])]
    with pytest.raises(ProvenanceError, match="heads"):
        trace_entity("e", rows)
    lin = trace_entity("e", rows, head="head")
    assert [s.version_id for s in lin.steps] == ["a"]


def test_entity_that_never_existed_is_reported_not_invented():
    lin = trace_entity("e", [V("r", sessions=[S1]), V("a", ["r"], None, [S1])])
    assert lin.steps == () and [g.kind for g in lin.gaps] == ["entity_not_found"]
    tr = evidence_for(lin, INDEX)
    assert tr.trace_level == "none" and "not present" in tr.reason


def test_conflicting_duplicate_rows_and_unknown_parents_are_loud():
    with pytest.raises(ProvenanceError, match="twice"):
        trace_entity("e", [V("a", sessions=[S1]), V("a", entity=ent(), sessions=[S1])])
    with pytest.raises(Exception, match="unknown parent"):
        trace_entity("e", [V("a", ["ghost"], ent(), [S1])])


# ---------------------------------------------------------------- G4: the lost evidence trace

def g4(sessions_after):
    return [
        V("v1", entity=ent(), sessions=[S1]),                         # reconstructed wall, from session S1
        V("v2", ["v1"], ent(), sessions_after),                        # generated-object commit: wall untouched
    ]


def test_g4_shape_empty_sessions_on_a_reconstructed_entity_is_a_gap_and_trace_none_with_reason():
    lin = trace_entity("e", g4([]))
    assert [(g.kind, g.version_id) for g in lin.gaps] == [("sessions_dropped", "v2")]
    assert lin.head_session_ids == () and lin.origin_session_ids == (S1,)
    tr = evidence_for(lin, INDEX)
    assert tr.trace_level == "none" and tr.evidence_ids == ()
    assert "origin version recorded session(s) ['S1']" in tr.reason and "sessions_dropped" in tr.reason
    assert tr.gaps == lin.gaps  # detected, not repaired: the trace stays none


def test_same_history_with_sessions_inherited_is_clean_session_level_evidence():
    lin = trace_entity("e", g4([S1]))
    assert lin.gaps == ()
    tr = evidence_for(lin, INDEX)
    assert (tr.trace_level, tr.evidence_ids, tr.session_ids, tr.reason) == ("session", ("photo-1a", "photo-1b"), (S1,), None)


def test_a_generated_entity_is_never_traced_to_photos_even_if_the_version_has_sessions():
    rows = [V("v1", entity=None, sessions=[S1]), V("v2", ["v1"], ent("GENERATED"), [S1])]
    lin = trace_entity("e", rows)
    assert kinds(lin) == [("v2", "introduced", "generated")] and lin.gaps == ()
    tr = evidence_for(lin, INDEX)
    assert tr.trace_level == "none" and "generated" in tr.reason
    clean = trace_entity("e", [V("v1", sessions=[S1]), V("v2", ["v1"], ent("GENERATED"), [])])
    assert clean.gaps == ()  # a generated commit with no sessions is not a loss


def test_an_entity_with_no_recorded_origin_is_reported():
    lin = trace_entity("e", [V("v1", entity=ent("UNKNOWN"), sessions=[])])
    assert [g.kind for g in lin.gaps] == ["no_recorded_origin"] and lin.steps[0].label == "unknown"
    assert evidence_for(lin, INDEX).trace_level == "none"


# ---------------------------------------------------------------- adoption

def adopted_entity(new_version="v2", op="add", session=S2):
    record = AdoptionProvenance(entity_id="e", adoption_id="adp-1", source_session_id=session,
                                candidate_source=CandidateSource.SESSION_RECONSTRUCTION, candidate_version_id="vc",
                                base_parent_version_id="v1", new_version_id=new_version, op=op,
                                registration_basis="none", reason="no registration was run")
    return stamp_entity(ent("RECONSTRUCTED"), record), record


def test_an_adopted_entity_traces_to_its_adoption_and_the_candidate_sessions_evidence_even_if_a_later_commit_drops_sessions():
    adopted, record = adopted_entity()
    rows = [V("v1", sessions=[S1]), V("v2", ["v1"], adopted, [S2]), V("v3", ["v2"], adopted, [])]  # v3: G4 shape
    lin = trace_entity("e", rows)
    assert kinds(lin) == [("v2", "introduced", "adoption")]
    assert lin.steps[0].adoption_records == (record,) and lin.adoption_records == (record,)
    assert [g.kind for g in lin.gaps] == ["sessions_dropped"]          # the version-level loss is still reported
    tr = evidence_for(lin, INDEX)
    assert (tr.trace_level, tr.evidence_ids, tr.session_ids) == ("session", ("photo-2a",), (S2,))  # but the entity keeps its trace
    assert tr.gaps == lin.gaps


def test_tenant_safety_only_the_supplied_index_is_consulted():
    adopted, _ = adopted_entity()
    lin = trace_entity("e", [V("v1", sessions=[S1]), V("v2", ["v1"], adopted, [S2])])
    other_tenant = {S1: ["photo-1a"]}                                  # S2 not visible to this caller
    tr = evidence_for(lin, other_tenant)
    assert tr.trace_level == "none" and "no evidence in the supplied index" in tr.reason and tr.evidence_ids == ()
    assert evidence_for(lin, {}).trace_level == "none"


def test_keep_and_drop_records_do_not_lend_their_session_as_evidence_and_extras_attach_to_removals():
    kept, keep_rec = adopted_entity(op="keep")
    lin = trace_entity("e", [V("v1", entity=ent("UNKNOWN"), sessions=[]), V("v2", ["v1"], kept, [])])
    assert lin.adoption_session_ids == () and evidence_for(lin, INDEX).trace_level == "none"
    drop = AdoptionProvenance(entity_id="e", adoption_id="adp-2", source_session_id=S2,
                              candidate_source=CandidateSource.SESSION_RECONSTRUCTION, candidate_version_id=None,
                              base_parent_version_id="v1", new_version_id="v2", op="drop", registration_basis="none",
                              reason="x")
    lin = trace_entity("e", [V("v1", entity=ent(), sessions=[S1]), V("v2", ["v1"], None, [S2])], extra_records=[drop])
    assert kinds(lin)[-1] == ("v2", "removed", "adoption") and lin.steps[-1].adoption_records == (drop,)


def test_an_invalid_stamped_record_is_a_gap_not_a_crash():
    bad = ent(adoption_provenance={"records": [{"new_version_id": "v2", "bogus": 1}]})
    lin = trace_entity("e", [V("v1", sessions=[S1]), V("v2", ["v1"], bad, [S1])])
    assert "invalid_adoption_record" in {g.kind for g in lin.gaps}


def test_evidence_trace_none_must_carry_a_reason_and_levels_are_closed():
    with pytest.raises(ProvenanceError):
        EvidenceTrace("e", "none", (), ())
    with pytest.raises(ProvenanceError):
        EvidenceTrace("e", "guess", (), (), "x")


def test_entity_recorded_supporting_evidence_beats_the_session_fallback_and_reports_unresolved_ids():
    rows = [V("v1", entity=ent(supporting_evidence_ids=["photo-2a", "photo-gone"]), sessions=[S1])]
    tr = evidence_for(trace_entity("e", rows), INDEX)
    assert (tr.trace_level, tr.evidence_ids, tr.unresolved_evidence_ids) == ("entity_evidence", ("photo-2a",), ("photo-gone",))


# ---------------------------------------------------------------- properties

def _random_history(rng: random.Random) -> tuple[list[EntityVersion], str]:
    n = rng.randint(1, 14)
    snaps = [None, ent(x=0), ent(x=1), ent("GENERATED", x=2)]
    rows = []
    for i in range(n):
        k = min(i, rng.choice([0, 1, 1, 2]))
        parents = tuple(f"v{p}" for p in rng.sample(range(i), k)) if i else ()
        rows.append(V(f"v{i}", parents, rng.choice(snaps), rng.sample([S1, S2], rng.randint(0, 2))))
    return rows, f"v{n - 1}"


def _check_history(rng: random.Random) -> None:
    rows, head = _random_history(rng)
    lin = trace_entity("e", rows, head=head)
    dag = VersionDag((VersionNode(r.version_id, "w", r.parent_ids) for r in rows), allow_multiple_roots=True)
    ids = [s.version_id for s in lin.steps]
    assert set(ids) <= dag.ancestors(head) | {head}                       # never outside the entity's ancestry
    for i, a in enumerate(ids):                                           # ordered consistently with the DAG
        for b in ids[i + 1:]:
            assert not dag.is_ancestor(b, a)
    shuffled = rows[:]
    rng.shuffle(shuffled)
    assert trace_entity("e", shuffled, head=head) == lin                  # deterministic under input shuffling
    assert evidence_for(lin, INDEX) == evidence_for(trace_entity("e", shuffled, head=head), INDEX)


try:
    from hypothesis import given, settings
    from hypothesis import strategies as st

    @settings(max_examples=200, deadline=None)
    @given(st.randoms(use_true_random=False))
    def test_lineage_properties(rng):
        _check_history(rng)
except ImportError:  # seeded random fallback
    @pytest.mark.parametrize("seed", range(200))
    def test_lineage_properties(seed):
        _check_history(random.Random(seed))


# ---------------------------------------------------------------- scale

def test_ten_thousand_version_linear_history_traces_in_under_a_second():
    n = 10_000
    rows = [V("v0", entity=ent(x=0), sessions=[S1])] + [
        V(f"v{i}", [f"v{i - 1}"], ent(x=i // 100), [S1]) for i in range(1, n)  # changes every 100 versions
    ]
    random.Random(1).shuffle(rows)
    t0 = time.perf_counter()
    lin = trace_entity("e", rows, head=f"v{n - 1}")
    elapsed = time.perf_counter() - t0
    assert len(lin.steps) == 100 and lin.gaps == () and lin.steps[0].version_id == "v0"
    assert elapsed < 1.0, f"lineage over {n} versions took {elapsed:.2f}s"
