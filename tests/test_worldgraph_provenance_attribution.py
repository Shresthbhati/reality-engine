"""attribute_plan: exactly one exact record per op; stamping is pure, idempotent and capped oldest-first."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import pytest

from worldgraph.contracts import (
    CandidateSource,
    ChangeSet,
    EvidenceSource,
    EvidenceStatus,
    ProposalRecord,
    ProposalStatus,
    RegistrationEvidence,
    RegistrationFigure,
)
from worldgraph.provenance import (
    Actor,
    AdoptionProvenance,
    Match,
    ProvenanceError,
    Resolution,
    attribute_plan,
    read_stamped,
    registration_basis,
    stamp_entity,
)

REF = "b" * 64
TS = "2026-12-12T10:00:00+00:00"
ACTOR = Actor("alice", "user")


@dataclass(frozen=True)
class Op:
    kind: str
    target_id: str
    candidate_id: str | None = None
    base_id: str | None = None


@dataclass(frozen=True)
class M:
    candidate_id: str
    base_id: str | None
    method: str
    distance_m: float | None = None
    ambiguous: bool = False


@dataclass(frozen=True)
class Res:
    action: str
    timestamp: str = TS


def fig(v, src=EvidenceSource.MEASURED):
    return RegistrationFigure(v, src, "m", "p", ("S1",)) if src is EvidenceSource.MEASURED else RegistrationFigure(v, src)


def proposal(evidence: RegistrationEvidence | None = None) -> ProposalRecord:
    ev = evidence or RegistrationEvidence(fig(0.9), RegistrationFigure(), fig(1.0), status=EvidenceStatus.ACCEPTED)
    return ProposalRecord("adp-1", "w1", "S1", "v-base", CandidateSource.SESSION_RECONSTRUCTION, "v-cand", ev,
                          ChangeSet(), ProposalStatus.PROPOSED, TS)


OPS = [Op("add", "c-new", "c-new"), Op("replace", "b1", "c9", "b1"), Op("keep", "b2", "c2", "b2"), Op("drop", "b3", None, "b3")]
MATCHES = [M("c-new", None, "none"), M("c9", "b1", "spatial", 0.03), M("c2", "b2", "id", 0.2)]
RESOLUTIONS = {"c2": Res("keep_user_edit")}


def common(**kw):
    d = dict(adoption_id="adp-1", source_session_id="S1", candidate_source=CandidateSource.SESSION_RECONSTRUCTION,
             candidate_version_id="v-cand", base_parent_version_id="v-base", new_version_id="v-new",
             registration_basis="measured", registration_evidence_ref=REF)
    d.update(kw)
    return d


def test_each_plan_shape_yields_the_exact_record():
    got = attribute_plan(OPS, proposal(), REF, RESOLUTIONS, ACTOR, "v-new", matches=MATCHES)
    assert got == [
        AdoptionProvenance(entity_id="c-new", op="add", match=Match("c-new", None, "none"), **common()),
        # spatial replace: recorded under the BASE/target id, carrying the candidate -> base pairing
        AdoptionProvenance(entity_id="b1", op="replace", match=Match("c9", "b1", "spatial", 0.03), **common()),
        AdoptionProvenance(entity_id="b2", op="keep", match=Match("c2", "b2", "id", 0.2), **common(),
                           resolution=Resolution("keep_user_edit", "alice", "user", TS)),
        AdoptionProvenance(entity_id="b3", op="drop", match=None, **common()),
    ]


def test_every_op_yields_exactly_one_record_and_untouched_entities_get_none():
    got = attribute_plan(OPS, proposal(), REF, {}, ACTOR, "v-new", matches=MATCHES)
    assert [r.entity_id for r in got] == [o.target_id for o in OPS]
    assert "untouched-entity" not in {r.entity_id for r in got}
    assert attribute_plan([], proposal(), REF, {}, ACTOR, "v-new") == []


def test_matches_default_to_the_proposals_own_records():
    class WithMatches:
        adoption_id, session_id, parent_version_id = "adp-1", "S1", "v-base"
        candidate_source, candidate_version_id = CandidateSource.SESSION_RECONSTRUCTION, "v-cand"
        evidence = proposal().evidence
        matches = tuple(MATCHES)

    got = attribute_plan(OPS, WithMatches(), REF, {}, ACTOR, "v-new")
    assert got[1].match == Match("c9", "b1", "spatial", 0.03)


def test_a_resolution_may_carry_its_own_actor_and_falls_back_to_target_id_key():
    @dataclass(frozen=True)
    class Who(Res):
        actor_id: str = "bot"
        actor_kind: str = "system"

    got = attribute_plan(OPS, proposal(), REF, {"b3": Who("accept_drop")}, ACTOR, "v-new", matches=MATCHES)
    assert got[3].resolution == Resolution("accept_drop", "bot", "system", TS)


def test_unrecorded_or_contradictory_matches_are_refused_not_invented():
    with pytest.raises(ProvenanceError, match="no recorded match"):
        attribute_plan([OPS[1]], proposal(), REF, {}, ACTOR, "v-new", matches=[])
    with pytest.raises(ProvenanceError, match="was matched to"):
        attribute_plan([OPS[1]], proposal(), REF, {}, ACTOR, "v-new", matches=[M("c9", "other", "spatial", 0.03)])
    # an ambiguous candidate has no base: a keep on the target is still attributable and carries the ambiguity
    got = attribute_plan([OPS[2]], proposal(), REF, {}, ACTOR, "v-new", matches=[M("c2", None, "none", 0.1, True)])
    assert got[0].match == Match("c2", None, "none", 0.1, True)


@pytest.mark.parametrize("ops, text", [
    ([Op("add", "x", "x"), Op("add", "x", "x")], "more than once"),
    ([Op("add", "x", None)], "needs a candidate"),
    ([Op("add", "x", "x", "x")], "no base"),
    ([Op("replace", "x", "c", "y")], "must be the target"),
    ([Op("replace", "x", None, "x")], "needs a candidate"),
    ([Op("merge", "x", "x")], "unknown kind"),
])
def test_malformed_plans_raise(ops, text):
    with pytest.raises(ProvenanceError, match=text):
        attribute_plan(ops, proposal(), REF, {}, ACTOR, "v-new", matches=MATCHES)


def test_registration_basis_comes_from_the_evidence_sources_and_never_claims_measured_without_a_ref():
    none = RegistrationEvidence()
    mixed = RegistrationEvidence(fig(0.9), fig(0.5, EvidenceSource.CALLER_SUPPLIED), fig(1.0))
    assert registration_basis(none) == "none"
    assert registration_basis(proposal().evidence) == "measured"
    assert registration_basis(mixed) == "caller_supplied"  # the weakest source wins
    got = attribute_plan([OPS[3]], proposal(none), None, {}, ACTOR, "v-new")
    assert (got[0].registration_basis, got[0].registration_evidence_ref) == ("none", None) and got[0].reason
    with pytest.raises(ProvenanceError, match="measured"):  # measured figures but no stored record: refuse, don't downgrade
        attribute_plan([OPS[3]], proposal(), None, {}, ACTOR, "v-new")


# ---- stamping into the world ----

def rec(i: int, entity="e1") -> AdoptionProvenance:
    return AdoptionProvenance(entity_id=entity, op="add", **common(adoption_id=f"adp-{i}", new_version_id=f"v-{i}"))


def test_stamp_returns_new_mappings_and_never_mutates_the_input():
    entity = {"id": "e1", "custom_properties": {"keep": {"nested": 1}}}
    before = copy.deepcopy(entity)
    out = stamp_entity(entity, rec(1))
    assert entity == before and out is not entity and out["custom_properties"] is not entity["custom_properties"]
    assert out["custom_properties"]["keep"] == {"nested": 1}
    records, evicted = read_stamped(out)
    assert records == (rec(1),) and evicted == 0
    assert read_stamped({"id": "e1"}) == ((), 0)


def test_stamping_the_same_record_twice_is_a_noop():
    once = stamp_entity({"id": "e1"}, rec(1))
    assert stamp_entity(once, rec(1)) == once


def test_cap_evicts_oldest_first_and_counts_what_it_dropped():
    e = {"id": "e1"}
    for i in range(1, 6):
        e = stamp_entity(e, rec(i), cap=3)
    records, evicted = read_stamped(e)
    assert [r.adoption_id for r in records] == ["adp-3", "adp-4", "adp-5"] and evicted == 2
    assert read_stamped(stamp_entity(e, rec(6), cap=3))[1] == 3


def test_stamp_refuses_a_record_for_another_entity_or_a_zero_cap():
    with pytest.raises(ProvenanceError):
        stamp_entity({"id": "e2"}, rec(1))
    with pytest.raises(ProvenanceError):
        stamp_entity({"id": "e1"}, rec(1), cap=0)


def test_read_stamped_rejects_malformed_storage():
    with pytest.raises(ProvenanceError):
        read_stamped({"custom_properties": {"adoption_provenance": {"records": [{"bogus": 1}]}}})
    with pytest.raises(ProvenanceError):
        read_stamped({"custom_properties": {"adoption_provenance": "x"}})
