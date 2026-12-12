"""AdoptionProvenance records: strict round trip, immutability, stable citation hash, no fabricated registration."""

from __future__ import annotations

import dataclasses
import json
import random

import pytest

from worldgraph.contracts import CandidateSource
from worldgraph.provenance import AdoptionProvenance, Match, ProvenanceError, Resolution
from worldgraph.provenance.records import canonical_bytes

REF = "a" * 64
TS = "2026-12-12T10:00:00+00:00"


def make(**kw) -> AdoptionProvenance:
    base = dict(
        entity_id="wall-1", adoption_id="adp-1", source_session_id="S1",
        candidate_source=CandidateSource.SESSION_RECONSTRUCTION, candidate_version_id="v-cand",
        base_parent_version_id="v-base", new_version_id="v-new", op="replace", registration_basis="measured",
        match=Match("c-wall", "wall-1", "spatial", 0.03), registration_evidence_ref=REF,
        resolution=Resolution("accept_candidate", "user-7", "user", TS),
    )
    base.update(kw)
    return AdoptionProvenance(**base)


def test_round_trip_is_exact_and_json_safe():
    rec = make()
    d = json.loads(json.dumps(rec.to_dict()))
    assert d["schema_version"] == 1
    assert AdoptionProvenance.from_dict(d) == rec


def test_minimal_record_without_match_resolution_or_candidate_version_round_trips():
    rec = make(match=None, resolution=None, candidate_version_id=None, registration_evidence_ref=None,
               registration_basis="none", reason="no registration was run", op="add")
    assert AdoptionProvenance.from_dict(rec.to_dict()) == rec


def test_records_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        make().entity_id = "other"  # type: ignore[misc]


@pytest.mark.parametrize("mutate", [
    lambda d: d.update(surprise=1),
    lambda d: d["match"].update(extra=1),
    lambda d: d["resolution"].update(extra=1),
    lambda d: d.update(schema_version=2),
    lambda d: d.pop("op"),
    lambda d: d.update(op="merge"),
    lambda d: d.update(candidate_source="guess"),
    lambda d: d.update(registration_basis="assumed"),
    lambda d: d["resolution"].update(actor_kind="robot"),
    lambda d: d["resolution"].update(timestamp="2026-12-12T10:00:00"),  # naive: not an explicit UTC time
    lambda d: d["resolution"].update(timestamp="2026-12-12T10:00:00+05:30"),
    lambda d: d["match"].update(method="magic"),
    lambda d: d["match"].update(distance_m=-1.0),
    lambda d: d["match"].update(distance_m=float("nan")),
])
def test_from_dict_rejects_bad_input(mutate):
    d = make().to_dict()
    mutate(d)
    with pytest.raises(ProvenanceError):
        AdoptionProvenance.from_dict(d)


def test_from_dict_rejects_non_objects():
    with pytest.raises(ProvenanceError):
        AdoptionProvenance.from_dict(["not", "an", "object"])


def test_canonical_hash_is_stable_across_key_order_and_changes_with_content():
    rec = make()
    d = rec.to_dict()
    shuffled = dict(random.Random(3).sample(sorted(d.items()), len(d)))
    assert canonical_bytes(shuffled) == canonical_bytes(d)
    assert AdoptionProvenance.from_dict(shuffled).content_hash() == rec.content_hash()
    assert len(rec.content_hash()) == 64
    assert make(adoption_id="adp-2").content_hash() != rec.content_hash()


def test_measured_basis_is_unrepresentable_without_a_reference():
    with pytest.raises(ProvenanceError, match="measured"):
        make(registration_evidence_ref=None, reason="lost it")
    d = make().to_dict()
    d["registration_evidence_ref"], d["reason"] = None, "lost it"
    with pytest.raises(ProvenanceError, match="measured"):
        AdoptionProvenance.from_dict(d)


def test_reference_and_reason_are_mutually_exclusive_and_the_ref_must_be_a_record_id():
    with pytest.raises(ProvenanceError):
        make(registration_evidence_ref=None)  # absent ref needs a reason, never a silent None
    with pytest.raises(ProvenanceError):
        make(reason="both")  # a ref plus a reason is contradictory
    with pytest.raises(ProvenanceError):
        make(registration_evidence_ref="not-a-hash")
    with pytest.raises(ProvenanceError):
        make(registration_basis="none")  # claims no evidence while citing a record
    ok = make(registration_basis="caller_supplied", registration_evidence_ref=None, reason="figures typed in by caller")
    assert ok.reason


def test_match_is_internally_consistent():
    with pytest.raises(ProvenanceError):
        Match("c", "b", "none")
    with pytest.raises(ProvenanceError):
        Match("c", None, "spatial")
    assert Match("c", None, "none", 0.01, ambiguous=True).ambiguous
