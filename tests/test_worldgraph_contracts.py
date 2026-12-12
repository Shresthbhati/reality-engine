"""worldgraph contracts: round-trip, strict rejection, and the Decision 027 confidence formula."""

from __future__ import annotations

import copy

import pytest

from worldgraph.contracts import (
    CandidateSource,
    ChangeSet,
    ConflictRecord,
    ContractError,
    EvidenceSource,
    EvidenceStatus,
    ProposalRecord,
    ProposalStatus,
    RefKind,
    RegistrationEvidence,
    RegistrationFigure,
    VersionRef,
)


def measured(v: float) -> RegistrationFigure:
    return RegistrationFigure(v, EvidenceSource.MEASURED, "icp", "registration.cross_session", ("s1", "s2"))


def supplied(v: float) -> RegistrationFigure:
    return RegistrationFigure(v, EvidenceSource.CALLER_SUPPLIED)


def evidence(o: float, f: float, s: float) -> RegistrationEvidence:
    return RegistrationEvidence(measured(o), supplied(f), measured(s), "tf_1", EvidenceStatus.ACCEPTED)


def route_formula(o: float, f: float, s: float) -> tuple[float, str]:
    """Decision 027 as written in apps/api/routes_adoptions.py (lines ~274-289), reproduced verbatim."""
    scale_val = max(0.0, 1.0 - (abs(1.0 - s) / 0.02))
    c = round(0.45 * o + 0.35 * f + 0.20 * scale_val, 4)
    return c, ("HIGH" if c >= 0.85 else "MODERATE" if c >= 0.60 else "LOW")


CASES = [
    (0.90, 0.88, 1.0),  # the route's old defaults: still HIGH
    (1.0, 1.0, 1.0),
    (0.0, 0.0, 1.0),
    (0.0, 0.0, 1.5),  # scale far off -> scale_score clamps to 0
    (0.80, 0.80, 1.02),  # scale exactly at tolerance -> scale_score 0
    (0.85, 0.85, 1.0),  # 0.85 boundary region
    (0.60, 0.60, 0.99),  # scale_score 0.5
    (0.50, 0.60, 1.0),  # lands near MODERATE boundary
    (0.7, 0.7, 1.0),
    (0.4, 0.4, 1.0),
]


@pytest.mark.parametrize("o,f,s", CASES)
def test_confidence_matches_route_formula(o, f, s):
    expected, tier = route_formula(o, f, s)
    ev = evidence(o, f, s)
    assert ev.confidence() == expected
    assert ev.tier() == tier


def test_tier_boundaries_exact():
    # c = 0.45*o + 0.35*f + 0.20*1.0 ; pick o=f so c = 0.8*o + 0.2
    assert evidence(0.8125, 0.8125, 1.0).confidence() == 0.85
    assert evidence(0.8125, 0.8125, 1.0).tier() == "HIGH"
    assert evidence(0.5, 0.5, 1.0).confidence() == 0.6
    assert evidence(0.5, 0.5, 1.0).tier() == "MODERATE"
    assert evidence(0.49, 0.5, 1.0).tier() == "LOW"


@pytest.mark.parametrize("missing", ["overlap_ratio", "feature_inlier_ratio", "scale_factor"])
def test_confidence_is_none_when_any_figure_missing(missing):
    kw = {"overlap_ratio": measured(1.0), "feature_inlier_ratio": measured(1.0), "scale_factor": measured(1.0), missing: RegistrationFigure()}
    ev = RegistrationEvidence(**kw)
    assert ev.confidence() is None
    assert ev.tier() == "UNKNOWN"


def test_default_evidence_is_unknown_not_assumed():
    ev = RegistrationEvidence()
    assert ev.confidence() is None and ev.tier() == "UNKNOWN" and ev.status is EvidenceStatus.UNKNOWN


def test_value_requires_explicit_source():
    with pytest.raises(ContractError, match="explicit source"):
        RegistrationFigure(0.9)
    with pytest.raises(ContractError, match="without a value"):
        RegistrationFigure(None, EvidenceSource.MEASURED)


def test_measured_requires_method_and_producer():
    with pytest.raises(ContractError, match="method and produced_by"):
        RegistrationFigure(0.9, EvidenceSource.MEASURED)
    with pytest.raises(ContractError, match="method and produced_by"):
        RegistrationFigure(0.9, EvidenceSource.MEASURED, method="icp")
    RegistrationFigure(0.9, EvidenceSource.CALLER_SUPPLIED)  # supplied needs no method


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "0.5"])
def test_figure_rejects_non_finite_or_non_numeric(bad):
    with pytest.raises(ContractError):
        RegistrationFigure(bad, EvidenceSource.CALLER_SUPPLIED)


def test_evidence_range_checks():
    with pytest.raises(ContractError, match=r"\[0, 1\]"):
        RegistrationEvidence(overlap_ratio=supplied(1.2))
    with pytest.raises(ContractError, match="positive"):
        RegistrationEvidence(scale_factor=supplied(0.0))


def make_proposal(**over) -> ProposalRecord:
    base = dict(
        adoption_id="ad_1",
        world_id="w1",
        session_id="s1",
        parent_version_id="v1",
        candidate_source=CandidateSource.SESSION_RECONSTRUCTION,
        candidate_version_id=None,
        evidence=evidence(0.9, 0.88, 1.0),
        change_set=ChangeSet(("a",), ("b",), ("c",), ("d",), (ConflictRecord("e", "geometry", "moved"),)),
        status=ProposalStatus.PROPOSED,
        created_at="2026-12-12T10:00:00+00:00",
    )
    base.update(over)
    return ProposalRecord(**base)


def test_proposal_round_trip():
    p = make_proposal()
    d = p.to_dict()
    assert d["schema_version"] == 1
    assert ProposalRecord.from_dict(d) == p
    assert ProposalRecord.from_dict(copy.deepcopy(d)).to_dict() == d


def test_version_ref_round_trip():
    v = VersionRef("main", "v9", RefKind.BRANCH)
    assert VersionRef.from_dict(v.to_dict()) == v


def test_unmeasured_figure_round_trips_as_none():
    ev = RegistrationEvidence(overlap_ratio=measured(0.9))
    assert RegistrationEvidence.from_dict(ev.to_dict()) == ev


def test_proposal_rejects_unknown_and_missing_fields():
    d = make_proposal().to_dict()
    with pytest.raises(ContractError, match="unknown field"):
        ProposalRecord.from_dict({**d, "extra": 1})
    d2 = dict(d)
    del d2["world_id"]
    with pytest.raises(ContractError, match="missing field"):
        ProposalRecord.from_dict(d2)


def test_nested_unknown_field_rejected():
    d = make_proposal().to_dict()
    d["evidence"]["overlap_ratio"]["confidence"] = 0.99
    with pytest.raises(ContractError, match="overlap_ratio.*unknown field"):
        ProposalRecord.from_dict(d)


@pytest.mark.parametrize(
    "path,value",
    [
        (("status",), "MERGED"),
        (("candidate_source",), "assumed"),
        (("created_at",), "yesterday"),
        (("created_at",), "2026-12-12T10:00:00+05:30"),  # not UTC
        (("created_at",), "2026-12-12T10:00:00"),  # naive
        (("schema_version",), 2),
        (("evidence", "status"), "maybe"),
        (("evidence", "overlap_ratio", "source"), "assumed"),
        (("change_set", "matched"), "abc"),
        (("change_set", "conflicting"), "x"),
    ],
)
def test_proposal_rejects_invalid_values(path, value):
    d = make_proposal().to_dict()
    cur = d
    for k in path[:-1]:
        cur = cur[k]
    cur[path[-1]] = value
    with pytest.raises(ContractError):
        ProposalRecord.from_dict(d)


def test_from_dict_rejects_non_objects():
    for bad in (None, [], "x", 3):
        with pytest.raises(ContractError, match="expected an object"):
            VersionRef.from_dict(bad)


def test_default_evidence_status_rejects_invalid_enum_on_construction_path():
    with pytest.raises(ContractError):
        VersionRef.from_dict({"name": "n", "version_id": "v", "kind": "bookmark"})
