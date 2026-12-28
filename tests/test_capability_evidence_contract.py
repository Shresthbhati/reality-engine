"""Tests for the common Engine Capability & Evidence Contract."""

from __future__ import annotations

from pathlib import Path

import pytest

from engine.multiengine.capability_evidence_contract import (
    EVIDENCE_EXPANSION_PLAN,
    UNIT_REQUIRED,
    CapabilityDeclaration,
    CapabilityRegistry,
    ContractError,
    EvidenceKind,
    EvidenceSource,
    PhysicalProperty,
    TrustVerdict,
    UncertaintySpec,
    UncertaintyState,
    declarations,
)


def _decl(**kw):
    base = dict(
        engine_id="a", version="1", family="fa", licence="mit", commercial_ok=True,
        consumes=(EvidenceKind.RGB_PHOTO,),
        produces=(PhysicalProperty.RELATIVE_DEPTH,),
        estimates={PhysicalProperty.RELATIVE_DEPTH: "relative affine depth"},
        uncertainty=UncertaintySpec(UncertaintyState.UNMEASURED, "none"),
        independent_validators=("check:held-out",),
        trust_preconditions=("anchor scale",),
        status="IMPLEMENTED_UNVERIFIED",
    )
    base.update(kw)
    return CapabilityDeclaration(**base)


def test_evidence_source_preserves_frame_units_timestamp_and_hash():
    src = EvidenceSource(
        source_id="lidar_01", kind=EvidenceKind.LIDAR_POINT_CLOUD,
        coordinate_frame="sensor:lidar_01", units="meters",
        timestamp_utc="2026-12-28T00:00:00Z", sha256="abc", quality={"returns": 3},
    )
    d = src.to_dict()
    assert d["units"] == "meters" and d["timestamp_utc"] == "2026-12-28T00:00:00Z"
    assert d["sha256"] == "abc" and d["quality"] == {"returns": 3}


def test_evidence_source_never_guesses_frame_or_units():
    with pytest.raises(ContractError, match="coordinate_frame"):
        EvidenceSource("x", EvidenceKind.RGB_PHOTO, "")
    for kind in UNIT_REQUIRED:
        with pytest.raises(ContractError, match="requires units"):
            EvidenceSource("x", kind, "sensor:x", "")


def test_calibrated_uncertainty_needs_a_calibration_record():
    with pytest.raises(ContractError, match="calibration record"):
        UncertaintySpec(UncertaintyState.CALIBRATED, "held-out points")
    spec = UncertaintySpec(UncertaintyState.CALIBRATED, "held-out points", "benchmarks/calibration.json")
    assert spec.state is UncertaintyState.CALIBRATED


def test_declaration_rejects_unbacked_status_self_validation_and_missing_preconditions():
    with pytest.raises(ContractError, match="evidence record"):
        _decl(status="VERIFIED")
    with pytest.raises(ContractError, match="cannot validate itself"):
        _decl(independent_validators=("engine:a",))
    with pytest.raises(ContractError, match="at least one trust precondition"):
        _decl(trust_preconditions=())
    with pytest.raises(ContractError, match="estimates must cover"):
        _decl(estimates={})
    with pytest.raises(ContractError, match="unknown status"):
        _decl(status="PROVEN")


def test_registry_rejects_same_family_validators_and_filters_them():
    a = _decl(engine_id="a", family="shared", independent_validators=("engine:b", "check:geometry"))
    b = _decl(engine_id="b", family="shared", produces=(PhysicalProperty.METRIC_DEPTH,),
              estimates={PhysicalProperty.METRIC_DEPTH: "metric m"},
              independent_validators=("engine:a",))
    with pytest.raises(ContractError, match="share family"):
        CapabilityRegistry((a, b))
    c = _decl(engine_id="c", family="other", produces=(PhysicalProperty.METRIC_DEPTH,),
              estimates={PhysicalProperty.METRIC_DEPTH: "metric m"})
    reg = CapabilityRegistry((a, c))
    assert reg.validators_for(PhysicalProperty.RELATIVE_DEPTH, "a") == ("check:geometry",)
    a2 = _decl(engine_id="a", family="shared", independent_validators=("engine:b", "engine:c", "check:geometry"))
    reg2 = CapabilityRegistry((a2, c))
    assert reg2.validators_for(PhysicalProperty.RELATIVE_DEPTH, "a") == ("engine:c", "check:geometry")


def test_trust_verdicts_are_explicit_and_never_a_number():
    cal = UncertaintySpec(UncertaintyState.CALIBRATED, "held-out points", "benchmarks/cal.json")
    reg = CapabilityRegistry((
        _decl(status="VERIFIED", evidence_path="benchmarks/cal.json", uncertainty=cal,
              independent_validators=("engine:b", "check:held-out")),
        _decl(engine_id="b", family="fb", produces=(PhysicalProperty.METRIC_DEPTH,),
              estimates={PhysicalProperty.METRIC_DEPTH: "metric m"}),
    ))
    verdict, reasons = reg.trust("a", frozenset({EvidenceKind.RGB_PHOTO}), frozenset({"anchor scale"}))
    assert verdict is TrustVerdict.TRUSTED and not reasons
    verdict, reasons = reg.trust("a", frozenset(), frozenset())
    assert verdict is TrustVerdict.INSUFFICIENT_EVIDENCE
    assert any("missing evidence" in r for r in reasons)
    assert any("unmet preconditions" in r for r in reasons)
    verdict, reasons = reg.trust("a", frozenset({EvidenceKind.RGB_PHOTO}), frozenset({"anchor scale"}),
                                 require_independent_validator=False)
    assert verdict is TrustVerdict.TRUSTED
    blocked = CapabilityRegistry((_decl(status="BLOCKED"),))
    assert blocked.trust("a", frozenset(), frozenset())[0] is TrustVerdict.UNTRUSTED


def test_populated_declarations_match_recorded_evidence_and_expansion_plan():
    reg = declarations()
    assert len(reg.all()) >= 8
    for d in reg.all():
        if d.status == "VERIFIED":
            assert Path(d.evidence_path).is_file(), d.evidence_path
    for item in EVIDENCE_EXPANSION_PLAN:
        kind = EvidenceKind(item["kind"])
        if kind in UNIT_REQUIRED:
            assert item["units"], kind
        assert item["required_metadata"], kind
