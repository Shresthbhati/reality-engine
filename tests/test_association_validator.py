"""Tests for perception/instances/association_validator.py and identity_ledger.py.

Synthetic fixtures with known ground truth:
  * known merge     - same object, two views, geometry-close
  * known split     - same object assigned to two entities, geometry-close
  * false merge     - distinct objects merged (same image, or far-apart + similar appearance)
  * geom-vs-app conflict - strong appearance, weak geometry -> flagged, not promoted

No DINOv2 / neural inference is used.  Appearance evidence is synthetic
deterministic signatures (use_synthetic_appearance=True).
"""

from __future__ import annotations

import json

from perception.instances.association_validator import (
    CAP_OBJ_04,
    CAP_OBJ_07,
    AssociationVerdict,
    validate_associations,
    validation_summary,
)
from perception.instances.identity_ledger import (
    IdentityLedger,
    Provenance,
)
from world_ir.observations import (
    AssociationDecision,
    AssociationState,
    Observation,
)

_IMG_A = "view_a"
_IMG_B = "view_b"
_IMG_C = "view_c"


def _obs(oid, image_id, label, pos, bbox=None):
    return Observation(
        observation_id=oid,
        image_id=image_id,
        label=label,
        world_pos=pos,
        sigma_m=0.1,
        depth_source="mvs",
        bbox_px=bbox,
    )


def _decision(oid, eid, state, dist=None, m2=None, geom=None, normal=None, iou=None):
    return AssociationDecision(
        observation_id=oid,
        state=state,
        entity_id=eid,
        probability=0.9,
        reason="test",
        dist_m=dist,
        mahalanobis_sq=m2,
        normal_diff_deg=normal,
        iou3d=iou,
        geom_verified=geom,
    )


def _entities(decisions, obs_by_id):
    """entity_id -> list of observation_ids, derived from decisions."""
    out: dict[str, list[str]] = {}
    for d in decisions:
        out.setdefault(d.entity_id, []).append(d.observation_id)
    return out


# ------------------------------------------------------------------ geometry-supported

def test_geometry_supported_association_no_risks():
    obs_a = _obs("o1", _IMG_A, "chair", (0.0, 0.0, 0.0), (100, 100, 200, 300))
    obs_b = _obs("o2", _IMG_B, "chair", (0.05, 0.0, 0.0), (110, 110, 210, 310))
    obs_by_id = {"o1": obs_a, "o2": obs_b}
    decs = [
        _decision("o1", "ent-1", AssociationState.SAME_ENTITY_CONFIRMED.value, dist=0.05, m2=1.0, geom=True),
        _decision("o2", "ent-1", AssociationState.SAME_ENTITY_CONFIRMED.value, dist=0.05, m2=1.0, geom=True),
    ]
    em = _entities(decs, obs_by_id)
    verdicts = validate_associations(decs, obs_by_id, em, use_synthetic_appearance=True)
    v1 = {v.observation_id: v for v in verdicts}
    assert v1["o1"].geometry_supported is True
    assert v1["o1"].appearance_only is False
    assert v1["o1"].false_merge_risk is False
    assert v1["o1"].false_split_risk is False
    assert v1["o1"].identity_uncertainty is not None
    assert v1["o1"].confidence is not None
    assert v1["o1"].provenance in (Provenance.OBSERVED, Provenance.RECONSTRUCTED)


# ------------------------------------------------------------------ appearance-only

def test_appearance_only_flagged_not_promoted():
    obs_a = _obs("o1", _IMG_A, "chair", (0.0, 0.0, 0.0))
    obs_b = _obs("o2", _IMG_B, "chair", (5.0, 5.0, 5.0))  # far apart
    obs_by_id = {"o1": obs_a, "o2": obs_b}
    decs = [
        _decision("o1", "ent-1", AssociationState.SAME_ENTITY_CONFIRMED.value, dist=5.0, m2=50.0, geom=False),
        _decision("o2", "ent-1", AssociationState.SAME_ENTITY_CONFIRMED.value, dist=5.0, m2=50.0, geom=False),
    ]
    em = _entities(decs, obs_by_id)
    # strong synthetic appearance between far-apart objects -> appearance-only, flagged
    app_sims = {("o1", "o2"): 0.9}
    verdicts = validate_associations(decs, obs_by_id, em, appearance_sims=app_sims)
    v1 = {v.observation_id: v for v in verdicts}
    assert v1["o1"].geometry_supported is False
    assert v1["o1"].appearance_only is True
    assert v1["o1"].false_merge_risk is True   # strong appearance, far geometry
    assert v1["o1"].identity_uncertainty is not None
    assert v1["o1"].geometry.distance_m is not None
    assert v1["o1"].geometry.distance_m >= 5.0   # far apart in 3D


# ------------------------------------------------------------------ same-image false merge

def test_same_image_false_merge():
    obs_a = _obs("o1", _IMG_A, "chair", (0.0, 0.0, 0.0))
    obs_b = _obs("o2", _IMG_A, "chair", (0.1, 0.0, 0.0))  # same image, cannot be same object
    obs_by_id = {"o1": obs_a, "o2": obs_b}
    decs = [
        _decision("o1", "ent-1", AssociationState.SAME_ENTITY_CONFIRMED.value, dist=0.1, m2=1.0, geom=True),
        _decision("o2", "ent-1", AssociationState.SAME_ENTITY_CONFIRMED.value, dist=0.1, m2=1.0, geom=True),
    ]
    em = _entities(decs, obs_by_id)
    verdicts = validate_associations(decs, obs_by_id, em, use_synthetic_appearance=True)
    v1 = {v.observation_id: v for v in verdicts}
    assert v1["o1"].false_merge_risk is True
    assert v1["o1"].geometry.same_image is True
    assert v1["o1"].provenance == Provenance.CONFLICT
    assert any("same-image" in r for r in v1["o1"].reasons)


# ------------------------------------------------------------------ false split across entities

def test_false_split_across_entities():
    obs_a = _obs("o1", _IMG_A, "chair", (0.0, 0.0, 0.0))
    obs_b = _obs("o2", _IMG_B, "chair", (0.05, 0.0, 0.0))
    obs_by_id = {"o1": obs_a, "o2": obs_b}
    # assigned to DIFFERENT entities despite geometry-close + same label
    decs = [
        _decision("o1", "ent-1", AssociationState.DIFFERENT_ENTITY.value, dist=0.05, m2=1.0, geom=True),
        _decision("o2", "ent-2", AssociationState.DIFFERENT_ENTITY.value, dist=0.05, m2=1.0, geom=True),
    ]
    em = _entities(decs, obs_by_id)
    app_sims = {("o1", "o2"): 0.9}  # strong appearance suggests they are the same
    verdicts = validate_associations(decs, obs_by_id, em, appearance_sims=app_sims, use_synthetic_appearance=True)
    v1 = {v.observation_id: v for v in verdicts}
    assert v1["o1"].false_split_risk is True
    assert v1["o2"].false_split_risk is True
    assert any("false split" in r.lower() for r in v1["o1"].reasons)


# ------------------------------------------------------------------ no evidence -> None confidence

def test_no_evidence_confidence_none():
    obs_a = _obs("o1", _IMG_A, "chair", (0.0, 0.0, 0.0))
    obs_by_id = {"o1": obs_a}
    decs = [_decision("o1", "ent-1", AssociationState.DIFFERENT_ENTITY.value)]
    em = _entities(decs, obs_by_id)
    verdicts = validate_associations(decs, obs_by_id, em)
    v = verdicts[0]
    assert v.confidence is None
    assert v.identity_uncertainty is None
    assert v.provenance == Provenance.UNKNOWN


# ------------------------------------------------------------------ summary metrics

def test_validation_summary():
    obs_a = _obs("o1", _IMG_A, "chair", (0.0, 0.0, 0.0))
    obs_b = _obs("o2", _IMG_B, "chair", (0.05, 0.0, 0.0))
    obs_by_id = {"o1": obs_a, "o2": obs_b}
    decs = [
        _decision("o1", "ent-1", AssociationState.SAME_ENTITY_CONFIRMED.value, dist=0.05, m2=1.0, geom=True),
        _decision("o2", "ent-1", AssociationState.SAME_ENTITY_CONFIRMED.value, dist=0.05, m2=1.0, geom=True),
    ]
    em = _entities(decs, obs_by_id)
    verdicts = validate_associations(decs, obs_by_id, em, use_synthetic_appearance=True)
    s = validation_summary(verdicts)
    assert s["total_associations"] == 2
    assert s["geometry_supported_ratio"] == 1.0
    assert s["appearance_only_ratio"] == 0.0
    assert s["false_merge_risk_count"] == 0
    assert s["false_split_risk_count"] == 0
    assert s["measured_confidence_count"] == 2


# ------------------------------------------------------------------ JSON round-trip: verdict

def test_verdict_json_roundtrip():
    obs_a = _obs("o1", _IMG_A, "chair", (0.0, 0.0, 0.0))
    obs_by_id = {"o1": obs_a}
    decs = [_decision("o1", "ent-1", AssociationState.SAME_ENTITY_CONFIRMED.value, dist=0.05, m2=1.0, geom=True)]
    em = _entities(decs, obs_by_id)
    verdicts = validate_associations(decs, obs_by_id, em, use_synthetic_appearance=True)
    d = verdicts[0].to_dict()
    json.dumps(d)  # must be JSON-serialisable
    v2 = AssociationVerdict.from_dict(d)
    assert v2.observation_id == verdicts[0].observation_id
    assert v2.geometry_supported == verdicts[0].geometry_supported
    assert v2.appearance_only == verdicts[0].appearance_only
    assert v2.identity_uncertainty == verdicts[0].identity_uncertainty
    assert v2.provenance == verdicts[0].provenance
    assert v2.geometry.distance_m == verdicts[0].geometry.distance_m


# ------------------------------------------------------------------ identity ledger

def test_ledger_record_and_get():
    ledger = IdentityLedger()
    ledger.record_association("ent-1", "o1", "view_a", Provenance.OBSERVED, 0.9, first=True)
    ledger.record_association("ent-1", "o2", "view_b", Provenance.OBSERVED, 0.8)
    rec = ledger.get_identity("ent-1")
    assert rec is not None
    assert rec.entity_id == "ent-1"
    assert rec.provenance == Provenance.OBSERVED
    assert rec.confidence == 0.8
    assert set(rec.observation_ids) == {"o1", "o2"}
    assert set(rec.image_ids) == {"view_a", "view_b"}
    assert rec.first_observation_id == "o1"
    assert ledger.entity_of_observation("o2") == "ent-1"
    assert ledger.entity_count() == 1
    assert ledger.observation_count() == 2


def test_ledger_confidence_none_when_unmeasured():
    ledger = IdentityLedger()
    ledger.record_association("ent-1", "o1", "view_a", Provenance.ESTIMATED, None)
    rec = ledger.get_identity("ent-1")
    assert rec.confidence is None


def test_ledger_record_false_merge():
    ledger = IdentityLedger()
    ledger.record_association("ent-1", "o1", "view_a", Provenance.OBSERVED, 0.9)
    ledger.record_false_merge(
        "ent-1", "o1", "same-image pair cannot be one physical object",
        geometry_supported=False, appearance_only=True,
    )
    rec = ledger.get_identity("ent-1")
    assert rec.provenance == Provenance.CONFLICT
    assert len(rec.false_merge_decisions) == 1
    fm = rec.false_merge_decisions[0]
    assert fm.observation_id == "o1"
    assert fm.geometry_supported is False
    assert fm.appearance_only is True
    assert ledger.false_merge_count() == 1


def test_ledger_record_false_split():
    ledger = IdentityLedger()
    ledger.record_association("ent-1", "o1", "view_a", Provenance.OBSERVED, 0.9)
    ledger.record_false_split(
        "ent-1", "o1", "ent-2", "geometry-close to another entity with shared label",
        geometry_distance_m=0.1, epipolar_consistent=True,
    )
    rec = ledger.get_identity("ent-1")
    assert rec.provenance == Provenance.CONFLICT
    assert len(rec.false_split_decisions) == 1
    fs = rec.false_split_decisions[0]
    assert fs.likely_same_as_entity == "ent-2"
    assert fs.geometry_distance_m == 0.1
    assert fs.epipolar_consistent is True
    assert ledger.false_split_count() == 1


def test_ledger_json_roundtrip():
    ledger = IdentityLedger()
    ledger.record_association("ent-1", "o1", "view_a", Provenance.OBSERVED, 0.9, first=True)
    ledger.record_false_merge("ent-1", "o1", "test reason", False, True)
    d = ledger.to_dict()
    json.dumps(d)
    ledger2 = IdentityLedger.from_dict(d)
    rec = ledger2.get_identity("ent-1")
    assert rec is not None
    assert rec.provenance == Provenance.CONFLICT
    assert len(rec.false_merge_decisions) == 1
    assert rec.false_merge_decisions[0].reason == "test reason"


def test_ledger_merge_conflict_upgrade():
    a = IdentityLedger()
    a.record_association("ent-1", "o1", "view_a", Provenance.OBSERVED, 0.9)
    b = IdentityLedger()
    b.record_association("ent-1", "o2", "view_b", Provenance.INFERRED, 0.4)
    merged = a.merge(b)
    rec = merged.get_identity("ent-1")
    assert rec is not None
    assert set(rec.observation_ids) == {"o1", "o2"}
    assert set(rec.image_ids) == {"view_a", "view_b"}
    assert rec.provenance == Provenance.CONFLICT  # conflicting provenance upgraded


def test_capability_constants():
    assert CAP_OBJ_04 == "CAP-OBJ-04"
    assert CAP_OBJ_07 == "CAP-OBJ-07"
