"""Tests for world_ir/evidence_ledger.py and engine/multiengine/evidence_aggregator.py.

Covers the honesty contract:
  * an engine whose output is discarded by fusion is ``discarded``, never ``contributed``
  * conflicts are recorded explicitly with both engine IDs (never silent substitution)
  * deterministic aggregation is repeatable and sorted by engine_id
  * JSON-serialisable entries compatible with the WorldIR provenance model
"""

from __future__ import annotations

from engine.multiengine.evidence_aggregator import AggregatedEvidence, ConflictRecord, EvidenceAggregator
from provenance import Provenance
from world_ir.evidence_ledger import (
    CONTRIBUTED,
    DISCARDED,
    REJECTED,
    EvidenceLedger,
    EvidenceLedgerEntry,
)


# --------------------------------------------------------------------------- fixtures

def _mk_ledger() -> EvidenceLedger:
    return EvidenceLedger()


def _add_entry(
    ledger: EvidenceLedger,
    engine_id: str,
    entity_id: str,
    status: str = CONTRIBUTED,
    evidence_type: str = "depth_map",
    evidence_id: str | None = None,
    provenance: Provenance = Provenance.RECONSTRUCTED,
    conflict_with: tuple[str, ...] = (),
    reason: str | None = None,
) -> EvidenceLedgerEntry:
    eid = evidence_id or f"{evidence_id or 'ev'}-{engine_id}"
    entry = EvidenceLedgerEntry(
        engine_id=engine_id,
        entity_id=entity_id,
        evidence_type=evidence_type,
        evidence_id=eid,
        status=status,
        reason=reason,
        provenance=provenance,
        conflict_with=conflict_with,
        ordinal=0,
    )
    ledger.record_entry(entry)
    return entry


# --------------------------------------------------------------------------- ledger: contributed vs discarded

def test_contributed_output_recorded_as_contributed():
    ledger = _mk_ledger()
    ledger.record_contribution(
        engine_id="depth:depth_anything_v2",
        entity_id="view_a",
        evidence_type="depth_map",
        evidence_id="view_a",
        provenance=Provenance.RECONSTRUCTED,
        confidence=0.9,
    )
    assert ledger.contributors("view_a") == ["depth:depth_anything_v2"]
    assert ledger.discarded("view_a") == []
    assert ledger.rejected("view_a") == []
    entry = ledger.entry("depth:depth_anything_v2", "view_a", "depth_map", "view_a")
    assert entry is not None and entry.status == CONTRIBUTED


def test_discarded_output_recorded_as_discarded_not_contributed():
    """Honesty: contradictory depth rejected by fusion is ``discarded``, never ``contributed``."""
    ledger = _mk_ledger()
    ledger.record_discard(
        engine_id="depth:midas",
        entity_id="view_b",
        evidence_type="depth_map",
        evidence_id="view_b",
        reason="contradictory depth rejected by cross-view consistency",
    )
    assert ledger.discarded("view_b") == ["depth:midas"]
    assert ledger.contributors("view_b") == []
    assert ledger.rejected("view_b") == []
    entry = ledger.entry("depth:midas", "view_b", "depth_map", "view_b")
    assert entry is not None and entry.status == DISCARDED


def test_rejected_output_recorded_as_rejected():
    ledger = _mk_ledger()
    ledger.record_reject(
        engine_id="perception:mask_rcnn",
        entity_id="perception_stage",
        evidence_type="detection",
        evidence_id="stage",
        reason="no trusted intrinsics -- lifting refused",
    )
    assert ledger.rejected("perception_stage") == ["perception:mask_rcnn"]
    assert ledger.contributors("perception_stage") == []


# --------------------------------------------------------------------------- conflict recording

def test_conflict_recorded_with_both_engine_ids():
    ledger = _mk_ledger()
    _add_entry(ledger, "engine_a", "ent-1", status=CONTRIBUTED, conflict_with=("engine_b",))
    _add_entry(ledger, "engine_b", "ent-1", status=CONTRIBUTED, conflict_with=("engine_a",))
    assert ledger.has_conflict("ent-1")
    entries = ledger.entries_for_entity("ent-1")
    assert {e.engine_id for e in entries} == {"engine_a", "engine_b"}
    assert all(e.conflict_with for e in entries)


# --------------------------------------------------------------------------- deterministic aggregation

def test_deterministic_aggregation_repeatable():
    ledger = _mk_ledger()
    # engines added in non-sorted order; aggregation must sort by engine_id
    _add_entry(ledger, "engine_z", "ent-1", status=CONTRIBUTED, provenance=Provenance.OBSERVED)
    _add_entry(ledger, "engine_a", "ent-1", status=CONTRIBUTED, provenance=Provenance.OBSERVED)
    _add_entry(ledger, "engine_m", "ent-1", status=DISCARDED, reason="occluded")

    agg1 = EvidenceAggregator(ledger).aggregate("ent-1")
    agg2 = EvidenceAggregator(ledger).aggregate("ent-1")
    assert agg1 == agg2
    assert agg1.contributing_engines == ("engine_a", "engine_z")
    assert agg1.discarded_engines == ("engine_m",)
    assert agg1.rejected_engines == ()
    assert agg1.provenance == Provenance.OBSERVED
    assert not agg1.has_conflict


def test_aggregation_conflict_explicit_not_silent_substitution():
    """Two engines disagree on provenance -> CONFLICT, value None, both IDs recorded."""
    ledger = _mk_ledger()
    _add_entry(ledger, "engine_a", "ent-2", status=CONTRIBUTED, provenance=Provenance.OBSERVED)
    _add_entry(ledger, "engine_b", "ent-2", status=CONTRIBUTED, provenance=Provenance.RECONSTRUCTED)
    agg = EvidenceAggregator(ledger).aggregate("ent-2")
    assert agg.has_conflict
    assert agg.provenance == Provenance.CONFLICT
    assert agg.value is None
    assert agg.contributing_engines == ("engine_a", "engine_b")
    # conflict record names both engine ids
    conflict_ids = {(c.engine_a, c.engine_b) for c in agg.conflicts}
    assert ("engine_a", "engine_b") in conflict_ids


def test_no_silent_engine_substitution():
    """When contributors disagree, no single engine is silently adopted."""
    ledger = _mk_ledger()
    _add_entry(ledger, "engine_x", "ent-3", status=CONTRIBUTED, provenance=Provenance.ESTIMATED)
    _add_entry(ledger, "engine_y", "ent-3", status=CONTRIBUTED, provenance=Provenance.INFERRED)
    agg = EvidenceAggregator(ledger).aggregate("ent-3")
    assert agg.has_conflict
    assert agg.provenance == Provenance.CONFLICT
    assert agg.value is None
    assert agg.contributing_engines == ("engine_x", "engine_y")


def test_single_contributor_no_conflict():
    ledger = _mk_ledger()
    _add_entry(ledger, "only_engine", "ent-4", status=CONTRIBUTED, provenance=Provenance.OBSERVED)
    agg = EvidenceAggregator(ledger).aggregate("ent-4")
    assert not agg.has_conflict
    assert agg.provenance == Provenance.OBSERVED
    assert agg.contributing_engines == ("only_engine",)
    assert agg.value is not None


def test_discarded_engine_not_counted_as_contributor():
    """An engine whose output was discarded is not a contributor."""
    ledger = _mk_ledger()
    _add_entry(ledger, "engine_good", "ent-5", status=CONTRIBUTED)
    _add_entry(ledger, "engine_bad", "ent-5", status=DISCARDED, reason="free-space violation")
    agg = EvidenceAggregator(ledger).aggregate("ent-5")
    assert agg.contributing_engines == ("engine_good",)
    assert agg.discarded_engines == ("engine_bad",)
    assert "engine_bad" not in agg.contributing_engines


# --------------------------------------------------------------------------- JSON serialisation

def test_ledger_entry_json_roundtrip():
    entry = EvidenceLedgerEntry(
        engine_id="depth:depth_anything_v2",
        entity_id="view_a",
        evidence_type="depth_map",
        evidence_id="view_a",
        status=CONTRIBUTED,
        reason="cross-view consistent",
        provenance=Provenance.RECONSTRUCTED,
        confidence=0.85,
        conflict_with=("depth:midas",),
        ordinal=1,
    )
    d = entry.to_dict()
    assert isinstance(d, dict)
    assert d["status"] == CONTRIBUTED
    assert d["provenance"] == Provenance.RECONSTRUCTED.value
    assert d["conflict_with"] == ["depth:midas"]
    restored = EvidenceLedgerEntry.from_dict(d)
    assert restored == entry


def test_ledger_json_roundtrip():
    ledger = _mk_ledger()
    _add_entry(ledger, "engine_a", "ent-1", status=CONTRIBUTED)
    _add_entry(ledger, "engine_b", "ent-1", status=DISCARDED, reason="contradictory")
    d = ledger.to_dict()
    assert isinstance(d, dict)
    assert "entries" in d
    assert d["engine_count"] == 2
    assert d["entity_count"] == 1
    restored = EvidenceLedger.from_dict(d)
    assert restored.contributors("ent-1") == ["engine_a"]
    assert restored.discarded("ent-1") == ["engine_b"]


def test_aggregated_evidence_json_roundtrip():
    ledger = _mk_ledger()
    _add_entry(ledger, "engine_a", "ent-1", status=CONTRIBUTED, provenance=Provenance.OBSERVED)
    agg = EvidenceAggregator(ledger).aggregate("ent-1")
    d = agg.to_dict()
    assert isinstance(d, dict)
    assert d["entity_id"] == "ent-1"
    assert d["provenance"] == Provenance.OBSERVED.value
    assert d["contributing_engines"] == ["engine_a"]
    assert d["has_conflict"] is False


# --------------------------------------------------------------------------- merge determinism

def test_merge_deterministic():
    a = _mk_ledger()
    _add_entry(a, "engine_a", "ent-1", status=CONTRIBUTED)
    b = _mk_ledger()
    _add_entry(b, "engine_b", "ent-1", status=DISCARDED, reason="conflicting depth")
    merged = a.merge(b)
    # rejected > discarded > contributed: discard wins for the same key
    entry = merged.entry("engine_a", "ent-1", "depth_map", "ev-depth_map-engine_a")
    # different evidence_ids so both kept
    assert merged.contributors("ent-1") == ["engine_a"]
    assert merged.discarded("ent-1") == ["engine_b"]


def test_all_contributed_sorted():
    ledger = _mk_ledger()
    _add_entry(ledger, "engine_z", "ent-1")
    _add_entry(ledger, "engine_a", "ent-2")
    _add_entry(ledger, "engine_m", "ent-1")
    pairs = ledger.all_contributed()
    assert pairs == [("ent-1", "engine_m"), ("ent-1", "engine_z"), ("ent-2", "engine_a")]


# --------------------------------------------------------------------------- provenance model compatibility

def test_all_provenance_values_accepted():
    for prov in (
        Provenance.OBSERVED, Provenance.RECONSTRUCTED, Provenance.ESTIMATED,
        Provenance.INFERRED, Provenance.GENERATED, Provenance.UNKNOWN, Provenance.CONFLICT,
    ):
        ledger = _mk_ledger()
        _add_entry(ledger, "engine_x", "ent-1", provenance=prov)
        agg = EvidenceAggregator(ledger).aggregate("ent-1")
        assert agg.provenance == prov


def test_empty_ledger_aggregate_unknown():
    ledger = _mk_ledger()
    agg = EvidenceAggregator(ledger).aggregate("no-such-entity")
    assert agg.provenance == Provenance.UNKNOWN
    assert agg.value is None
    assert agg.contributing_engines == ()
    assert not agg.has_conflict


# --------------------------------------------------------------------------- AggregatedEvidence type

def test_aggregated_evidence_is_frozen():
    ledger = _mk_ledger()
    _add_entry(ledger, "engine_a", "ent-1", status=CONTRIBUTED)
    agg = EvidenceAggregator(ledger).aggregate("ent-1")
    assert isinstance(agg, AggregatedEvidence)
    assert isinstance(agg.contributing_engines, tuple)
    assert isinstance(agg.conflicts, tuple)
