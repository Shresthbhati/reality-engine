"""Deterministic multi-engine evidence aggregation.

Aggregates evidence from multiple engines for one entity. Sorted by engine_id
for deterministic output. Conflicts are reported explicitly -- one engine is
never silently preferred over another. When contributors disagree, the
aggregated provenance is CONFLICT and the value is None (no substituted
winner).

Compatible with the WorldIR provenance model
(OBSERVED / RECONSTRUCTED / ESTIMATED / INFERRED / GENERATED / UNKNOWN / CONFLICT).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from provenance import Provenance

from world_ir.evidence_ledger import (
    CONTRIBUTED,
    DISCARDED,
    REJECTED,
    EvidenceLedger,
    EvidenceLedgerEntry,
)


@dataclass(frozen=True)
class ConflictRecord:
    """One explicit disagreement between two contributing engines."""

    engine_a: str
    engine_b: str
    quantity: str
    detail: str


@dataclass(frozen=True)
class AggregatedEvidence:
    """One entity's aggregated multi-engine evidence."""

    entity_id: str
    value: Any  # None when a conflict has no adopted winner
    provenance: Provenance
    contributing_engines: tuple[str, ...]  # sorted
    discarded_engines: tuple[str, ...]  # sorted
    rejected_engines: tuple[str, ...]  # sorted
    conflicts: tuple[ConflictRecord, ...]
    evidence_entries: tuple[EvidenceLedgerEntry, ...]

    @property
    def has_conflict(self) -> bool:
        return len(self.conflicts) > 0

    def to_dict(self) -> dict:
        return {
            "entity_id": self.entity_id,
            "value": self.value,
            "provenance": self.provenance.value,
            "contributing_engines": list(self.contributing_engines),
            "discarded_engines": list(self.discarded_engines),
            "rejected_engines": list(self.rejected_engines),
            "conflicts": [
                {
                    "engine_a": c.engine_a,
                    "engine_b": c.engine_b,
                    "quantity": c.quantity,
                    "detail": c.detail,
                }
                for c in self.conflicts
            ],
            "has_conflict": self.has_conflict,
            "evidence_entries": [e.to_dict() for e in self.evidence_entries],
        }


class EvidenceAggregator:
    """Aggregates multi-engine evidence for one entity deterministically."""

    _PROVENANCE_RANK = {
        Provenance.OBSERVED: 0,
        Provenance.RECONSTRUCTED: 1,
        Provenance.ESTIMATED: 2,
        Provenance.INFERRED: 3,
        Provenance.UNKNOWN: 4,
        Provenance.GENERATED: 5,
        Provenance.CONFLICT: 6,
    }

    def __init__(self, ledger: EvidenceLedger) -> None:
        self._ledger = ledger

    # ---------------------------------------------------------------- aggregation

    def aggregate(self, entity_id: str) -> AggregatedEvidence:
        entries = self._ledger.entries_for_entity(entity_id)
        # deterministic: sort by engine_id, then evidence_type, then evidence_id
        entries = sorted(entries, key=lambda e: (e.engine_id, e.evidence_type, e.evidence_id))

        contributed = [e for e in entries if e.status == CONTRIBUTED]
        discarded = [e for e in entries if e.status == DISCARDED]
        rejected = [e for e in entries if e.status == REJECTED]

        contributing_engines = tuple(sorted({e.engine_id for e in contributed}))
        discarded_engines = tuple(sorted({e.engine_id for e in discarded}))
        rejected_engines = tuple(sorted({e.engine_id for e in rejected}))

        conflicts: list[ConflictRecord] = []

        # explicit conflict_with links between contributed engines
        for i in range(len(contributed)):
            for j in range(i + 1, len(contributed)):
                a, b = contributed[i], contributed[j]
                if b.engine_id in a.conflict_with or a.engine_id in b.conflict_with:
                    conflicts.append(ConflictRecord(
                        engine_a=a.engine_id,
                        engine_b=b.engine_id,
                        quantity=a.evidence_type,
                        detail=(
                            f"explicit conflict_with link between {a.engine_id} and {b.engine_id}"
                        ),
                    ))

        # provenance disagreement among contributors (two different provenance claims)
        by_provenance: dict[Provenance, list[EvidenceLedgerEntry]] = {}
        for e in contributed:
            by_provenance.setdefault(e.provenance, []).append(e)
        provenances = sorted(by_provenance, key=lambda p: self._PROVENANCE_RANK[p])
        if len(provenances) > 1:
            for i in range(len(provenances)):
                for j in range(i + 1, len(provenances)):
                    pa, pb = provenances[i], provenances[j]
                    ea = by_provenance[pa][0].engine_id
                    eb = by_provenance[pb][0].engine_id
                    conflicts.append(ConflictRecord(
                        engine_a=ea,
                        engine_b=eb,
                        quantity=by_provenance[pa][0].evidence_type,
                        detail=(
                            f"provenance disagreement: {ea}={pa.value}, {eb}={pb.value}"
                        ),
                    ))

        # Decide aggregated value & provenance. A conflict means NO silent
        # substitution: value is None, provenance is CONFLICT.
        if conflicts:
            provenance = Provenance.CONFLICT
            value: Any = None
        elif contributed:
            best = min(by_provenance, key=lambda p: self._PROVENANCE_RANK[p])
            provenance = best
            first = sorted(by_provenance[best], key=lambda e: e.engine_id)[0]
            value = {
                "engine_id": first.engine_id,
                "evidence_id": first.evidence_id,
                "evidence_type": first.evidence_type,
                "confidence": first.confidence,
            }
        else:
            provenance = Provenance.UNKNOWN
            value = None

        return AggregatedEvidence(
            entity_id=entity_id,
            value=value,
            provenance=provenance,
            contributing_engines=contributing_engines,
            discarded_engines=discarded_engines,
            rejected_engines=rejected_engines,
            conflicts=tuple(conflicts),
            evidence_entries=tuple(entries),
        )

    def aggregate_all(self) -> dict[str, AggregatedEvidence]:
        """Aggregate every entity in the ledger. Keys sorted by entity_id."""
        entity_ids = sorted({e.entity_id for e in self._ledger.all_entries()})
        return {eid: self.aggregate(eid) for eid in entity_ids}
