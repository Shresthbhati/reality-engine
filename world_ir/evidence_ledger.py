"""Engine-to-entity evidence contribution ledger.

Records which engine contributed what evidence to which WorldIR entity, with
per-engine contribution status (contributed / discarded / rejected).

Honesty invariant: an engine whose output is discarded by fusion (e.g.
contradictory depth) is recorded as ``discarded``, never as ``contributed``.
An engine whose output is invalid / unusable is recorded as ``rejected``.

JSON-serialisable. Deterministic: entries are ordered by (engine_id, entity_id).
Compatible with the WorldIR provenance model
(OBSERVED / RECONSTRUCTED / ESTIMATED / INFERRED / GENERATED / UNKNOWN / CONFLICT).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from provenance import Provenance

CONTRIBUTED = "contributed"
DISCARDED = "discarded"
REJECTED = "rejected"

STATUSES = (CONTRIBUTED, DISCARDED, REJECTED)


@dataclass(frozen=True)
class EvidenceLedgerEntry:
    """One engine's contribution to one entity's evidence."""

    engine_id: str
    entity_id: str
    evidence_type: str  # "depth", "geometry", "position", "association", "mask", ...
    evidence_id: str  # reference: observation_id / geometry_id / mesh_id / ...
    status: str  # contributed | discarded | rejected
    reason: str | None = None
    provenance: Provenance = Provenance.UNKNOWN
    confidence: float | None = None
    conflict_with: tuple[str, ...] = ()
    ordinal: int = 0  # deterministic tie-break within an entity

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {self.status!r}")
        if self.confidence is not None and not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence!r}")

    def to_dict(self) -> dict:
        return {
            "engine_id": self.engine_id,
            "entity_id": self.entity_id,
            "evidence_type": self.evidence_type,
            "evidence_id": self.evidence_id,
            "status": self.status,
            "reason": self.reason,
            "provenance": self.provenance.value,
            "confidence": self.confidence,
            "conflict_with": list(self.conflict_with),
            "ordinal": self.ordinal,
        }

    @staticmethod
    def from_dict(d: dict) -> "EvidenceLedgerEntry":
        return EvidenceLedgerEntry(
            engine_id=d["engine_id"],
            entity_id=d["entity_id"],
            evidence_type=d["evidence_type"],
            evidence_id=d["evidence_id"],
            status=d["status"],
            reason=d.get("reason"),
            provenance=Provenance(d.get("provenance", Provenance.UNKNOWN.value)),
            confidence=d.get("confidence"),
            conflict_with=tuple(d.get("conflict_with", []) or []),
            ordinal=int(d.get("ordinal", 0)),
        )


class EvidenceLedger:
    """Append-only ledger of engine -> entity evidence contributions.

    Entries are keyed by (engine_id, entity_id, evidence_type, evidence_id).
    Recording the same key twice replaces the entry (latest wins) so a
    downstream stage can correct an earlier provisional contribution.
    """

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str, str, str], EvidenceLedgerEntry] = {}
        self._order: list[tuple[str, str, str, str]] = []

    # ---------------------------------------------------------------- recording

    def record_entry(self, entry: EvidenceLedgerEntry) -> None:
        key = (entry.engine_id, entry.entity_id, entry.evidence_type, entry.evidence_id)
        if key not in self._entries:
            self._order.append(key)
        self._entries[key] = entry

    def record_contribution(
        self,
        *,
        engine_id: str,
        entity_id: str,
        evidence_type: str,
        evidence_id: str,
        provenance: Provenance = Provenance.UNKNOWN,
        confidence: float | None = None,
        reason: str | None = None,
        conflict_with: tuple[str, ...] = (),
        ordinal: int = 0,
    ) -> None:
        self.record_entry(EvidenceLedgerEntry(
            engine_id=engine_id, entity_id=entity_id, evidence_type=evidence_type,
            evidence_id=evidence_id, status=CONTRIBUTED, reason=reason,
            provenance=provenance, confidence=confidence,
            conflict_with=tuple(sorted(conflict_with)), ordinal=ordinal,
        ))

    def record_discard(
        self,
        *,
        engine_id: str,
        entity_id: str,
        evidence_type: str,
        evidence_id: str,
        reason: str,
        provenance: Provenance = Provenance.UNKNOWN,
        confidence: float | None = None,
        conflict_with: tuple[str, ...] = (),
        ordinal: int = 0,
    ) -> None:
        """Record that ``engine_id``'s output for ``entity_id`` was discarded
        (e.g. contradictory depth rejected by fusion). Not a contribution."""
        self.record_entry(EvidenceLedgerEntry(
            engine_id=engine_id, entity_id=entity_id, evidence_type=evidence_type,
            evidence_id=evidence_id, status=DISCARDED, reason=reason,
            provenance=provenance, confidence=confidence,
            conflict_with=tuple(sorted(conflict_with)), ordinal=ordinal,
        ))

    def record_reject(
        self,
        *,
        engine_id: str,
        entity_id: str,
        evidence_type: str,
        evidence_id: str,
        reason: str,
        provenance: Provenance = Provenance.UNKNOWN,
        confidence: float | None = None,
        conflict_with: tuple[str, ...] = (),
        ordinal: int = 0,
    ) -> None:
        """Record that ``engine_id``'s output for ``entity_id`` was rejected
        (invalid / unusable). Not a contribution."""
        self.record_entry(EvidenceLedgerEntry(
            engine_id=engine_id, entity_id=entity_id, evidence_type=evidence_type,
            evidence_id=evidence_id, status=REJECTED, reason=reason,
            provenance=provenance, confidence=confidence,
            conflict_with=tuple(sorted(conflict_with)), ordinal=ordinal,
        ))

    # ---------------------------------------------------------------- queries

    def entry(self, engine_id: str, entity_id: str, evidence_type: str,
              evidence_id: str) -> EvidenceLedgerEntry | None:
        return self._entries.get((engine_id, entity_id, evidence_type, evidence_id))

    def entries_for_entity(self, entity_id: str) -> list[EvidenceLedgerEntry]:
        keys = [k for k in self._order if k[1] == entity_id]
        keys.sort(key=lambda k: (k[0], k[2], k[3]))  # engine_id, type, id
        return [self._entries[k] for k in keys]

    def entries_for_engine(self, engine_id: str) -> list[EvidenceLedgerEntry]:
        keys = [k for k in self._order if k[0] == engine_id]
        keys.sort(key=lambda k: (k[1], k[2], k[3]))
        return [self._entries[k] for k in keys]

    def all_entries(self) -> list[EvidenceLedgerEntry]:
        ordered = sorted(self._order, key=lambda k: (k[0], k[1], k[2], k[3]))
        return [self._entries[k] for k in ordered]

    def contributors(self, entity_id: str) -> list[str]:
        """Engine ids whose output for ``entity_id`` is ``contributed`` (sorted)."""
        return sorted({
            e.engine_id for e in self.entries_for_entity(entity_id) if e.status == CONTRIBUTED
        })

    def discarded(self, entity_id: str) -> list[str]:
        """Engine ids whose output for ``entity_id`` was ``discarded`` (sorted)."""
        return sorted({
            e.engine_id for e in self.entries_for_entity(entity_id) if e.status == DISCARDED
        })

    def rejected(self, entity_id: str) -> list[str]:
        """Engine ids whose output for ``entity_id`` was ``rejected`` (sorted)."""
        return sorted({
            e.engine_id for e in self.entries_for_entity(entity_id) if e.status == REJECTED
        })

    def all_contributed(self) -> list[tuple[str, str]]:
        """All (entity_id, engine_id) pairs with status contributed, sorted."""
        pairs = sorted({
            (e.entity_id, e.engine_id) for e in self.all_entries() if e.status == CONTRIBUTED
        })
        return pairs

    def has_conflict(self, entity_id: str) -> bool:
        """True when any entry for ``entity_id`` names a conflict_with engine."""
        return any(e.conflict_with for e in self.entries_for_entity(entity_id))

    # ---------------------------------------------------------------- serialisation

    def to_dict(self) -> dict:
        return {
            "entries": [e.to_dict() for e in self.all_entries()],
            "engine_count": len({e.engine_id for e in self.all_entries()}),
            "entity_count": len({e.entity_id for e in self.all_entries()}),
        }

    @staticmethod
    def from_dict(d: dict) -> "EvidenceLedger":
        ledger = EvidenceLedger()
        for raw in d.get("entries", []):
            ledger.record_entry(EvidenceLedgerEntry.from_dict(raw))
        return ledger

    def merge(self, other: "EvidenceLedger") -> "EvidenceLedger":
        """Merge another ledger into this one deterministically.

        A key present in both is won by the entry whose status is more
        severe (rejected > discarded > contributed); ties keep this ledger's
        entry. Result is re-sorted deterministically.
        """
        severity = {CONTRIBUTED: 0, DISCARDED: 1, REJECTED: 2}
        result = EvidenceLedger()
        for e in self.all_entries():
            result.record_entry(e)
        for e in other.all_entries():
            key = (e.engine_id, e.entity_id, e.evidence_type, e.evidence_id)
            existing = result._entries.get(key)
            if existing is None:
                result.record_entry(e)
            elif severity[e.status] > severity[existing.status]:
                result.record_entry(e)
        return result
