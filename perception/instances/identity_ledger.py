"""Identity ledger (B1-S5).

Tracks entity identity across views with explicit provenance and
confidence.  Records false-merge / false-split decisions with reasons.

Provenance: OBSERVED / RECONSTRUCTED / ESTIMATED / INFERRED / GENERATED / UNKNOWN / CONFLICT
Confidence: None when unmeasured -- never fabricated.

JSON-serialisable.  No neural inference.  Geometry remains the sole
identity evidence; appearance is a cross-check only.

Compatible with A1's capability toggle: CAP-OBJ-04 / CAP-OBJ-07
(BUILD_SPEC 28.2.2).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from provenance import Provenance

#: association verdicts that change a ledger identity
FALSE_MERGE = "false_merge"
FALSE_SPLIT = "false_split"


@dataclass
class FalseMergeRecord:
    """One recorded false-merge decision: two distinct objects were merged."""
    entity_id: str
    observation_id: str
    reason: str
    geometry_supported: bool
    appearance_only: bool
    provenance: Provenance = Provenance.CONFLICT

    def to_dict(self) -> dict:
        return {
            "entity_id": self.entity_id,
            "observation_id": self.observation_id,
            "reason": self.reason,
            "geometry_supported": self.geometry_supported,
            "appearance_only": self.appearance_only,
            "provenance": self.provenance.value,
        }

    @staticmethod
    def from_dict(d: dict) -> FalseMergeRecord:
        return FalseMergeRecord(
            entity_id=d["entity_id"],
            observation_id=d["observation_id"],
            reason=d["reason"],
            geometry_supported=bool(d.get("geometry_supported", False)),
            appearance_only=bool(d.get("appearance_only", False)),
            provenance=Provenance(d.get("provenance", Provenance.CONFLICT.value)),
        )


@dataclass
class FalseSplitRecord:
    """One recorded false-split decision: one object split across entities."""
    entity_id: str
    observation_id: str
    likely_same_as_entity: str
    reason: str
    geometry_distance_m: float | None = None
    epipolar_consistent: bool | None = None
    provenance: Provenance = Provenance.CONFLICT

    def to_dict(self) -> dict:
        return {
            "entity_id": self.entity_id,
            "observation_id": self.observation_id,
            "likely_same_as_entity": self.likely_same_as_entity,
            "reason": self.reason,
            "geometry_distance_m": self.geometry_distance_m,
            "epipolar_consistent": self.epipolar_consistent,
            "provenance": self.provenance.value,
        }

    @staticmethod
    def from_dict(d: dict) -> FalseSplitRecord:
        return FalseSplitRecord(
            entity_id=d["entity_id"],
            observation_id=d["observation_id"],
            likely_same_as_entity=d["likely_same_as_entity"],
            reason=d["reason"],
            geometry_distance_m=d.get("geometry_distance_m"),
            epipolar_consistent=d.get("epipolar_consistent"),
            provenance=Provenance(d.get("provenance", Provenance.CONFLICT.value)),
        )


@dataclass
class IdentityRecord:
    """One tracked entity identity across views."""
    entity_id: str
    provenance: Provenance
    confidence: float | None = None          # None = not measured
    observation_ids: list[str] = field(default_factory=list)
    image_ids: list[str] = field(default_factory=list)
    first_observation_id: str | None = None
    false_merge_decisions: list[FalseMergeRecord] = field(default_factory=list)
    false_split_decisions: list[FalseSplitRecord] = field(default_factory=list)
    cross_view_consistency: float | None = None
    spatial_consistency: float | None = None

    def to_dict(self) -> dict:
        return {
            "entity_id": self.entity_id,
            "provenance": self.provenance.value,
            "confidence": self.confidence,
            "observation_ids": list(self.observation_ids),
            "image_ids": list(self.image_ids),
            "first_observation_id": self.first_observation_id,
            "false_merge_decisions": [r.to_dict() for r in self.false_merge_decisions],
            "false_split_decisions": [r.to_dict() for r in self.false_split_decisions],
            "cross_view_consistency": self.cross_view_consistency,
            "spatial_consistency": self.spatial_consistency,
        }

    @staticmethod
    def from_dict(d: dict) -> IdentityRecord:
        return IdentityRecord(
            entity_id=d["entity_id"],
            provenance=Provenance(d.get("provenance", Provenance.UNKNOWN.value)),
            confidence=d.get("confidence"),
            observation_ids=list(d.get("observation_ids", [])),
            image_ids=list(d.get("image_ids", [])),
            first_observation_id=d.get("first_observation_id"),
            false_merge_decisions=[FalseMergeRecord.from_dict(r) for r in d.get("false_merge_decisions", [])],
            false_split_decisions=[FalseSplitRecord.from_dict(r) for r in d.get("false_split_decisions", [])],
            cross_view_consistency=d.get("cross_view_consistency"),
            spatial_consistency=d.get("spatial_consistency"),
        )


class IdentityLedger:
    """Tracks entity identity across views.

    Every recorded association carries provenance and confidence
    (None when unmeasured).  False-merge and false-split decisions are
    recorded with reasons so identity corrections are auditable.
    """

    def __init__(self) -> None:
        self._records: dict[str, IdentityRecord] = {}
        self._obs_to_entity: dict[str, str] = {}

    # ------------------------------------------------------------------ recording

    def record_association(
        self,
        entity_id: str,
        observation_id: str,
        image_id: str,
        provenance: Provenance,
        confidence: float | None,
        *,
        first: bool = False,
    ) -> None:
        """Record one observation's membership in an entity identity."""
        rec = self._records.get(entity_id)
        if rec is None:
            rec = IdentityRecord(
                entity_id=entity_id,
                provenance=provenance,
                confidence=confidence,
            )
            self._records[entity_id] = rec
        if observation_id not in rec.observation_ids:
            rec.observation_ids.append(observation_id)
        if image_id not in rec.image_ids:
            rec.image_ids.append(image_id)
        if first or rec.first_observation_id is None:
            rec.first_observation_id = observation_id
        self._obs_to_entity[observation_id] = entity_id

        # refine provenance / confidence when we have a stronger signal
        if provenance in (Provenance.OBSERVED, Provenance.RECONSTRUCTED):
            rec.provenance = provenance
        if confidence is not None:
            rec.confidence = confidence

    def record_false_merge(
        self,
        entity_id: str,
        observation_id: str,
        reason: str,
        geometry_supported: bool,
        appearance_only: bool,
        provenance: Provenance = Provenance.CONFLICT,
    ) -> None:
        """Record that ``observation_id`` was wrongly merged into ``entity_id``."""
        rec = self._records.setdefault(
            entity_id,
            IdentityRecord(entity_id=entity_id, provenance=Provenance.UNKNOWN),
        )
        rec.false_merge_decisions.append(FalseMergeRecord(
            entity_id=entity_id,
            observation_id=observation_id,
            reason=reason,
            geometry_supported=geometry_supported,
            appearance_only=appearance_only,
            provenance=provenance,
        ))
        rec.provenance = Provenance.CONFLICT

    def record_false_split(
        self,
        entity_id: str,
        observation_id: str,
        likely_same_as_entity: str,
        reason: str,
        geometry_distance_m: float | None = None,
        epipolar_consistent: bool | None = None,
        provenance: Provenance = Provenance.CONFLICT,
    ) -> None:
        """Record that ``observation_id`` in ``entity_id`` was wrongly split
        from ``likely_same_as_entity``."""
        rec = self._records.setdefault(
            entity_id,
            IdentityRecord(entity_id=entity_id, provenance=Provenance.UNKNOWN),
        )
        rec.false_split_decisions.append(FalseSplitRecord(
            entity_id=entity_id,
            observation_id=observation_id,
            likely_same_as_entity=likely_same_as_entity,
            reason=reason,
            geometry_distance_m=geometry_distance_m,
            epipolar_consistent=epipolar_consistent,
            provenance=provenance,
        ))
        rec.provenance = Provenance.CONFLICT

    # ------------------------------------------------------------------ queries

    def get_identity(self, entity_id: str) -> IdentityRecord | None:
        return self._records.get(entity_id)

    def entity_of_observation(self, observation_id: str) -> str | None:
        return self._obs_to_entity.get(observation_id)

    def all_identities(self) -> list[IdentityRecord]:
        return [self._records[k] for k in sorted(self._records)]

    def entity_count(self) -> int:
        return len(self._records)

    def observation_count(self) -> int:
        return len(self._obs_to_entity)

    def false_merge_count(self) -> int:
        return sum(len(r.false_merge_decisions) for r in self._records.values())

    def false_split_count(self) -> int:
        return sum(len(r.false_split_decisions) for r in self._records.values())

    # ------------------------------------------------------------------ serialisation

    def to_dict(self) -> dict:
        return {
            "identities": [r.to_dict() for r in self.all_identities()],
            "entity_count": self.entity_count(),
            "observation_count": self.observation_count(),
            "false_merge_count": self.false_merge_count(),
            "false_split_count": self.false_split_count(),
        }

    @staticmethod
    def from_dict(d: dict) -> IdentityLedger:
        ledger = IdentityLedger()
        for raw in d.get("identities", []):
            rec = IdentityRecord.from_dict(raw)
            ledger._records[rec.entity_id] = rec
            for oid in rec.observation_ids:
                ledger._obs_to_entity[oid] = rec.entity_id
        return ledger

    # ------------------------------------------------------------------ merge

    def merge(self, other: IdentityLedger) -> IdentityLedger:
        """Merge another ledger into this one (e.g. combining views).

        Conflicting provenance for the same entity is upgraded to CONFLICT.
        """
        result = IdentityLedger()
        for rec in self.all_identities():
            result._records[rec.entity_id] = rec
            for oid in rec.observation_ids:
                result._obs_to_entity[oid] = rec.entity_id
        for rec in other.all_identities():
            existing = result._records.get(rec.entity_id)
            if existing is None:
                result._records[rec.entity_id] = rec
                for oid in rec.observation_ids:
                    result._obs_to_entity[oid] = rec.entity_id
            else:
                # merge observations / images
                for oid in rec.observation_ids:
                    if oid not in existing.observation_ids:
                        existing.observation_ids.append(oid)
                for iid in rec.image_ids:
                    if iid not in existing.image_ids:
                        existing.image_ids.append(iid)
                # conflict upgrade
                if existing.provenance != rec.provenance:
                    existing.provenance = Provenance.CONFLICT
                if rec.confidence is not None:
                    existing.confidence = rec.confidence
                existing.false_merge_decisions.extend(rec.false_merge_decisions)
                existing.false_split_decisions.extend(rec.false_split_decisions)
                for oid in rec.observation_ids:
                    result._obs_to_entity[oid] = rec.entity_id
        return result
