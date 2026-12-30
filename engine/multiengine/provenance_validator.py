"""Provenance validation and uncertainty tracking for WorldIR.

Evidence-first: unknown provenance is "unknown", never invented.
Confidence of 0.5 or 1.0 without evidence is flagged as fabricated.
Uncertainty values are stored per entity and aggregated per domain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone

from provenance import Provenance
from world_ir.schema_v1 import Entity
from world_ir.world_v1 import WorldIR


@dataclass(frozen=True)
class ProvenanceReport:
    """Result of validating provenance across a WorldIR."""

    valid: bool
    entities_without_provenance: list[str] = field(default_factory=list)
    entities_without_confidence: list[str] = field(default_factory=list)
    entities_with_fake_confidence: list[str] = field(default_factory=list)
    provenance_stats: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class UncertaintyRecord:
    """A tracked uncertainty value for one entity."""

    entity_id: str
    uncertainty_value: float | None
    source: str
    timestamp: float


# Module-level storage: entity_id -> list of UncertaintyRecord
_uncertainty_store: dict[str, list[UncertaintyRecord]] = {}


def validate_provenance(world_ir: WorldIR) -> ProvenanceReport:
    """Validate provenance on all entities, geometries, and materials.

    Checks:
    - Every entity has a real provenance (not UNKNOWN)
    - Confidence is None when unmeasured
    - No fabricated confidence (0.5 or 1.0 without evidence)
    - Unknown provenance = "unknown", never invented

    Raises ValueError if world_ir is malformed.
    """
    if not isinstance(world_ir, WorldIR):
        raise ValueError("world_ir must be a WorldIR instance")

    entities_without_provenance: list[str] = []
    entities_without_confidence: list[str] = []
    entities_with_fake_confidence: list[str] = []
    provenance_stats: dict[str, int] = {prov.value: 0 for prov in Provenance}

    def _check_confidence(obj_provenance: Provenance, confidence: float | None, label: str) -> None:
        if confidence is None:
            return
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence)
            or not 0.0 <= confidence <= 1.0
        ):
            raise ValueError(f"{label} confidence {confidence!r} outside [0, 1]")
        if confidence in (0.5, 1.0) and obj_provenance in (Provenance.UNKNOWN, Provenance.GENERATED):
            entities_with_fake_confidence.append(label)

    # Entities
    for entity_id in sorted(world_ir.entities):
        entity = world_ir.entities[entity_id]

        prov = entity.provenance
        if prov in provenance_stats:
            provenance_stats[prov.value] += 1

        if prov is Provenance.UNKNOWN:
            entities_without_provenance.append(entity_id)

        if entity.confidence is None:
            entities_without_confidence.append(entity_id)

        _check_confidence(prov, entity.confidence, f"entity:{entity_id}")

    # Geometries
    for geom_id in sorted(world_ir.geometries):
        geometry = world_ir.geometries[geom_id]
        prov = geometry.provenance
        if prov in provenance_stats:
            provenance_stats[prov.value] += 1
        _check_confidence(prov, geometry.confidence, f"geometry:{geom_id}")

    # Materials
    for mat_id in sorted(world_ir.materials):
        material = world_ir.materials[mat_id]
        prov = material.provenance
        if prov in provenance_stats:
            provenance_stats[prov.value] += 1
        _check_confidence(prov, material.confidence, f"material:{mat_id}")

    valid = (
        len(entities_without_provenance) == 0
        and len(entities_with_fake_confidence) == 0
    )

    return ProvenanceReport(
        valid=valid,
        entities_without_provenance=entities_without_provenance,
        entities_without_confidence=entities_without_confidence,
        entities_with_fake_confidence=entities_with_fake_confidence,
        provenance_stats=provenance_stats,
    )


def track_uncertainty(
    entity: Entity,
    uncertainty_value: float | None,
    source: str,
) -> UncertaintyRecord:
    """Track an uncertainty value for an entity with its source.

    Stores the uncertainty per entity and aggregates per domain.
    Unknown uncertainty = None, never fabricated.

    Raises ValueError if entity is malformed or uncertainty_value is invalid.
    """
    if not isinstance(entity, Entity):
        raise ValueError("entity must be an Entity instance")

    if uncertainty_value is not None:
        if (
            isinstance(uncertainty_value, bool)
            or not isinstance(uncertainty_value, (int, float))
            or not math.isfinite(uncertainty_value)
            or not 0.0 <= uncertainty_value <= 1.0
        ):
            raise ValueError(
                f"uncertainty_value must be in [0, 1] or None, got {uncertainty_value!r}"
            )

    if not source or not isinstance(source, str):
        raise ValueError("source must be a non-empty string")

    record = UncertaintyRecord(
        entity_id=entity.id,
        uncertainty_value=uncertainty_value,
        source=source,
        timestamp=datetime.now(timezone.utc).timestamp(),
    )

    _uncertainty_store.setdefault(entity.id, []).append(record)
    return record


def get_uncertainty_records(entity_id: str) -> list[UncertaintyRecord]:
    """Return all uncertainty records for an entity."""
    return list(_uncertainty_store.get(entity_id, []))


def aggregate_uncertainty_by_domain(world_ir: WorldIR) -> dict[str, list[UncertaintyRecord]]:
    """Aggregate uncertainty records by entity type domain.

    Returns a mapping from EntityType value to the list of uncertainty
    records for entities of that type.
    """
    if not isinstance(world_ir, WorldIR):
        raise ValueError("world_ir must be a WorldIR instance")

    aggregated: dict[str, list[UncertaintyRecord]] = {}
    for entity_id, records in _uncertainty_store.items():
        entity = world_ir.entities.get(entity_id)
        domain = entity.type.value if entity is not None else "unknown"
        aggregated.setdefault(domain, []).extend(records)
    return aggregated


def clear_uncertainty_store() -> None:
    """Clear all tracked uncertainty records (primarily for testing)."""
    _uncertainty_store.clear()
