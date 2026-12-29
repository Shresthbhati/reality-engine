"""CPU-ready validator for water-body records (B1-S8: Materials, Textures, Lighting & Difficult Surfaces).

Honesty rules enforced:
  * depth / volume / surface_area are None with a reason when no physical measurement exists
  * water detection masks carry confidence=None and provenance=INFERRED (prediction, not measurement)
  * no invented water geometry (a PLANE geometry only when a level is known)

Consumes existing world_ir/water.py records and detection outputs plus synthetic fixtures.
No neural inference, no GPU.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from provenance import Provenance

#: water depth/volume/area are unknown in W1; they are recorded as None with this reason
UNKNOWN_REASON_PREFIX = "no depth, volume or area measurement"


# ------------------------------------------------------------------------------------------------ per water body


@dataclass(frozen=True)
class WaterBodyValidation:
    """Result of validating one water-body record."""

    entity_id: str
    depth: float | None
    volume: float | None
    surface_area: float | None
    unknown_because: str | None
    geometry_present: bool            # a PLANE geometry exists in the world for this body
    level_known: bool                 # a measured water level supports the geometry
    geometry_invented: bool           # geometry present without a measured level: contract violation
    detections: Sequence[Mapping[str, Any]]
    detection_confidence_none: bool   # every detection carries confidence=None
    detection_provenance_inferred: bool  # every detection carries provenance=INFERRED
    captured_appearance_present: bool
    valid: bool                         # all honesty rules pass for this body
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "depth": self.depth,
            "volume": self.volume,
            "surface_area": self.surface_area,
            "unknown_because": self.unknown_because,
            "geometry_present": self.geometry_present,
            "level_known": self.level_known,
            "geometry_invented": self.geometry_invented,
            "detections": [dict(d) for d in self.detections],
            "detection_confidence_none": self.detection_confidence_none,
            "detection_provenance_inferred": self.detection_provenance_inferred,
            "captured_appearance_present": self.captured_appearance_present,
            "valid": self.valid,
            "notes": list(self.notes),
        }


# ------------------------------------------------------------------------------------------------ report


@dataclass(frozen=True)
class WaterValidationReport:
    """Whole-scene water validation report, JSON-serialisable via :meth:`to_dict`."""

    water_bodies: Sequence[WaterBodyValidation]
    n_with_none_depth_volume_area: int
    n_with_reason: int
    n_with_confidence_none: int
    n_with_inferred_provenance: int
    n_invented_geometry: int            # must be 0
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "water_bodies": [b.to_dict() for b in self.water_bodies],
            "metrics": {
                "n_water_bodies": len(self.water_bodies),
                "n_with_none_depth_volume_area": self.n_with_none_depth_volume_area,
                "n_with_reason": self.n_with_reason,
                "n_with_confidence_none": self.n_with_confidence_none,
                "n_with_inferred_provenance": self.n_with_inferred_provenance,
                "n_invented_geometry": self.n_invented_geometry,
            },
            "notes": list(self.notes),
        }


def _provenance_of(value: Any) -> str | None:
    """Normalise a provenance value that may be a Provenance enum or a string."""
    if value is None:
        return None
    if isinstance(value, Provenance):
        return value.value
    return str(value)


def validate_water_body(
    entity_id: str,
    record: Mapping[str, Any],
    *,
    detections: Sequence[Mapping[str, Any]] | None = None,
    geometry_present: bool = False,
    level_known: bool = False,
) -> WaterBodyValidation:
    """Validate one water-body record against the honesty rules.

    ``record`` is the ``custom_properties["water"]`` mapping written by
    ``world_ir.water.record_water_body``. ``detections`` are the detection dicts from
    ``perception.water.detect_water`` (each carries ``prediction.confidence`` and
    ``prediction.provenance``). ``geometry_present``/``level_known`` describe whether the
    world holds a supporting PLANE geometry and whether a measured level backs it.
    """
    notes: list[str] = []
    depth = record.get("depth")
    volume = record.get("volume")
    surface_area = record.get("surface_area")
    unknown_because = record.get("unknown_because")

    none_depth_volume_area = depth is None and volume is None and surface_area is None
    has_reason = unknown_because is not None and isinstance(unknown_because, str) and len(unknown_because) > 0

    detections = list(detections or [])
    confidences_none = all(d.get("prediction", {}).get("confidence") is None for d in detections) if detections else True
    provenances_inferred = all(
        _provenance_of(d.get("prediction", {}).get("provenance")) == Provenance.INFERRED.value
        for d in detections
    ) if detections else True

    geometry_invented = geometry_present and not level_known
    captured_present = record.get("captured_appearance") is not None

    if not none_depth_volume_area:
        notes.append("depth/volume/surface_area not all None: physical measurement claimed without a source")
    if not has_reason:
        notes.append("no unknown_because reason recorded for the missing depth/volume/area")
    if not confidences_none:
        notes.append("detection confidence not None: a segmenter prediction is not a measurement")
    if not provenances_inferred:
        notes.append("detection provenance not INFERRED: a segmenter prediction is not observed")
    if geometry_invented:
        notes.append("water geometry present without a measured level: invented geometry")

    valid = (none_depth_volume_area and has_reason and confidences_none and provenances_inferred
             and not geometry_invented)

    return WaterBodyValidation(
        entity_id=entity_id,
        depth=depth,
        volume=volume,
        surface_area=surface_area,
        unknown_because=unknown_because,
        geometry_present=geometry_present,
        level_known=level_known,
        geometry_invented=geometry_invented,
        detections=detections,
        detection_confidence_none=confidences_none,
        detection_provenance_inferred=provenances_inferred,
        captured_appearance_present=captured_present,
        valid=valid,
        notes=tuple(notes),
    )


def validate_water_bodies(
    water_records: Sequence[Mapping[str, Any]],
    *,
    entity_ids: Sequence[str] | None = None,
    detections_by_entity: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    geometry_by_entity: Mapping[str, bool] | None = None,
    level_known_by_entity: Mapping[str, bool] | None = None,
) -> WaterValidationReport:
    """Validate every water-body record.

    Returns a JSON-serialisable report. No inference: every value is measured, stated, or
    explicitly unknown.
    """
    detections_by_entity = detections_by_entity or {}
    geometry_by_entity = geometry_by_entity or {}
    level_known_by_entity = level_known_by_entity or {}

    if entity_ids is None:
        entity_ids = [f"water-body-{i}" for i in range(len(water_records))]

    body_validations: list[WaterBodyValidation] = []
    n_none = 0
    n_reason = 0
    n_conf_none = 0
    n_prov_inferred = 0
    n_invented = 0
    notes: list[str] = []

    for i, record in enumerate(water_records):
        entity_id = entity_ids[i] if i < len(entity_ids) else f"water-body-{i}"
        v = validate_water_body(
            entity_id, record,
            detections=detections_by_entity.get(entity_id),
            geometry_present=bool(geometry_by_entity.get(entity_id, False)),
            level_known=bool(level_known_by_entity.get(entity_id, False)),
        )
        body_validations.append(v)
        if v.depth is None and v.volume is None and v.surface_area is None:
            n_none += 1
        if v.unknown_because:
            n_reason += 1
        if v.detection_confidence_none:
            n_conf_none += 1
        if v.detection_provenance_inferred:
            n_prov_inferred += 1
        if v.geometry_invented:
            n_invented += 1
        if v.notes:
            notes.extend(f"{entity_id}: {n}" for n in v.notes)

    if n_invented:
        notes.append(f"{n_invented} water body/ies have geometry without a measured level: invented geometry")

    return WaterValidationReport(
        water_bodies=tuple(body_validations),
        n_with_none_depth_volume_area=n_none,
        n_with_reason=n_reason,
        n_with_confidence_none=n_conf_none,
        n_with_inferred_provenance=n_prov_inferred,
        n_invented_geometry=n_invented,
        notes=tuple(notes),
    )
