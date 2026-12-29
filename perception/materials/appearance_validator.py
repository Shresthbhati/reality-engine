"""CPU-ready validator for surface-appearance outputs (B1-S8: Materials, Textures, Lighting & Difficult Surfaces).

Honesty rules enforced:
  * observed colour (capture lighting) is never reported as albedo
  * roughness / metallic are never defaulted; null/unknown is the only lawful value
  * lighting record keeps captured_appearance / estimated_illumination / relighting separate
  * material classification hypotheses are ESTIMATED, never asserted

Consumes existing perception outputs (SurfaceAppearance, AppearanceReport, lighting record,
material attributes, material hypotheses) plus synthetic fixtures. No neural inference, no GPU.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .surface_appearance import (
    AppearanceReport,
    SurfaceAppearance,
)

#: colour states that mean a photo actually observed the surface
OBSERVED_COLOUR_STATES = frozenset({"measured_approximate"})

#: every material classification produced by this repo is ESTIMATED; asserted classifications are
#: a contract violation (a hypothesis must never silently become observed truth).
ESTIMATED = "ESTIMATED"


# ------------------------------------------------------------------------------------------------ per-surface


@dataclass(frozen=True)
class SurfaceValidation:
    """Result of validating one surface's appearance output."""

    surface_id: str
    kind: str
    color_state: str
    color_is_observed: bool          # True only when a photo observed the surface
    color_is_albedo: bool            # always False: colour is capture lighting, never albedo
    coverage: float
    spread_delta_e: float | None
    n_samples: int
    views_used: Sequence[str]
    roughness: float | None       # from material attributes; None = unknown
    roughness_basis: str
    metalness: float | None       # from material attributes; None = unknown
    metalness_basis: str
    roughness_defaulted: bool        # True iff a non-null roughness was supplied without measurement
    metalness_defaulted: bool
    material_classification: Sequence[Mapping[str, Any]]  # hypotheses (ESTIMATED only)
    classification_state: str | None   # "ESTIMATED" or None
    classification_asserted: bool
    uncertainty: str                 # human-readable uncertainty band
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "surface_id": self.surface_id,
            "kind": self.kind,
            "color_state": self.color_state,
            "color_is_observed": self.color_is_observed,
            "color_is_albedo": self.color_is_albedo,
            "coverage": round(float(self.coverage), 4),
            "spread_delta_e": None if self.spread_delta_e is None else round(float(self.spread_delta_e), 2),
            "n_samples": int(self.n_samples),
            "views_used": list(self.views_used),
            "roughness": None if self.roughness is None else round(float(self.roughness), 4),
            "roughness_basis": self.roughness_basis,
            "metalness": None if self.metalness is None else round(float(self.metalness), 4),
            "metalness_basis": self.metalness_basis,
            "roughness_defaulted": self.roughness_defaulted,
            "metalness_defaulted": self.metalness_defaulted,
            "material_classification": [dict(h) for h in self.material_classification],
            "classification_state": self.classification_state,
            "classification_asserted": self.classification_asserted,
            "uncertainty": self.uncertainty,
            "notes": list(self.notes),
        }


# ------------------------------------------------------------------------------------------------ lighting record


@dataclass(frozen=True)
class LightingRecordValidation:
    """Result of validating the captured / estimated / relighting separation."""

    has_captured_appearance: bool
    has_estimated_illumination: bool
    has_relighting: bool
    separated: bool                       # all three present as distinct mappings
    captured_appearance: Any
    estimated_illumination: Any
    relighting: Any
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_captured_appearance": self.has_captured_appearance,
            "has_estimated_illumination": self.has_estimated_illumination,
            "has_relighting": self.has_relighting,
            "separated": self.separated,
            "captured_appearance": self.captured_appearance,
            "estimated_illumination": self.estimated_illumination,
            "relighting": self.relighting,
            "notes": list(self.notes),
        }


# ------------------------------------------------------------------------------------------------ report


@dataclass(frozen=True)
class AppearanceValidationReport:
    """Whole-scene validation report, JSON-serialisable via :meth:`to_dict`."""

    surfaces: Sequence[SurfaceValidation]
    lighting: LightingRecordValidation
    n_observed_colour: int
    n_inferred_albedo: int                # must be 0
    n_defaulted_roughness: int            # must be 0
    n_defaulted_metalness: int            # must be 0
    n_estimated_classifications: int
    n_asserted_classifications: int
    classification_estimated_ratio: float  # estimated / (estimated + asserted)
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "surfaces": [s.to_dict() for s in self.surfaces],
            "lighting": self.lighting.to_dict(),
            "metrics": {
                "n_observed_colour": self.n_observed_colour,
                "n_inferred_albedo": self.n_inferred_albedo,
                "n_defaulted_roughness": self.n_defaulted_roughness,
                "n_defaulted_metalness": self.n_defaulted_metalness,
                "n_estimated_classifications": self.n_estimated_classifications,
                "n_asserted_classifications": self.n_asserted_classifications,
                "classification_estimated_ratio": round(self.classification_estimated_ratio, 4),
                "n_surfaces": len(self.surfaces),
            },
            "notes": list(self.notes),
        }


def _material_attribute(attrs: Mapping[str, Any] | None, name: str) -> tuple[float | None, str]:
    """Return (value, basis) for a material attribute record like ``{"value": None, "basis": "unknown"}``."""
    rec = (attrs or {}).get(name)
    if isinstance(rec, Mapping):
        return rec.get("value"), str(rec.get("basis", "unknown"))
    return None, "unknown"


def validate_surface(
    surface_id: str,
    appearance: SurfaceAppearance,
    *,
    material_attributes: Mapping[str, Any] | None = None,
    material_hypotheses: Sequence[Mapping[str, Any]] | None = None,
) -> SurfaceValidation:
    """Validate one surface's appearance output against the honesty rules.

    ``material_attributes`` is the ``extra_fields["attributes"]`` dict written by
    ``segment_material.attach_surface_material`` (keys ``material``, ``roughness``,
    ``metalness``). ``material_hypotheses`` is the list written by
    ``material_hypotheses.attach_material_hypotheses`` (each hypothesis has
    ``state == "ESTIMATED"`` and ``asserted == False``).
    """
    attrs = dict(material_attributes or {})
    roughness, roughness_basis = _material_attribute(attrs, "roughness")
    metalness, metalness_basis = _material_attribute(attrs, "metalness")

    # A non-null roughness/metalness is a default/guess: the only lawful value is None/unknown.
    roughness_defaulted = roughness is not None
    metalness_defaulted = metalness is not None

    hyps = list(material_hypotheses or [])
    states = {str(h.get("state")) for h in hyps}
    asserted = any(bool(h.get("asserted")) for h in hyps)
    classification_state = ESTIMATED if ESTIMATED in states else None
    if hyps and classification_state is None:
        classification_state = "unknown"

    observed = appearance.color_state in OBSERVED_COLOUR_STATES
    if observed:
        uncertainty = "observed_colour_under_capture_lighting: not albedo; roughness/metallic unknown"
    else:
        uncertainty = "no_observation: colour not measured; no hypothesis invented"

    notes = list(appearance.notes)
    if roughness_defaulted:
        notes.append("roughness defaulted to a non-null value without measurement: contract violation")
    if metalness_defaulted:
        notes.append("metalness defaulted to a non-null value without measurement: contract violation")
    if asserted:
        notes.append("material classification asserted: hypotheses must stay ESTIMATED")
    if not observed and hyps:
        notes.append("hypotheses recorded despite no observed colour: contract violation")

    return SurfaceValidation(
        surface_id=surface_id,
        kind=appearance.kind,
        color_state=appearance.color_state,
        color_is_observed=observed,
        color_is_albedo=False,
        coverage=float(appearance.coverage),
        spread_delta_e=appearance.spread_delta_e,
        n_samples=int(appearance.n_samples),
        views_used=tuple(appearance.views_used),
        roughness=roughness,
        roughness_basis=roughness_basis,
        metalness=metalness,
        metalness_basis=metalness_basis,
        roughness_defaulted=roughness_defaulted,
        metalness_defaulted=metalness_defaulted,
        material_classification=hyps,
        classification_state=classification_state,
        classification_asserted=asserted,
        uncertainty=uncertainty,
        notes=tuple(notes),
    )


def validate_lighting_record(record: Mapping[str, Any] | None) -> LightingRecordValidation:
    """Validate that the lighting record keeps captured / estimated / relighting separate."""
    notes: list[str] = []
    if record is None or not isinstance(record, Mapping):
        notes.append("no lighting record present: captured/estimated/relighting separation cannot be confirmed")
        return LightingRecordValidation(
            False, False, False, False, None, None, None, tuple(notes),
        )

    keys = set(record.keys())
    has_cap = "captured_appearance" in keys
    has_est = "estimated_illumination" in keys
    has_rel = "relighting" in keys
    separated = has_cap and has_est and has_rel

    if not separated:
        missing = [k for k in ("captured_appearance", "estimated_illumination", "relighting") if k not in keys]
        notes.append(f"lighting record missing parts: {missing}")
    else:
        # confirm the three parts are distinct objects (deep copies), not aliased
        distinct = (
            record["captured_appearance"] is not record["estimated_illumination"]
            and record["captured_appearance"] is not record["relighting"]
            and record["estimated_illumination"] is not record["relighting"]
        )
        if not distinct:
            separated = False
            notes.append("lighting record parts alias each other: separation violated")
        else:
            notes.append("captured_appearance / estimated_illumination / relighting kept separate")

    return LightingRecordValidation(
        has_captured_appearance=has_cap,
        has_estimated_illumination=has_est,
        has_relighting=has_rel,
        separated=separated,
        captured_appearance=record.get("captured_appearance"),
        estimated_illumination=record.get("estimated_illumination"),
        relighting=record.get("relighting"),
        notes=tuple(notes),
    )


def _albedo_is_inferred(props: Mapping[str, Any]) -> bool:
    """True when a material record states an albedo not backed by a de-lighting step."""
    albedo = props.get("albedo_rgb")
    if albedo is None:
        return False
    if props.get("albedo_state") != "estimated_delit" or not props.get("lighting_ref"):
        return True
    observed = props.get("observed_rgb")
    if observed is not None and list(albedo) == list(observed):
        return True  # capture colour copied into albedo
    return False


def validate_appearances(
    appearances: Mapping[str, SurfaceAppearance],
    *,
    material_attributes_by_surface: Mapping[str, Mapping[str, Any]] | None = None,
    material_hypotheses_by_surface: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    lighting_record: Mapping[str, Any] | None = None,
    pbr_materials: Mapping[str, Mapping[str, Any]] | None = None,
) -> AppearanceValidationReport:
    """Validate every surface's appearance output and the scene lighting record.

    Returns a JSON-serialisable report. No inference: every value is either measured, stated,
    or explicitly unknown.
    """
    material_attributes_by_surface = material_attributes_by_surface or {}
    material_hypotheses_by_surface = material_hypotheses_by_surface or {}

    surface_validations: list[SurfaceValidation] = []
    n_observed_colour = 0
    n_defaulted_roughness = 0
    n_defaulted_metalness = 0
    n_estimated = 0
    n_asserted = 0
    notes: list[str] = []

    for surface_id, appearance in appearances.items():
        attrs = material_attributes_by_surface.get(surface_id)
        hyps = material_hypotheses_by_surface.get(surface_id)
        v = validate_surface(surface_id, appearance, material_attributes=attrs, material_hypotheses=hyps)
        surface_validations.append(v)
        if v.color_is_observed:
            n_observed_colour += 1
        if v.roughness_defaulted:
            n_defaulted_roughness += 1
        if v.metalness_defaulted:
            n_defaulted_metalness += 1
        if v.classification_state == ESTIMATED:
            n_estimated += 1
        if v.classification_asserted:
            n_asserted += 1
        if v.notes:
            notes.extend(f"{surface_id}: {n}" for n in v.notes)

    lighting = validate_lighting_record(lighting_record)
    notes.extend(f"lighting: {n}" for n in lighting.notes)

    # n_inferred_albedo is measured from the supplied material records, not hard-coded.
    inspected: list[tuple[str, Mapping[str, Any]]] = list((pbr_materials or {}).items())
    inspected += [
        (sid, attrs) for sid, attrs in material_attributes_by_surface.items()
        if isinstance(attrs, Mapping) and "albedo_rgb" in attrs
    ]
    inferred_ids = [mid for mid, props in inspected if isinstance(props, Mapping) and _albedo_is_inferred(props)]
    n_inferred_albedo = len(inferred_ids)
    if inferred_ids:
        notes.append(f"albedo reported without de-lighting provenance: {inferred_ids}")
    if not inspected:
        notes.append("n_inferred_albedo not evaluated: no material albedo records supplied")

    total = n_estimated + n_asserted
    ratio = (n_estimated / total) if total else 0.0

    return AppearanceValidationReport(
        surfaces=tuple(surface_validations),
        lighting=lighting,
        n_observed_colour=n_observed_colour,
        n_inferred_albedo=n_inferred_albedo,
        n_defaulted_roughness=n_defaulted_roughness,
        n_defaulted_metalness=n_defaulted_metalness,
        n_estimated_classifications=n_estimated,
        n_asserted_classifications=n_asserted,
        classification_estimated_ratio=ratio,
        notes=tuple(notes),
    )


def validate_report(report: AppearanceReport,
                    *,
                    material_attributes_by_surface: Mapping[str, Mapping[str, Any]] | None = None,
                    material_hypotheses_by_surface: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
                    lighting_record: Mapping[str, Any] | None = None,
                    pbr_materials: Mapping[str, Mapping[str, Any]] | None = None) -> AppearanceValidationReport:
    """Convenience wrapper over an :class:`AppearanceReport`."""
    return validate_appearances(
        report.appearances,
        material_attributes_by_surface=material_attributes_by_surface,
        material_hypotheses_by_surface=material_hypotheses_by_surface,
        lighting_record=lighting_record,
        pbr_materials=pbr_materials,
    )
