"""Unit tests for perception/materials/appearance_validator.py (B1-S8).

Synthetic fixtures only: SurfaceAppearance objects, material attributes, material
hypotheses and lighting records constructed by hand. No photos, no GPU, no neural
inference. Every assertion is a contract check against the honesty rules.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from perception.materials.appearance_validator import (
    ESTIMATED,
    AppearanceValidationReport,
    SurfaceValidation,
    validate_appearances,
    validate_lighting_record,
    validate_report,
    validate_surface,
)
from perception.materials.surface_appearance import (
    LIGHTING_NOTE,
    AppearanceReport,
    SurfaceAppearance,
)


def _appearance(surface_id: str, color_state: str = "measured_approximate",
                color_rgb=(180, 90, 60), coverage=0.9) -> SurfaceAppearance:
    return SurfaceAppearance(
        surface_id=surface_id, kind="wall", color_rgb=color_rgb, color_lab=(50.0, 10.0, 20.0),
        color_state=color_state, lighting=LIGHTING_NOTE, views_used=("v0",), n_samples=5,
        rejected_fraction=0.0, spread_delta_e=4.0, coverage=coverage, notes=(),
    )


def _material_attributes(roughness=None, metalness=None, material_basis="predicted") -> dict[str, Any]:
    return {
        "material": {"value": "concrete", "basis": material_basis, "source": "oneformer_ade@rev"},
        "roughness": {"value": roughness, "basis": "unknown"},
        "metalness": {"value": metalness, "basis": "unknown"},
    }


def _hypotheses(asserted: bool = False) -> list[dict[str, Any]]:
    return [{
        "material": "concrete", "category": "concrete", "score": 0.6, "confidence": 0.5,
        "basis": "neutral grey chroma with matte mineral appearance",
        "evidence": {}, "pbr_parameters": None, "state": ESTIMATED, "asserted": asserted,
        "note": "hypothesis from measured color and texture statistics; not verified by physical contact",
    }]


def test_observed_colour_is_not_albedo():
    v = validate_surface("wall-1", _appearance("wall-1", "measured_approximate"))
    assert v.color_is_observed is True
    assert v.color_is_albedo is False
    assert v.color_state == "measured_approximate"
    assert "not albedo" in v.uncertainty


def test_not_measured_surface_has_no_colour_and_no_invention():
    v = validate_surface("wall-2", _appearance("wall-2", "not_measured", color_rgb=None, coverage=0.0))
    assert v.color_is_observed is False
    assert v.color_is_albedo is False
    assert v.coverage == 0.0
    assert "no_observation" in v.uncertainty


def test_defaulted_roughness_is_rejected():
    v = validate_surface("wall-1", _appearance("wall-1"), material_attributes=_material_attributes(roughness=0.5))
    assert v.roughness_defaulted is True
    assert v.roughness == 0.5
    assert any("roughness defaulted" in n for n in v.notes)


def test_defaulted_metalness_is_rejected():
    v = validate_surface("wall-1", _appearance("wall-1"), material_attributes=_material_attributes(metalness=0.9))
    assert v.metalness_defaulted is True
    assert v.metalness == 0.9
    assert any("metalness defaulted" in n for n in v.notes)


def test_null_roughness_metalness_is_lawful():
    v = validate_surface("wall-1", _appearance("wall-1"), material_attributes=_material_attributes())
    assert v.roughness is None and v.roughness_basis == "unknown"
    assert v.metalness is None and v.metalness_basis == "unknown"
    assert v.roughness_defaulted is False and v.metalness_defaulted is False


def test_material_classification_is_estimated_never_asserted():
    v = validate_surface("wall-1", _appearance("wall-1"),
                         material_hypotheses=_hypotheses(asserted=False))
    assert v.classification_state == ESTIMATED
    assert v.classification_asserted is False
    assert v.material_classification[0]["state"] == ESTIMATED


def test_asserted_classification_is_rejected():
    v = validate_surface("wall-1", _appearance("wall-1"),
                         material_hypotheses=_hypotheses(asserted=True))
    assert v.classification_asserted is True
    assert any("material classification asserted" in n for n in v.notes)


def test_hypotheses_without_observed_colour_are_rejected():
    app = _appearance("wall-1", "not_measured", color_rgb=None, coverage=0.0)
    v = validate_surface("wall-1", app, material_hypotheses=_hypotheses())
    assert any("hypotheses recorded despite no observed colour" in n for n in v.notes)


def test_lighting_record_three_parts_separate():
    record = {
        "captured_appearance": {"a": {"sha256": "abc"}},
        "estimated_illumination": {"sun": {}, "spherical_harmonics": None},
        "relighting": {},
    }
    lv = validate_lighting_record(record)
    assert lv.separated is True
    assert lv.has_captured_appearance and lv.has_estimated_illumination and lv.has_relighting
    assert any("kept separate" in n for n in lv.notes)


def test_lighting_record_missing_part_is_not_separated():
    record = {"captured_appearance": {"a": {}}, "estimated_illumination": {}}
    lv = validate_lighting_record(record)
    assert lv.separated is False
    assert lv.has_relighting is False
    assert any("missing parts" in n for n in lv.notes)


def test_lighting_record_none_is_unknown():
    lv = validate_lighting_record(None)
    assert lv.separated is False
    assert any("no lighting record present" in n for n in lv.notes)


def test_whole_report_metrics():
    appearances = {
        "wall-1": _appearance("wall-1", "measured_approximate"),
        "wall-2": _appearance("wall-2", "not_measured", color_rgb=None, coverage=0.0),
        "wall-3": _appearance("wall-3", "measured_approximate"),
    }
    attrs_by_surface = {
        "wall-1": _material_attributes(),
        "wall-2": _material_attributes(roughness=0.4),      # defaulted: must be flagged
        "wall-3": _material_attributes(),
    }
    hyps_by_surface = {
        "wall-1": _hypotheses(),
        "wall-2": [],
        "wall-3": _hypotheses(),
    }
    lighting = {
        "captured_appearance": {"a": {}},
        "estimated_illumination": {"sun": {}},
        "relighting": {},
    }
    rep = validate_appearances(
        appearances,
        material_attributes_by_surface=attrs_by_surface,
        material_hypotheses_by_surface=hyps_by_surface,
        lighting_record=lighting,
    )
    assert isinstance(rep, AppearanceValidationReport)
    d = rep.to_dict()
    assert d["metrics"]["n_observed_colour"] == 2
    assert d["metrics"]["n_inferred_albedo"] == 0
    assert d["metrics"]["n_defaulted_roughness"] == 1
    assert d["metrics"]["n_defaulted_metalness"] == 0
    assert d["metrics"]["n_estimated_classifications"] == 2
    assert d["metrics"]["n_asserted_classifications"] == 0
    assert d["metrics"]["classification_estimated_ratio"] == 1.0
    assert d["lighting"]["separated"] is True


def test_n_inferred_albedo_counts_records_without_delighting_provenance():
    appearances = {"wall-1": _appearance("wall-1", "measured_approximate")}
    pbr = {
        "m_bad": {"albedo_rgb": [0.78, 0.70, 0.63], "observed_rgb": [0.78, 0.70, 0.63]},
        "m_unknown": {"observed_rgb": [0.5, 0.5, 0.5], "albedo_rgb": None, "albedo_state": "unknown"},
        "m_delit": {"observed_rgb": [0.8, 0.7, 0.6], "albedo_rgb": [0.7, 0.6, 0.5],
                    "albedo_state": "estimated_delit", "lighting_ref": "world.lighting_record"},
    }
    rep = validate_appearances(appearances, pbr_materials=pbr)
    assert rep.n_inferred_albedo == 1
    assert any("m_bad" in n for n in rep.notes)
    d = rep.to_dict()
    assert d["metrics"]["n_inferred_albedo"] == 1


def test_validate_report_wrapper():
    report = AppearanceReport(
        {"w": _appearance("w")},
        view_gains={"v0": (1.0, 1.0, 1.0)},
        gain_estimated={"v0": True},
    )
    rep = validate_report(report)
    assert rep.n_observed_colour == 1
    assert rep.n_inferred_albedo == 0


def test_report_is_json_serialisable():
    import json
    appearances = {"wall-1": _appearance("wall-1", "measured_approximate")}
    rep = validate_appearances(
        appearances,
        material_attributes_by_surface={"wall-1": _material_attributes()},
        material_hypotheses_by_surface={"wall-1": _hypotheses()},
        lighting_record={"captured_appearance": {}, "estimated_illumination": {}, "relighting": {}},
    )
    payload = json.dumps(rep.to_dict())
    assert "n_observed_colour" in payload and "separated" in payload


def test_empty_world_has_zero_counts_and_ratio_zero():
    rep = validate_appearances({})
    assert len(rep.surfaces) == 0
    assert rep.n_observed_colour == 0
    assert rep.n_defaulted_roughness == 0
    assert rep.n_defaulted_metalness == 0
    assert rep.classification_estimated_ratio == 0.0


def test_numpy_roughness_is_coerced_to_plain_float():
    v = validate_surface("wall-1", _appearance("wall-1"),
                         material_attributes=_material_attributes(roughness=np.float64(0.7)))
    assert v.roughness_defaulted is True
    d = v.to_dict()
    assert isinstance(d["roughness"], float)


def test_surface_validation_is_dataclass_with_expected_fields():
    app = _appearance("wall-1")
    v = validate_surface("wall-1", app)
    assert isinstance(v, SurfaceValidation)
    assert set(v.to_dict()) >= {
        "surface_id", "color_is_observed", "color_is_albedo", "roughness_defaulted",
        "metalness_defaulted", "classification_state", "classification_asserted", "uncertainty",
    }
