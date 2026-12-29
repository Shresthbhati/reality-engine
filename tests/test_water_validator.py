"""Unit tests for perception/materials/water_validator.py (B1-S8).

Synthetic fixtures only: water-body records and detection dicts constructed by hand.
No photos, no GPU, no neural inference. Every assertion is a contract check against
the W1 honesty rules (depth/volume/area = None + reason; detection confidence None +
provenance INFERRED; no invented geometry).
"""

from __future__ import annotations

import json
from typing import Any

from perception.materials.water_validator import (
    UNKNOWN_REASON_PREFIX,
    WaterBodyValidation,
    WaterValidationReport,
    validate_water_bodies,
    validate_water_body,
)
from provenance import Provenance


def _record(depth=None, volume=None, surface_area=None, unknown_because=None,
            captured_appearance=None) -> dict[str, Any]:
    return {
        "water_level": {"level": 2.0, "basis": "surface", "reason": None, "up": [0, 0, 1]},
        "units": "m",
        "metric_status": "metric",
        "depth": depth,
        "volume": volume,
        "surface_area": surface_area,
        "unknown_because": unknown_because,
        "predictions": [],
        "captured_appearance": captured_appearance,
        "simulation_level": "W1 static surface",
    }


def _detection(confidence=None, provenance=Provenance.INFERRED, model="m") -> dict[str, Any]:
    return {"prediction": {"model": model, "repo": "r", "revision": "v", "confidence": confidence,
                           "provenance": provenance}, "labels": ["river"], "area_fraction": 0.3}


def test_water_depth_volume_area_none_with_reason():
    reason = "no depth, volume or area measurement; the supporting points do not bound the water body"
    v = validate_water_body("wb-1", _record(unknown_because=reason))
    assert v.depth is None and v.volume is None and v.surface_area is None
    assert v.unknown_because is not None and UNKNOWN_REASON_PREFIX in str(v.unknown_because)
    assert v.valid is True


def test_water_depth_not_none_is_flagged():
    v = validate_water_body("wb-1", _record(depth=3.5))
    assert v.valid is False
    assert any("not all None" in n for n in v.notes)


def test_water_missing_reason_is_flagged():
    v = validate_water_body("wb-1", _record(unknown_because=None))
    assert v.valid is False
    assert any("no unknown_because reason" in n for n in v.notes)


def test_detection_confidence_none_is_required():
    reason = "no depth, volume or area measurement; the supporting points do not bound the water body"
    v = validate_water_body("wb-1", _record(unknown_because=reason),
                            detections=[_detection(confidence=None)])
    assert v.detection_confidence_none is True
    assert v.valid is True


def test_detection_confidence_not_none_is_flagged():
    v = validate_water_body("wb-1", _record(), detections=[_detection(confidence=0.9)])
    assert v.detection_confidence_none is False
    assert v.valid is False
    assert any("confidence not None" in n for n in v.notes)


def test_detection_provenance_inferred_is_required():
    v = validate_water_body("wb-1", _record(), detections=[_detection(provenance=Provenance.INFERRED)])
    assert v.detection_provenance_inferred is True


def test_detection_provenance_observed_is_flagged():
    v = validate_water_body("wb-1", _record(), detections=[_detection(provenance=Provenance.OBSERVED)])
    assert v.detection_provenance_inferred is False
    assert v.valid is False
    assert any("provenance not INFERRED" in n for n in v.notes)


def test_no_detections_is_vacuously_valid():
    v = validate_water_body("wb-1", _record())
    assert v.detection_confidence_none is True
    assert v.detection_provenance_inferred is True


def test_geometry_without_level_is_invented():
    v = validate_water_body("wb-1", _record(), geometry_present=True, level_known=False)
    assert v.geometry_invented is True
    assert v.valid is False
    assert any("invented geometry" in n for n in v.notes)


def test_geometry_with_level_is_lawful():
    reason = "no depth, volume or area measurement; the supporting points do not bound the water body"
    v = validate_water_body("wb-1", _record(unknown_because=reason),
                            geometry_present=True, level_known=True)
    assert v.geometry_invented is False
    assert v.valid is True


def test_no_geometry_is_lawful():
    reason = "no depth, volume or area measurement; the supporting points do not bound the water body"
    v = validate_water_body("wb-1", _record(unknown_because=reason),
                            geometry_present=False, level_known=False)
    assert v.geometry_invented is False
    assert v.valid is True


def test_whole_report_metrics():
    records = [
        _record(unknown_because="no depth, volume or area measurement; the supporting points do not bound the water body"),  # valid
        _record(depth=2.0, unknown_because="a depth measurement exists"),                                                  # invalid: depth measured
        _record(unknown_because=None),                                                                                     # invalid: no reason
    ]
    detections = {
        "water-body-0": [_detection()],
        "water-body-1": [_detection(confidence=0.5)],                  # invalid confidence
        "water-body-2": [_detection()],
    }
    geometry = {"water-body-0": False, "water-body-1": True, "water-body-2": False}
    level_known = {"water-body-0": False, "water-body-1": False, "water-body-2": False}

    rep = validate_water_bodies(
        records,
        entity_ids=["water-body-0", "water-body-1", "water-body-2"],
        detections_by_entity=detections,
        geometry_by_entity=geometry,
        level_known_by_entity=level_known,
    )
    assert isinstance(rep, WaterValidationReport)
    d = rep.to_dict()
    assert d["metrics"]["n_water_bodies"] == 3
    assert d["metrics"]["n_with_none_depth_volume_area"] == 2
    assert d["metrics"]["n_with_reason"] == 2
    assert d["metrics"]["n_with_confidence_none"] == 2
    assert d["metrics"]["n_with_inferred_provenance"] == 3
    assert d["metrics"]["n_invented_geometry"] == 1


def test_report_is_json_serialisable():
    rep = validate_water_bodies([_record()])
    payload = json.dumps(rep.to_dict())
    assert "n_with_none_depth_volume_area" in payload and "n_invented_geometry" in payload


def test_empty_world_has_zero_counts():
    rep = validate_water_bodies([])
    assert len(rep.water_bodies) == 0
    assert rep.n_with_none_depth_volume_area == 0
    assert rep.n_invented_geometry == 0


def test_water_body_validation_is_dataclass_with_expected_fields():
    v = validate_water_body("wb-1", _record())
    assert isinstance(v, WaterBodyValidation)
    d = v.to_dict()
    assert set(d) >= {"entity_id", "depth", "volume", "surface_area", "unknown_because",
                      "geometry_invented", "valid", "detection_confidence_none",
                      "detection_provenance_inferred", "captured_appearance_present", "notes"}
