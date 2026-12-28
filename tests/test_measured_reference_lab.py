"""Tests for the v2 measured-reference schema, dataset validation and accuracy-lab metrics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.measured_rooms import measured_reference as mr
from benchmarks.measured_rooms import metrics_lab, validate_dataset


def _measurement(**kw):
    base = {
        "id": "m1", "property": "wall_length", "entity_id": "wall-south",
        "value": 5.2, "unit": "m", "uncertainty": 0.002,
        "method": "laser", "instrument": "Bosch GLM 50 C",
        "timestamp_utc": "2026-12-28T09:00:00Z",
        "reference_frame": "world:room-01/local_meters",
        "provenance_class": "measured", "replicates": [5.201, 5.199],
    }
    base.update(kw)
    return mr.Measurement(**base)


def _reference(**kw):
    base = {
        "schema_version": "2.0.0", "dataset_id": "test-suite", "version": "1.0.0",
        "room_id": "room-01", "split": "dev", "coordinate_frame": "world:room-01/local_meters",
        "synthetic": False, "capture": {"consent_reference": "test-consent"},
        "measurements": (_measurement(),),
    }
    base.update(kw)
    return mr.MeasuredReference(**base)


def test_measurement_requires_units_uncertainty_and_instrument_provenance():
    with pytest.raises(mr.ReferenceError, match="must be in 'm'"):
        _measurement(unit="cm")
    with pytest.raises(mr.ReferenceError, match="uncertainty must be > 0"):
        _measurement(uncertainty=0.0)
    with pytest.raises(mr.ReferenceError, match="measured provenance requires method"):
        _measurement(method="guessed")
    with pytest.raises(mr.ReferenceError, match="measured provenance requires method"):
        _measurement(method="estimated")
    with pytest.raises(mr.ReferenceError, match="replicate disagreement"):
        _measurement(replicates=(5.20, 5.40))
    assert _measurement(replicates=(5.201, 5.199)).as_dimension_item()["provenance_class"] == "measured"


def test_reference_rejects_missing_capture_and_provenance_mixing():
    with pytest.raises(mr.ReferenceError, match="capture/consent"):
        _reference(capture={})
    with pytest.raises(mr.ReferenceError, match="cannot contain measured provenance"):
        _reference(synthetic=True, measurements=(_measurement(provenance_class="measured", method="laser", instrument="x"),))
    ref = _reference()
    assert len(ref.measured_dimensions) == 1
    assert ref.dimension_items()[0]["name"] == "wall_length:wall-south"


def test_camera_pose_rejects_non_orthogonal_rotation():
    bad = list(([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 2, 0], [0, 0, 0, 1])[i][j]
               for i in range(4) for j in range(4))
    with pytest.raises(mr.ReferenceError, match="not SO"):
        mr.KnownCameraPose("p1", tuple(bad), 0.01, "total_station", "2026-12-28T09:00:00Z")
    ident = tuple(float(v) for v in (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1))
    assert mr.KnownCameraPose("p1", ident, 0.01, "total_station", "2026-12-28T09:00:00Z").photo_id == "p1"


def test_error_distribution_and_calibration_never_invent_zero_on_missing_data():
    assert metrics_lab.error_distribution([])["mae_m"] is None
    d = metrics_lab.error_distribution([-0.01, 0.03])
    assert d["bias_m"] == pytest.approx(0.01) and d["mae_m"] == pytest.approx(0.02)
    assert metrics_lab.uncertainty_calibration([0.01], [0.002], provenance_class="synthetic")["status"] == "BLOCKED"
    cal = metrics_lab.uncertainty_calibration([0.001, 0.0035], [0.002, 0.002])
    assert cal["coverage_1sigma"] == 0.5 and cal["coverage_2sigma"] == 1.0


def test_semantics_normals_and_fusion_comparison():
    sem = metrics_lab.semantic_scores({"a": "wall", "b": "door"}, {"gt1": "wall", "gt2": "window"},
                                      matches={"gt1": "a"})
    assert sem["per_class"]["wall"]["f1"] == 1.0
    assert sem["missed_rate"] == 0.5 and sem["duplicate_rate"] == 0.0
    assert metrics_lab.normal_consistency([[1, 0, 0]], [[1, 0, 0]])["fraction_within_threshold"] == 1.0
    assert metrics_lab.normal_consistency([], [])["status"] == "BLOCKED"
    items = [
        {"name": "wall_length:wall-south", "value_m": 5.2, "uncertainty_m": 0.002, "provenance_class": "measured"},
        {"name": "wall_length:wall-north", "value_m": 4.1, "uncertainty_m": 0.002, "provenance_class": "measured"},
        {"name": "wall_length:wall-east", "value_m": 3.0, "uncertainty_m": 0.002, "provenance_class": "measured"},
    ]
    members = {
        "a": {"wall_length:wall-south": 5.21, "wall_length:wall-north": 4.12, "wall_length:wall-east": 3.01},
        "b": {"wall_length:wall-south": 5.23, "wall_length:wall-north": 4.08, "wall_length:wall-east": 2.98},
    }
    fused = {"wall_length:wall-south": 5.20, "wall_length:wall-north": 4.10, "wall_length:wall-east": 3.00}
    out = metrics_lab.fusion_comparison(members, fused, items)
    assert out["status"] == "OK" and out["fusion_beats_strongest_single_rmse"] is True
    assert "a|b" in out["pairwise_abs_error_correlation"]


def test_evaluate_measured_reference_blocks_synthetic_and_scores_measured(tmp_path):
    ref = _reference()
    assert metrics_lab.evaluate_measured_reference(ref, {"wall_length:wall-south": 5.21})["status"] == "OK"
    syn = _reference(synthetic=True, capture={},
                     measurements=(_measurement(provenance_class="synthetic", method="generator", instrument="script"),))
    assert metrics_lab.evaluate_measured_reference(syn, {"wall_length:wall-south": 5.21})["status"] == "BLOCKED"


def test_dataset_validation_checks_photos_splits_and_version(tmp_path):
    photo = tmp_path / "p1.jpg"
    photo.write_bytes(b"photo-bytes")
    sha = hashlib.sha256(photo.read_bytes()).hexdigest()
    data = {
        "schema_version": "2.0.0", "dataset_id": "test", "version": "unset",
        "room_id": "room-01", "split": "dev", "coordinate_frame": "world:room-01/local_meters",
        "synthetic": False, "capture": {"consent_reference": "c1"},
        "photos": [{"path": "p1.jpg", "sha256": sha, "timestamp_utc": "2026-12-28T09:00:00Z"}],
        "measurements": [_measurement().__dict__ | {"replicates": [5.201, 5.199]}],
    }
    data["version"] = mr.dataset_version(data)
    (tmp_path / "room-01.reference.json").write_text(json.dumps(data), encoding="utf-8")
    assert validate_dataset.validate(tmp_path)["status"] == "OK"
    (tmp_path / "room-01-copy.reference.json").write_text(
        json.dumps(data | {"split": "test"}), encoding="utf-8"
    )
    bad = validate_dataset.validate(tmp_path)
    assert bad["status"] == "BLOCKED" and any("multiple splits" in e for e in bad["errors"])
    assert validate_dataset.validate(tmp_path / "nonexistent")["status"] == "BLOCKED"


def test_json_schema_is_valid_json_and_declares_provenance_fields():
    schema = json.loads((Path("benchmarks/measured_rooms/measured_reference.schema.v2.json")).read_text(encoding="utf-8"))
    assert schema["properties"]["schema_version"]["const"] == "2.0.0"
    props = schema["properties"]["measurements"]["items"]["required"]
    for field in ("value", "unit", "uncertainty", "method", "instrument", "timestamp_utc", "reference_frame", "provenance_class"):
        assert field in props
