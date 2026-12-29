"""Physical measurement protocol validator tests.

Unit tests on synthetic fidelity_room ground truth (known schema compliance)
and on deliberately incomplete ground truth (missing baseline -> blocked).
No physical measurements are fabricated; all fixtures are synthetic or
synthetically derived.
"""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.measured_rooms.validate_ground_truth import validate

FIXTURE_GT = Path(__file__).resolve().parents[1] / "synthetic" / "fidelity_room" / "ground_truth.json"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_synthetic_fixture_schema_compliant_and_complete(tmp_path: Path) -> None:
    """The committed fidelity_room fixture validates and reports full completeness
    except camera_baseline (synthetic fixture has no measured baseline)."""
    result = validate(FIXTURE_GT)
    assert result["schema_valid"] is True
    assert result["schema_problems"] == []
    assert result["source"] == "synthetic"
    assert result["units"] == "m"
    assert result["up_axis"] == "z"
    assert result["scale_basis"] == "exact (synthetic generator)"
    assert result["provenance"]["capture_block_present"] is False
    assert result["provenance"]["capture_required_for_real"] is False

    comp = result["completeness"]
    assert comp["length_m"]["present"] is True and comp["length_m"]["value_m"] == 5.0
    assert comp["width_m"]["present"] is True and comp["width_m"]["value_m"] == 4.0
    assert comp["height_m"]["present"] is True and comp["height_m"]["value_m"] == 2.6
    assert comp["doors"]["present"] is True and comp["doors"]["count"] == 1
    assert comp["windows"]["present"] is True and comp["windows"]["count"] == 1
    assert comp["camera_baseline"]["present"] is False
    assert comp["camera_baseline"]["count"] == 0

    assert result["metrics"]["required_present"] == 5
    assert result["metrics"]["coverage_pct"] == 83.3
    assert result["status"] == "BLOCKED"
    assert "baseline" in result["reason"]


def test_missing_baseline_reported_as_blocked(tmp_path: Path) -> None:
    """A deliberately incomplete ground truth missing the camera baseline must
    be reported as BLOCKED even when all room dimensions and openings exist."""
    gt = _load(FIXTURE_GT)
    # strip any baseline and keep everything else
    gt.pop("camera_baseline", None)
    incomplete = tmp_path / "incomplete.json"
    incomplete.write_text(json.dumps(gt, indent=2), encoding="utf-8")

    result = validate(incomplete)
    assert result["schema_valid"] is True
    assert result["completeness"]["length_m"]["present"] is True
    assert result["completeness"]["width_m"]["present"] is True
    assert result["completeness"]["height_m"]["present"] is True
    assert result["completeness"]["doors"]["present"] is True
    assert result["completeness"]["windows"]["present"] is True
    assert result["completeness"]["camera_baseline"]["present"] is False
    assert result["metrics"]["required_present"] == 5
    assert result["metrics"]["coverage_pct"] == 83.3
    assert result["status"] == "BLOCKED"
    assert "baseline" in result["reason"]


def test_multiple_missing_measurements_reported(tmp_path: Path) -> None:
    """Ground truth missing length, height, doors and baseline reports each
    missing item and a low coverage percentage."""
    gt = {
        "schema": "room_fidelity_ground_truth/1",
        "fixture": "synthetic",
        "source": "synthetic",
        "units": "m",
        "up_axis": "z",
        "scale_basis": "synthetic",
        "room": {"id": "room-x", "length_m": 5.0, "width_m": 4.0, "height_m": 2.6, "area_m2": 20.0},
        "walls": [{"id": "w1", "start": [0, 0], "end": [5, 0], "length_m": 5.0}],
        "openings": [],
    }
    p = tmp_path / "partial.json"
    p.write_text(json.dumps(gt, indent=2), encoding="utf-8")

    result = validate(p)
    assert result["schema_valid"] is True
    comp = result["completeness"]
    assert comp["length_m"]["present"] is True
    assert comp["width_m"]["present"] is True
    assert comp["height_m"]["present"] is True
    assert comp["doors"]["present"] is False and comp["doors"]["count"] == 0
    assert comp["windows"]["present"] is False and comp["windows"]["count"] == 0
    assert comp["camera_baseline"]["present"] is False
    assert result["metrics"]["required_present"] == 3
    assert result["metrics"]["coverage_pct"] == 50.0
    assert result["status"] == "BLOCKED"
    assert "doors" in result["reason"]
    assert "windows" in result["reason"]
    assert "baseline" in result["reason"]


def test_real_room_without_capture_block_is_blocked(tmp_path: Path) -> None:
    """A real-room ground truth without a capture block is BLOCKED: the schema
    itself requires `capture` for non-synthetic rooms, so schema validation
    fails and provenance on every measurement is incomplete."""
    gt = {
        "schema": "room_fidelity_ground_truth/1",
        "source": "real",
        "units": "m",
        "up_axis": "z",
        "scale_basis": "tape",
        "room": {"id": "room-r", "length_m": 5.0, "width_m": 4.0, "height_m": 2.6, "area_m2": 20.0},
        "walls": [{"id": "w1", "start": [0, 0], "end": [5, 0], "length_m": 5.0}],
        "openings": [{"kind": "door", "center": [1.0, 0.0, 1.0], "width_m": 0.9, "height_m": 2.1, "wall": "w1"}],
    }
    p = tmp_path / "real_no_capture.json"
    p.write_text(json.dumps(gt, indent=2), encoding="utf-8")

    result = validate(p)
    assert result["source"] == "real"
    assert result["schema_valid"] is False
    assert any("capture" in prob for prob in result["schema_problems"])
    assert result["provenance"]["capture_block_present"] is False
    assert result["provenance"]["capture_required_for_real"] is True
    assert result["status"] == "BLOCKED"
    assert "schema invalid" in result["reason"]


def test_nonexistent_file_is_blocked(tmp_path: Path) -> None:
    result = validate(tmp_path / "does_not_exist.json")
    assert result["status"] == "BLOCKED"
    assert "does not exist" in result["reason"]


def test_output_is_json_serialisable(tmp_path: Path) -> None:
    result = validate(FIXTURE_GT)
    out = tmp_path / "report.json"
    # round-trip through json to prove serialisability
    assert json.loads(json.dumps(result)) == result
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    assert json.loads(out.read_text(encoding="utf-8"))["status"] == "BLOCKED"
