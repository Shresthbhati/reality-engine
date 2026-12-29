"""Physical measurement protocol validator.

Validates a measured-room ``ground_truth.json`` against the
``room_fidelity_ground_truth/1`` schema and reports measurement completeness:
which of length/width/height/doors/windows/camera-baseline are present, which
missing. Outputs JSON-serialisable evaluation records. Units are metres only
when measured. Never fabricates measurements.

    python -m benchmarks.measured_rooms.validate_ground_truth <ground_truth.json> [--report <out.json>]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

SCHEMA_PATH = Path(__file__).resolve().parent / "ground_truth.schema.json"

REQUIRED_MEASURES = ("length_m", "width_m", "height_m", "doors", "windows", "camera_baseline")


def _load_schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _schema_problems(data: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    try:
        import jsonschema as js

        v = js.Draft202012Validator(schema)
        return sorted(f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}"
                      for e in v.iter_errors(data))
    except Exception as exc:  # pragma: no cover - jsonschema is a dev dependency
        return [f"schema validation unavailable: {exc}"]


def _openings_by_kind(openings: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [o for o in openings if o.get("kind") == kind]


def validate(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    result: dict[str, Any] = {
        "file": str(path),
        "schema_valid": False,
        "schema_problems": [],
        "source": None,
        "scale_basis": None,
        "units": None,
        "up_axis": None,
        "provenance": {
            "capture_block_present": False,
            "capture_required_for_real": False,
            "method": None,
            "tolerance_m": None,
            "consent_reference": None,
        },
        "completeness": {},
        "metrics": {"coverage_pct": 0.0, "required_present": 0, "required_total": len(REQUIRED_MEASURES)},
        "status": "BLOCKED",
        "reason": None,
    }

    if not path.is_file():
        result["status"] = "BLOCKED"
        result["reason"] = f"ground truth file does not exist: {path}"
        return result

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        result["status"] = "BLOCKED"
        result["reason"] = f"ground truth file unreadable: {exc}"
        return result

    if not isinstance(data, dict):
        result["status"] = "BLOCKED"
        result["reason"] = "ground truth root must be a JSON object"
        return result

    schema = _load_schema()
    problems = _schema_problems(data, schema)
    result["schema_valid"] = not problems
    result["schema_problems"] = problems

    result["source"] = data.get("source")
    result["scale_basis"] = data.get("scale_basis")
    result["units"] = data.get("units")
    result["up_axis"] = data.get("up_axis")

    is_real = data.get("source") == "real"
    capture = data.get("capture")
    result["provenance"]["capture_block_present"] = capture is not None
    result["provenance"]["capture_required_for_real"] = is_real
    if isinstance(capture, dict):
        result["provenance"]["method"] = capture.get("method")
        result["provenance"]["tolerance_m"] = capture.get("tolerance_m")
        result["provenance"]["consent_reference"] = capture.get("consent_reference")

    room = data.get("room", {}) if isinstance(data.get("room"), dict) else {}
    openings = data.get("openings", []) if isinstance(data.get("openings"), list) else []
    camera_baseline = data.get("camera_baseline", [])
    if not isinstance(camera_baseline, list):
        camera_baseline = []

    doors = _openings_by_kind(openings, "door")
    windows = _openings_by_kind(openings, "window")

    def _num(v: Any) -> float | None:
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    comp: dict[str, Any] = {}
    comp["length_m"] = {
        "present": "length_m" in room and _num(room.get("length_m")) is not None and room.get("length_m", 0) > 0,
        "value_m": _num(room.get("length_m")),
        "uncertainty_m": None,
        "provenance": data.get("source"),
    }
    comp["width_m"] = {
        "present": "width_m" in room and _num(room.get("width_m")) is not None and room.get("width_m", 0) > 0,
        "value_m": _num(room.get("width_m")),
        "uncertainty_m": None,
        "provenance": data.get("source"),
    }
    comp["height_m"] = {
        "present": "height_m" in room and _num(room.get("height_m")) is not None and room.get("height_m", 0) > 0,
        "value_m": _num(room.get("height_m")),
        "uncertainty_m": None,
        "provenance": data.get("source"),
    }
    comp["doors"] = {
        "present": len(doors) > 0,
        "count": len(doors),
        "items": [{"id": o.get("id"), "width_m": _num(o.get("width_m")), "height_m": _num(o.get("height_m")),
                   "wall": o.get("wall"), "sill_m": _num(o.get("sill_m"))} for o in doors],
        "provenance": data.get("source"),
    }
    comp["windows"] = {
        "present": len(windows) > 0,
        "count": len(windows),
        "items": [{"id": o.get("id"), "width_m": _num(o.get("width_m")), "height_m": _num(o.get("height_m")),
                   "wall": o.get("wall"), "sill_m": _num(o.get("sill_m"))} for o in windows],
        "provenance": data.get("source"),
    }
    baseline_items = []
    for b in camera_baseline:
        if isinstance(b, dict):
            baseline_items.append({"image_a": b.get("image_a"), "image_b": b.get("image_b"),
                                   "distance_m": _num(b.get("distance_m")), "method": b.get("method")})
    comp["camera_baseline"] = {
        "present": len(baseline_items) > 0 and all(it["distance_m"] is not None for it in baseline_items),
        "count": len(baseline_items),
        "items": baseline_items,
        "provenance": data.get("source"),
        "reason": None if len(baseline_items) > 0 else "no camera-to-camera baseline measured",
    }
    result["completeness"] = comp

    present = sum(1 for m in REQUIRED_MEASURES if comp[m]["present"])
    result["metrics"]["required_present"] = present
    result["metrics"]["coverage_pct"] = round(100.0 * present / len(REQUIRED_MEASURES), 1)

    _HUMAN = {"length_m": "length", "width_m": "width", "height_m": "height",
              "doors": "doors", "windows": "windows", "camera_baseline": "baseline"}
    missing = [m for m in REQUIRED_MEASURES if not comp[m]["present"]]
    schema_ok = result["schema_valid"]
    capture_ok = (not is_real) or result["provenance"]["capture_block_present"]

    if schema_ok and capture_ok and present == len(REQUIRED_MEASURES):
        result["status"] = "OK"
        result["reason"] = None
    else:
        result["status"] = "BLOCKED"
        parts: list[str] = []
        if not schema_ok:
            parts.append("schema invalid")
        if not capture_ok:
            parts.append("capture block required for real room")
        if missing:
            parts.append("missing measurements: " + ", ".join(_HUMAN[m] for m in missing))
        result["reason"] = "; ".join(parts) if parts else "incomplete physical ground truth"

    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate a measured-room ground_truth.json against the physical measurement protocol.")
    ap.add_argument("ground_truth", type=Path, help="path to ground_truth.json")
    ap.add_argument("--report", type=Path, default=None, help="write JSON report to this path")
    args = ap.parse_args(argv)
    result = validate(args.ground_truth)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "OK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
