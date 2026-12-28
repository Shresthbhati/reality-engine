"""Reproducible accuracy-lab evaluation CLI.

    python -m benchmarks.measured_rooms.run_accuracy_lab \
        --reference <v2.reference.json> --predictions <name:value.json> --report <out.json>

Synthetic references are refused unless `--allow-synthetic-smoke` is passed; then the report is
labelled `data_type: synthetic_smoke_test` and `physical_accuracy_claim: false`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmarks.measured_rooms import measured_reference as mr
from benchmarks.measured_rooms import metrics_lab


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--allow-synthetic-smoke", action="store_true")
    ap.add_argument("--smoke-compute", action="store_true",
                    help="compute metric mechanics on synthetic input; never a physical accuracy claim")
    args = ap.parse_args(argv)

    ref = mr.load(args.reference)
    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    if not isinstance(predictions, dict):
        raise SystemExit("predictions file must be a JSON object mapping dimension name -> metres")
    if (ref.synthetic or not ref.measured_dimensions) and not args.allow_synthetic_smoke:
        report = {
            "status": "BLOCKED", "data_type": "synthetic_or_unmeasured",
            "physical_accuracy_claim": False, "room_id": ref.room_id, "split": ref.split,
            "reason": "no measured physical reference; accuracy cannot be claimed",
        }
    elif (ref.synthetic or not ref.measured_dimensions) and not args.smoke_compute:
        report = {
            "status": "BLOCKED", "data_type": "synthetic_or_unmeasured",
            "physical_accuracy_claim": False, "room_id": ref.room_id, "split": ref.split,
            "reason": "measured physical reference required; pass --smoke-compute only to test metric mechanics",
        }
    elif args.smoke_compute:
        # Compute distribution mechanics only; no function is told synthetic values are measured truth.
        residuals = [predictions.get(m.as_dimension_item()["name"], m.value) - m.value for m in ref.measurements]
        report = {
            "status": "SYNTHETIC_SMOKE", "data_type": "synthetic_smoke_test",
            "physical_accuracy_claim": False, "room_id": ref.room_id, "split": ref.split,
            "note": "metric mechanics on synthetic fixture; not physical accuracy",
            "raw_synthetic_deviation_m": metrics_lab.error_distribution(residuals),
            "dataset_version": mr.dataset_version(json.loads(args.reference.read_text(encoding="utf-8"))),
        }
    else:
        report = metrics_lab.evaluate_measured_reference(ref, predictions)
        report["data_type"] = "measured_physical_reference"
        report["physical_accuracy_claim"] = True
        report["dataset_version"] = mr.dataset_version(json.loads(args.reference.read_text(encoding="utf-8")))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] in ("OK", "BLOCKED", "SYNTHETIC_SMOKE") else 1


if __name__ == "__main__":
    raise SystemExit(main())
