"""Extended real inference test for LightglueEngineAdapter and SuperglueEngineAdapter.

Runs both adapters on CUDA across multiple image pairs from
datasets/south_building/images/, recording num_matches, confidence mean,
match_time_s, and elapsed wall time for every pair/adapter. Also verifies the
no-load edge case (infer() before load() raises EngineError with MODEL_ERROR).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.multiengine.adapters.lightglue import (
    LightglueEngineAdapter,
    ENGINE_SPEC as LIGHTGLUE_SPEC,
)
from engine.multiengine.adapters.superglue import (
    SuperglueEngineAdapter,
    ENGINE_SPEC as SUPERGLUE_SPEC,
)
from engine.multiengine.contract import Device, EngineError, EngineErrorKind, EngineRequest

IMAGE_DIR = Path("datasets/south_building/images")
DEVICE = Device("cuda")

pytestmark = [pytest.mark.requires("dataset:south_building")]

# Adjacent and non-adjacent pairs from the dataset.
PAIRS = [
    ("P1180141.JPG", "P1180145.JPG", "adjacent"),
    ("P1180149.JPG", "P1180153.JPG", "adjacent"),
    ("P1180157.JPG", "P1180161.JPG", "adjacent"),
    ("P1180165.JPG", "P1180169.JPG", "adjacent"),
    ("P1180141.JPG", "P1180161.JPG", "non-adjacent"),
    ("P1180145.JPG", "P1180173.JPG", "non-adjacent"),
    ("P1180141.JPG", "P1180177.JPG", "non-adjacent"),
]


def run_adapter(adapter_cls, spec, pairs):
    results = []
    failures = []
    adapter = adapter_cls(spec)
    try:
        adapter.load(DEVICE)
        for img_a, img_b, rel in pairs:
            path_a = IMAGE_DIR / img_a
            path_b = IMAGE_DIR / img_b
            entry = {
                "adapter": spec.engine_id,
                "image_a": img_a,
                "image_b": img_b,
                "relationship": rel,
            }
            try:
                t0 = time.perf_counter()
                drafts = adapter.infer(
                    EngineRequest(sources=(str(path_a), str(path_b)))
                )
                elapsed = time.perf_counter() - t0

                draft = drafts[0]
                pred = draft.predicted or {}
                num_matches = int(pred.get("num_matches", 0))
                match_time_s = float(pred.get("match_time_s", float("nan")))
                confidence = draft.confidence

                entry.update(
                    {
                        "num_matches": num_matches,
                        "confidence_mean": confidence,
                        "match_time_s": match_time_s,
                        "elapsed_s": elapsed,
                        "status": "succeeded",
                        "error": None,
                    }
                )

                # Checks.
                if num_matches <= 0:
                    failures.append(
                        f"{spec.engine_id} {img_a}->{img_b}: num_matches={num_matches} (expected > 0)"
                    )
                if confidence is None or not math.isfinite(confidence):
                    failures.append(
                        f"{spec.engine_id} {img_a}->{img_b}: confidence not finite ({confidence})"
                    )
            except Exception as exc:  # noqa: BLE001
                entry.update(
                    {
                        "num_matches": None,
                        "confidence_mean": None,
                        "match_time_s": None,
                        "elapsed_s": None,
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                failures.append(f"{spec.engine_id} {img_a}->{img_b}: exception {exc}")
            results.append(entry)
    finally:
        adapter.unload()
    return results, failures


def test_no_load_edge_case():
    """infer() before load() must raise EngineError with MODEL_ERROR."""
    outcomes = []
    for adapter_cls, spec in (
        (LightglueEngineAdapter, LIGHTGLUE_SPEC),
        (SuperglueEngineAdapter, SUPERGLUE_SPEC),
    ):
        adapter = adapter_cls(spec)
        path_a = IMAGE_DIR / "P1180141.JPG"
        path_b = IMAGE_DIR / "P1180145.JPG"
        entry = {"adapter": spec.engine_id, "no_load": None, "error": None}
        try:
            adapter.infer(
                EngineRequest(sources=(str(path_a), str(path_b)))
            )
            entry["no_load"] = "no_exception_raised"
            outcomes.append(entry)
        except EngineError as exc:
            entry["no_load"] = "EngineError"
            entry["kind"] = exc.kind
            entry["ok"] = exc.kind is EngineErrorKind.MODEL_ERROR
            outcomes.append(entry)
        except Exception as exc:  # noqa: BLE001
            entry["no_load"] = f"{type(exc).__name__}"
            entry["error"] = str(exc)
            outcomes.append(entry)
    return outcomes


def main():
    all_results = []
    all_failures = []

    for adapter_cls, spec in (
        (LightglueEngineAdapter, LIGHTGLUE_SPEC),
        (SuperglueEngineAdapter, SUPERGLUE_SPEC),
    ):
        results, failures = run_adapter(adapter_cls, spec, PAIRS)
        all_results.extend(results)
        all_failures.extend(failures)

    no_load = test_no_load_edge_case()

    report = {
        "device": str(DEVICE),
        "image_dir": str(IMAGE_DIR),
        "pairs": PAIRS,
        "results": all_results,
        "failures": all_failures,
        "no_load_edge_case": no_load,
    }

    out_path = Path("tests/lightglue_superglue_inference_report.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Console report.
    print("=" * 78)
    print("LIGHTGLUE / SUPERGLUE EXTENDED INFERENCE REPORT")
    print("=" * 78)
    print(f"Device: {DEVICE}")
    print(f"Image directory: {IMAGE_DIR}")
    print(f"Pairs: {len(PAIRS)}")
    print()
    for res in all_results:
        print(
            f"[{res['adapter']:10s}] {res['image_a']:14s} -> {res['image_b']:14s} "
            f"({res['relationship']:11s}) | status={res['status']:9s}"
        )
        if res["status"] == "succeeded":
            print(
                f"   num_matches={res['num_matches']:5d}  "
                f"confidence_mean={res['confidence_mean']:.4f}  "
                f"match_time_s={res['match_time_s']:.4f}  "
                f"elapsed_s={res['elapsed_s']:.4f}"
            )
        else:
            print(f"   ERROR: {res['error']}")
    print()
    print("-" * 78)
    print("NO-LOAD EDGE CASE (infer() before load())")
    print("-" * 78)
    for entry in no_load:
        print(
            f"[{entry['adapter']:10s}] no_load={entry['no_load']} "
            f"kind={entry.get('kind')} ok={entry.get('ok')} error={entry.get('error')}"
        )
    print()
    print("-" * 78)
    print("FAILURES")
    print("-" * 78)
    if all_failures:
        for f in all_failures:
            print(f"  - {f}")
    else:
        print("  None")
    print()
    print(f"Full JSON report written to: {out_path}")
    print("=" * 78)

    return 0 if not all_failures and all(e.get("ok") for e in no_load) else 1


if __name__ == "__main__":
    sys.exit(main())
