"""Regression tests for Gemini Mega Mandate 6.1 benchmark integrity invariants.

Verifies:
1. Missing ground truth cannot produce VERIFIED accuracy.
2. Synthetic ground truth cannot be labeled as a physical survey.
3. Hardcoded placeholder accuracy numbers are no longer emitted by reconstruction_benchmark.py.
4. Missing artifacts / empty measurements cannot produce VERIFIED status.
5. Non-finite (NaN / Inf) and boolean metric values are rejected.
6. Canonical benchmark JSON output is deterministic and reproducible.
7. measured_rooms/run_accuracy_benchmark.py never substitutes synthetic WorldIR for verified physical captures.
"""

from __future__ import annotations

import math
from unittest.mock import patch

import pytest

from benchmarks.measured_rooms import run_accuracy_benchmark as rab
from benchmarks.reconstruction_benchmark import (
    BenchmarkDomain,
    UniversalReconstructionBenchmark,
)
from benchmarks.result_schema import (
    SCHEMA_VERSION,
    canonical_json,
    make_benchmark_result,
    validate_benchmark_result,
)


def _base_valid_result(**overrides):
    data = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": "test_room_01",
        "dataset_type": "real_surveyed",
        "input_hashes": {"IMG_0001.jpg": "abc123"},
        "config": {"backend": "colmap"},
        "git_commit": "65e8f9de",
        "colmap_version": "4.2.0",
        "model_versions": {},
        "hardware": {"platform": "test"},
        "peak_vram_mb": 512.0,
        "metric_definitions": {"rmse_m": "Euclidean position RMSE in meters"},
        "measurements": {"rmse_m": 0.012},
        "status": "VERIFIED",
        "gt_provenance": {"is_physically_surveyed": True, "instrument": "laser"},
    }
    data.update(overrides)
    return data


def test_missing_gt_cannot_produce_verified():
    payload = _base_valid_result(gt_provenance={"is_physically_surveyed": False})
    errors = validate_benchmark_result(payload)
    assert any("is_physically_surveyed=True" in e for e in errors)


def test_synthetic_gt_cannot_be_labeled_physical_survey():
    payload = _base_valid_result(
        dataset_type="synthetic",
        gt_provenance={"is_physically_surveyed": True},
    )
    errors = validate_benchmark_result(payload)
    assert any("cannot declare gt_provenance.is_physically_surveyed=True" in e for e in errors)


def test_missing_artifacts_and_empty_measurements_rejected_for_verified():
    payload_no_hashes = _base_valid_result(input_hashes={})
    assert any("input_hashes" in e for e in validate_benchmark_result(payload_no_hashes))

    payload_empty_meas = _base_valid_result(measurements={"rmse_m": None})
    assert any("non-null measurement" in e for e in validate_benchmark_result(payload_empty_meas))


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf, True, False])
def test_invalid_nan_inf_bool_metrics_rejected(bad_val):
    payload = _base_valid_result(measurements={"rmse_m": bad_val})
    errors = validate_benchmark_result(payload)
    assert errors, f"expected rejection for {bad_val!r}"


def test_reconstruction_benchmark_emits_no_hardcoded_metrics():
    bench = UniversalReconstructionBenchmark()
    score = bench.evaluate_domain(BenchmarkDomain.ROOMS)
    assert score.status == "UNAVAILABLE"
    assert score.passed is False
    assert score.geometric_rmse_mm is None
    assert score.rotation_error_deg is None
    assert score.entity_precision_pct is None
    assert score.entity_recall_pct is None
    assert score.entity_f1_score is None
    assert score.topology_connectivity_pct is None
    assert score.ground_truth_count is None

    report = bench.run_all_domains()
    assert report.status == "UNAVAILABLE"
    assert report.overall_pass is False
    assert report.mean_geometric_rmse_mm is None
    assert report.mean_f1_score is None


def test_canonical_json_is_deterministic_and_refuses_nan():
    a = make_benchmark_result(
        dataset_id="south_building",
        dataset_type="real_unanchored",
        status="UNAVAILABLE",
        measurements={"registered": 25, "rmse_m": None},
        gt_provenance={"is_physically_surveyed": False, "source": "colmap_sparse"},
        git_commit="65e8f9de",
        hardware={"platform": "win"},
    )
    assert canonical_json(a) == canonical_json(dict(reversed(list(a.items()))))
    bad = dict(a, measurements={"rmse_m": math.nan})
    with pytest.raises(ValueError):
        canonical_json(bad)


def test_measured_rooms_refuses_synthetic_substitution_when_physical_verified():
    with (
        patch.object(rab, "verify_room_capture", return_value={"status": "VERIFIED"}),
        patch.object(rab, "load_room_ground_truth", return_value={"room": {"name": "Living"}}),
        patch.object(rab, "build_synthetic_room_world") as synth_mock,
    ):
        res = rab.run_room_benchmark("room_01_living_studio", reconstructed_world=None)
    assert res.status == "BLOCKED"
    assert res.data_type == "physical"
    synth_mock.assert_not_called()
