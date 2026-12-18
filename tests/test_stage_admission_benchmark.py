"""Tests for the repeatable stage-admission resource benchmark."""
from __future__ import annotations

from benchmarks.hardware.stage_admission_benchmark import run_stage_admission_benchmark


def test_stage_admission_benchmark_records_workload_resources_and_variability():
    result = run_stage_admission_benchmark(
        photo_count=20,
        quality_profile="high_precision",
        repeats=3,
        admission_mode="record",
    )

    assert result.workload["photo_count"] == 20
    assert result.workload["stage"] == "reconstruct"
    assert result.workload["need_ram_mb"] > 2500.0
    assert result.quality_profile == "high_precision"
    assert result.preserve_quality is True

    assert "ram" in result.resources and "vram" in result.resources
    assert result.resources["vram"]["scope"] in ("whole_device", "unavailable")

    assert result.run_conditions["repeats"] == 3
    assert len(result.timings_s) == 3
    assert result.timing_summary_s["min_s"] <= result.timing_summary_s["median_s"] <= result.timing_summary_s["max_s"]
    assert result.timing_summary_s["stdev_s"] is not None
    assert len(result.decisions) == 3
