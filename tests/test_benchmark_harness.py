"""Benchmark harness: pipeline run measurement on an evaluation dataset."""

from __future__ import annotations

from engine.multiengine.benchmark_harness import BenchmarkResult, PipelineConfig, run_benchmark
from engine.multiengine.evaluation_dataset import EvaluationDataset


def _dataset(tmp_path, names=("a.jpg", "b.jpg")) -> EvaluationDataset:
    for n in names:
        (tmp_path / n).write_bytes(b"\xff\xd8\xff fake")
    return EvaluationDataset(dataset_id="bench-1", images=[str(tmp_path / n) for n in names])


def test_successful_run_records_metrics_and_success_true(tmp_path):
    dataset = _dataset(tmp_path)

    def runner(image_path: str) -> dict[str, float]:
        return {"registration_ratio": 1.0, "points_total": 1000.0, "rmse": 0.05}

    result = run_benchmark(dataset, PipelineConfig(runner=runner))

    assert isinstance(result, BenchmarkResult)
    assert result.success is True
    assert result.dataset_id == "bench-1"
    assert result.errors == []
    assert result.runtime_seconds >= 0.0
    assert result.memory_mb >= 0.0
    assert "registration_ratio" in result.metrics
    assert "points_total" in result.metrics
    assert result.metrics["registration_ratio_n"] == 2.0


def test_failed_pipeline_records_success_false_and_errors(tmp_path):
    dataset = _dataset(tmp_path, names=("ok.jpg", "bad.jpg"))

    def runner(image_path: str) -> dict[str, float]:
        if "bad" in image_path:
            raise RuntimeError("COLMAP backend crashed")
        return {"points_total": 100.0}

    result = run_benchmark(dataset, PipelineConfig(runner=runner))

    assert result.success is False
    assert len(result.errors) == 1
    assert "bad.jpg" in result.errors[0]
    assert "COLMAP backend crashed" in result.errors[0]
    # The successful run still contributed metrics.
    assert result.metrics["points_total_n"] == 1.0


def test_runner_returning_non_dict_raises_value_error(tmp_path):
    dataset = _dataset(tmp_path)

    def runner(image_path: str):  # type: ignore[no-untyped-def]
        return "not a dict"

    try:
        run_benchmark(dataset, PipelineConfig(runner=runner))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for non-dict runner output")


def test_missing_runner_raises_value_error(tmp_path):
    dataset = _dataset(tmp_path)
    try:
        run_benchmark(dataset, PipelineConfig(runner=None))  # type: ignore[arg-type]
    except ValueError as exc:
        assert "runner" in str(exc).lower()
    else:
        raise AssertionError("expected ValueError when runner is None")


def test_none_dataset_raises():
    try:
        run_benchmark(None, PipelineConfig(runner=lambda p: {}))  # type: ignore[arg-type]
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for None dataset")

