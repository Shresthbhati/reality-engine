"""Benchmark harness: runs the reconstruction pipeline on an evaluation dataset.

Measures wall-clock time and peak memory (via :mod:`tracemalloc`, CPU-only) for
each pipeline run, aggregates metrics across successful runs, and honestly
records success or failure. A failed pipeline run is recorded with
``success=False`` and its errors; nothing is fabricated and no failure is
swallowed silently.
"""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Callable

from engine.multiengine.evaluation_dataset import EvaluationDataset


@dataclass
class PipelineConfig:
    """Configuration for a benchmark pipeline run.

    ``runner`` is the pipeline invocation point: a callable accepting one image
    path (str) and returning a mapping of metric name -> numeric value. The
    runner is responsible for invoking the real pipeline (e.g.
    :func:`engine.pipeline.vertical_slice.vertical_slice`) and translating its
    output into metrics. When ``None`` the harness cannot run anything and
    raises ValueError -- it never fabricates a pipeline.
    """

    runner: Callable[[str], dict[str, float]] | None = None


@dataclass(frozen=True)
class BenchmarkResult:
    """Outcome of benchmarking one dataset."""

    dataset_id: str
    metrics: dict[str, float]
    runtime_seconds: float
    memory_mb: float
    success: bool
    errors: list[str]


def _aggregate(per_run: list[dict[str, float]]) -> dict[str, float]:
    if not per_run:
        return {}
    keys: set[str] = set()
    for metrics in per_run:
        keys.update(metrics)
    out: dict[str, float] = {}
    for key in keys:
        values = [m[key] for m in per_run if key in m]
        if values:
            out[key] = sum(values) / len(values)
            out[f"{key}_min"] = min(values)
            out[f"{key}_max"] = max(values)
            out[f"{key}_n"] = float(len(values))
    return out


def run_benchmark(dataset: EvaluationDataset, pipeline_config: PipelineConfig) -> BenchmarkResult:
    """Run the pipeline on every image in ``dataset``.

    Returns a BenchmarkResult. If any image's pipeline run raises, the error is
    recorded and later images are still attempted, so the result reflects what
    actually happened. Metrics are aggregated (mean/min/max/count) over
    successful runs. Never fabricates metrics or success.
    """
    if dataset is None:
        raise ValueError("dataset must not be None")
    if not isinstance(dataset, EvaluationDataset):
        raise ValueError("dataset must be an EvaluationDataset")
    if pipeline_config is None:
        raise ValueError("pipeline_config must not be None")
    if pipeline_config.runner is None:
        raise ValueError(
            "pipeline_config.runner is required -- the harness does not fabricate a pipeline"
        )

    errors: list[str] = []
    per_run: list[dict[str, float]] = []

    tracemalloc.start()
    start = time.perf_counter()
    try:
        for image_path in dataset.images:
            try:
                metrics = pipeline_config.runner(image_path)
            except Exception as exc:  # noqa: BLE001 -- record, never fabricate
                errors.append(f"{image_path}: {type(exc).__name__}: {exc}")
                continue
            if not isinstance(metrics, dict):
                raise ValueError(
                    f"runner returned non-dict for {image_path!r}: {type(metrics).__name__}"
                )
            per_run.append({
                k: float(v) for k, v in metrics.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            })
    finally:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    runtime_seconds = time.perf_counter() - start

    success = len(errors) == 0 and len(per_run) > 0
    metrics = _aggregate(per_run)
    memory_mb = peak_bytes / (1024.0 * 1024.0)

    return BenchmarkResult(
        dataset_id=dataset.dataset_id,
        metrics=metrics,
        runtime_seconds=runtime_seconds,
        memory_mb=memory_mb,
        success=success,
        errors=list(errors),
    )


__all__ = ["BenchmarkResult", "PipelineConfig", "run_benchmark"]
