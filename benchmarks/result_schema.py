"""Unified machine-readable benchmark result schema and integrity validator.

Enforces honest accuracy reporting across Reality Engine benchmark scripts:
- Missing ground truth can never produce ``VERIFIED`` accuracy.
- Synthetic ground truth can never be labeled a physical survey.
- Non-finite (NaN / Inf) and boolean values are rejected in numeric metrics.
- Missing artifacts / empty measurements cannot be reported as ``VERIFIED``.
- Serialization is deterministic (sorted keys, ``allow_nan=False``).
"""

from __future__ import annotations

import json
import math
import platform
import subprocess
from typing import Any

SCHEMA_VERSION = "reality-engine.benchmark-result/1"

VALID_DATASET_TYPES = frozenset({
    "real_surveyed",
    "real_unanchored",
    "synthetic",
    "mixed",
})

VALID_STATUSES = frozenset({
    "VERIFIED",
    "SYNTHETIC_ONLY",
    "BLOCKED",
    "UNAVAILABLE",
    "FAILED",
})

REQUIRED_FIELDS = (
    "schema_version",
    "dataset_id",
    "dataset_type",
    "input_hashes",
    "config",
    "git_commit",
    "colmap_version",
    "model_versions",
    "hardware",
    "peak_vram_mb",
    "metric_definitions",
    "measurements",
    "status",
    "gt_provenance",
)


def _check_finite_metrics(value: Any, path: str, errors: list[str]) -> None:
    if isinstance(value, bool):
        errors.append(f"{path}: boolean is not a valid numeric metric")
    elif isinstance(value, float):
        if not math.isfinite(value):
            errors.append(f"{path}: non-finite metric value ({value!r})")
    elif isinstance(value, dict):
        for k, v in value.items():
            _check_finite_metrics(v, f"{path}.{k}", errors)
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            _check_finite_metrics(v, f"{path}[{i}]", errors)


def validate_benchmark_result(payload: dict[str, Any]) -> list[str]:
    """Validate a benchmark result dict. Returns a list of error strings (empty = valid)."""
    errors: list[str] = []
    if not isinstance(payload, dict):
        return ["benchmark result must be a dict"]

    for field in REQUIRED_FIELDS:
        if field not in payload:
            errors.append(f"missing required field: '{field}'")

    if payload.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"schema_version must be '{SCHEMA_VERSION}', got {payload.get('schema_version')!r}"
        )

    dataset_type = payload.get("dataset_type")
    if dataset_type not in VALID_DATASET_TYPES:
        errors.append(
            f"invalid dataset_type {dataset_type!r}; expected one of {sorted(VALID_DATASET_TYPES)}"
        )

    status = payload.get("status")
    if status not in VALID_STATUSES:
        errors.append(
            f"invalid status {status!r}; expected one of {sorted(VALID_STATUSES)}"
        )

    gt_prov = payload.get("gt_provenance")
    is_surveyed = False
    if not isinstance(gt_prov, dict):
        errors.append("gt_provenance must be a dict")
    else:
        is_surveyed = gt_prov.get("is_physically_surveyed") is True
        if dataset_type in ("synthetic", "mixed") and is_surveyed:
            errors.append(
                f"dataset_type '{dataset_type}' cannot declare gt_provenance.is_physically_surveyed=True"
            )

    measurements = payload.get("measurements")
    if not isinstance(measurements, dict):
        errors.append("measurements must be a dict")
    else:
        _check_finite_metrics(measurements, "measurements", errors)

    peak_vram = payload.get("peak_vram_mb")
    if peak_vram is not None:
        if isinstance(peak_vram, bool) or not isinstance(peak_vram, (int, float)) or not math.isfinite(float(peak_vram)) or peak_vram < 0:
            errors.append(f"peak_vram_mb must be a finite non-negative number or null, got {peak_vram!r}")

    input_hashes = payload.get("input_hashes")
    if not isinstance(input_hashes, dict):
        errors.append("input_hashes must be a dict")

    if status == "VERIFIED":
        if dataset_type != "real_surveyed":
            errors.append(
                f"status 'VERIFIED' requires dataset_type='real_surveyed', got {dataset_type!r}"
            )
        if not is_surveyed:
            errors.append(
                "status 'VERIFIED' requires gt_provenance.is_physically_surveyed=True"
            )
        if not isinstance(measurements, dict) or not any(v is not None for v in measurements.values()):
            errors.append("status 'VERIFIED' requires at least one non-null measurement")
        if not isinstance(input_hashes, dict) or not input_hashes:
            errors.append("status 'VERIFIED' requires non-empty input_hashes")

    return errors


def detect_git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True, timeout=5
        ).strip()
        return out or None
    except Exception:
        return None


def detect_hardware() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "python_version": platform.python_version(),
    }


def make_benchmark_result(
    *,
    dataset_id: str,
    dataset_type: str,
    status: str,
    measurements: dict[str, Any],
    gt_provenance: dict[str, Any],
    input_hashes: dict[str, str] | None = None,
    config: dict[str, Any] | None = None,
    colmap_version: str | None = None,
    model_versions: dict[str, str] | None = None,
    peak_vram_mb: float | None = None,
    metric_definitions: dict[str, str] | None = None,
    git_commit: str | None = None,
    hardware: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct and validate a canonical benchmark result envelope."""
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "dataset_type": dataset_type,
        "input_hashes": dict(input_hashes or {}),
        "config": dict(config or {}),
        "git_commit": git_commit if git_commit is not None else detect_git_commit(),
        "colmap_version": colmap_version,
        "model_versions": dict(model_versions or {}),
        "hardware": dict(hardware if hardware is not None else detect_hardware()),
        "peak_vram_mb": peak_vram_mb,
        "metric_definitions": dict(metric_definitions or {}),
        "measurements": dict(measurements),
        "status": status,
        "gt_provenance": dict(gt_provenance),
    }
    errors = validate_benchmark_result(payload)
    if errors:
        raise ValueError("Invalid benchmark result: " + "; ".join(errors))
    return payload


def canonical_json(payload: dict[str, Any]) -> str:
    """Deterministic JSON serialization refusing NaN/Infinity."""
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
