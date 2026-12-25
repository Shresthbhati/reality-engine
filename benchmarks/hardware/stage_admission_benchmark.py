"""Repeatable stage-admission and resource-snapshot benchmark.

Records workload, quality profile, measured available RAM, whole-device VRAM
(explicitly marked as an estimate / upper bound), run conditions, and timing
variability across repeated trials.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import statistics
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from engine.hardware.admission import (
    StageAdmission,
    build_workload_needs,
    read_resource_snapshot,
)
from engine.pipeline.stages.base import StageContext, StageResult, StageSpec
from engine.pipeline.stages.runner import run_stages


@dataclass
class AdmissionBenchmarkResult:
    measured_at: str
    workload: dict[str, Any]
    quality_profile: str
    preserve_quality: bool
    resources: dict[str, Any]
    run_conditions: dict[str, Any]
    timings_s: list[float]
    timing_summary_s: dict[str, float | None]
    decisions: list[str]


class _NoopBenchStage:
    def __init__(self, name: str):
        self.spec = StageSpec(name=name, version="1", resource_class="highmem", required=True)

    def run(self, ctx: StageContext) -> StageResult:
        now = datetime.now(timezone.utc)
        return StageResult(
            name=self.spec.name,
            status="succeeded",
            inputs_hash="",
            outputs={},
            metrics={},
            warnings=[],
            error=None,
            started_at=now,
            ended_at=now,
            peak_rss_mb=None,
        )


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def run_stage_admission_benchmark(
    *,
    photo_count: int = 25,
    quality_profile: str = "standard",
    repeats: int = 3,
    preserve_quality: bool = True,
    admission_mode: str = "record",
) -> AdmissionBenchmarkResult:
    repeats = max(1, int(repeats))
    snap = read_resource_snapshot()
    gpu_available = snap["vram"]["scope"] == "whole_device"
    needs, basis = build_workload_needs(
        photo_count=photo_count,
        quality_profile=quality_profile,
        gpu_available=gpu_available,
    )

    timings: list[float] = []
    decisions: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        for i in range(repeats):
            adm = StageAdmission(
                mode=admission_mode,
                needs=needs,
                preserve_quality=preserve_quality,
                basis_by_stage=basis,
                max_wait_s=0.0,
                sleep=lambda _s: None,
                sampler_interval_s=0.05,
            )
            ctx = StageContext(
                job_id=f"bench-{i}",
                workdir=workdir,
                artifacts={},
                params={"photo_count": photo_count, "quality_profile": quality_profile},
                state={},
            )
            t0 = time.perf_counter()
            run_stages([_NoopBenchStage("reconstruct")], ctx, admission=adm)
            timings.append(round(time.perf_counter() - t0, 6))
            decisions.append(ctx.state.get("admission", {}).get("reconstruct", {}).get("decision", "unknown"))

    summary = {
        "min_s": min(timings),
        "median_s": round(statistics.median(timings), 6),
        "max_s": max(timings),
        "stdev_s": round(statistics.stdev(timings), 6) if len(timings) >= 2 else None,
    }

    recon_need = needs["reconstruct"]
    return AdmissionBenchmarkResult(
        measured_at=datetime.now(timezone.utc).isoformat(),
        workload={
            "photo_count": photo_count,
            "stage": "reconstruct",
            "need_ram_mb": recon_need.ram_mb,
            "need_vram_mb": recon_need.vram_mb,
            "basis": basis.get("reconstruct"),
        },
        quality_profile=quality_profile,
        preserve_quality=preserve_quality,
        resources=snap,
        run_conditions={
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": _pkg_version("torch"),
            "psutil": _pkg_version("psutil"),
            "admission_mode": admission_mode,
            "gpu_available": gpu_available,
            "repeats": repeats,
        },
        timings_s=timings,
        timing_summary_s=summary,
        decisions=decisions,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Repeatable stage-admission resource benchmark.")
    parser.add_argument("--photo-count", type=int, default=25)
    parser.add_argument("--quality-profile", default="standard")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--mode", choices=("record", "enforce"), default="record")
    args = parser.parse_args()
    res = run_stage_admission_benchmark(
        photo_count=args.photo_count,
        quality_profile=args.quality_profile,
        repeats=args.repeats,
        admission_mode=args.mode,
    )
    print(json.dumps(asdict(res), indent=2))


if __name__ == "__main__":
    main()
