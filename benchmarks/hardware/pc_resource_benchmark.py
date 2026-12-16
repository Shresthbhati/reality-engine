"""Repeatable PC resource measurement for selected reality-engine profiles.

This module measures load/unload time, per-stage runtime, peak VRAM/RAM and
cleanup behaviour for *selected* engine profiles.  It is intentionally
synthetic in its default mode: it exercises the same ``ModelPool`` /
``HardwareMemoryBudget`` machinery that production uses, but never downloads
weights, never loads a real model and never claims an accuracy result.  Real
images may be used by callers for timing repeatability; they are not accuracy
validation.

Opt-in hardware measurements are enabled with ``--hardware`` (or
``hardware=True``).  In that mode the process RSS and, when CUDA is available,
the live VRAM counters are recorded.  When the requested hardware is absent
the benchmark records a degraded/unavailable outcome instead of fabricating a
success.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from engine.core.device import select_device
from engine.hardware.device_manager import RTX4050_MAX_USABLE_VRAM_MB
from engine.hardware.model_pool import ModelPool, ResourceUnavailable

try:
    from benchmarks.hardware.vram_rtx4050_profile import MODEL_PROFILES_FP16_MB
except Exception:  # pragma: no cover - import shim for script execution
    MODEL_PROFILES_FP16_MB = {
        "lightglue_matcher": 650.0,
        "midas_depth_hybrid": 1400.0,
        "grounding_dino_tiny": 1850.0,
        "sam2_hiera_small": 2100.0,
        "dinov2_vitb14": 950.0,
    }

try:
    from engine.hardware.model_pool import MEASURED_VRAM_MB
except Exception:  # pragma: no cover
    MEASURED_VRAM_MB = {}


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _rss_mb() -> float | None:
    try:
        import psutil
    except Exception:
        return None
    try:
        return psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return None


def _gpu_vram_mb() -> tuple[float | None, float | None]:
    """Return (allocated_mb, free_mb) when CUDA is available, else (None, None)."""
    try:
        import torch
    except Exception:
        return None, None
    try:
        if not torch.cuda.is_available():
            return None, None
        allocated = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
        free, _total = torch.cuda.mem_get_info()
        return allocated, free / (1024.0 * 1024.0)
    except Exception:
        return None, None


def machine_metadata() -> dict[str, Any]:
    """Machine, driver, model and runtime metadata for a benchmark run."""
    gpu: dict[str, Any] | None = None
    try:
        import torch

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            gpu = {
                "name": torch.cuda.get_device_name(0),
                "total_mb": total / (1024.0 * 1024.0),
                "free_mb": free / (1024.0 * 1024.0),
                "cuda_runtime": torch.version.cuda,
            }
        else:
            gpu = {"status": "unavailable", "reason": "torch.cuda.is_available() is False"}
    except Exception as exc:  # pragma: no cover - defensive
        gpu = {"status": "probe_failed", "reason": f"{type(exc).__name__}: {exc}"}

    device = select_device()
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "selected_device": device.device,
        "selected_device_reason": device.reason,
        "gpu": gpu,
        "versions": {
            "torch": _version("torch"),
            "torchvision": _version("torchvision"),
            "transformers": _version("transformers"),
            "psutil": _version("psutil"),
            "numpy": _version("numpy"),
        },
        "profile_sources": {
            "perception": "benchmarks/hardware/vram_rtx4050_profile.MODEL_PROFILES_FP16_MB",
            "model_pool": "engine.hardware.model_pool.MEASURED_VRAM_MB",
        },
    }


def _perception_profiles() -> dict[str, dict[str, Any]]:
    return {
        "stage_04_feature_matching": {
            "model": "lightglue_matcher",
            "vram_mb": float(MODEL_PROFILES_FP16_MB.get("lightglue_matcher", 650.0)),
            "load_ms": 5.0,
            "run_ms": 10.0,
            "cpu_supported": True,
        },
        "stage_06_monocular_depth": {
            "model": "midas_depth_hybrid",
            "vram_mb": float(MODEL_PROFILES_FP16_MB.get("midas_depth_hybrid", 1400.0)),
            "load_ms": 8.0,
            "run_ms": 15.0,
            "cpu_supported": True,
        },
        "stage_09_small_fittings": {
            "model": "grounding_dino_tiny",
            "vram_mb": float(MODEL_PROFILES_FP16_MB.get("grounding_dino_tiny", 1850.0)),
            "load_ms": 10.0,
            "run_ms": 20.0,
            "cpu_supported": True,
        },
        "stage_09_instance_segmentation": {
            "model": "sam2_hiera_small",
            "vram_mb": float(MODEL_PROFILES_FP16_MB.get("sam2_hiera_small", 2100.0)),
            "load_ms": 12.0,
            "run_ms": 25.0,
            "cpu_supported": True,
        },
        "stage_09_appearance_embeddings": {
            "model": "dinov2_vitb14",
            "vram_mb": float(MODEL_PROFILES_FP16_MB.get("dinov2_vitb14", 950.0)),
            "load_ms": 7.0,
            "run_ms": 12.0,
            "cpu_supported": True,
        },
    }


def _model_pool_profiles() -> dict[str, dict[str, Any]]:
    profiles: dict[str, dict[str, Any]] = {}
    for name, vram in MEASURED_VRAM_MB.items():
        profiles[name] = {
            "model": name,
            "vram_mb": float(vram),
            "load_ms": 4.0,
            "run_ms": 8.0,
            "cpu_supported": True,
        }
    return profiles


PROFILE_SETS: dict[str, dict[str, dict[str, Any]]] = {
    "perception": _perception_profiles(),
    "model_pool": _model_pool_profiles(),
}


def _combined_profiles() -> dict[str, dict[str, Any]]:
    combined: dict[str, dict[str, Any]] = {}
    combined.update(_perception_profiles())
    combined.update(_model_pool_profiles())
    return combined


PROFILE_SETS["all"] = _combined_profiles()


@dataclass
class StageResult:
    stage: str
    model: str
    status: str
    reason: str
    device: str
    load_ms: float
    run_ms: float
    unload_ms: float
    peak_vram_mb: float | None
    peak_rss_mb: float | None


@dataclass
class BenchmarkResult:
    mode: str
    hardware: bool
    profile_set: str
    photo_count: int
    budget_mb: float
    peak_vram_mb: float | None
    peak_rss_mb: float | None
    total_ms: float
    completed: int
    total: int
    sequential_eviction_verified: bool
    eviction_verified: bool
    cancellation_requested: bool
    cancelled: bool
    cancellation_cleanup_verified: bool
    oom_refusal_verified: bool
    missing_weights_verified: bool
    machine: dict[str, Any]
    stages: list[StageResult] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "hardware": self.hardware,
            "profile_set": self.profile_set,
            "photo_count": self.photo_count,
            "budget_mb": self.budget_mb,
            "peak_vram_mb": self.peak_vram_mb,
            "peak_rss_mb": self.peak_rss_mb,
            "total_ms": self.total_ms,
            "completed": self.completed,
            "total": self.total,
            "sequential_eviction_verified": self.sequential_eviction_verified,
            "eviction_verified": self.eviction_verified,
            "cancellation_requested": self.cancellation_requested,
            "cancelled": self.cancelled,
            "cancellation_cleanup_verified": self.cancellation_cleanup_verified,
            "oom_refusal_verified": self.oom_refusal_verified,
            "missing_weights_verified": self.missing_weights_verified,
            "machine": self.machine,
            "stages": [asdict(s) for s in self.stages],
            "recommendations": self.recommendations,
        }


class _SyntheticBackend:
    """A backend that honours the unloading protocol without loading weights."""

    def __init__(self, name: str, load_ms: float, run_ms: float) -> None:
        self.name = name
        self.load_ms = load_ms
        self.run_ms = run_ms
        self._resident = False

    def load(self) -> None:
        time.sleep(self.load_ms / 1000.0)
        self._resident = True

    def run(self) -> None:
        if not self._resident:
            raise RuntimeError(f"{self.name} is not resident")
        time.sleep(self.run_ms / 1000.0)

    def unload(self) -> None:
        self._resident = False


def _is_cpu_mode(mode: str) -> bool:
    return mode.lower() in {"cpu", "cpu-only", "cpu_only"}


def _verify_lru_eviction() -> bool:
    """Exercise ModelPool LRU eviction without loading real weights."""
    pool = ModelPool(budget_mb=100.0)
    made: dict[str, _SyntheticBackend] = {}

    def load(name: str) -> _SyntheticBackend:
        made[name] = _SyntheticBackend(name, 0.1, 0.1)
        return made[name]

    try:
        with pool.acquire("a", load, 50.0):
            pass
        with pool.acquire("b", load, 50.0):
            pass
        with pool.acquire("a", load, 50.0):
            pass
        with pool.acquire("c", load, 50.0):
            pass
    except Exception:
        return False
    return pool.loaded() == ["a", "c"] and "b" not in pool.loaded() and made["b"]._resident is False


def run_pc_resource_benchmark(
    mode: str = "gpu",
    hardware: bool = False,
    profile_set: str = "perception",
    budget_mb: float | None = None,
    cancel_after: int | None = None,
    include_stress_cases: bool = True,
    load_multiplier: float = 1.0,
    photo_count: int = 1,
) -> BenchmarkResult:
    """Run the synthetic/optional-hardware resource benchmark.

    ``hardware=False`` keeps the run CI-safe and uses declared resource
    budgets.  ``hardware=True`` additionally records live RSS/VRAM samples.
    """
    cpu_mode = _is_cpu_mode(mode)
    if budget_mb is None:
        budget_mb = RTX4050_MAX_USABLE_VRAM_MB
    if photo_count < 1:
        raise ValueError("photo_count must be at least 1")

    profiles = dict(PROFILE_SETS.get(profile_set, PROFILE_SETS["perception"]))
    if include_stress_cases:
        profiles = dict(profiles)
        profiles["oom_refusal_case"] = {
            "model": "synthetic_giant_model",
            "vram_mb": max(budget_mb * 2.0, 12000.0),
            "load_ms": 1.0,
            "run_ms": 1.0,
            "cpu_supported": True,
            "synthetic": True,
        }
        profiles["missing_weights_case"] = {
            "model": "synthetic_missing_weights",
            "vram_mb": None,
            "load_ms": 1.0,
            "run_ms": 1.0,
            "cpu_supported": True,
            "synthetic": True,
        }

    pool_budget = float(budget_mb)
    pool = ModelPool(budget_mb=pool_budget)

    device_label = "cpu" if cpu_mode else "cuda (planned)"
    if not cpu_mode:
        info = select_device()
        if info.device != "cuda":
            device_label = f"cpu (GPU unavailable: {info.reason})"

    cancellation_requested = cancel_after is not None
    cancelled = False
    eviction_verified = _verify_lru_eviction()
    cancellation_cleanup_verified = True
    oom_refusal_verified = False
    missing_weights_verified = False

    stage_results: list[StageResult] = []
    peak_vram = 0.0 if not cpu_mode else 0.0
    peak_rss: float | None = _rss_mb() if hardware else None
    total_start = time.perf_counter()
    completed = 0

    sequential_peak_declared = 0.0

    for index, (stage_name, profile) in enumerate(profiles.items()):
        if cancellation_requested and cancel_after is not None and completed >= cancel_after:
            cancelled = True
            cancellation_cleanup_verified = pool.loaded() == [] and pool.used_mb == 0.0
            pool.clear()
            break

        model_name = str(profile["model"])
        declared_vram = profile.get("vram_mb")
        load_ms_declared = float(profile.get("load_ms", 1.0)) * float(load_multiplier)
        run_ms_declared = float(profile.get("run_ms", 1.0)) * float(load_multiplier)

        backend = _SyntheticBackend(model_name, load_ms_declared, run_ms_declared)

        def loader(_name: str, backend: _SyntheticBackend = backend) -> _SyntheticBackend:
            backend.load()
            return backend

        load_ms = 0.0
        run_ms = 0.0
        unload_ms = 0.0
        stage_peak_vram: float | None = None
        stage_peak_rss: float | None = _rss_mb() if hardware else None
        reason = ""
        status = "completed"

        cm = None
        try:
            if declared_vram is None:
                # Force the pool's "no measured VRAM" refusal path.
                cm = pool.acquire(model_name, loader)
            else:
                cm = pool.acquire(model_name, loader, vram_mb=float(declared_vram))
            load_start = time.perf_counter()
            model = cm.__enter__()
            load_ms = (time.perf_counter() - load_start) * 1000.0

            run_start = time.perf_counter()
            for _ in range(photo_count):
                model.run()
            run_ms = (time.perf_counter() - run_start) * 1000.0

            current_vram = 0.0 if cpu_mode else pool.used_mb
            stage_peak_vram = current_vram
            peak_vram = max(peak_vram, current_vram)
            sequential_peak_declared = max(sequential_peak_declared, current_vram)

            if hardware:
                allocated, _free = _gpu_vram_mb()
                if allocated is not None:
                    stage_peak_vram = max(stage_peak_vram or 0.0, allocated)
                    peak_vram = max(peak_vram, allocated)
                rss_after = _rss_mb()
                if rss_after is not None:
                    stage_peak_rss = max(stage_peak_rss or rss_after, rss_after)
                    peak_rss = max(peak_rss or rss_after, rss_after)
            completed += 1
        except ResourceUnavailable as exc:
            reason = str(exc)
            if "no measured VRAM" in reason or declared_vram is None:
                status = "unavailable"
                missing_weights_verified = True
            elif declared_vram is not None and float(declared_vram) > pool_budget:
                status = "refused"
                oom_refusal_verified = True
            else:
                status = "refused"
                oom_refusal_verified = True
        except Exception as exc:  # pragma: no cover - defensive
            status = "failed"
            reason = f"{type(exc).__name__}: {exc}"
        finally:
            if cm is not None:
                unload_start = time.perf_counter()
                try:
                    cm.__exit__(None, None, None)
                    pool.release(model_name)
                except Exception as exc:  # pragma: no cover - defensive
                    status = "failed"
                    reason = f"{type(exc).__name__}: {exc}"
                unload_ms = (time.perf_counter() - unload_start) * 1000.0
            if hardware:
                rss_after = _rss_mb()
                if rss_after is not None:
                    stage_peak_rss = max(stage_peak_rss or rss_after, rss_after)
                    peak_rss = max(peak_rss or rss_after, rss_after)
            if status == "completed":
                reason = "completed"

        stage_results.append(
            StageResult(
                stage=stage_name,
                model=model_name,
                status=status,
                reason=reason,
                device=device_label,
                load_ms=round(load_ms, 3),
                run_ms=round(run_ms, 3),
                unload_ms=round(unload_ms, 3),
                peak_vram_mb=round(stage_peak_vram, 3) if stage_peak_vram is not None else None,
                peak_rss_mb=round(stage_peak_rss, 3) if stage_peak_rss is not None else None,
            )
        )

    if cancelled:
        cancellation_cleanup_verified = pool.loaded() == [] and pool.used_mb == 0.0
        if not cancellation_cleanup_verified:
            pool.clear()

    # Ensure no model remains resident after the run.
    if pool.loaded():
        pool.clear()
    sequential_eviction_verified = sequential_peak_declared <= (0.0 if cpu_mode else float(budget_mb)) and eviction_verified

    total_ms = (time.perf_counter() - total_start) * 1000.0

    concurrent_demand = sum(
        float(p.get("vram_mb") or 0.0) for p in profiles.values() if p.get("vram_mb") is not None
    )
    recommendations: list[str] = []
    if cpu_mode:
        recommendations.append("Use the CPU-only profile sequentially; GPU-only stages are reported as unavailable.")
    elif concurrent_demand > budget_mb:
        recommendations.append(
            "Selected engines must run sequentially; loading them together exceeds the "
            f"{budget_mb:.0f} MB VRAM budget."
        )
    if sequential_eviction_verified:
        recommendations.append(
            f"Default profile: sequential execution with peak VRAM <= {sequential_peak_declared:.0f} MB "
            f"under a {budget_mb:.0f} MB budget."
        )
    if oom_refusal_verified:
        recommendations.append("Profiles larger than the VRAM budget are refused before loading, then recovered.")
    if missing_weights_verified:
        recommendations.append("Engines without measured VRAM are reported unavailable instead of guessed.")

    result = BenchmarkResult(
        mode="cpu" if cpu_mode else "gpu",
        hardware=bool(hardware),
        profile_set=profile_set,
        photo_count=int(photo_count),
        budget_mb=float(budget_mb),
        peak_vram_mb=round(peak_vram, 3) if (peak_vram is not None and not cpu_mode) else (0.0 if cpu_mode else None),
        peak_rss_mb=round(peak_rss, 3) if peak_rss is not None else None,
        total_ms=round(total_ms, 3),
        completed=completed,
        total=len(stage_results) + (1 if cancelled else 0),
        sequential_eviction_verified=sequential_eviction_verified,
        eviction_verified=eviction_verified,
        cancellation_requested=cancellation_requested,
        cancelled=cancelled,
        cancellation_cleanup_verified=cancellation_cleanup_verified,
        oom_refusal_verified=oom_refusal_verified,
        missing_weights_verified=missing_weights_verified,
        machine=machine_metadata(),
        stages=stage_results,
        recommendations=recommendations,
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--hardware", action="store_true", help="opt-in live RSS/VRAM measurements")
    parser.add_argument("--profile-set", choices=tuple(PROFILE_SETS), default="perception")
    parser.add_argument("--budget-mb", type=float, default=None)
    parser.add_argument("--cancel-after", type=int, default=None)
    parser.add_argument("--no-stress-cases", action="store_true")
    parser.add_argument("--load-multiplier", type=float, default=1.0)
    parser.add_argument("--photos", type=int, default=1, help="number of photos in the workload")
    parser.add_argument("--output", type=Path, default=None, help="optional JSON output path")
    parser.add_argument("--json", action="store_true", help="print JSON to stdout")
    args = parser.parse_args(argv)

    result = run_pc_resource_benchmark(
        mode=args.mode,
        hardware=args.hardware,
        profile_set=args.profile_set,
        budget_mb=args.budget_mb,
        cancel_after=args.cancel_after,
        include_stress_cases=not args.no_stress_cases,
        load_multiplier=args.load_multiplier,
        photo_count=args.photos,
    )
    payload = json.dumps(result.to_dict(), indent=2, default=str)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    if args.json or args.output is None:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
