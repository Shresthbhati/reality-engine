"""Which models this machine may run, and which one each pipeline stage uses.

A short benchmark (:func:`run_benchmark`) is saved to disk; from then on a model is allowed only when its declared VRAM
and RAM need fit, its licence is cleared for production, and any checkpoint bytes present match the registry's
recorded sha256. ``REALITY_DEV_MODE=1`` allows everything. With no saved
benchmark (library and CLI use before the app has ever started) nothing is gated.

``REALITY_BENCHMARK_PATH`` moves the saved result (default ``~/.reality_engine/benchmark.json``).
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from engine.hardware import preflight

#: a card reports a little under its nominal size (a 6 GB card says 6141 MB)
_SLACK_MB = 256
#: ponytail: without a GPU, only models this small are worth running on the CPU
_CPU_MAX_VRAM_NEED_MB = 1200

#: stage -> models with a working adapter in the reconstruction pipeline, most accurate first
STAGES: dict[str, tuple[str, ...]] = {
    "depth": ("depth_anything_v2", "midas_dpt_hybrid", "midas_small"),
    "single_image_depth": ("midas_dpt_hybrid", "midas_small"),
    "detection": ("grounding_dino_tiny", "maskrcnn_resnet50_fpn"),
    "masks": ("sam2_1_hiera_small_hf",),
    "appearance": ("dinov2_small_hf",),
    "second_opinion": ("florence2_base_hf",),
    "layout_depth": ("depth_anything_v2_metric_indoor",),
    "layout_surfaces": ("upernet_convnext_tiny",),
}
WIRED = frozenset(m for models in STAGES.values() for m in models)


class ModelNotAllowed(RuntimeError):
    """This machine's benchmark (or the model's licence) does not allow the model to run."""


def dev_mode() -> bool:
    return os.environ.get("REALITY_DEV_MODE") == "1"


def benchmark_path() -> Path:
    return Path(os.environ.get("REALITY_BENCHMARK_PATH") or Path.home() / ".reality_engine" / "benchmark.json")


def load_benchmark() -> dict[str, Any] | None:
    try:
        data = json.loads(benchmark_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _time_tensor_op() -> dict[str, Any]:
    """Three 2048x2048 matrix products. A GPU that cannot do this is not counted as a GPU."""
    try:
        import torch
    except ImportError as exc:
        return {"device": None, "seconds": None, "error": f"torch unavailable: {exc}"}
    error = ""
    for device in (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]):
        try:
            a = torch.rand(2048, 2048, device=device)
            start = time.perf_counter()
            for _ in range(3):
                a = (a @ a) / 2048
            float(a.sum())  # forces the GPU to finish
            return {"device": device, "seconds": round(time.perf_counter() - start, 4), "error": error}
        except Exception as exc:  # noqa: BLE001 -- recorded; the next device is tried
            error = f"{device}: {type(exc).__name__}: {exc}"
    return {"device": None, "seconds": None, "error": error}


def run_benchmark() -> dict[str, Any]:
    """Measure this machine and save the result."""
    facts = preflight.machine_facts()
    op = _time_tensor_op()
    gpu = facts["gpu"]
    usable_gpu = gpu["status"] == "present" and op["device"] == "cuda"
    result = {
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "gpu_name": gpu["name"] if usable_gpu else "",
        "vram_mb": int(gpu["total_mb"] or 0) if usable_gpu else 0,
        "ram_mb": int(facts["ram_mb"] or 0),
        "disk_free_gb": facts["disk"].get("hf_cache", {}).get("free_gb"),
        "tensor_op": op,
    }
    path = benchmark_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _spec(key: str) -> Any:
    """Registry entry by name, or by Hugging Face repo id."""
    from perception import model_registry

    if key in model_registry.DECLARED:
        return model_registry.DECLARED[key]
    return next((s for s in model_registry.DECLARED.values()
                 if s.source.startswith("huggingface:") and s.source.partition(":")[2].partition("@")[0] == key), None)


def licence_cleared(licence: str | None) -> bool:
    """Whether a weights licence may run by default."""
    from perception import model_registry

    return licence in model_registry.ALLOWED_PRODUCTION_LICENCES


def refusal(key: str) -> str | None:
    """Why ``key`` may not run here, or None when it may."""
    bench = load_benchmark()
    if dev_mode() or bench is None:
        return None
    from perception import model_registry

    spec = _spec(key)
    if spec is None:
        return "not in the model registry"
    if not spec.commercial_ok or spec.license not in model_registry.ALLOWED_PRODUCTION_LICENCES:
        return f"licence {spec.license!r} is not cleared for production"
    declared_sha = getattr(spec, "sha256", None)
    checkpoint = getattr(spec, "checkpoint", None)
    if declared_sha and checkpoint is not None and Path(checkpoint).exists():
        # a recorded hash is a gate, not decoration: present weights that do not match it may not run
        matches = getattr(model_registry, "_hash_matches", None)
        ok = matches(checkpoint, declared_sha) if matches else model_registry.verify_checkpoint(checkpoint, declared_sha)
        if not ok:
            return f"checkpoint sha256 does not match the registry hash for {key}"
    if spec.vram_need_mb is None or spec.ram_need_mb is None:
        return "its memory need is unknown"
    vram, ram = bench.get("vram_mb", 0), bench.get("ram_mb", 0)
    if spec.ram_need_mb > ram + _SLACK_MB:
        return f"needs {spec.ram_need_mb} MB of RAM, this PC has {ram}"
    if vram:
        if spec.vram_need_mb > vram + _SLACK_MB:
            return f"needs {spec.vram_need_mb} MB of VRAM, this PC has {vram}"
    elif "cpu" not in spec.device_compatibility or spec.vram_need_mb > _CPU_MAX_VRAM_NEED_MB:
        return "needs a GPU, none was measured"
    return None


def require_allowed(key: str) -> None:
    """Called by every model loader before it loads weights."""
    why = refusal(key)
    if why:
        raise ModelNotAllowed(f"{key} is not allowed on this machine: {why}")


def _downloaded(name: str) -> bool:
    from perception.model_acquisition import downloaded_bytes

    spec = _spec(name)
    return spec is not None and downloaded_bytes(spec) > 0


def select_stack() -> dict[str, dict[str, Any]]:
    """Per stage: the most accurate model that is allowed AND downloaded, and why the better ones were passed over."""
    out: dict[str, dict[str, Any]] = {}
    for stage, names in STAGES.items():
        passed: dict[str, str] = {}
        chosen = None
        for name in names:
            why = refusal(name) or ("" if _downloaded(name) else "not downloaded")
            if not why:
                chosen = name
                break
            passed[name] = why
        out[stage] = {"model": chosen, "passed_over": passed}
    return out


# ------------------------------------------------------------------ app: status and confirmed download

_job: dict[str, Any] = {"running": False, "current": None, "results": []}
_lock = threading.Lock()


def status() -> dict[str, Any]:
    """Everything the first-run screen shows. ``pending`` is what a confirmed download would fetch."""
    from perception import model_registry
    from perception.model_acquisition import downloaded_bytes, weight_url

    models = []
    for name, spec in model_registry.DECLARED.items():
        if spec.checkpoint is None:
            continue
        why = refusal(name)
        fetchable = spec.source.startswith("huggingface:") or weight_url(spec) is not None
        have = downloaded_bytes(spec) > 0
        # end users only fetch models the pipeline can use; dev mode fetches everything
        # the surface model is only half of the layout stage: no use fetching it where the metric depth half may not run
        useful = name in WIRED and not (name in STAGES["layout_surfaces"] and refusal(STAGES["layout_depth"][0]))
        pending = not have and fetchable and why is None and (dev_mode() or useful)
        models.append({"name": name, "task": spec.task, "allowed": why is None, "reason": why or "",
                       "wired": name in WIRED, "downloaded": have, "pending": pending, "size_mb": spec.size_mb,
                       "licence": spec.license})
    return {"dev_mode": dev_mode(), "benchmark": load_benchmark(), "models": models,
            "pending_mb": sum(m["size_mb"] or 0 for m in models if m["pending"]),
            "download": dict(_job, results=list(_job["results"]))}


def _download_all(names: list[str]) -> None:
    from perception.model_acquisition import download_model

    try:
        for name in names:
            _job["current"] = name
            _job["results"].append(download_model(name))
    finally:
        _job.update(running=False, current=None)


def start_download(expected_mb: int) -> list[str]:
    """Download what :func:`status` lists as pending, in the background. ``expected_mb`` is the total the user confirmed."""
    with _lock:
        if _job["running"]:
            raise RuntimeError("a download is already running")
        if load_benchmark() is None:
            raise RuntimeError("run the benchmark first")
        now = status()
        if now["pending_mb"] != expected_mb:
            raise RuntimeError(f"the download is now {now['pending_mb']} MB, not {expected_mb}; confirm again")
        names = [m["name"] for m in now["models"] if m["pending"]]
        _job.update(running=True, current=None, results=[])
        threading.Thread(target=_download_all, args=(names,), daemon=True, name="model-download").start()
    return names
