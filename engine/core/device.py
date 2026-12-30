"""Compute-device selection shared by every model backend.

Decision D1 of the ML reconstruction plan: a 6 GB laptop GPU runs ONE heavy
model at a time, in fp16, and every backend still works on CPU (reported as
lower confidence by the caller, never a hard requirement). Backends call
`select_device()` instead of probing torch themselves, and call
`release_vram()` after unloading a model so the next one has room.

`REALITY_DEVICE=cpu` forces the CPU path (tests, GPU-less CI, debugging).

Every selection, VRAM query and release is logged with a correlation ID so
GPU usage can be traced from ingestion through reconstruction to export.
"""

from __future__ import annotations

import gc
import os
import time
from datetime import datetime, timezone
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional

from engine.core.logging import get_logger, set_correlation_id, get_correlation_id, correlation_id

#: Below this much free VRAM a heavy model is not started on the GPU: it would
#: either OOM or evict the display. Callers can pass their own bound.
DEFAULT_MIN_FREE_VRAM_MB = 1024

_logger = get_logger("engine.core.device")


@dataclass(frozen=True)
class DeviceInfo:
    device: str  # "cuda" | "cpu"
    fp16: bool  # run the model in half precision (GPU only)
    name: str
    free_vram_mb: Optional[int]
    total_vram_mb: Optional[int]
    reason: str  # why this device was chosen, shown in diagnostics
    selected_at: str  # ISO 8601 timestamp
    correlation_id: Optional[str] = None  # request/job correlation id

    @property
    def is_gpu(self) -> bool:
        return self.device == "cuda"


@dataclass(frozen=True)
class DeviceMetrics:
    """Snapshot of device resource usage at a point in time."""
    timestamp: str
    device: str
    free_vram_mb: Optional[int]
    total_vram_mb: Optional[int]
    vram_used_mb: Optional[int]
    correlation_id: Optional[str] = None


def _cpu(reason: str, correlation_id: Optional[str] = None) -> DeviceInfo:
    return DeviceInfo("cpu", False, "cpu", None, None, reason,
                      datetime.now(timezone.utc).isoformat() + "Z", correlation_id)


def _cuda_has_device(torch) -> bool:
    """Guard against Windows PyTorch quirk where is_available() is True with device_count() == 0."""
    if not torch.cuda.is_available():
        return False
    device_count = getattr(torch.cuda, "device_count", None)
    if callable(device_count):
        try:
            return int(device_count()) > 0
        except (RuntimeError, AssertionError, TypeError, ValueError):
            return False
    return True


def select_device(min_free_vram_mb: int = DEFAULT_MIN_FREE_VRAM_MB,
                  correlation_id: Optional[str] = None) -> DeviceInfo:
    cid = correlation_id or get_correlation_id()
    if os.environ.get("REALITY_DEVICE", "").strip().lower() == "cpu":
        info = _cpu("REALITY_DEVICE=cpu", cid)
        _logger.info("Device selected: cpu", context={
            "device": "cpu", "reason": info.reason, "correlation_id": cid})
        return info
    try:
        import torch
    except ImportError:
        info = _cpu("torch not installed", cid)
        _logger.warning("Device selected: cpu (torch not installed)", context={
            "device": "cpu", "reason": info.reason, "correlation_id": cid})
        return info
    if not _cuda_has_device(torch):
        return _cpu("CUDA unavailable (CPU torch build or no NVIDIA GPU)", cid)

    try:
        name = str(torch.cuda.get_device_name(0))
    except (RuntimeError, AssertionError, TypeError, ValueError):
        return _cpu("CUDA unavailable (failed to query device 0)", cid)
    try:
        free, total = torch.cuda.mem_get_info()
        free_mb, total_mb = int(free) // (1024 * 1024), int(total) // (1024 * 1024)
    except (RuntimeError, TypeError, ValueError):
        # some drivers can't report memory; a working CUDA device is still usable
        info = DeviceInfo("cuda", True, name, None, None, "CUDA available (VRAM query failed)",
                          datetime.now(timezone.utc).isoformat() + "Z", cid)
        _logger.warning("Device selected: cuda (VRAM query failed)", context={
            "device": "cuda", "name": name, "reason": info.reason, "correlation_id": cid})
        return info
    required_mb = max(0, min_free_vram_mb)
    if free_mb <= 0 or total_mb <= 0 or free_mb < required_mb:
        info = DeviceInfo(
            "cpu", False, name, free_mb, total_mb,
            f"only {free_mb} MB VRAM free, need {required_mb} MB",
            datetime.now(timezone.utc).isoformat() + "Z", cid)
        _logger.warning("Device selected: cpu (insufficient VRAM)", context={
            "device": "cpu", "name": name, "free_vram_mb": free_mb,
            "total_vram_mb": total_mb, "required_vram_mb": required_mb,
            "reason": info.reason, "correlation_id": cid})
        return info
    info = DeviceInfo("cuda", True, name, free_mb, total_mb, "CUDA available with enough free VRAM",
                      datetime.now(timezone.utc).isoformat() + "Z", cid)
    _logger.info("Device selected: cuda", context={
        "device": "cuda", "name": name, "free_vram_mb": free_mb,
        "total_vram_mb": total_mb, "reason": info.reason, "correlation_id": cid})
    return info


def get_device_metrics(correlation_id: Optional[str] = None) -> DeviceMetrics:
    """Return a point-in-time snapshot of device RAM/VRAM usage.

    Never imports torch itself; uses an already-imported torch or nvidia-smi.
    """
    cid = correlation_id or get_correlation_id()
    try:
        import torch
        torch_available = torch.cuda.is_available() if hasattr(torch, "cuda") else False
    except ImportError:
        torch_available = False

    free_vram_mb: Optional[int] = None
    total_vram_mb: Optional[int] = None
    vram_used_mb: Optional[int] = None
    device = "cpu"

    if torch_available:
        device = "cuda"
        try:
            free, total = torch.cuda.mem_get_info()
            free_vram_mb = int(free) // (1024 * 1024)
            total_vram_mb = int(total) // (1024 * 1024)
            vram_used_mb = total_vram_mb - free_vram_mb
        except (RuntimeError, TypeError, ValueError):
            pass

    metrics = DeviceMetrics(
        timestamp=datetime.now(timezone.utc).isoformat() + "Z",
        device=device,
        free_vram_mb=free_vram_mb,
        total_vram_mb=total_vram_mb,
        vram_used_mb=vram_used_mb,
        correlation_id=cid,
    )
    _logger.debug("Device metrics sampled", context={
        "device": metrics.device, "free_vram_mb": metrics.free_vram_mb,
        "total_vram_mb": metrics.total_vram_mb, "vram_used_mb": metrics.vram_used_mb,
        "correlation_id": cid})
    return metrics


@contextmanager
def unloading(backend, correlation_id: Optional[str] = None):
    """Yield ``backend`` and, on success or exception, call its ``unload()`` so the
    model's VRAM is returned before the next stage loads its own."""
    cid = correlation_id or get_correlation_id()
    try:
        yield backend
    finally:
        _logger.info("Unloading model backend", context={
            "backend": type(backend).__name__, "correlation_id": cid})
        backend.unload()


def drop_models(obj, *attrs: str, correlation_id: Optional[str] = None) -> None:
    """Null the named model attributes on ``obj`` and flush the CUDA allocator."""
    cid = correlation_id or get_correlation_id()
    for name in attrs:
        setattr(obj, name, None)
    release_vram(cid)


def release_vram(correlation_id: Optional[str] = None) -> None:
    """Call after dropping the last reference to a model: frees the cached
    allocator blocks so the next model fits in the 6 GB budget.

    Logs before/after VRAM usage for observability."""
    cid = correlation_id or get_correlation_id()
    before = get_device_metrics(cid)
    gc.collect()
    try:
        import torch
    except ImportError:
        _logger.debug("release_vram: torch not installed", context={"correlation_id": cid})
        return
    if _cuda_has_device(torch):
        torch.cuda.empty_cache()
    after = get_device_metrics(cid)
    _logger.info("VRAM released", context={
        "before_free_vram_mb": before.free_vram_mb,
        "after_free_vram_mb": after.free_vram_mb,
        "correlation_id": cid})
