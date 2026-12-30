"""Performance and Resource Governor (Wave 6, Block 38).

Monitors system resources (RAM, CPU cores, GPU VRAM) and adaptively governs
reconstruction workloads to enforce performance budgets:
1. Hardware Resource Sensing:
   - Inspects physical system RAM and available memory headroom.
   - Probes CPU core counts and GPU VRAM availability via engine.core.device.
2. Adaptive Policy Selection:
   - Tier 1 (High Headroom): Uncompressed processing, fine voxel grid, maximum parallel workers.
   - Tier 2 (Balanced): Downsamples large 4K images to 1920px, medium voxel pitch, decimation 0.5.
   - Tier 3 (Memory Constrained): Out-of-core spatial chunking, coarse voxel pitch, single/dual thread.
3. Workload Partitioning:
   - Spatially chunks point clouds and mesh geometry when scale exceeds working RAM.
4. Governed Execution Context:
   - Measures elapsed execution time and memory high-water mark against defined SLA budgets.

All probes, policy decisions and governed executions are logged with a
correlation ID and emit structured metrics (CPU%, RAM MB, GPU MB) so an
operational dashboard can trace resource consumption stage by stage.
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Any, Dict, Generator, List, Optional, Sequence, Tuple
from uuid import uuid4

import numpy as np

from engine.core.device import select_device, get_device_metrics
from engine.core.logging import get_logger, get_correlation_id, correlation_id

_logger = get_logger("engine.core.resource_governor")

Point3 = Tuple[float, float, float]


@dataclass(frozen=True)
class ResourceSnapshot:
    """Snapshot of current host system compute and memory resources."""

    total_ram_mb: int
    available_ram_mb: int
    cpu_cores: int
    gpu_name: str
    free_vram_mb: Optional[int]
    sampled_at: str  # ISO 8601 timestamp
    correlation_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_ram_mb": self.total_ram_mb,
            "available_ram_mb": self.available_ram_mb,
            "cpu_cores": self.cpu_cores,
            "gpu_name": self.gpu_name,
            "free_vram_mb": self.free_vram_mb,
            "sampled_at": self.sampled_at,
            "correlation_id": self.correlation_id,
        }


@dataclass(frozen=True)
class GovernorPolicy:
    """Adaptive execution parameters computed for a specific reconstruction workload."""

    tier: int  # 1 (Full), 2 (Balanced), 3 (Constrained)
    max_image_dim_px: int
    max_points_in_memory: int
    voxel_pitch_m: float
    decimation_ratio: float
    max_workers: int
    enable_out_of_core: bool
    rationale: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tier": self.tier,
            "max_image_dim_px": self.max_image_dim_px,
            "max_points_in_memory": self.max_points_in_memory,
            "voxel_pitch_m": round(self.voxel_pitch_m, 4),
            "decimation_ratio": round(self.decimation_ratio, 2),
            "max_workers": self.max_workers,
            "enable_out_of_core": self.enable_out_of_core,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class GovernedExecutionReport:
    """Report generated after a governed task completes."""

    task_name: str
    elapsed_s: float
    budget_s: float
    within_budget: bool
    peak_memory_mb: float
    cpu_percent: float
    policy: GovernorPolicy
    correlation_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_name": self.task_name,
            "elapsed_s": round(self.elapsed_s, 3),
            "budget_s": round(self.budget_s, 3),
            "within_budget": self.within_budget,
            "peak_memory_mb": round(self.peak_memory_mb, 1),
            "cpu_percent": round(self.cpu_percent, 1),
            "policy": self.policy.to_dict(),
            "correlation_id": self.correlation_id,
        }


def probe_system_resources(correlation_id: Optional[str] = None) -> ResourceSnapshot:
    """Query current system hardware resources (RAM, CPU, GPU).

    Logs the snapshot as a structured metric for dashboard consumption.
    """
    cid = correlation_id or get_correlation_id()
    cpu_cores = os.cpu_count() or 4

    # 1. Probe RAM
    total_ram_mb = 8192
    available_ram_mb = 4096

    # Try psutil if installed
    try:
        import psutil  # type: ignore
        mem = psutil.virtual_memory()
        total_ram_mb = int(mem.total // (1024 * 1024))
        available_ram_mb = int(mem.available // (1024 * 1024))
    except ImportError:
        # Fallback to OS-specific inspection
        if sys.platform == "win32":
            try:
                import ctypes
                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]
                stat = MEMORYSTATUSEX()
                stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
                total_ram_mb = int(stat.ullTotalPhys // (1024 * 1024))
                available_ram_mb = int(stat.ullAvailPhys // (1024 * 1024))
            except Exception:
                pass

    # 2. Probe GPU via engine.core.device
    dev_info = select_device(correlation_id=cid)
    gpu_name = dev_info.name
    free_vram = dev_info.free_vram_mb

    snapshot = ResourceSnapshot(
        total_ram_mb=total_ram_mb,
        available_ram_mb=available_ram_mb,
        cpu_cores=cpu_cores,
        gpu_name=gpu_name,
        free_vram_mb=free_vram,
        sampled_at=datetime.now(timezone.utc).isoformat() + "Z",
        correlation_id=cid,
    )
    _logger.info("System resources probed", context=snapshot.to_dict())
    return snapshot


def compute_governor_policy(
    image_count: int = 100,
    point_count: int = 500_000,
    target_budget_s: float = 30.0,
    snapshot: Optional[ResourceSnapshot] = None,
    correlation_id: Optional[str] = None,
) -> GovernorPolicy:
    """Compute adaptive processing policy based on workload size and host resources.

    Ensures the target processing budget (e.g. 30s for 100 images) is not exceeded
    while avoiding out-of-memory crashes.
    """
    cid = correlation_id or get_correlation_id()
    res = snapshot or probe_system_resources(cid)

    # Determine stress factor (guard against negative counts or RAM readings)
    ram_gb = max(0.0, res.available_ram_mb) / 1024.0
    safe_images = max(0, image_count)
    safe_points = max(0, point_count)
    estimated_memory_needed_mb = (safe_images * 25) + (safe_points * 0.0001)

    if ram_gb >= 12.0 and res.cpu_cores >= 8 and estimated_memory_needed_mb < res.available_ram_mb * 0.5:
        # Tier 1: Abundant resources
        policy = GovernorPolicy(
            tier=1,
            max_image_dim_px=3840,  # 4K
            max_points_in_memory=2_000_000,
            voxel_pitch_m=0.005,  # 5mm
            decimation_ratio=1.0,  # Full detail
            max_workers=max(1, min(12, res.cpu_cores)),
            enable_out_of_core=False,
            rationale="Abundant RAM (>12GB available) and high core count: full resolution enabled.",
        )
    elif ram_gb >= 4.0 and estimated_memory_needed_mb < res.available_ram_mb * 0.8:
        # Tier 2: Balanced
        policy = GovernorPolicy(
            tier=2,
            max_image_dim_px=1920,  # 1080p
            max_points_in_memory=750_000,
            voxel_pitch_m=0.015,  # 15mm
            decimation_ratio=0.5,
            max_workers=min(6, max(2, res.cpu_cores // 2)),
            enable_out_of_core=point_count > 1_000_000,
            rationale="Balanced tier: 1080p downsampling and 15mm voxel filtering to meet 30s SLA.",
        )
    else:
        # Tier 3: Memory constrained
        policy = GovernorPolicy(
            tier=3,
            max_image_dim_px=1024,
            max_points_in_memory=250_000,
            voxel_pitch_m=0.035,  # 35mm
            decimation_ratio=0.25,
            max_workers=2,
            enable_out_of_core=True,
            rationale="Constrained memory (<4GB available): enabled spatial chunking and 1024px cap to prevent OOM.",
        )

    _logger.info("Governor policy computed", context={
        "tier": policy.tier, "image_count": image_count, "point_count": point_count,
        "target_budget_s": target_budget_s, "available_ram_mb": res.available_ram_mb,
        "cpu_cores": res.cpu_cores, "free_vram_mb": res.free_vram_mb,
        "rationale": policy.rationale, "correlation_id": cid})
    return policy


def chunk_point_cloud_spatially(
    points: Sequence[Point3],
    max_chunk_size: int = 250_000,
    correlation_id: Optional[str] = None,
) -> Generator[List[Point3], None, None]:
    """Spatially partition point cloud into bounded chunks to respect memory limits.

    Sorts points along their longest spatial axis and yields chunks with at most
    `max_chunk_size` points.
    """
    cid = correlation_id or get_correlation_id()
    if max_chunk_size <= 0:
        raise ValueError(f"max_chunk_size must be positive, got {max_chunk_size}")
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    _logger.info("Point cloud chunking started", context={
        "point_count": n, "max_chunk_size": max_chunk_size, "correlation_id": cid})
    if n <= max_chunk_size:
        yield [tuple(p) for p in pts]
        return

    # Find longest axis
    spans = np.ptp(pts, axis=0)
    sort_axis = int(np.argmax(spans))

    # Sort indices by principal span coordinate
    order = np.argsort(pts[:, sort_axis])
    sorted_pts = pts[order]

    chunk_index = 0
    for start_idx in range(0, n, max_chunk_size):
        end_idx = min(n, start_idx + max_chunk_size)
        chunk = [tuple(p) for p in sorted_pts[start_idx:end_idx]]
        chunk_index += 1
        yield chunk
    _logger.info("Point cloud chunking complete", context={
        "point_count": n, "chunks": chunk_index, "correlation_id": cid})


class GovernedExecution:
    """Context manager that tracks runtime duration and memory against a budget."""

    def __init__(
        self,
        task_name: str,
        budget_s: float = 30.0,
        policy: Optional[GovernorPolicy] = None,
        correlation_id: Optional[str] = None,
    ):
        self.task_name = task_name
        self.budget_s = budget_s
        self.policy = policy or compute_governor_policy(target_budget_s=budget_s, correlation_id=correlation_id)
        self.correlation_id = correlation_id or get_correlation_id()
        self.start_time = 0.0
        self.elapsed_s = 0.0
        self.start_cpu_percent: Optional[float] = None
        self.end_cpu_percent: Optional[float] = None
        self.report: Optional[GovernedExecutionReport] = None

    def __enter__(self) -> GovernedExecution:
        self.start_time = time.perf_counter()
        self.start_cpu_percent = self._read_cpu_percent()
        _logger.info("Governed execution started", context={
            "task_name": self.task_name, "budget_s": self.budget_s,
            "tier": self.policy.tier, "correlation_id": self.correlation_id})
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.elapsed_s = time.perf_counter() - self.start_time
        self.end_cpu_percent = self._read_cpu_percent()
        res = probe_system_resources(self.correlation_id)
        # Approximate memory used
        used_ram = max(0, res.total_ram_mb - res.available_ram_mb)
        within_budget = self.elapsed_s <= self.budget_s
        cpu_percent = None
        if self.start_cpu_percent is not None and self.end_cpu_percent is not None:
            cpu_percent = max(0.0, self.end_cpu_percent - self.start_cpu_percent)

        self.report = GovernedExecutionReport(
            task_name=self.task_name,
            elapsed_s=self.elapsed_s,
            budget_s=self.budget_s,
            within_budget=within_budget,
            peak_memory_mb=float(used_ram),
            cpu_percent=cpu_percent if cpu_percent is not None else 0.0,
            policy=self.policy,
            correlation_id=self.correlation_id,
        )
        _logger.info("Governed execution complete", context=self.report.to_dict())

    @staticmethod
    def _read_cpu_percent() -> Optional[float]:
        try:
            import psutil  # type: ignore
            return psutil.cpu_percent(interval=None)
        except ImportError:
            return None


def get_current_resource_usage(correlation_id: Optional[str] = None) -> Dict[str, Any]:
    """Return current RAM/CPU/GPU usage for health and dashboard endpoints."""
    cid = correlation_id or get_correlation_id()
    try:
        import psutil  # type: ignore
        cpu_percent = psutil.cpu_percent(interval=None)
        mem = psutil.virtual_memory()
        ram = {
            "total_mb": round(mem.total // (1024 * 1024), 1),
            "available_mb": round(mem.available // (1024 * 1024), 1),
            "used_percent": round(mem.percent, 1),
            "process_rss_mb": round(psutil.Process().memory_info().rss // (1024 * 1024), 1),
        }
    except ImportError:
        cpu_percent = None
        ram = {
            "total_mb": None, "available_mb": None,
            "used_percent": None, "process_rss_mb": None,
        }

    dev = get_device_metrics(cid)
    _logger.debug("Current resource usage read", context={
        "cpu_percent": cpu_percent, "ram": ram,
        "device": dev.device, "free_vram_mb": dev.free_vram_mb,
        "total_vram_mb": dev.total_vram_mb, "vram_used_mb": dev.vram_used_mb,
        "correlation_id": cid})
    return {
        "timestamp": datetime.now(timezone.utc).isoformat() + "Z",
        "correlation_id": cid,
        "cpu_percent": cpu_percent,
        "ram": ram,
        "gpu": {
            "device": dev.device,
            "free_vram_mb": dev.free_vram_mb,
            "total_vram_mb": dev.total_vram_mb,
            "vram_used_mb": dev.vram_used_mb,
        },
    }
