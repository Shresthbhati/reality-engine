"""Hardware intelligence: detects what the machine can run."""

from __future__ import annotations

import os
import platform
import shutil
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class CPUInfo:
    architecture: str
    processor: str
    cores: Optional[int] = None
    threads: Optional[int] = None
    instruction_sets: List[str] = field(default_factory=list)


@dataclass
class GPUInfo:
    vendor: Optional[str] = None
    model: Optional[str] = None
    memory_mb: Optional[int] = None
    compute_capability: Optional[str] = None


@dataclass
class MemoryInfo:
    total_mb: Optional[int] = None
    available_mb: Optional[int] = None
    swap_mb: Optional[int] = None


@dataclass
class StorageInfo:
    path: str
    total_mb: Optional[int] = None
    free_mb: Optional[int] = None
    storage_type: Optional[str] = None


@dataclass
class HardwareProfile:
    cpu: CPUInfo
    gpu: Optional[GPUInfo] = None
    memory: Optional[MemoryInfo] = None
    storage: List[StorageInfo] = field(default_factory=list)
    python_version: Optional[str] = None
    detected_backends: List[str] = field(default_factory=list)


class HardwareScanner:
    """Complete hardware discovery using the standard library where possible."""

    def scan(self) -> HardwareProfile:
        cpu = self._cpu()
        gpu = self._gpu()
        memory = self._memory()
        storage = self._storage()
        backends = self._detect_backends()
        return HardwareProfile(
            cpu=cpu,
            gpu=gpu,
            memory=memory,
            storage=storage,
            python_version=platform.python_version(),
            detected_backends=backends,
        )

    def _cpu(self) -> CPUInfo:
        return CPUInfo(
            architecture=platform.machine(),
            processor=platform.processor() or platform.machine(),
        )

    def _gpu(self) -> Optional[GPUInfo]:
        # Prefer real GPU detection when tooling is present; otherwise absent.
        for tool in ("nvidia-smi", "rocm-smi"):
            if shutil.which(tool):
                return GPUInfo(vendor=tool.split("-")[0])
        return None

    def _memory(self) -> Optional[MemoryInfo]:
        try:  # psutil is optional
            import psutil  # type: ignore
            vm = psutil.virtual_memory()
            swap = psutil.swap_memory()
            return MemoryInfo(
                total_mb=vm.total // (1024 * 1024),
                available_mb=vm.available // (1024 * 1024),
                swap_mb=swap.total // (1024 * 1024),
            )
        except Exception:
            return None

    def _storage(self) -> List[StorageInfo]:
        paths = [os.getcwd(), os.path.expanduser("~"), "/"]
        seen = set()
        out: List[StorageInfo] = []
        for path in paths:
            if path in seen or not os.path.exists(path):
                continue
            seen.add(path)
            try:
                usage = shutil.disk_usage(path)
                out.append(StorageInfo(
                    path=path,
                    total_mb=usage.total // (1024 * 1024),
                    free_mb=usage.free // (1024 * 1024),
                ))
            except Exception:
                continue
        return out

    def _detect_backends(self) -> List[str]:
        backends: List[str] = ["cpu"]
        try:
            import torch  # type: ignore
            if torch.cuda.is_available():
                backends.append("cuda")
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                backends.append("metal")
        except Exception:
            pass
        return backends


def scan_hardware() -> HardwareProfile:
    return HardwareScanner().scan()
