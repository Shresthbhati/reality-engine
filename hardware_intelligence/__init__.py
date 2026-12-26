"""Hardware intelligence package."""

from __future__ import annotations

from .hardware_compatibility import CompatibilityResult, HardwareCompatibility
from .hardware_report import hardware_report
from .hardware_scanner import (
    CPUInfo,
    GPUInfo,
    HardwareProfile,
    HardwareScanner,
    MemoryInfo,
    StorageInfo,
    scan_hardware,
)
from .model_capacity_planner import CapacityVerdict, ModelCapacityPlanner

__all__ = [
    "CPUInfo", "GPUInfo", "HardwareProfile", "HardwareScanner", "MemoryInfo",
    "StorageInfo", "scan_hardware", "hardware_report",
    "CompatibilityResult", "HardwareCompatibility",
    "CapacityVerdict", "ModelCapacityPlanner",
]
