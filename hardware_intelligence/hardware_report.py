"""Hardware report: produces a complete machine capability report."""

from __future__ import annotations

from typing import List

from .hardware_scanner import scan_hardware


def hardware_report() -> str:
    profile = scan_hardware()
    lines: List[str] = []
    lines.append(f"python: {profile.python_version}")
    lines.append(f"cpu: {profile.cpu.architecture} ({profile.cpu.processor})")
    if profile.memory is not None:
        lines.append(f"memory: {profile.memory.total_mb}MB total, {profile.memory.available_mb}MB available")
    if profile.gpu is not None:
        lines.append(f"gpu: {profile.gpu.vendor} {profile.gpu.model} ({profile.gpu.memory_mb}MB)")
    else:
        lines.append("gpu: none detected")
    lines.append(f"backends: {', '.join(profile.detected_backends)}")
    for storage in profile.storage:
        lines.append(f"storage {storage.path}: {storage.free_mb}MB free of {storage.total_mb}MB")
    return "\n".join(lines)
