"""Capacity probes. Every probe is allowed to fail, and a failure is UNKNOWN -- never a padded number.

The kernel itself has no dependency on psutil or a GPU library. RAM comes from psutil when it is installed (it is an
optional ``[resources]`` extra); VRAM is reported only by a caller-supplied probe, because the supported way to ask a
GPU for free memory differs per driver and a wrong answer here silently over-commits the device.
"""

from __future__ import annotations

from collections.abc import Callable

from .types import ResourceSnapshot

VramProbe = Callable[[], tuple[int | None, int | None]]


def probe_ram() -> tuple[int | None, int | None]:
    """(total, available) system RAM in bytes, or (None, None) when it cannot be measured."""
    try:
        import psutil
    except Exception:  # psutil is optional: no measurement is honest, a guess is not
        return None, None
    try:
        mem = psutil.virtual_memory()
    except Exception:
        return None, None
    total = getattr(mem, "total", None)
    available = getattr(mem, "available", None)
    return (total if isinstance(total, int) and total > 0 else None,
            available if isinstance(available, int) and available >= 0 else None)


def probe_snapshot(vram_probe: VramProbe | None = None) -> ResourceSnapshot:
    """Measure what can be measured. Fields with no probe stay None (UNKNOWN), which admission refuses to treat as free.

    `vram_probe` returns (total, available) or (None, None); pass None on a CPU-only host so the snapshot says "no GPU
    measured" instead of "0 bytes of VRAM", which would look like a full device.
    """
    ram_total, ram_available = probe_ram()
    if vram_probe is None:
        return ResourceSnapshot(ram_total=ram_total, ram_available=ram_available)
    try:
        vram_total, vram_available = vram_probe()
    except Exception:
        vram_total, vram_available = None, None
    return ResourceSnapshot(ram_total=ram_total, ram_available=ram_available,
                            vram_total=vram_total, vram_available=vram_available)
