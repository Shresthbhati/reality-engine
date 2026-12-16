"""Where specialist engines plug into the RERES refinement loop.

The platform owns the loop, its budget and the commit rules; a specialist (detector, SAM, association) owns what one kind of
refinement task actually does. An engine is ``engine(task, world) -> bool | None`` with the executor contract of
``AutonomousCorrectionLoop.run_refinement_loop``: True = changed the world, False = tried and changed nothing, None = could not
run. Nothing is registered by default, so ``redetect_crop`` and ``segment`` are reported unavailable until someone registers a
real engine; the loop never fakes them.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from engine.hardware.model_pool import ModelPool, ResourceUnavailable
from engine.quality.autonomous_correction_loop import (
    RefinementKind,
    RefinementTask,
    builtin_refinement_executor,
)

Engine = Callable[[RefinementTask, Any], "bool | None"]  # the second argument is the WorldIR being refined


@dataclass(frozen=True)
class RegisteredEngine:
    fn: Engine
    model_name: str | None = None
    vram_mb: float | None = None
    unload: Callable[[], None] | None = None
    license: str | None = None
    code_license: str | None = None
    checkpoint_license: str | None = None
    weight_available: bool | None = None
    hardware_supported: bool | None = None
    unavailable_reason: str | None = None


class _EngineSlot:
    def __init__(self, unload_fn: Callable[[], None] | None) -> None:
        self._unload = unload_fn

    def unload(self) -> None:
        if self._unload is not None:
            self._unload()


_ENGINES: dict[RefinementKind, RegisteredEngine] = {}
_DEFAULT_POOL = ModelPool()


def register_engine(
    kind: RefinementKind,
    engine: Engine,
    *,
    model_name: str | None = None,
    vram_mb: float | None = None,
    unload: Callable[[], None] | None = None,
    license: str | None = None,
    code_license: str | None = None,
    checkpoint_license: str | None = None,
    weight_available: bool | None = None,
    hardware_supported: bool | None = None,
    unavailable_reason: str | None = None,
) -> None:
    """Register (or replace) the engine that runs ``kind`` tasks, with optional VRAM footprint."""
    if vram_mb is not None and vram_mb <= 0:
        raise ValueError("vram_mb must be positive")
    _ENGINES[RefinementKind(kind)] = RegisteredEngine(
        fn=engine,
        model_name=model_name,
        vram_mb=float(vram_mb) if vram_mb is not None else None,
        unload=unload,
        license=license,
        code_license=code_license or license,
        checkpoint_license=checkpoint_license or license,
        weight_available=weight_available,
        hardware_supported=hardware_supported,
        unavailable_reason=unavailable_reason,
    )


def unregister_engine(kind: RefinementKind) -> None:
    _ENGINES.pop(RefinementKind(kind), None)


def registered_kinds() -> list[str]:
    return sorted(k.value for k in _ENGINES)


def engine_diagnostics() -> dict[str, dict[str, object]]:
    """Return license, weight availability, hardware support, and VRAM metadata for each registered engine."""
    from engine.hardware.model_pool import MEASURED_VRAM_MB

    out: dict[str, dict[str, object]] = {}
    for kind in sorted(_ENGINES, key=lambda k: k.value):
        entry = _ENGINES[kind]
        vram = entry.vram_mb if entry.vram_mb is not None else (
            MEASURED_VRAM_MB.get(entry.model_name) if entry.model_name else None
        )
        out[kind.value] = {
            "model_name": entry.model_name,
            "vram_mb": vram,
            "license": entry.license,
            "code_license": entry.code_license,
            "checkpoint_license": entry.checkpoint_license,
            "weight_available": entry.weight_available,
            "hardware_supported": entry.hardware_supported,
            "unavailable_reason": entry.unavailable_reason,
        }
    return out


def make_pool_aware_executor(pool: ModelPool | None = None) -> Engine:
    """Return an executor that gates GPU-backed specialist engines through ``ModelPool``."""
    active_pool = pool if pool is not None else _DEFAULT_POOL

    def _execute(task: RefinementTask, world) -> bool | None:
        entry = _ENGINES.get(task.kind)
        if entry is None:
            return builtin_refinement_executor(task, world)
        if entry.model_name is None and entry.vram_mb is None:
            return entry.fn(task, world)
        slot_name = entry.model_name or task.kind.value
        try:
            with active_pool.acquire(slot_name, lambda _n: _EngineSlot(entry.unload), vram_mb=entry.vram_mb):
                return entry.fn(task, world)
        except ResourceUnavailable:
            return None

    return _execute


def registered_executor(task: RefinementTask, world):
    """Registered engine for the task's kind (VRAM-gated if declared), else the built-in executor."""
    return make_pool_aware_executor(_DEFAULT_POOL)(task, world)
