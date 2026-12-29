"""Engine admission gate: decides whether an engine may be used in the production path.

An engine is admitted when all of:
  1. an adapter exists for it (integration is "adapter" or "wired", not "registry-only"),
  2. its licence is commercial-cleared, or developer mode is on,
  3. its master-registry status is at least "adapter".

No silent provider substitution: a non-admitted engine is refused, never swapped for another.
"""

from __future__ import annotations

import os
from typing import Optional

from engine.multiengine.master_registry import ORDER, _key, statuses as _master_statuses
from engine.multiengine.registry import EngineRegistry, RegistryError, default_registry


def is_engine_admitted(
    engine_id: str,
    *,
    dev_mode: Optional[bool] = None,
    reg: Optional[EngineRegistry] = None,
) -> bool:
    """Return True when ``engine_id`` is admitted to the production path.

    Conditions (all required):
      - an adapter exists (integration is "adapter" or "wired", not "registry-only")
      - the engine's licence is commercial_ok, or dev_mode is True
      - master registry status is at least "adapter"

    Parameters
    ----------
    engine_id:
        The engine id to check.
    dev_mode:
        Override for the REALITY_DEV_MODE environment check. Defaults to reading the env.
    reg:
        Registry to query. Defaults to ``default_registry()``.
    """
    if dev_mode is None:
        dev_mode = os.environ.get("REALITY_DEV_MODE") == "1"

    registry = reg if reg is not None else default_registry()
    try:
        spec = registry.get(engine_id)
    except RegistryError:
        return False

    # 1. adapter exists
    if spec.integration == "registry-only":
        return False

    # 2. licence: commercial_ok or dev mode
    if spec.commercial_ok is not True and not dev_mode:
        return False

    # 3. status at least "adapter"
    master = _master_statuses()
    status = master.get(_key(spec.name), "listed")
    if status not in ORDER or ORDER.index(status) < ORDER.index("adapter"):
        return False

    return True


def admission_reasons(
    engine_id: str,
    *,
    dev_mode: Optional[bool] = None,
    reg: Optional[EngineRegistry] = None,
) -> list[str]:
    """Human-readable reasons why ``engine_id`` is not admitted, empty when admitted."""
    reasons: list[str] = []
    if dev_mode is None:
        dev_mode = os.environ.get("REALITY_DEV_MODE") == "1"

    registry = reg if reg is not None else default_registry()
    try:
        spec = registry.get(engine_id)
    except RegistryError:
        return [f"unknown engine {engine_id!r}"]

    if spec.integration == "registry-only":
        reasons.append(f"no adapter for {engine_id!r} (integration={spec.integration!r})")
    if spec.commercial_ok is not True and not dev_mode:
        reasons.append(
            f"licence not commercial-cleared (commercial_ok={spec.commercial_ok}, dev_mode={dev_mode})"
        )
    master = _master_statuses()
    status = master.get(_key(spec.name), "listed")
    if status not in ORDER or ORDER.index(status) < ORDER.index("adapter"):
        reasons.append(f"status {status!r} below required 'adapter'")
    return reasons
