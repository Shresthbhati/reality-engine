"""The machine's one-GPU lock: the folder ``~/.reality_engine/gpu.lock``, made with a plain mkdir (BUILD_SPEC S.2).

Every acquire/release/wait/timeout is logged with a correlation ID and the
queue delay (time spent waiting for the lock) is tracked as a metric so the
operational dashboard can see GPU contention across jobs.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from engine.core.device import release_vram
from engine.core.logging import get_logger, get_correlation_id

_logger = get_logger("engine.core.gpu_lock")

LOCK = Path.home() / ".reality_engine" / "gpu.lock"
WAIT_S = 600.0
POLL_S = 5.0


@contextmanager
def gpu_lock(correlation_id: Optional[str] = None) -> Iterator[None]:
    """Holds the lock for the block, freeing cached VRAM before release. TimeoutError when another run keeps it.

    ponytail: a lock left by a killed process stays until a person removes it; it is never removed here.

    Logs acquire (with queue delay), release, and timeout events. Emits a
    ``gpu_lock_wait_s`` metric on every acquire.
    """
    cid = correlation_id or get_correlation_id()
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + WAIT_S
    waited_s = 0.0
    lock_start = time.monotonic()
    acquired_at = None
    while True:
        try:
            LOCK.mkdir()
            acquired_at = datetime.now(timezone.utc).isoformat() + "Z"
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                _logger.error("GPU lock timeout", context={
                    "lock": str(LOCK), "waited_s": round(waited_s, 1),
                    "timeout_s": WAIT_S, "correlation_id": cid})
                raise TimeoutError(f"GPU lock is held: {LOCK}") from None
            time.sleep(POLL_S)
            waited_s = time.monotonic() - lock_start
    try:
        _logger.info("GPU lock acquired", context={
            "lock": str(LOCK), "waited_s": round(waited_s, 1),
            "acquired_at": acquired_at, "correlation_id": cid})
        # Emit the queue delay as a structured metric
        try:
            _logger.metric("gpu_lock_wait_s", round(waited_s, 3), "seconds",
                           context={"lock": str(LOCK), "correlation_id": cid})
        except Exception:
            pass
        yield
    finally:
        released_at = datetime.now(timezone.utc).isoformat() + "Z"
        held_s = time.monotonic() - lock_start - waited_s
        try:
            release_vram(cid)
        finally:
            LOCK.rmdir()
            _logger.info("GPU lock released", context={
                "lock": str(LOCK), "held_s": round(held_s, 1),
                "released_at": released_at, "correlation_id": cid})
