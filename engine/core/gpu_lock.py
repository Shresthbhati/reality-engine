"""The machine's one-GPU lock: the folder ``~/.reality_engine/gpu.lock``, made with a plain mkdir (BUILD_SPEC S.2)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from engine.core.device import release_vram

LOCK = Path.home() / ".reality_engine" / "gpu.lock"
WAIT_S = 600.0
POLL_S = 5.0


@contextmanager
def gpu_lock() -> Iterator[None]:
    """Holds the lock for the block, freeing cached VRAM before release. TimeoutError when another run keeps it.

    ponytail: a lock left by a killed process stays until a person removes it; it is never removed here.
    """
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + WAIT_S
    while True:
        try:
            LOCK.mkdir()
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"GPU lock is held: {LOCK}") from None
            time.sleep(POLL_S)
    try:
        yield
    finally:
        try:
            release_vram()
        finally:
            LOCK.rmdir()
