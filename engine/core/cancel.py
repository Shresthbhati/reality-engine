"""Cooperative cancellation primitives shared by the stage runner, the pipeline and the reconstruction process layer.

The runner binds one ``threading.Event`` per stage ATTEMPT to the thread that runs the stage (``bind_cancel``). Anything on that
thread -- the ladder, a host segment, a per-view loop, an owned subprocess wait -- observes it through ``current_cancel()`` /
``checkpoint()`` without being handed a context. A retry is a new attempt and therefore gets a fresh event.

``StageAbandoned`` derives from ``BaseException`` ON PURPOSE (like ``asyncio.CancelledError``): the pipeline is full of
``except Exception`` fallbacks ("depth backend failed -> skip", "multi-view failed -> single-image bootstrap"). A cancellation
must never be absorbed by one of those, because the fallback would START MORE WORK for a job that has already been abandoned.
"""
from __future__ import annotations

import contextlib
import threading


class StageAbandoned(BaseException):
    """Raised inside an abandoned stage attempt at its next cancellation point. Not an ``Exception``: see the module docstring."""


_bound = threading.local()


def current_cancel() -> threading.Event | None:
    """The cancel event of the stage attempt running on THIS thread (bound by the runner), else None."""
    return getattr(_bound, "event", None)


@contextlib.contextmanager
def bind_cancel(event: threading.Event):
    prev = getattr(_bound, "event", None)
    _bound.event = event
    try:
        yield
    finally:
        _bound.event = prev


def is_cancelled() -> bool:
    ev = getattr(_bound, "event", None)
    return ev is not None and ev.is_set()


def checkpoint(where: str = "") -> None:
    """Raise ``StageAbandoned`` when this thread's stage attempt has been abandoned. Cost: one thread-local read and one flag read
    (~100 ns), so it is safe at the head of any per-view / per-item loop that does real work per iteration."""
    ev = getattr(_bound, "event", None)
    if ev is not None and ev.is_set():
        raise StageAbandoned(f"stage abandoned{(' at ' + where) if where else ''}")
