"""Retry policy for optimistic writers: bounded attempts, full-jitter exponential backoff, deadline.

Pure: the clock, sleep and rng are injected, so schedules are deterministic in tests. Retry applies only to
errors classified ``head_moved`` (a conditional update lost the race, nothing committed) or ``transient``
(momentary failure, outcome possibly unknown). Everything else -- validation, tenant, tamper, contract -- is
``fatal`` and is never retried.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

Kind = Literal["head_moved", "transient", "fatal"]


class HeadMovedError(Exception):
    """HEAD moved between the writer's read and its conditional update; nothing was committed."""


class TransientError(Exception):
    """A momentary failure (lock timeout, dropped connection). The outcome of the write may be unknown."""


class RetryExhausted(RuntimeError):
    """The attempt budget or the deadline ran out while the failure was still retryable."""

    def __init__(self, reason: str, attempts: int, last: BaseException) -> None:
        self.reason, self.attempts, self.last = reason, attempts, last
        super().__init__(f"retry exhausted ({reason}) after {attempts} attempt(s): {last!r}")


def classify(exc: BaseException) -> Kind:
    # Duck-typed so the store's own ConcurrentModificationError (expected_parent/current_head) counts as a
    # moved HEAD without this module importing the store.
    if isinstance(exc, HeadMovedError) or (hasattr(exc, "expected_parent") and hasattr(exc, "current_head")):
        return "head_moved"
    if isinstance(exc, (TransientError, TimeoutError)):
        return "transient"
    if type(exc).__name__ == "OperationalError" and "locked" in str(exc).lower():
        return "transient"
    return "fatal"


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 8
    base_delay: float = 0.005
    max_delay: float = 0.25
    deadline: float | None = None  # seconds from the first attempt
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], object] = asyncio.sleep  # may return an awaitable; the writer awaits it
    rng: Callable[[], float] = random.random

    def __post_init__(self) -> None:
        if self.max_attempts < 1 or self.base_delay < 0 or self.max_delay < 0:
            raise ValueError("max_attempts must be >= 1 and delays must be >= 0")

    def backoff(self, attempt: int) -> float:
        """Full jitter: uniform in [0, min(max_delay, base * 2**(attempt-1))]; ``attempt`` is 1-based."""
        return self.rng() * min(self.max_delay, self.base_delay * 2 ** min(attempt - 1, 62))

    def exhausted(self, attempts_made: int, started: float, next_delay: float) -> str | None:
        """Why one more attempt is not allowed, or None."""
        if attempts_made >= self.max_attempts:
            return "max_attempts"
        if self.deadline is not None and (self.clock() - started) + next_delay > self.deadline:
            return "deadline"
        return None
