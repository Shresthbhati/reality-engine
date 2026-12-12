"""Adoption quotas: pure checks plus an injectable-clock rolling window. No env magic: limits live in
``QuotaPolicy`` (defaults below) and are overridden by passing an explicit policy.

Boundary rule: a value AT the limit is allowed, limit + 1 is refused. Errors name the limit and the caller's own
observed value only, never another tenant's data. Status mapping follows ``adoption.errors`` (422 for a request
that is too large, 429 for exhausted rate/capacity), defined locally.

Concurrency: ``QuotaEnforcer`` is thread-safe in-process only (state is per-process memory and lost on restart);
a shared store is a later slice. ``open_in_world`` must come from the proposal store, the source of truth.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any

from adoption.errors import AdoptionError


@dataclass(frozen=True)
class QuotaPolicy:
    #: A reviewer can meaningfully triage ~20 pending proposals per world; more is a runaway client.
    max_open_proposals_per_world: int = 20
    #: Each proposal costs a registration run plus a stored candidate world; 200/hour/tenant bounds that cost.
    max_proposals_per_tenant_window: int = 200
    window_s: float = 3600.0
    #: Matches the largest scenes the matcher handles (KD-tree) without multi-second proposal builds.
    max_candidate_entities: int = 5000
    #: Candidate world is stored inline as JSON; 8 MiB keeps one proposal file bounded and fast to load.
    max_payload_bytes: int = 8 * 1024 * 1024
    #: One resolution per conflicting/uncertain entity; bounded by entities but kept lower to cap commit time.
    max_resolutions_per_commit: int = 1000

    def __post_init__(self) -> None:
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
                raise ValueError(f"{f.name} must be a positive number")


DEFAULT_POLICY = QuotaPolicy()


class QuotaExceeded(AdoptionError):
    code = "quota_exceeded"
    http_status = 422

    def __init__(self, limit_name: str, limit: float, observed: float, retry_after_s: float | None = None) -> None:
        super().__init__(f"quota exceeded: {limit_name} limit is {limit:g}, observed {observed:g}")
        self.limit_name, self.limit, self.observed, self.retry_after_s = limit_name, limit, observed, retry_after_s


class RateQuotaExceeded(QuotaExceeded):
    """Capacity/rate exhaustion: the client may retry later (429)."""

    code = "quota_rate_exceeded"
    http_status = 429


def serialized_size(obj: Any) -> int:
    """UTF-8 byte length of the compact JSON form (what a proposal file costs). Unserialisable -> 422."""
    try:
        return len(json.dumps(obj, separators=(",", ":"), default=str).encode("utf-8"))
    except (TypeError, ValueError, RecursionError):
        raise QuotaExceeded("serializable_payload", 0, 0) from None


class QuotaEnforcer:
    def __init__(self, policy: QuotaPolicy = DEFAULT_POLICY, clock: Callable[[], float] = time.monotonic) -> None:
        self.policy = policy
        self._clock = clock
        self._lock = threading.Lock()
        self._stamps: dict[str, deque[float]] = {}

    def check_size(self, *, candidate_entities: int, payload_bytes: int) -> None:
        p = self.policy
        if candidate_entities > p.max_candidate_entities:
            raise QuotaExceeded("max_candidate_entities", p.max_candidate_entities, candidate_entities)
        if payload_bytes > p.max_payload_bytes:
            raise QuotaExceeded("max_payload_bytes", p.max_payload_bytes, payload_bytes)

    def check_resolutions(self, count: int) -> None:
        if count > self.policy.max_resolutions_per_commit:
            raise QuotaExceeded("max_resolutions_per_commit", self.policy.max_resolutions_per_commit, count)

    def _recent(self, tenant_id: str) -> deque[float]:
        q = self._stamps.setdefault(tenant_id, deque())
        cutoff = self._clock() - self.policy.window_s
        while q and q[0] <= cutoff:
            q.popleft()
        return q

    def admit_proposal(
        self, tenant_id: str, *, open_in_world: int, candidate_entities: int, payload_bytes: int
    ) -> None:
        """Check every proposal limit, then (only if all pass) count it against the tenant's rolling window."""
        p = self.policy
        self.check_size(candidate_entities=candidate_entities, payload_bytes=payload_bytes)
        if open_in_world + 1 > p.max_open_proposals_per_world:
            raise RateQuotaExceeded("max_open_proposals_per_world", p.max_open_proposals_per_world, open_in_world + 1)
        with self._lock:
            q = self._recent(tenant_id)
            if len(q) + 1 > p.max_proposals_per_tenant_window:
                raise RateQuotaExceeded(
                    "max_proposals_per_tenant_window", p.max_proposals_per_tenant_window, len(q) + 1,
                    retry_after_s=max(0.0, q[0] + p.window_s - self._clock()),
                )
            q.append(self._clock())
            if len(self._stamps) > 1024:  # bound memory: forget tenants whose window has fully expired
                for t in [t for t in self._stamps if t != tenant_id and not self._recent(t)]:
                    del self._stamps[t]
