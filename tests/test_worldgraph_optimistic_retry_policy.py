"""RetryPolicy: deterministic schedule, deadline, and the retryable/fatal classification table."""

from __future__ import annotations

import pytest

from adoption.errors import MissingBaseVersionError, StaleProposalError
from worldgraph.optimistic import Conflict, RebaseConflict
from worldgraph.retry_policy import HeadMovedError, RetryPolicy, TransientError, classify


class FakeConcurrentModification(RuntimeError):
    """Shape of apps.api.worldstore_service.ConcurrentModificationError (checked for real in the integration test)."""

    def __init__(self):
        self.expected_parent, self.current_head, self.orphan_version_id = "a", "b", "c"
        super().__init__("moved")


class OperationalError(Exception):  # sqlalchemy / sqlite3 name; classify matches by name, not import
    pass


def test_schedule_is_deterministic_full_jitter_with_cap():
    p = RetryPolicy(max_attempts=9, base_delay=0.01, max_delay=0.05, rng=lambda: 0.5)
    assert [round(p.backoff(n), 6) for n in range(1, 6)] == [0.005, 0.01, 0.02, 0.025, 0.025]
    assert RetryPolicy(base_delay=0.01, max_delay=0.05, rng=lambda: 0.0).backoff(4) == 0.0   # full jitter: down to 0
    assert RetryPolicy(base_delay=0.01, max_delay=0.05, rng=lambda: 1.0).backoff(4) == 0.05  # ... up to the cap
    assert RetryPolicy(rng=lambda: 1.0).backoff(100_000) == RetryPolicy().max_delay          # no overflow


def test_max_attempts_and_deadline_are_respected():
    now = [100.0]
    p = RetryPolicy(max_attempts=3, deadline=1.0, clock=lambda: now[0])
    assert p.exhausted(1, 100.0, 0.1) is None
    assert p.exhausted(3, 100.0, 0.1) == "max_attempts"
    now[0] = 100.95
    assert p.exhausted(1, 100.0, 0.1) == "deadline"          # 0.95 elapsed + 0.1 sleep would pass the deadline
    now[0] = 100.5
    assert p.exhausted(2, 100.0, 0.1) is None
    assert RetryPolicy(deadline=None, clock=lambda: 1e9).exhausted(1, 0.0, 9e9) is None


@pytest.mark.parametrize("bad", [dict(max_attempts=0), dict(base_delay=-1), dict(max_delay=-1)])
def test_invalid_policy_is_rejected(bad):
    with pytest.raises(ValueError):
        RetryPolicy(**bad)


def _locked():
    return OperationalError("database is locked")


@pytest.mark.parametrize(
    "exc, kind",
    [
        (HeadMovedError("moved"), "head_moved"),
        (FakeConcurrentModification(), "head_moved"),
        (TransientError("timeout"), "transient"),
        (TimeoutError(), "transient"),
        (_locked(), "transient"),
        (OperationalError("no such table: worlds"), "fatal"),
        (ValueError("validation"), "fatal"),
        (PermissionError("tenant mismatch"), "fatal"),
        (StaleProposalError("stale"), "fatal"),
        (MissingBaseVersionError("428"), "fatal"),
        (RebaseConflict(Conflict("same field"), "a", "b", 1), "fatal"),
        (RuntimeError("hash mismatch: tampered"), "fatal"),
    ],
)
def test_classify_table(exc, kind):
    assert classify(exc) == kind
