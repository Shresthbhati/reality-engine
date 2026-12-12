"""Leases and fencing tokens: monotonic per world, expiring by clock, crash-safe, and a zombie cannot write."""

from __future__ import annotations

import threading

import pytest

from adoption.atomic import (
    FenceGuard,
    LeaseExpiredError,
    LeaseHeldError,
    LeaseManager,
    StaleFenceError,
    fence_admits,
)
from adoption.errors import AdoptionError, http_status_for


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture()
def mgr(tmp_path):
    clock = Clock()
    return LeaseManager(tmp_path / "leases", clock, fsync=False), clock


def test_tokens_are_strictly_monotonic_across_eight_threads_and_independent_per_world(mgr):
    m, _ = mgr
    got: dict[str, list[int]] = {"wld_a": [], "wld_b": []}
    lock = threading.Lock()

    def worker(n):
        for i in range(50):
            world = "wld_a" if (n + i) % 2 == 0 else "wld_b"
            while True:
                try:
                    lease = m.acquire(world, f"owner-{n}", ttl=60)
                    break
                except LeaseHeldError:
                    continue
            with lock:
                got[world].append(lease.token)
            m.release(world, lease.token)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    for world, toks in got.items():
        assert len(toks) == 200
        assert sorted(toks) == list(range(1, 201)), f"{world}: duplicate or skipped token"
        assert m.highest_seen(world) == 200
    assert toks == sorted(toks), "tokens recorded in issue order never decrease"


def test_the_lease_is_exclusive_until_it_is_released_or_expires(mgr):
    m, clock = mgr
    a = m.acquire("w", "A", ttl=10)
    with pytest.raises(LeaseHeldError) as ei:
        m.acquire("w", "B", ttl=10)
    assert ei.value.http_status == 409 and http_status_for(ei.value) == 409
    assert m.is_live("w", "A") and m.is_live("w", a.token) and not m.is_live("w", "B")
    assert m.acquire("w", "A", ttl=10).token == a.token + 1, "the same owner re-acquiring supersedes itself"
    assert m.release("w", a.token) is False, "a superseded token cannot release the new lease"
    clock.t += 11
    assert not m.is_live("w", "A")
    assert m.acquire("w", "B", ttl=10).token == a.token + 2


def test_expiry_renew_and_release_semantics(mgr):
    m, clock = mgr
    a = m.acquire("w", "A", ttl=10)
    clock.t += 6
    renewed = m.renew("w", a.token, ttl=10)
    assert renewed.token == a.token and renewed.expires_at == clock.t + 10
    clock.t += 9
    assert m.is_live("w", "A"), "the renewal pushed the expiry out"
    clock.t += 2
    assert not m.is_live("w", "A")
    with pytest.raises(LeaseExpiredError):
        m.renew("w", a.token, ttl=10)                          # an expired lease must be re-acquired, not revived
    b = m.acquire("w", "B", ttl=10)
    with pytest.raises(StaleFenceError):
        m.renew("w", a.token, ttl=10)
    assert m.release("w", b.token) is True and m.release("w", b.token) is False
    assert not m.is_live("w", "B")
    with pytest.raises(LeaseExpiredError):
        m.renew("w", b.token, ttl=10)
    assert m.acquire("w", "C", ttl=1).token == b.token + 1, "release never rewinds the counter"


def test_zombie_scenario_the_holder_that_lost_its_lease_is_fenced(mgr):
    m, clock = mgr
    guard = FenceGuard(m.highest_seen)
    a = m.acquire("w", "A", ttl=10)
    guard.check("w", a.token)                                  # A is fine while it is the newest
    clock.t += 30                                              # A is paused (GC, SIGSTOP, VM freeze); lease expires
    b = m.acquire("w", "B", ttl=10)
    assert b.token > a.token
    with pytest.raises(StaleFenceError) as ei:
        guard.check("w", a.token)                              # A wakes up and tries to move HEAD
    assert ei.value.http_status == 409 and ei.value.code == "stale_fence"
    guard.check("w", b.token)


def test_recovery_revoke_fences_the_expired_holder_even_if_nobody_else_acquired(mgr):
    m, clock = mgr
    guard = FenceGuard(m.highest_seen)
    a = m.acquire("w", "A", ttl=10)
    clock.t += 30
    guard.check("w", a.token)                                  # nothing fenced it yet: the gap revoke closes
    fresh = m.revoke("w", a.token)
    assert fresh > a.token
    with pytest.raises(StaleFenceError):
        guard.check("w", a.token)
    assert not m.is_live("w", "A")
    assert m.acquire("w", "B", ttl=10).token == fresh + 1


def test_revoking_a_token_that_is_already_stale_leaves_the_current_holder_alone(mgr):
    m, clock = mgr
    a = m.acquire("w", "A", ttl=10)
    clock.t += 30
    b = m.acquire("w", "B", ttl=60)
    assert m.revoke("w", a.token) == b.token and m.is_live("w", "B")


def test_the_pure_fence_rule():
    assert fence_admits(5, 5) and fence_admits(6, 5) and not fence_admits(4, 5)
    assert fence_admits(None, 0), "no fencing in use for this world yet"
    assert not fence_admits(None, 1), "an unfenced writer is refused once tokens are in use"
    assert issubclass(StaleFenceError, AdoptionError)


def test_state_survives_a_crash_and_reopen(tmp_path):
    clock = Clock()
    m1 = LeaseManager(tmp_path / "l", clock, fsync=False)
    toks = [m1.acquire("wld/x", "A", ttl=5).token]
    clock.t += 10
    toks.append(m1.acquire("wld/x", "B", ttl=5).token)
    m2 = LeaseManager(tmp_path / "l", clock, fsync=False)       # the process died; a new one opens the directory
    assert m2.highest_seen("wld/x") == toks[-1]
    clock.t += 10
    assert m2.acquire("wld/x", "C", ttl=5).token == toks[-1] + 1
    assert m2.highest_seen("never-seen") == 0
