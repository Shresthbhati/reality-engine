"""Per-world leases and fencing tokens, so a paused ("zombie") process cannot move HEAD after it lost its right to.

`LeaseManager` hands out per-world, strictly monotonic integer tokens (persisted before they are returned, so a crash
and reopen never reissues one). Holding a token is an exclusive, expiring lease: a second owner is refused
(`LeaseHeldError`) until the first one releases or its lease expires. Time comes from an injected clock.

LATER WIRING CONTRACT (not done here; it needs apps/api/worldstore_service.py, which another lane shares):
  * ``begin_adoption`` acquires ``LeaseManager.acquire(world_id, owner.key, ttl)`` and stores {owner, lease} in the
    intent; ``commit_version`` passes ``fence_token = lease.token`` down to the HEAD move.
  * the HEAD move is the existing ONE conditional UPDATE; it gains one predicate and one value:
        UPDATE worlds SET current_version_id=:vid, max_fence_token=:token
         WHERE id=:world AND <existing head predicate> AND :token >= max_fence_token
    (``worlds.max_fence_token`` is one new INTEGER NOT NULL DEFAULT 0 column). rowcount 0 is disambiguated with
    `fence_admits(token, current max_fence_token)` -> `StaleFenceError` (409) vs the existing ConcurrentModification.
  * recovery calls ``LeaseManager.revoke(world_id, token)`` before it quarantines an expired adopter's version, so
    the zombie's token is now below the fence and its late HEAD move is refused.
Cross-process safety here is an OS lock per world (msvcrt on Windows, fcntl elsewhere); the posix branch is untested.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote

from adoption.atomic.intent_log import Lease, atomic_write_text
from adoption.errors import AdoptionError

if os.name == "nt":
    import msvcrt
else:  # pragma: no cover - posix branch is not exercised on the Windows dev machine
    import fcntl


class LeaseError(AdoptionError):
    code = "lease_error"
    http_status = 409


class StaleFenceError(LeaseError):
    """The token is lower than the highest one issued for the world: its holder lost the right to write."""

    code = "stale_fence"


class LeaseHeldError(LeaseError):
    code = "lease_held"


class LeaseExpiredError(LeaseError):
    code = "lease_expired"


def fence_admits(token: int | None, highest_seen: int) -> bool:
    """The pure fence rule: a writer is admitted iff its token is not below the highest seen. An unfenced writer
    (``None``) is admitted only while no token has ever been issued for the world."""
    return highest_seen == 0 if token is None else token >= highest_seen


class FenceGuard:
    def __init__(self, highest_seen: Callable[[str], int]) -> None:
        self._highest = highest_seen

    def check(self, world_id: str, token: int | None) -> None:
        highest = self._highest(world_id)
        if not fence_admits(token, highest):
            raise StaleFenceError(f"fence token {token} for {world_id} is below the highest seen ({highest})")


class LeaseManager:
    def __init__(self, directory: Path | str, clock: Callable[[], float] = time.time, *, fsync: bool = True) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._clock, self._fsync = clock, fsync
        self._guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}

    @contextmanager
    def _txn(self, world_id: str) -> Iterator[Path]:
        name = quote(world_id, safe="")
        with self._guard:
            tlock = self._locks.setdefault(name, threading.Lock())
        with tlock, open(self.dir / f"{name}.lock", "a+b") as lf:
            deadline = time.monotonic() + 10
            while True:
                try:
                    if os.name == "nt":
                        lf.seek(0)
                        msvcrt.locking(lf.fileno(), msvcrt.LK_NBLCK, 1)
                    else:  # pragma: no cover
                        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise LeaseError(f"timed out locking the lease state of {world_id}") from None
                    time.sleep(0.002)
            try:
                yield self.dir / f"{name}.lease.json"
            finally:
                if os.name == "nt":
                    lf.seek(0)
                    msvcrt.locking(lf.fileno(), msvcrt.LK_UNLCK, 1)
                else:  # pragma: no cover
                    fcntl.flock(lf, fcntl.LOCK_UN)

    @staticmethod
    def _read(path: Path) -> dict[str, Any]:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"max_token": 0, "holder": None}

    def _write(self, path: Path, state: dict[str, Any]) -> None:
        atomic_write_text(path, json.dumps(state, sort_keys=True), fsync=self._fsync)

    def acquire(self, world_id: str, owner: str, ttl: float) -> Lease:
        now = self._clock()
        with self._txn(world_id) as path:
            st = self._read(path)
            h = st["holder"]
            if h and h["owner"] != owner and h["expires_at"] > now:
                raise LeaseHeldError(f"{world_id} is leased to {h['owner']} until {h['expires_at']}")
            token = st["max_token"] + 1
            lease = Lease(token, now + ttl)
            self._write(path, {"max_token": token,
                               "holder": {"owner": owner, "token": token, "expires_at": lease.expires_at}})
            return lease

    def renew(self, world_id: str, token: int, ttl: float) -> Lease:
        """Extend a lease that is still live. An expired lease cannot be renewed (recovery may already have acted on
        that expiry): the holder must `acquire` again and thereby fence out whatever it left behind."""
        now = self._clock()
        with self._txn(world_id) as path:
            st = self._read(path)
            h = st["holder"]
            if not h or h["token"] != token:
                if token < st["max_token"]:
                    raise StaleFenceError(f"token {token} was superseded by {st['max_token']}")
                raise LeaseExpiredError(f"no lease {token} held on {world_id}")
            if h["expires_at"] <= now:
                raise LeaseExpiredError(f"lease {token} on {world_id} expired")
            h["expires_at"] = now + ttl
            self._write(path, st)
            return Lease(token, h["expires_at"])

    def release(self, world_id: str, token: int) -> bool:
        with self._txn(world_id) as path:
            st = self._read(path)
            if st["holder"] and st["holder"]["token"] == token:
                st["holder"] = None
                self._write(path, st)
                return True
            return False

    def revoke(self, world_id: str, token: int) -> int:
        """Fence out `token` (recovery, before it quarantines that holder's version). A no-op when a newer token
        already exists: that token is stale and its current holder must not be disturbed. Returns the highest token."""
        with self._txn(world_id) as path:
            st = self._read(path)
            if st["max_token"] == token:
                st["max_token"] += 1
                st["holder"] = None
                self._write(path, st)
            return st["max_token"]

    def highest_seen(self, world_id: str) -> int:
        with self._txn(world_id) as path:
            return int(self._read(path)["max_token"])

    def is_live(self, world_id: str, who: str | int) -> bool:
        """Is `who` (an owner key, or a token) the holder of an unexpired lease on the world?"""
        with self._txn(world_id) as path:
            h = self._read(path)["holder"]
        field = "owner" if isinstance(who, str) else "token"
        return bool(h and h[field] == who and h["expires_at"] > self._clock())
