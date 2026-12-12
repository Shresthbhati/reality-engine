"""OptimisticWriter: the one standard way to commit against a moving HEAD.

    read HEAD -> build candidate from that HEAD -> commit(expect_parent=HEAD)
        HEAD moved?  reload HEAD -> rebase(candidate, old, new) -> commit again
        rebase says semantic conflict?  STOP with RebaseConflict (no blind retry, never an overwrite)

The writer never guesses a merge: ``rebase`` is supplied by the caller (omit it and the candidate is simply
rebuilt from the new HEAD, which is a re-derivation, not a merge). The store is injected as callables, so this
module imports nothing from the store layer. Callables may be sync or async.

Idempotency: with ``idempotency_key`` and ``find_by_key`` a call whose outcome is unknown (commit landed, caller
was told it failed) is detected and returns the earlier result instead of committing twice. Without that guard a
``transient`` failure is NOT retried (it could double-apply), it is raised.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from adoption.errors import AdoptionError
from worldgraph.retry_policy import RetryExhausted, RetryPolicy, classify


@dataclass(frozen=True)
class Conflict:
    """Returned by ``rebase`` when the candidate cannot be carried onto the new HEAD without a human/semantic decision."""

    reason: str
    detail: Mapping[str, Any] = field(default_factory=dict)


class RebaseConflict(AdoptionError):
    code = "rebase_conflict"
    http_status = 409

    def __init__(self, conflict: Conflict, old_head: str | None, new_head: str | None, attempts: int) -> None:
        self.conflict, self.old_head, self.new_head, self.attempts = conflict, old_head, new_head, attempts
        super().__init__(f"rebase conflict ({conflict.reason}) moving from {old_head!r} to {new_head!r}")


@dataclass(frozen=True)
class OptimisticResult:
    version_id: str
    parent: str | None  # the HEAD the winning commit was based on (None when replayed before any attempt)
    attempts: int  # commit() calls made by this call
    rebased: bool
    heads: tuple[str | None, ...]  # every HEAD observed, in order
    replayed: bool = False  # True: an earlier success was found by idempotency key, nothing was committed


async def _call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    out = fn(*args, **kwargs)
    return await out if inspect.isawaitable(out) else out


class OptimisticWriter:
    def __init__(
        self,
        *,
        read_head: Callable[[], Any],
        build: Callable[[str | None], Any],
        commit: Callable[..., Any],
        rebase: Callable[[Any, str | None, str | None], Any] | None = None,
        find_by_key: Callable[[str], Any] | None = None,
        policy: RetryPolicy | None = None,
    ) -> None:
        """``commit(payload, expect_parent, *, idempotency_key=None) -> version_id`` must be a conditional update."""
        self._read_head, self._build, self._commit = read_head, build, commit
        self._rebase, self._find, self.policy = rebase, find_by_key, policy or RetryPolicy()

    def write(self, *, idempotency_key: str | None = None) -> OptimisticResult:
        """Sync entry point. Not callable from a running event loop (use ``awrite``)."""
        return asyncio.run(self.awrite(idempotency_key=idempotency_key))

    async def awrite(self, *, idempotency_key: str | None = None) -> OptimisticResult:
        pol, key = self.policy, idempotency_key
        guard = key is not None and self._find is not None
        if guard and (hit := await _call(self._find, key)) is not None:
            return OptimisticResult(hit, None, 0, False, (), True)

        started = pol.clock()
        based_on = await _call(self._read_head)
        heads = [based_on]
        payload = await _call(self._build, based_on)
        rebased, attempts = False, 0
        while True:
            attempts += 1
            try:
                vid = await _call(self._commit, payload, based_on, idempotency_key=key)
                return OptimisticResult(vid, based_on, attempts, rebased, tuple(heads))
            except Exception as exc:  # noqa: BLE001 -- classified; fatal re-raised untouched
                kind = classify(exc)
                if kind == "fatal" or (kind == "transient" and not guard):
                    raise
                delay = pol.backoff(attempts)
                if (why := pol.exhausted(attempts, started, delay)) is not None:
                    raise RetryExhausted(why, attempts, exc) from exc
                await _call(pol.sleep, delay)
                if kind == "transient" and (hit := await _call(self._find, key)) is not None:
                    return OptimisticResult(hit, based_on, attempts, rebased, tuple(heads), True)
                new_head = await _call(self._read_head)
                if new_head == based_on:  # transient, HEAD unchanged: the same candidate is still valid
                    continue
                heads.append(new_head)
                if self._rebase is None:
                    payload = await _call(self._build, new_head)
                else:
                    out = await _call(self._rebase, payload, based_on, new_head)
                    if isinstance(out, Conflict):
                        raise RebaseConflict(out, based_on, new_head, attempts) from exc
                    payload = out
                based_on, rebased = new_head, True
