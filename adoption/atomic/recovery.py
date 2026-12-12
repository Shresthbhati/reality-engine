"""Startup/periodic recovery of adoption intents a process left behind.

Same job and same report family as `worldstore_service.reconcile_adoptions` ({quarantined, cleared, errors}), plus the
two things it cannot do: never touch an adoption whose owner/lease is still live (``waiting``), and refuse to guess
when the evidence is inconsistent (``escalated``). Every store/DB/lease/clock interaction is an injected port.

Write-ahead journalling: the outcome is journalled BEFORE it is acted on, then the effect, then the intent is removed.
A crash in between re-decides on the next run and may journal the same outcome twice, but never loses one. A failed
effect journals ``recovery_error`` and keeps the intent. Errors are journalled on every attempt (each is a real attempt).
Nothing is ever deleted from the store: quarantine moves, it does not remove.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, Protocol

from adoption.atomic.commit_protocol import (
    DEFAULT_CEILING_S,
    Action,
    Decision,
    Observations,
    decide_recovery,
)
from adoption.atomic.intent_log import IntentRecord, IntentStore, Owner
from adoption.atomic.journal import Journal


class RecoveryPorts(Protocol):
    def mirror_exists(self, version_id: str) -> bool: ...
    def store_has(self, version_id: str) -> bool: ...
    def quarantine(self, version_id: str) -> None:
        """Idempotent; a version that no longer exists must return normally (a never-written one is not an error)."""
    def head_of(self, world_id: str) -> str | None: ...
    def liveness(self, owner: Owner) -> bool | None: ...
    def lease_live(self, world_id: str, token: int) -> bool | None: ...
    def fence(self, world_id: str, token: int) -> None:
        """Make `token` stale (LeaseManager.revoke), before the expired adopter's version is parked."""


def _age_s(created_at: str, now: float) -> float:
    try:
        dt = datetime.fromisoformat(created_at)
    except ValueError:
        return 0.0
    return now - (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp()


class RecoveryRunner:
    def __init__(self, intents: IntentStore, journal: Journal, ports: RecoveryPorts, *, run_id: str,
                 clock: Callable[[], float] = time.time, ceiling_s: float = DEFAULT_CEILING_S) -> None:
        self.intents, self.journal, self.ports = intents, journal, ports
        self.run_id, self._clock, self._ceiling = run_id, clock, ceiling_s

    def _decide(self, rec: IntentRecord) -> tuple[Decision, Observations]:
        p = self.ports
        obs = Observations(
            db_mirrors_version=p.mirror_exists(rec.version_id),
            store_has_version=p.store_has(rec.version_id),
            head_is_version=p.head_of(rec.world_id) == rec.version_id,
            owner_alive=p.liveness(rec.owner) if rec.owner else None,
            lease_live=p.lease_live(rec.world_id, rec.lease.token) if rec.lease else None,
            age_s=_age_s(rec.created_at, self._clock()),
        )
        return decide_recovery(rec, obs, ceiling_s=self._ceiling), obs

    def plan(self) -> dict[str, Any]:
        """Dry run: what `execute` would do right now. No port with side effects is called, nothing is journalled."""
        return self._run(apply=False)

    def execute(self) -> dict[str, Any]:
        return self._run(apply=True)

    def _journal(self, rec: IntentRecord, outcome: str, reason: str) -> None:
        self.journal.append(rec.version_id, rec.world_id, outcome, reason, self.run_id)

    def _run(self, *, apply: bool) -> dict[str, Any]:
        out: dict[str, Any] = {"run_id": self.run_id, "dry_run": not apply, "quarantined": [], "cleared": [],
                               "cleared_stale": [], "waiting": [], "escalated": [], "errors": [], "decisions": []}
        records, corrupt = self.intents.scan()
        for exc in corrupt:
            out["errors"].append({"version": exc.version_id, "error": f"{type(exc).__name__}: {exc}"})
            if apply:
                self._safe_error_journal(exc.version_id, "-", f"intent_corrupt:{exc}")
        for rec in sorted(records, key=lambda r: (r.created_at, r.version_id)):          # oldest first
            try:
                d, obs = self._decide(rec)
                out["decisions"].append({"version": rec.version_id, "world": rec.world_id, "action": d.action.value,
                                         "reason": d.reason, "rule": d.rule, "stage": rec.stage.value,
                                         "age_s": round(obs.age_s, 3)})
                if d.action is Action.CLEAR:
                    if apply:
                        self._journal(rec, "adopted" if d.rule == "R1" else "cleared_stale", d.reason)
                        self.intents.remove(rec.version_id)
                    out["cleared" if d.rule == "R1" else "cleared_stale"].append(rec.version_id)
                elif d.action is Action.QUARANTINE:
                    if apply:
                        self._journal(rec, "quarantined", d.reason)
                        if rec.lease is not None:
                            self.ports.fence(rec.world_id, rec.lease.token)
                        self.ports.quarantine(rec.version_id)
                        self.intents.remove(rec.version_id)
                    out["quarantined"].append(rec.version_id)
                elif d.action is Action.WAIT:
                    out["waiting"].append({"version": rec.version_id, "stage": rec.stage.value,
                                           "age_s": round(obs.age_s, 3)})
                else:
                    if apply:
                        self._journal(rec, "recovery_error", f"escalate:{d.reason}")
                    out["escalated"].append({"version": rec.version_id, "reason": d.reason,
                                             "stage": rec.stage.value})
            except Exception as exc:  # noqa: BLE001 -- one bad intent must not stop the others; it stays for the next run
                out["errors"].append({"version": rec.version_id, "error": f"{type(exc).__name__}: {exc}"})
                if apply:
                    self._safe_error_journal(rec.version_id, rec.world_id, f"{type(exc).__name__}: {exc}")
        return out

    def _safe_error_journal(self, version_id: str, world_id: str, reason: str) -> None:
        try:
            self.journal.append(version_id, world_id, "recovery_error", reason[:300], self.run_id)
        except Exception:  # noqa: BLE001 -- the journal itself is failing: the errors list in the report still carries it
            pass
