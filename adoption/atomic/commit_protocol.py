"""The adoption stage machine and the recovery decision table (both pure: no I/O, no clock, no store).

    INTENT -> STORED -> VERIFIED -> HEAD_MOVED -> MIRRORED -> FINISHED        any non-terminal -> ABANDONED

`decide_recovery(record, observed)` maps what recovery can SEE about one leftover intent to one action. The table
below IS the implementation (first matching rule wins), so docs and behaviour cannot drift apart:

  rule  condition (all must hold)                                   action      reason
  R1    DB mirrors the version                                      CLEAR       adopted_db_mirrors
  R2    head is the version, DB has no mirror                       ESCALATE    head_without_mirror
  R3    stage MIRRORED recorded, DB has no mirror                   ESCALATE    mirrored_without_row
  R4    owner/lease live, older than the hard ceiling               ESCALATE    live_over_ceiling
  R5    owner/lease live                                            WAIT        owner_live
  R6    store does not have the version                             CLEAR       never_written
  R7    (otherwise: owner dead, lease expired, or legacy/unknown)   QUARANTINE  orphan_owner_dead

"Live": a lease verdict, when there is one, is authoritative (expired => dead even if the pid still exists: that is
the zombie case, fenced by token); with no lease, a live owner is live. Legacy intents carry neither, so they fall to
R6/R7 exactly as `reconcile_adoptions` treats every intent today (parity is tested against the real function).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum

from adoption.atomic.intent_log import PERSISTED, IntentRecord, IntentStore, Stage
from adoption.errors import AdoptionError

DEFAULT_CEILING_S = 6 * 3600.0
_ORDER = (Stage.INTENT, Stage.STORED, Stage.VERIFIED, Stage.HEAD_MOVED, Stage.MIRRORED, Stage.FINISHED)


class IllegalTransitionError(AdoptionError):
    code = "illegal_transition"
    http_status = 500


class AdoptionState:
    """Legal edges: each stage to the next one (no skipping, no going back), and any non-terminal to ABANDONED."""

    @staticmethod
    def legal(frm: Stage, to: Stage) -> bool:
        if frm not in _ORDER[:-1]:                      # FINISHED and ABANDONED are terminal
            return False
        if to is Stage.ABANDONED:
            return True
        return to in _ORDER and _ORDER.index(to) == _ORDER.index(frm) + 1


def advance(record: IntentRecord, to: Stage) -> IntentRecord:
    if not AdoptionState.legal(record.stage, to):
        raise IllegalTransitionError(f"{record.version_id}: {record.stage.value} -> {to.value} is not a legal transition")
    return replace(record, stage=to)


def step(store: IntentStore, record: IntentRecord, to: Stage) -> IntentRecord:
    """Validate the edge, then persist it as a compare-and-swap against the stage the caller last saw."""
    advance(record, to)
    if to not in PERSISTED:
        raise IllegalTransitionError(f"{to.value} is terminal: remove the intent and journal the outcome")
    return store.record_stage(record.version_id, to, expect_prior_stage=record.stage)


class Action(str, Enum):
    CLEAR = "CLEAR"
    WAIT = "WAIT"
    QUARANTINE = "QUARANTINE"
    ESCALATE = "ESCALATE"


@dataclass(frozen=True)
class Observations:
    db_mirrors_version: bool
    store_has_version: bool
    head_is_version: bool
    owner_alive: bool | None
    lease_live: bool | None
    age_s: float


@dataclass(frozen=True)
class Decision:
    action: Action
    reason: str
    rule: str


@dataclass(frozen=True)
class Rule:
    name: str
    when: Callable[[IntentRecord, Observations, float], bool]
    action: Action
    reason: str


def is_live(o: Observations) -> bool:
    return o.lease_live if o.lease_live is not None else o.owner_alive is True


RULES: tuple[Rule, ...] = (
    Rule("R1", lambda r, o, c: o.db_mirrors_version, Action.CLEAR, "adopted_db_mirrors"),
    Rule("R2", lambda r, o, c: o.head_is_version, Action.ESCALATE, "head_without_mirror"),
    Rule("R3", lambda r, o, c: r.stage is Stage.MIRRORED, Action.ESCALATE, "mirrored_without_row"),
    Rule("R4", lambda r, o, c: is_live(o) and o.age_s > c, Action.ESCALATE, "live_over_ceiling"),
    Rule("R5", lambda r, o, c: is_live(o), Action.WAIT, "owner_live"),
    Rule("R6", lambda r, o, c: not o.store_has_version, Action.CLEAR, "never_written"),
    Rule("R7", lambda r, o, c: True, Action.QUARANTINE, "orphan_owner_dead"),
)


def decide_recovery(record: IntentRecord, observed: Observations, *, ceiling_s: float = DEFAULT_CEILING_S) -> Decision:
    """Total and deterministic: R7 matches everything, so some rule always fires."""
    for rule in RULES:
        if rule.when(record, observed, ceiling_s):
            return Decision(rule.action, rule.reason, rule.name)
    raise AssertionError("unreachable: R7 matches every input")  # pragma: no cover
