"""Atomic adoption protocol: durable intents with stage + owner + lease, fencing tokens, an outcome journal, a pure
recovery decision table and a runner. Stdlib and adoption.* only; every store/DB/clock touch is an injected port."""

from adoption.atomic.commit_protocol import (
    RULES,
    Action,
    AdoptionState,
    Decision,
    IllegalTransitionError,
    Observations,
    advance,
    decide_recovery,
    step,
)
from adoption.atomic.fencing import (
    FenceGuard,
    LeaseError,
    LeaseExpiredError,
    LeaseHeldError,
    LeaseManager,
    StaleFenceError,
    fence_admits,
)
from adoption.atomic.intent_log import (
    IntentCorruptError,
    IntentExistsError,
    IntentRecord,
    IntentStore,
    Lease,
    Owner,
    Stage,
    StageConflictError,
)
from adoption.atomic.journal import Journal, JournalError, VerifyResult
from adoption.atomic.recovery import RecoveryPorts, RecoveryRunner

__all__ = [
    "RULES", "Action", "AdoptionState", "Decision", "FenceGuard", "IllegalTransitionError", "IntentCorruptError",
    "IntentExistsError", "IntentRecord", "IntentStore", "Journal", "JournalError", "Lease", "LeaseError",
    "LeaseExpiredError", "LeaseHeldError", "LeaseManager", "Observations", "Owner", "RecoveryPorts",
    "RecoveryRunner", "Stage", "StageConflictError", "StaleFenceError", "VerifyResult", "advance",
    "decide_recovery", "fence_admits", "step",
]
