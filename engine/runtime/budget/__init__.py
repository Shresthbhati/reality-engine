"""Runtime resource-budget kernel (P1 vertical slice).

WHAT THIS IS
    A small, typed, dependency-free core that answers one question per unit of work: may this stage run right now,
    given what the machine has and what the process has already committed? Answers are deterministic, refusals carry the
    numbers, and the ledger cannot be over-subscribed by concurrent callers.

WHAT THIS IS NOT (yet)
    It does not start, stop or throttle any job. It does not read GPU counters itself. It does not persist reservations
    across a process restart.     Those belong to the stage executor and the job runner. The first consumer is ``engine.hardware.model_pool.ModelPool``,
    which now reserves VRAM through a ledger for the lifetime of each cached model and refuses loads when capacity is
    unknown or exhausted; the perception adapters still manage their own models and can opt in the same way.

ADAPTER CONTRACT (for the API / job-runner owner -- nothing in this slice calls it)
    1. Worker startup: build ONE ledger per worker process from a measured snapshot
           snap = probe_snapshot(vram_probe=<device query owned by the GPU pool>)
           ledger = ReservationLedger(snap.ram_total or 0, snap.vram_total or 0)
       A snapshot with an unknown total yields a 0-capacity ledger, which admits only empty requests. That is the
       intended failure mode: an unmeasured machine does not get silent over-commitment.
    2. Per stage, before the handler runs:
           reservation = ledger.try_reserve(ResourceRequest(ram_bytes=stage.ram, vram_bytes=stage.vram), holder=job_id)
           if reservation is None: requeue the stage (never start it) and retry on the next admission tick
       The request is a PEAK claim the handler must honour; it must not allocate beyond it.
    3. Per stage, in a `finally` block:
           ledger.release(reservation)
       Release is idempotent, so a double release on the error path cannot corrupt the counters.
    4. Job teardown / worker exit: `ledger.release_holder(job_id)` reclaims anything a crashed handler leaked.
    5. Health/diagnostics: `ledger.state()` gives committed and free bytes plus the live claim count. Values are
       measured or absent; do not present an unknown capacity as free in a UI.
"""

from __future__ import annotations

from .admission import AdmissionDecision, Reason, decide
from .ledger import AdmissionDenied, LedgerState, ReservationLedger
from .probe import VramProbe, probe_ram, probe_snapshot
from .types import Reservation, ResourceRequest, ResourceSnapshot

__all__ = [
    "AdmissionDecision",
    "AdmissionDenied",
    "LedgerState",
    "Reason",
    "Reservation",
    "ReservationLedger",
    "ResourceRequest",
    "ResourceSnapshot",
    "VramProbe",
    "decide",
    "probe_ram",
    "probe_snapshot",
]
