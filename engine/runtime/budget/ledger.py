"""Reservation ledger: the only thing allowed to say "yes" to a claim against RAM/VRAM.

Why a ledger and not a check-then-run: two stages that both read "6 GiB free" on a 8 GiB device will both start and the
second one dies. Admission and bookkeeping must happen in ONE critical section, so the sum of live reservations can
never exceed the declared capacity. `try_reserve` and `release` are the whole public surface; nothing mutates the
counters from outside.

The ledger owns the totals it enforces (``ram_total`` / ``vram_total``). It does NOT read the machine: the caller passes
a snapshot from probes.py, so the policy stays deterministic and testable, and a host without psutil or a GPU still gets
a working kernel. Reservations are idempotent to release, so a ``finally`` block that also runs on the error path cannot
corrupt the counters.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from .admission import AdmissionDecision, decide
from .types import Reservation, ResourceRequest, ResourceSnapshot


class AdmissionDenied(RuntimeError):
    """The ledger refused the claim. Carries the decision, so the caller can log the numbers instead of guessing."""

    def __init__(self, decision: AdmissionDecision) -> None:
        super().__init__(f"{decision.reason.value}: {decision.detail}")
        self.decision = decision


@dataclass(frozen=True)
class LedgerState:
    """A consistent read of the ledger for diagnostics and health endpoints."""

    ram_total: int
    vram_total: int
    committed_ram: int
    committed_vram: int
    active: int

    @property
    def free_ram(self) -> int:
        return max(0, self.ram_total - self.committed_ram)

    @property
    def free_vram(self) -> int:
        return max(0, self.vram_total - self.committed_vram)


class ReservationLedger:
    """Thread-safe claim registry for one machine's RAM and VRAM."""

    def __init__(self, ram_total: int, vram_total: int = 0) -> None:
        self._snapshot = ResourceSnapshot(ram_total=ram_total, ram_available=ram_total,
                                          vram_total=vram_total, vram_available=vram_total)
        self._lock = threading.Lock()
        self._next_id = 1
        self._live: dict[int, Reservation] = {}
        self._committed = ResourceRequest()

    # -- reads ---------------------------------------------------------------------------------------------------
    @property
    def snapshot(self) -> ResourceSnapshot:
        return self._snapshot

    def committed(self) -> ResourceRequest:
        with self._lock:
            return self._committed

    def state(self) -> LedgerState:
        with self._lock:
            return LedgerState(self._snapshot.ram_total or 0, self._snapshot.vram_total or 0,
                               self._committed.ram_bytes, self._committed.vram_bytes, len(self._live))

    def reservations(self) -> list[Reservation]:
        with self._lock:
            return sorted(self._live.values(), key=lambda r: r.id)

    # -- writes --------------------------------------------------------------------------------------------------
    def try_reserve(self, request: ResourceRequest, *, holder: str) -> Reservation | None:
        """Admit and record the request, or return None with nothing changed. Never partially reserves."""
        with self._lock:
            decision = decide(request, self._snapshot, self._committed)
            if not decision.admitted:
                return None
            reservation = Reservation(id=self._next_id, holder=holder, request=request, reason=decision.reason.value)
            self._next_id += 1
            self._live[reservation.id] = reservation
            self._committed = self._committed + request
            return reservation

    def reserve(self, request: ResourceRequest, *, holder: str) -> Reservation:
        """Like `try_reserve`, but raise `AdmissionDenied` with the decision instead of returning None."""
        with self._lock:
            decision = decide(request, self._snapshot, self._committed)
            if not decision.admitted:
                raise AdmissionDenied(decision)
            reservation = Reservation(id=self._next_id, holder=holder, request=request, reason=decision.reason.value)
            self._next_id += 1
            self._live[reservation.id] = reservation
            self._committed = self._committed + request
            return reservation

    def release(self, reservation: Reservation) -> bool:
        """Give the claim back. Returns False if it was already released -- a double release is not an error, because
        the counter must never go negative and a ``finally`` that runs twice is normal."""
        with self._lock:
            live = self._live.pop(reservation.id, None)
            if live is None:
                return False
            self._committed = self._committed - live.request
            return True

    def release_holder(self, holder: str) -> int:
        """Release every claim held by `holder` (job teardown). Returns the number released."""
        with self._lock:
            ids = [r.id for r in self._live.values() if r.holder == holder]
            for rid in ids:
                self._committed = self._committed - self._live.pop(rid).request
            return len(ids)

    def reset(self) -> None:
        """Drop every claim. For tests and for a worker that restarted: the machine is empty again by definition."""
        with self._lock:
            self._live.clear()
            self._committed = ResourceRequest()
