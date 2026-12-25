"""Process-wide memory reservations shared by every admission in this process.

Admission alone can overcommit: two stages read the same free memory, both fit,
and both start. A ``ReservationBook`` turns the decision into an atomic claim --
``try_reserve`` checks the LIVE snapshot minus everything already promised,
under one lock, so only one claimant can spend a given byte.

Scope and honesty rules:

* The book is per process (threads share it). It does NOT coordinate separate
  worker processes, so its numbers are a floor on real overcommit protection,
  never a claim of cluster-wide arbitration.
* It only accounts memory this process intends to use. It never inspects,
  signals, throttles or kills other processes: foreign usage enters through the
  live snapshot (system-wide available RAM, device-wide free VRAM).
* A reservation is released exactly once, by whoever finishes the work, on every
  path (success, refusal, exception, timeout, cancellation). A leaked claim is
  recovered by ``release_owner`` (worker recovery) or ``reset`` (a new worker).
* Unknown readings keep the admission module's own rules: an unknown RAM
  reading does not block (it cannot be distinguished from "plenty"), a declared
  VRAM need without a reading is refused rather than assumed.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field


@dataclass
class Reservation:
    """One claim on memory, owned by one stage. Release is idempotent and thread-safe."""

    id: int
    owner: str
    ram_mb: float
    vram_mb: float
    stage: str = ""
    book: ReservationBook | None = field(repr=False, default=None)
    released: bool = field(default=False, repr=False)

    def release(self) -> bool:
        """Give the claim back. Returns True only for the call that actually released it."""
        return self.book.release(self) if self.book is not None else False


class ReservationBook:
    """Thread-safe ledger of outstanding memory claims (see the module docstring)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: dict[int, Reservation] = {}
        self._next_id = 0
        self._ram = 0.0
        self._vram = 0.0
        self.peak_ram_mb = 0.0
        self.peak_vram_mb = 0.0
        self.granted = 0
        self.refused = 0

    # ---- readings (always under the lock) -------------------------------------------------
    @property
    def reserved_ram_mb(self) -> float:
        with self._lock:
            return self._ram

    @property
    def reserved_vram_mb(self) -> float:
        with self._lock:
            return self._vram

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._active)

    def snapshot(self) -> dict:
        """The ledger's state, for admission metrics / the job summary."""
        with self._lock:
            return {
                "reserved_ram_mb": round(self._ram, 1),
                "reserved_vram_mb": round(self._vram, 1),
                "active": len(self._active),
                "peak_ram_mb": round(self.peak_ram_mb, 1),
                "peak_vram_mb": round(self.peak_vram_mb, 1),
                "granted": self.granted,
                "refused": self.refused,
            }

    # ---- claims ---------------------------------------------------------------------------
    def _fits_locked(self, snapshot, ram_mb: float, vram_mb: float,
                     reserve_ram_mb: float, reserve_vram_mb: float) -> bool:
        if ram_mb > 0:
            if snapshot.avail_ram_mb is None:
                return True  # unknown reading: same rule as admission -- it does not block
            if snapshot.avail_ram_mb - self._ram - reserve_ram_mb < ram_mb:
                return False
        if vram_mb > 0:
            if snapshot.free_vram_mb is None:
                return False  # a declared VRAM need without a reading is refused, never assumed
            if snapshot.free_vram_mb - self._vram - reserve_vram_mb < vram_mb:
                return False
        return True

    def fits(self, snapshot, ram_mb: float = 0.0, vram_mb: float = 0.0,
             reserve_ram_mb: float = 0.0, reserve_vram_mb: float = 0.0) -> bool:
        """Would ``ram_mb``/``vram_mb`` still fit against this snapshot, given the outstanding claims?"""
        with self._lock:
            return self._fits_locked(snapshot, ram_mb, vram_mb, reserve_ram_mb, reserve_vram_mb)

    def try_reserve(self, *, owner: str, ram_mb: float, vram_mb: float, snapshot,
                    reserve_ram_mb: float = 0.0, reserve_vram_mb: float = 0.0,
                    stage: str = "") -> Reservation | None:
        """Atomically claim ``ram_mb``/``vram_mb`` if they still fit against ``snapshot``.

        The check and the claim happen under one lock, so concurrent callers with
        the same snapshot cannot all succeed on the same free memory.
        """
        ram_mb, vram_mb = float(ram_mb), float(vram_mb)
        with self._lock:
            if not self._fits_locked(snapshot, ram_mb, vram_mb, reserve_ram_mb, reserve_vram_mb):
                self.refused += 1
                return None
            self._next_id += 1
            reservation = Reservation(id=self._next_id, owner=owner, ram_mb=ram_mb, vram_mb=vram_mb,
                                      stage=stage, book=self)
            self._active[reservation.id] = reservation
            self._ram += ram_mb
            self._vram += vram_mb
            self.peak_ram_mb = max(self.peak_ram_mb, self._ram)
            self.peak_vram_mb = max(self.peak_vram_mb, self._vram)
            self.granted += 1
            return reservation

    def release(self, reservation: Reservation | None) -> bool:
        """Release one claim. Idempotent: only the first call returns True."""
        if reservation is None:
            return False
        with self._lock:
            if self._active.pop(reservation.id, None) is None:
                return False
            self._ram -= reservation.ram_mb
            self._vram -= reservation.vram_mb
            reservation.released = True
            return True

    def release_owner(self, owner_prefix: str) -> int:
        """Release every claim whose owner starts with ``owner_prefix`` (worker recovery).

        Returns how many were released. Never touches other owners' claims.
        """
        with self._lock:
            ids = [i for i, r in self._active.items() if r.owner.startswith(owner_prefix)]
            for i in ids:
                r = self._active.pop(i)
                self._ram -= r.ram_mb
                self._vram -= r.vram_mb
                r.released = True
            return len(ids)

    def reset(self) -> None:
        """Drop every claim (a new worker process starts empty). Existing handles become inert."""
        with self._lock:
            for r in self._active.values():
                r.released = True
            self._active.clear()
            self._ram = 0.0
            self._vram = 0.0


_GLOBAL_BOOK = ReservationBook()


def global_reservation_book() -> ReservationBook:
    """The one book every admission in this process shares by default."""
    return _GLOBAL_BOOK
