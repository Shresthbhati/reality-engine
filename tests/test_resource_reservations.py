"""Atomic resource reservations: concurrency, release on every path, cancellation and recovery.

Deterministic only -- fake readers, fake clocks, no models, no GPU.
"""
from __future__ import annotations

import threading
import time
from datetime import datetime, timezone

import pytest

from engine.hardware.admission import MemorySnapshot, StageAdmission, StageNeed
from engine.hardware.reservations import ReservationBook, global_reservation_book
from engine.pipeline.stages.base import StageContext, StageResult, StageSpec
from engine.pipeline.stages.runner import StageCancelled, run_stages


def _now():
    return datetime.now(timezone.utc)


def _snap(ram=8000.0, vram=None, rss=500.0):
    return MemorySnapshot(avail_ram_mb=ram, rss_mb=rss, free_vram_mb=vram, vram_source="fake")


def _policy(book, needs=None, *, mode="enforce", snap=None, reads=None, max_wait_s=0, poll_s=1):
    """A StageAdmission over ``book`` with a controllable reader."""
    seq = reads

    def reader():
        if seq and len(seq) > 1:
            return seq.pop(0)
        return seq[0] if seq else (snap or _snap())

    return StageAdmission(
        mode=mode, needs=needs or {}, book=book, reserve_mb=0, vram_reserve_mb=0,
        max_wait_s=max_wait_s, poll_s=poll_s, reader=reader, sleep=lambda s: None,
        release=lambda: None, sampler_interval_s=0.01,
    )


class Stage:
    def __init__(self, name, *, required=True, raises=None, sleep_s=0.0):
        self.spec = StageSpec(name=name, version="1", resource_class="cpu", required=required)
        self._raises, self._sleep = raises, sleep_s
        self.calls = 0

    def run(self, ctx):
        self.calls += 1
        if self._sleep:
            time.sleep(self._sleep)
        if self._raises:
            raise self._raises
        t = _now()
        return StageResult(self.spec.name, "succeeded", "", {}, {}, [], None, t, t, None)


def _ctx():
    return StageContext(job_id="job", workdir=None, artifacts={}, params={}, state={})


# ---- simultaneity: the same free memory is never spent twice ----------------------------------------

def test_simultaneous_claims_cannot_spend_the_same_memory():
    book = ReservationBook()
    snapshot = _snap(ram=3000)
    granted, barrier = [], threading.Barrier(8)

    def claim():
        barrier.wait()  # all eight read the same "3000 MB free" at once
        r = book.try_reserve(owner="j", ram_mb=1000, vram_mb=0, snapshot=snapshot)
        if r is not None:
            granted.append(r)

    threads = [threading.Thread(target=claim) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(granted) == 3, "3000 MB can fund exactly three 1000 MB claims"
    assert book.reserved_ram_mb == 3000
    assert book.refused == 5


def test_simultaneous_job_admissions_share_one_book():
    book = ReservationBook()
    snapshot = _snap(ram=3000)
    jobs = [_policy(book, {"heavy": StageNeed(ram_mb=1000)}, snap=snapshot) for _ in range(8)]
    outcomes, barrier = [], threading.Barrier(8)

    def admit(policy):
        barrier.wait()
        outcomes.append(policy.admit("heavy"))

    threads = [threading.Thread(target=admit, args=(j,)) for j in jobs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sum(1 for o in outcomes if o.decision == "admit") == 3
    assert sum(1 for o in outcomes if o.decision == "fail") == 5
    assert book.reserved_ram_mb == 3000
    for o in outcomes:
        o.release()


def test_two_jobs_cannot_both_take_the_last_block_and_release_unblocks():
    book = ReservationBook()
    snapshot = _snap(ram=3000)
    j1 = _policy(book, {"heavy": StageNeed(ram_mb=2500)}, snap=snapshot)
    j2 = _policy(book, {"heavy": StageNeed(ram_mb=2500)}, snap=snapshot)

    first = j1.admit("heavy")
    second = j2.admit("heavy")
    assert first.decision == "admit" and first.reservation is not None
    assert second.decision == "fail" and second.reservation is None
    assert "insufficient memory" in second.reason

    assert first.release() is True
    third = j2.admit("heavy")
    assert third.decision == "admit", "released capacity is immediately usable"
    third.release()


# ---- release: exactly once, on every path -----------------------------------------------------------

def test_release_is_idempotent_and_returns_capacity():
    book = ReservationBook()
    r = book.try_reserve(owner="a", ram_mb=100, vram_mb=50, snapshot=_snap(vram=1000))
    assert book.reserved_ram_mb == 100 and book.reserved_vram_mb == 50
    assert r.release() is True
    assert r.release() is False, "a second release must not double-refund"
    assert book.reserved_ram_mb == 0 and book.reserved_vram_mb == 0


def test_runner_releases_the_claim_after_success():
    book = ReservationBook()
    m = run_stages([Stage("ok")], _ctx(), admission=_policy(book))
    assert m.stages[0].status == "succeeded"
    assert book.active_count == 0 and book.reserved_ram_mb == 0


def test_runner_releases_the_claim_after_a_stage_exception():
    book = ReservationBook()
    m = run_stages([Stage("boom", raises=RuntimeError("x"))], _ctx(), admission=_policy(book))
    assert m.stages[0].status == "failed"
    assert book.active_count == 0, "an exception must not leak the reservation"


def test_runner_releases_the_claim_after_a_timeout():
    book = ReservationBook()
    m = run_stages([Stage("slow", sleep_s=0.3)], _ctx(), admission=_policy(book), stage_timeouts={"slow": 0.05})
    assert m.stages[0].status == "failed" and m.stages[0].metrics.get("timed_out") == 1.0
    assert book.active_count == 0, "a timeout must not leak the reservation"


def test_runner_releases_the_claim_after_an_admission_refusal():
    book = ReservationBook()
    m = run_stages([Stage("heavy")], _ctx(),
                   admission=_policy(book, {"heavy": StageNeed(ram_mb=2500)}, snap=_snap(ram=100)))
    assert m.stages[0].status == "failed" and "admission refused" in m.stages[0].error
    assert book.active_count == 0 and book.reserved_ram_mb == 0


# ---- cancellation -----------------------------------------------------------------------------------

def test_cancellation_during_the_wait_stops_without_a_claim():
    book = ReservationBook()
    calls = [0]

    def cancel():
        calls[0] += 1
        return calls[0] >= 2

    policy = _policy(book, {"heavy": StageNeed(ram_mb=2500)}, snap=_snap(ram=100), max_wait_s=10)
    adm = policy.admit("heavy", cancel)
    assert adm.decision == "cancelled" and adm.reservation is None
    assert adm.waited_s == 1.0, "cancellation is observed at the next poll, not after the whole budget"
    assert book.active_count == 0


def test_runner_turns_a_cancelled_wait_into_stage_cancelled():
    book = ReservationBook()
    calls = [0]

    def cancel():
        calls[0] += 1
        return calls[0] > 1  # first call is run_stages' own pre-stage check

    stage = Stage("heavy")
    with pytest.raises(StageCancelled):
        run_stages([stage], _ctx(), admission=_policy(book, {"heavy": StageNeed(ram_mb=2500)}, snap=_snap(ram=100),
                                                      max_wait_s=10),
                   should_cancel=cancel)
    assert stage.calls == 0 and book.active_count == 0


# ---- stale measurements and shrinking availability ---------------------------------------------------

def test_a_stale_good_reading_never_becomes_a_claim_when_memory_shrank():
    book = ReservationBook()
    # First read (the decision) says 8000 MB; the re-check just after the claim says 100 MB.
    policy = _policy(book, {"heavy": StageNeed(ram_mb=2500)}, reads=[_snap(ram=8000), _snap(ram=100)])
    adm = policy.admit("heavy")
    assert adm.decision == "fail", "the shrunken reading must win over the stale good one"
    assert adm.reservation is None
    assert book.active_count == 0, "the claim taken on the stale reading must be given back"


def test_memory_shrinking_while_waiting_is_refused_after_the_budget():
    book = ReservationBook()
    policy = _policy(book, {"heavy": StageNeed(ram_mb=2500)}, reads=[_snap(ram=900), _snap(ram=700), _snap(ram=500)],
                     max_wait_s=4)
    adm = policy.admit("heavy")
    assert adm.decision == "fail" and "insufficient memory after waiting" in adm.reason
    assert book.active_count == 0


# ---- unavailable readings ---------------------------------------------------------------------------

def test_unavailable_vram_refuses_but_unavailable_ram_does_not_block():
    book = ReservationBook()
    vram = _policy(book, {"gpu": StageNeed(vram_mb=1000)}, snap=_snap(vram=None)).admit("gpu")
    assert vram.decision == "fail" and "no GPU memory reading" in vram.reason

    ram = _policy(book, {"heavy": StageNeed(ram_mb=2500)}, snap=_snap(ram=None)).admit("heavy")
    assert ram.decision == "admit", "an unknown RAM reading cannot be distinguished from plenty"
    ram.release()


def test_record_mode_never_refuses_even_when_it_cannot_claim():
    book = ReservationBook()
    adm = _policy(book, {"gpu": StageNeed(vram_mb=1000)}, mode="record", snap=_snap(vram=None)).admit("gpu")
    assert adm.decision == "admit" and adm.reservation is None
    assert "would refuse" in adm.reason


# ---- worker recovery --------------------------------------------------------------------------------

def test_worker_recovery_releases_only_that_jobs_claims():
    book = ReservationBook()
    snapshot = _snap(ram=8000)
    a = book.try_reserve(owner="jobA:depth", ram_mb=100, vram_mb=0, snapshot=snapshot)
    b = book.try_reserve(owner="jobB:depth", ram_mb=200, vram_mb=0, snapshot=snapshot)
    assert book.release_owner("jobA:") == 1
    assert book.reserved_ram_mb == 200 and a.released and not b.released


def test_a_restarted_worker_starts_from_an_empty_book():
    book = ReservationBook()
    book.try_reserve(owner="jobA:depth", ram_mb=100, vram_mb=0, snapshot=_snap())
    book.reset()
    assert book.active_count == 0 and book.reserved_ram_mb == 0
    assert global_reservation_book() is not book, "the global book is the process default, not a test book"


# ---- metrics: the reservation reaches the admission summary -----------------------------------------

def test_admission_metrics_expose_reserved_and_headroom():
    book = ReservationBook()
    adm = _policy(book, {"heavy": StageNeed(ram_mb=1000)}, snap=_snap(ram=5000)).admit("heavy")
    assert adm.metrics["admission_reserved_ram_mb"] == 1000
    assert adm.metrics["admission_headroom_ram_mb"] == 4000
    adm.release()
