"""Runtime budget kernel: typed quantities, deterministic admission, a ledger that cannot be over-subscribed.

The properties under test are the ones a job runner will rely on:
  * an unmeasured capacity is UNKNOWN and is refused, never treated as free;
  * `decide` is a pure function -- same inputs, same decision, same reason;
  * no interleaving of concurrent claims can push committed RAM/VRAM past the declared total;
  * a release is idempotent, so a `finally` that runs twice cannot corrupt the counters.
"""

from __future__ import annotations

import random
import sys
import threading

import pytest

from engine.runtime.budget import (
    AdmissionDenied,
    Reason,
    ReservationLedger,
    ResourceRequest,
    ResourceSnapshot,
    decide,
    probe_ram,
    probe_snapshot,
)

MIB = 1024 * 1024
GIB = 1024 * MIB


# --- typed quantities -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("field", ["ram_bytes", "vram_bytes"])
@pytest.mark.parametrize("bad", [True, False, 1.0, "8", -1, None])
def test_a_request_refuses_anything_that_is_not_a_non_negative_byte_count(field, bad):
    with pytest.raises((TypeError, ValueError)):
        ResourceRequest(**{field: bad})


def test_a_request_refuses_an_absurd_quantity():
    with pytest.raises(ValueError):
        ResourceRequest(ram_bytes=1 << 63)


def test_a_snapshot_refuses_a_negative_measurement():
    with pytest.raises(ValueError):
        ResourceSnapshot(ram_total=-1)


def test_requests_add_and_subtract_without_going_negative():
    a = ResourceRequest(ram_bytes=3 * MIB, vram_bytes=0)
    b = ResourceRequest(ram_bytes=1 * MIB, vram_bytes=2 * MIB)
    assert (a + b).ram_bytes == 4 * MIB and (a + b).vram_bytes == 2 * MIB
    assert (a - b).vram_bytes == 0  # never negative


# --- deterministic admission ------------------------------------------------------------------------------------

def test_a_measured_capacity_admits_a_fitting_request():
    snap = ResourceSnapshot(ram_total=8 * GIB, ram_available=6 * GIB, vram_total=4 * GIB, vram_available=4 * GIB)
    decision = decide(ResourceRequest(ram_bytes=2 * GIB, vram_bytes=1 * GIB), snap, ResourceRequest())
    assert decision.admitted and decision.reason is Reason.ADMITTED


@pytest.mark.parametrize(
    "snap, reason",
    [
        (ResourceSnapshot(ram_total=None, ram_available=None), Reason.RAM_UNKNOWN),
        (ResourceSnapshot(ram_total=8 * GIB, ram_available=None), Reason.RAM_UNKNOWN),
        (ResourceSnapshot(ram_total=8 * GIB, ram_available=8 * GIB, vram_total=None), Reason.VRAM_UNKNOWN),
        (ResourceSnapshot(ram_total=8 * GIB, ram_available=8 * GIB, vram_total=4 * GIB), Reason.VRAM_UNKNOWN),
    ],
)
def test_an_unmeasured_capacity_is_refused_as_unknown_never_as_free(snap, reason):
    decision = decide(ResourceRequest(ram_bytes=MIB, vram_bytes=MIB), snap, ResourceRequest())
    assert not decision.admitted
    assert decision.reason is reason


def test_an_empty_request_needs_no_measurement():
    decision = decide(ResourceRequest(), ResourceSnapshot.unknown(), ResourceRequest())
    assert decision.admitted


def test_a_cpu_only_request_is_not_blocked_by_an_unmeasured_gpu():
    snap = ResourceSnapshot(ram_total=8 * GIB, ram_available=8 * GIB)  # no VRAM probe ran
    assert decide(ResourceRequest(ram_bytes=MIB), snap, ResourceRequest()).admitted


def test_an_impossible_request_is_refused_on_the_hardware_ground_first():
    snap = ResourceSnapshot(ram_total=1 * GIB, ram_available=None)
    decision = decide(ResourceRequest(ram_bytes=2 * GIB), snap, ResourceRequest())
    assert decision.reason is Reason.RAM_EXCEEDS_TOTAL
    assert "1.00 GiB" in decision.detail


def test_an_available_shortfall_counts_what_is_already_committed():
    snap = ResourceSnapshot(ram_total=8 * GIB, ram_available=5 * GIB)
    decision = decide(ResourceRequest(ram_bytes=3 * GIB), snap, ResourceRequest(ram_bytes=3 * GIB))
    assert not decision.admitted and decision.reason is Reason.RAM_INSUFFICIENT


def test_admission_is_a_pure_function_of_its_arguments():
    rng = random.Random(1234)
    for _ in range(2000):
        def maybe(limit):
            return rng.choice([None, rng.randint(0, limit)])

        request = ResourceRequest(ram_bytes=rng.randint(0, 4 * GIB), vram_bytes=rng.randint(0, 2 * GIB))
        snap = ResourceSnapshot(ram_total=maybe(16 * GIB), ram_available=maybe(16 * GIB),
                                vram_total=maybe(8 * GIB), vram_available=maybe(8 * GIB))
        committed = ResourceRequest(ram_bytes=rng.randint(0, 8 * GIB), vram_bytes=rng.randint(0, 4 * GIB))
        first = decide(request, snap, committed)
        second = decide(request, snap, committed)
        assert (first.admitted, first.reason, first.detail) == (second.admitted, second.reason, second.detail)
        if first.admitted:  # the decision never promises more than the measurement
            assert snap.ram_total is not None and snap.ram_available is not None
            if request.ram_bytes:
                assert committed.ram_bytes + request.ram_bytes <= min(snap.ram_total, snap.ram_available)
            assert snap.vram_total is not None and snap.vram_available is not None
            if request.vram_bytes:
                assert committed.vram_bytes + request.vram_bytes <= min(snap.vram_total, snap.vram_available)


# --- the ledger --------------------------------------------------------------------------------------------------

def test_the_ledger_refuses_the_claim_that_would_oversubscribe():
    ledger = ReservationLedger(ram_total=8 * GIB, vram_total=4 * GIB)
    held = [ledger.reserve(ResourceRequest(ram_bytes=2 * GIB, vram_bytes=1 * GIB), holder="job-a") for _ in range(4)]
    assert len({r.id for r in held}) == 4  # ids are unique
    denied = ledger.try_reserve(ResourceRequest(ram_bytes=MIB), holder="job-b")
    assert denied is None
    state = ledger.state()
    assert state.committed_ram == 8 * GIB and state.free_ram == 0 and state.active == 4


def test_reserve_raises_with_the_numbers_in_the_message():
    ledger = ReservationLedger(ram_total=1 * GIB)
    with pytest.raises(AdmissionDenied) as excinfo:
        ledger.reserve(ResourceRequest(ram_bytes=2 * GIB), holder="job-a")
    assert excinfo.value.decision.reason is Reason.RAM_EXCEEDS_TOTAL
    assert "GiB" in str(excinfo.value)


def test_release_restores_capacity_and_is_idempotent():
    ledger = ReservationLedger(ram_total=2 * GIB)
    first = ledger.reserve(ResourceRequest(ram_bytes=2 * GIB), holder="job-a")
    assert ledger.try_reserve(ResourceRequest(ram_bytes=MIB), holder="job-b") is None
    assert ledger.release(first) is True
    assert ledger.release(first) is False  # a `finally` that runs twice is not an error
    assert ledger.committed() == ResourceRequest()
    assert ledger.try_reserve(ResourceRequest(ram_bytes=2 * GIB), holder="job-b") is not None


def test_release_holder_reclaims_everything_for_one_job():
    ledger = ReservationLedger(ram_total=8 * GIB)
    for _ in range(3):
        ledger.reserve(ResourceRequest(ram_bytes=MIB), holder="job-a")
    ledger.reserve(ResourceRequest(ram_bytes=MIB), holder="job-b")
    assert ledger.release_holder("job-a") == 3
    assert ledger.committed().ram_bytes == MIB
    assert ledger.release_holder("job-a") == 0


def test_a_ledger_built_from_an_unknown_snapshot_admits_only_empty_work():
    ledger = ReservationLedger(ram_total=ResourceSnapshot.unknown().ram_total or 0)
    assert ledger.try_reserve(ResourceRequest(), holder="job-a") is not None
    assert ledger.try_reserve(ResourceRequest(ram_bytes=MIB), holder="job-b") is None


def test_concurrent_claims_cannot_oversubscribe_ram_or_vram():
    total_ram, total_vram = 8 * GIB, 4 * GIB
    ledger = ReservationLedger(ram_total=total_ram, vram_total=total_vram)
    want = ResourceRequest(ram_bytes=total_ram // 4, vram_bytes=total_vram // 4)
    barrier = threading.Barrier(16)
    admitted: list = []
    lock = threading.Lock()

    def claim():
        barrier.wait()
        got = ledger.try_reserve(want, holder="job")
        with lock:
            if got is not None:
                admitted.append(got)

    threads = [threading.Thread(target=claim) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(admitted) == 4  # exactly 4x a quarter, never 5
    state = ledger.state()
    assert state.committed_ram <= total_ram and state.committed_vram <= total_vram
    assert state.committed_ram == 4 * want.ram_bytes


def test_concurrent_churn_keeps_committed_within_capacity_and_returns_to_zero():
    total = 4 * GIB
    ledger = ReservationLedger(ram_total=total)
    errors: list[BaseException] = []

    def churn(seed: int):
        rng = random.Random(seed)
        try:
            for _ in range(200):
                request = ResourceRequest(ram_bytes=rng.randint(0, total // 2))
                held = ledger.try_reserve(request, holder="job")
                state = ledger.state()
                assert state.committed_ram <= total, state
                if held is not None:
                    assert ledger.release(held) is True
                    assert ledger.committed().ram_bytes + request.ram_bytes <= total
        except BaseException as exc:  # noqa: BLE001 - surfaced below, not swallowed
            errors.append(exc)

    threads = [threading.Thread(target=churn, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    assert ledger.committed() == ResourceRequest()


# --- probes ------------------------------------------------------------------------------------------------------

def test_a_missing_psutil_is_unknown_ram_not_zero(monkeypatch):
    monkeypatch.setitem(sys.modules, "psutil", None)
    assert probe_ram() == (None, None)
    snap = probe_snapshot()
    assert snap.ram_total is None and snap.ram_available is None


def test_a_failing_vram_probe_is_unknown_vram(monkeypatch):
    def boom():
        raise RuntimeError("no driver")

    snap = probe_snapshot(vram_probe=boom)
    assert snap.vram_total is None and snap.vram_available is None


def test_a_working_vram_probe_is_reported_as_measured():
    snap = probe_snapshot(vram_probe=lambda: (4 * GIB, 3 * GIB))
    assert snap.vram_total == 4 * GIB and snap.vram_available == 3 * GIB
