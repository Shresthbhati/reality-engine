"""B13: LRU eviction under a VRAM budget, loads once, never an OOM crash."""
import pytest

from engine.hardware.model_pool import ModelPool, ResourceUnavailable


class _M:
    def __init__(self, n): self.n, self.unloaded = n, False
    def unload(self): self.unloaded = True


def test_third_model_evicts_least_recently_used():
    p = ModelPool(budget_mb=100)
    made = {}
    def load(n): made[n] = _M(n); return made[n]
    with p.acquire("a", load, 50): pass
    with p.acquire("b", load, 50): pass
    with p.acquire("a", load, 50): pass          # touch a -> b is now LRU
    with p.acquire("c", load, 50): pass
    assert p.loaded() == ["a", "c"] and made["b"].unloaded and not made["a"].unloaded
    assert p.loads == {"a": 1, "b": 1, "c": 1}


def test_model_larger_than_budget_is_resource_unavailable():
    with pytest.raises(ResourceUnavailable):
        with ModelPool(budget_mb=100).acquire("big", lambda n: _M(n), 500): pass


def test_unknown_vram_is_refused_not_guessed():
    with pytest.raises(ResourceUnavailable):
        with ModelPool().acquire("mystery", lambda n: _M(n)): pass


from engine.runtime.budget import ReservationLedger, probe_snapshot


def test_pool_built_from_unknown_capacity_refuses_every_load():
    ledger = ReservationLedger(ram_total=0, vram_total=0)  # unknown / unmeasured
    p = ModelPool(ledger=ledger)
    with pytest.raises(ResourceUnavailable):
        with p.acquire("a", lambda n: _M(n), 50):
            pass


def test_loaded_model_holds_a_vram_reservation():
    p = ModelPool(budget_mb=100)
    with p.acquire("a", lambda n: _M(n), 50):
        pass
    assert p.ledger.state().committed_vram == 50 * 1024 * 1024
    assert p.ledger.state().active == 1


def test_eviction_releases_the_evicted_reservation():
    p = ModelPool(budget_mb=100)
    made = {}
    def load(n):
        made[n] = _M(n)
        return made[n]
    with p.acquire("a", load, 50):
        pass
    with p.acquire("b", load, 50):
        pass
    with p.acquire("a", load, 50):
        pass
    assert p.ledger.state().committed_vram == 2 * 50 * 1024 * 1024  # a + b before c
    with p.acquire("c", load, 50):
        pass
    # b evicted -> only a + c remain
    assert p.loaded() == ["a", "c"]
    assert p.ledger.state().committed_vram == 2 * 50 * 1024 * 1024
    assert p.ledger.state().active == 2


def test_release_all_clears_reservations():
    p = ModelPool(budget_mb=100)
    with p.acquire("a", lambda n: _M(n), 50):
        pass
    with p.acquire("b", lambda n: _M(n), 50):
        pass
    assert p.release_all() == 2
    assert p.ledger.state().committed_vram == 0
    assert p.ledger.state().active == 0


def test_probe_snapshot_unknown_yields_refusing_pool():
    snap = probe_snapshot()  # no probes -> unknown
    assert snap.vram_total is None
    ledger = ReservationLedger(ram_total=snap.ram_total or 0, vram_total=snap.vram_total or 0)
    p = ModelPool(ledger=ledger)
    with pytest.raises(ResourceUnavailable):
        with p.acquire("a", lambda n: _M(n), 50):
            pass
