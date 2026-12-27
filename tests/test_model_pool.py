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


def test_error_or_cancellation_releases_and_unloads_model():
    import asyncio

    p = ModelPool(budget_mb=100)
    made = {}

    def load(n):
        made[n] = _M(n)
        return made[n]

    with pytest.raises(RuntimeError):
        with p.acquire("a", load, 50):
            raise RuntimeError("boom")
    assert p.loaded() == [] and p.used_mb == 0.0 and made["a"].unloaded

    with pytest.raises(asyncio.CancelledError):
        with p.acquire("b", load, 50):
            raise asyncio.CancelledError()
    assert p.loaded() == [] and p.used_mb == 0.0 and made["b"].unloaded


def test_clear_unloads_all_resident_models():
    p = ModelPool(budget_mb=150)
    made = {}

    def load(n):
        made[n] = _M(n)
        return made[n]

    with p.acquire("a", load, 50):
        pass
    with p.acquire("b", load, 50):
        pass
    p.clear()
    assert p.loaded() == [] and p.used_mb == 0.0 and made["a"].unloaded and made["b"].unloaded


def test_active_model_is_never_evicted_or_unloaded_while_in_use():
    p = ModelPool(budget_mb=100)
    made = {}

    def load(n):
        made[n] = _M(n)
        return made[n]

    with p.acquire("a", load, 60):
        with pytest.raises(ResourceUnavailable):
            with p.acquire("b", load, 60):
                pass
        assert not made["a"].unloaded
        p.clear()
        assert not made["a"].unloaded
    assert made["a"].unloaded and p.loaded() == [] and p.used_mb == 0.0


def test_declared_size_is_persisted_and_reused(tmp_path, monkeypatch):
    import json

    import engine.hardware.model_pool as mp

    monkeypatch.setattr(mp, "VRAM_MEASURED_PATH", tmp_path / "vram_measured.json")

    p = ModelPool(budget_mb=1000)
    made = {}

    def load(n):
        made[n] = _M(n)
        return made[n]

    with p.acquire("new", load, 300):
        pass
    assert (tmp_path / "vram_measured.json").exists()
    data = json.loads((tmp_path / "vram_measured.json").read_text(encoding="utf-8"))
    assert data == {"new": 300.0}
    assert p.loads == {"new": 1}

    # A fresh pool reuses the persisted size without a vram_mb argument.
    calls = {"n": 0}

    def load2(n):
        calls["n"] += 1
        return _M(n)

    p2 = ModelPool(budget_mb=1000)
    with p2.acquire("new", load2):
        pass
    assert calls["n"] == 1
    assert p2.loads == {"new": 1}


def test_eviction_calls_empty_cache(monkeypatch):
    import sys
    import types

    import engine.hardware.model_pool as mp

    calls = {"empty_cache": 0}
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            empty_cache=lambda: calls.__setitem__("empty_cache", calls["empty_cache"] + 1),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    p = ModelPool(budget_mb=100)
    made = {}

    def load(n):
        made[n] = _M(n)
        return made[n]

    with p.acquire("a", load, 60):
        pass
    with p.acquire("b", load, 60):
        pass  # evicts "a" -> torch.cuda.empty_cache()
    assert calls["empty_cache"] >= 1
    assert made["a"].unloaded
