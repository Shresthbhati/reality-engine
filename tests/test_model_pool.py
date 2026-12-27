"""B13: LRU eviction under a VRAM budget, loads once, never an OOM crash."""
import ast
import json
import re
from pathlib import Path

import pytest

from engine.hardware import model_pool as mp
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


# ---- backend load methods (BUILD_SPEC B13: all loads go through the pool) ----------------------------------------------

class _FakeCuda:
    def __init__(self):
        self.allocated = 0.0
        self.cuda = self

    def memory_allocated(self):
        return self.allocated * 1024 * 1024

    max_memory_allocated = memory_allocated

    def reset_peak_memory_stats(self):
        pass

    def empty_cache(self):
        pass


class _Backend:
    def __init__(self, gpu, mb=0.0):
        self.gpu, self.mb, self.model, self.loads = gpu, mb, None, 0

    def load(self):
        if self.model is None:
            self.model, self.loads = object(), self.loads + 1
            self.gpu.allocated += self.mb
        return self.model

    def unload(self):
        if self.model is not None:
            self.model = None
            self.gpu.allocated -= self.mb


@pytest.fixture
def gpu(monkeypatch, tmp_path):
    fake = _FakeCuda()
    monkeypatch.setattr(mp, "_cuda", lambda: fake)
    monkeypatch.setattr(mp, "MEASURED_PATH", tmp_path / "vram.json")
    return fake


def test_backend_loads_once_and_third_evicts_lru(gpu):
    pool = mp.ModelPool(budget_mb=3600)
    a, b, c = _Backend(gpu), _Backend(gpu), _Backend(gpu)
    pool.admit("grounding_dino_tiny_fp16", a, a.load)
    pool.admit("grounding_dino_tiny_fp16", a, a.load)
    pool.admit("sam2_1_hiera_small_fp32", b, b.load)
    pool.admit("mask_rcnn", c, c.load)
    assert a.loads == 1 and a.model is None and b.model and c.model


def test_unmeasured_backend_is_measured_once_and_persisted(gpu):
    pool = mp.ModelPool(budget_mb=1000)
    a = _Backend(gpu, mb=300)
    pool.admit("new_model", a, a.load)
    assert json.loads(mp.MEASURED_PATH.read_text())["new_model"] == 300
    assert pool.used_mb == 300


def test_backend_too_big_is_refused_and_oom_is_not_a_crash(gpu):
    pool = mp.ModelPool(budget_mb=100)
    with pytest.raises(mp.ResourceUnavailable):
        pool.admit("mask_rcnn", _Backend(gpu), lambda: None)

    def oom():
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(mp.ResourceUnavailable):
        mp.ModelPool().admit("mask_rcnn", _Backend(gpu), oom)


def test_dead_and_cpu_backends_hold_no_budget(gpu):
    pool = mp.ModelPool()
    a = _Backend(gpu)
    pool.admit("mask_rcnn", a, a.load)
    del a
    assert pool.used_mb == 0
    b = _Backend(gpu)
    b.device = "cpu"
    pool.admit("mask_rcnn", b, b.load)
    assert pool.used_mb == 0


def test_make_room_for_a_model_that_is_not_kept(gpu):
    pool = mp.ModelPool(budget_mb=2000)
    a = _Backend(gpu)
    pool.admit("grounding_dino_tiny_fp16", a, a.load)
    pool.make_room("depth_anything_v2_small_fp16")  # does not fit beside 1700 MB
    assert a.model is None


def test_nested_acquire_of_same_name_loads_once():
    pool, made = mp.ModelPool(), []
    def loader(name):
        made.append(name)
        return object()

    with pool.acquire("m", loader, vram_mb=1) as x, pool.acquire("m", loader, vram_mb=1) as y:
        assert x is y
    assert made == ["m"]


def test_every_gpu_load_site_in_perception_and_reconstruction_uses_the_pool():
    """A function that puts a model on the GPU must be @pooled or call make_room()."""
    loads = re.compile(r"from_pretrained\(|build_sam2?\(|sam_model_registry\[|maskrcnn_resnet50_fpn\(weights|"
                       r"torch\.hub\.load\(|acquire_hub_model\(")
    to_gpu = re.compile(r"\.to\((self\.)?_?dev(ice)?\b|\.to\(self\._device|device=self\._device")
    missing = []
    for root in ("perception", "reconstruction"):
        for path in (Path(__file__).parents[1] / root).rglob("*.py"):
            src = path.read_text(encoding="utf-8")
            for fn in ast.walk(ast.parse(src)):
                if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    body = ast.get_source_segment(src, fn)
                    marks = body + "".join(ast.get_source_segment(src, d) for d in fn.decorator_list)
                    if loads.search(body) and to_gpu.search(body) and "pooled(" not in marks and "make_room(" not in body:
                        missing.append(f"{path.name}:{fn.name}")
    assert not missing, missing
