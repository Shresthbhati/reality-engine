"""LRU model pool under a VRAM budget (BUILD_SPEC B13).

``acquire(name, loader, vram_mb)`` yields a loaded model, evicting least-recently-used ones until it fits.
A backend with a device attribute that cannot fit runs on the CPU; anything else raises ``ResourceUnavailable`` (callers
mark the stage ``skipped`` with that reason) -- never an OOM crash.

Backends that keep their own model decorate the lazy load with ``@pooled(name)`` and provide ``unload()``; code that
loads, runs and drops a model is decorated ``@holds_models`` and calls ``make_room(name)`` first, which keeps the model
counted until the function returns. Both use the one process-wide ``default_pool()``.
"""
from __future__ import annotations

import functools
import itertools
import json
import logging
import sys
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

#: measured on the 6 GB RTX 4050 (BUILD_SPEC B13 / model_registry.py)
MEASURED_VRAM_MB = {
    "grounding_dino_tiny_fp16": 1700.0,
    "dpt_hybrid": 680.0,
    "depth_anything_v2_small_fp16": 420.0,
    "mask_rcnn": 1550.0,
    "sam2_1_hiera_small_fp32": 1670.0,
}


#: VRAM measured on this machine at the first load of a model that is not in the table above
MEASURED_PATH = Path(__file__).with_name("vram_measured.json")
MB = 1024 * 1024
log = logging.getLogger(__name__)
_SCOPES = threading.local()   # per thread: the open ``holds_models`` frames
_RUNNING = itertools.count()


#: unload hooks for models cached outside the pool; the owning module registers its own, and a finished job runs them all
JOB_UNLOADERS: list[Callable[[], None]] = []


class ResourceUnavailable(RuntimeError):
    pass


def _cuda():
    """torch.cuda when there is a usable GPU, else None."""
    try:
        import torch

        return torch.cuda if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001 -- no torch or a broken driver: nothing to budget
        return None


def _measured() -> dict[str, float]:
    try:
        return json.loads(MEASURED_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


class _Held:
    """A backend-owned model in the pool. Weak, so the pool never keeps a discarded backend's model alive."""

    def __init__(self, owner: Any) -> None:
        self.ref = weakref.ref(owner)

    def unload(self) -> None:
        owner = self.ref()
        if owner is not None:
            owner.unload()


class ModelPool:
    def __init__(self, budget_mb: float = 5000.0) -> None:   # 6 GB minus 1 GB headroom
        self.budget_mb = float(budget_mb)
        self._m: OrderedDict[str, tuple[Any, float]] = OrderedDict()
        self._active: dict[str, int] = {}
        self._clear_on_idle = False
        self._lock = threading.RLock()   # a loader may itself load through the pool
        self.loads: dict[str, int] = {}

    @property
    def used_mb(self) -> float:
        with self._lock:
            self._prune()
            return sum(v for _, v in self._m.values())

    def loaded(self) -> list[str]:
        with self._lock:
            return list(self._m)

    def _evict_one(self) -> bool:
        for k in list(self._m.keys()):
            if self._active.get(k, 0) == 0:
                model, _ = self._m.pop(k)
                unload = getattr(model, "unload", None)
                if callable(unload):
                    unload()
                cuda = sys.modules.get("torch") and _cuda()
                if cuda:
                    cuda.empty_cache()
                return True
        return False

    def _need(self, name: str, vram_mb: float | None = None) -> float | None:
        need = vram_mb if vram_mb is not None else MEASURED_VRAM_MB.get(name, _measured().get(name))
        return None if need is None else float(need)

    def _prune(self) -> None:
        """Forget backends that were discarded: their memory went with them."""
        for key in [k for k, (m, _) in self._m.items() if isinstance(m, _Held) and m.ref() is None]:
            del self._m[key]

    def _fit(self, name: str, need: float | None) -> None:
        """Evict until ``need`` MB fit. Unknown need: evict everything idle, so the first load has the whole GPU."""
        self._prune()
        if need is None:
            while self._evict_one():
                pass
            return
        if need > self.budget_mb:
            raise ResourceUnavailable(f"{name} needs {need:.0f} MB, whole budget is {self.budget_mb:.0f} MB")
        while sum(v for _, v in self._m.values()) + need > self.budget_mb:
            if not self._evict_one():
                raise ResourceUnavailable(f"cannot free {need:.0f} MB for {name!r}: active models hold VRAM")

    def make_room(self, name: str, vram_mb: float | None = None) -> None:
        """For a model the caller loads, uses and drops itself: make sure it fits first. Inside ``@holds_models`` it also
        stays counted until that function returns; an unmeasured one counts as the whole budget."""
        with self._lock:
            need = self._need(name, vram_mb)
            self._fit(name, need)
            frames = getattr(_SCOPES, "frames", None)
            if not frames or not _cuda():
                return
            key = f"{name}~running{next(_RUNNING)}"
            self._m[key] = (None, self.budget_mb if need is None else need)
            self._active[key] = 1

        def done() -> None:
            with self._lock:
                self._m.pop(key, None)
                self._active.pop(key, None)
                if not self._m:
                    self._clear_on_idle = False

        frames[-1].append(done)

    def admit(self, name: str, owner: Any, load: Callable[[], Any]) -> Any:
        """Run ``owner``'s lazy ``load()`` (a no-op when loaded) under the budget; ``owner.unload()`` evicts it.

        When it cannot fit (or the GPU is out of memory with the pool empty) an owner with a device attribute is loaded on
        the CPU instead; ponytail: that instance then stays on the CPU."""
        attr = next((a for a in ("_custom_device", "_device", "device") if hasattr(owner, a)), None)
        current = str(getattr(owner, "_device", None) or getattr(owner, "device", None) or "")
        if current.startswith("cpu"):
            return load()
        try:
            return self._admit_gpu(name, owner, load)
        except ResourceUnavailable as exc:
            if attr is None:
                raise
            log.warning("%s; running %s on CPU", exc, name)
            unload = getattr(owner, "unload", None)
            if callable(unload):
                unload()   # a half-moved model must not be reused
            setattr(owner, attr, "cpu")
            return load()

    def _admit_gpu(self, name: str, owner: Any, load: Callable[[], Any]) -> Any:
        key = f"{name}#{id(owner)}"
        with self._lock:
            held = self._m.get(key)
            if held is not None and held[0].ref() is owner:
                self._m.move_to_end(key)
                return load()
            need = self._need(name)
            self._fit(name, need)
            cuda = _cuda()
            before = 0
            if cuda and need is None:
                cuda.reset_peak_memory_stats()
                before = cuda.memory_allocated()
            try:
                result = load()
            except Exception as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                while self._evict_one():
                    pass
                try:
                    result = load()
                except Exception as again:
                    raise ResourceUnavailable(f"{name}: GPU out of memory with the pool empty: {again}") from again
            device = str(getattr(owner, "_device", None) or getattr(owner, "device", None) or "")
            if not cuda or device.startswith("cpu"):
                return result
            if need is None:
                need = (cuda.max_memory_allocated() - before) / MB
                if need <= 0:
                    return result
                MEASURED_PATH.write_text(json.dumps({**_measured(), name: round(need, 1)}, indent=1), encoding="utf-8")
            self._m[key] = (_Held(owner), need)
            return result

    def release(self, name: str) -> bool:
        """Unload and remove ``name`` from the pool if present and idle."""
        with self._lock:
            if self._active.get(name, 0) > 0:
                self._clear_on_idle = True
                return False
            item = self._m.pop(name, None)
        if item is None:
            return False
        model, _ = item
        unload = getattr(model, "unload", None)
        if callable(unload):
            unload()
        return True

    def clear(self) -> None:
        """Unload and evict all idle models; defer active ones until their call exits."""
        to_unload: list[Any] = []
        with self._lock:
            for k in list(self._m.keys()):
                if self._active.get(k, 0) == 0:
                    model, _ = self._m.pop(k)
                    to_unload.append(model)
            if self._m:
                self._clear_on_idle = True
        for model in to_unload:
            unload = getattr(model, "unload", None)
            if callable(unload):
                unload()

    @contextmanager
    def acquire(self, name: str, loader: Callable[[str], Any], vram_mb: float | None = None) -> Iterator[Any]:
        with self._lock:
            if name in self._m:
                self._m.move_to_end(name)
                model = self._m[name][0]
                self._active[name] = self._active.get(name, 0) + 1
            else:
                need = vram_mb if vram_mb is not None else MEASURED_VRAM_MB.get(name)
                if need is None:
                    raise ResourceUnavailable(f"no measured VRAM for {name!r}; pass vram_mb")
                need = float(need)
                if need > self.budget_mb:
                    raise ResourceUnavailable(f"{name} needs {need:.0f} MB, whole budget is {self.budget_mb:.0f} MB")
                while sum(v for _, v in self._m.values()) + need > self.budget_mb:
                    if not self._evict_one():
                        raise ResourceUnavailable(f"cannot free {need:.0f} MB for {name!r}: active models hold VRAM")
                model = loader(name)
                self.loads[name] = self.loads.get(name, 0) + 1
                self._m[name] = (model, need)
                self._active[name] = self._active.get(name, 0) + 1

        failed = False
        try:
            yield model
        except BaseException:
            failed = True
            raise
        finally:
            unload_model = None
            with self._lock:
                rem = max(0, self._active.get(name, 1) - 1)
                if rem == 0:
                    self._active.pop(name, None)
                    if failed or self._clear_on_idle:
                        item = self._m.pop(name, None)
                        if item is not None:
                            unload_model = item[0]
                    if not self._m:
                        self._clear_on_idle = False
                else:
                    self._active[name] = rem
            if unload_model is not None:
                unload = getattr(unload_model, "unload", None)
                if callable(unload):
                    unload()


_DEFAULT: ModelPool | None = None


def default_pool() -> ModelPool:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = ModelPool()
    return _DEFAULT


def holds_models(fn):
    """For a function that loads, uses and drops models: what its ``make_room`` calls reserve is counted until it returns."""
    @functools.wraps(fn)
    def inner(*args, **kwargs):
        frames = _SCOPES.__dict__.setdefault("frames", [])
        frames.append([])
        try:
            return fn(*args, **kwargs)
        finally:
            for done in frames.pop():
                done()
    return inner


def pooled(name: str | Callable[[Any], str]):
    """Decorator for a backend's lazy load method (idempotent, and the backend has ``unload()``)."""
    def wrap(load):
        @functools.wraps(load)
        def inner(self, *args, **kwargs):
            return default_pool().admit(name if isinstance(name, str) else name(self), self,
                                        lambda: load(self, *args, **kwargs))
        return inner
    return wrap
