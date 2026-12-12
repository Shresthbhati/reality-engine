"""LRU model pool under a VRAM budget (BUILD_SPEC B13).

``acquire(name, loader, vram_mb)`` yields a loaded model, evicting least-recently-used ones until it fits.
If it cannot fit even alone it raises ``ResourceUnavailable`` (callers mark the stage ``skipped``) -- never an OOM crash.

P2 integration: admission goes through the runtime budget kernel (``engine.runtime.budget``). Every loaded model holds a
VRAM reservation in a ``ReservationLedger`` for its lifetime; evicting a model releases its reservation. A pool built
from an unknown capacity (0 VRAM) refuses every load, so an unmeasured machine cannot silently over-commit. The ledger
is the single source of truth for committed VRAM; ``budget_mb`` is only the default when no ledger is supplied.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from engine.runtime.budget import Reservation, ReservationLedger, ResourceRequest

#: measured on the 6 GB RTX 4050 (BUILD_SPEC B13)
MEASURED_VRAM_MB = {"grounding_dino_tiny_fp16": 1700.0, "dpt_hybrid": 680.0, "depth_anything_v2_small_fp16": 420.0, "mask_rcnn": 1550.0, "owl_vit_base_patch32": 600.0, "torchvision_coco_fasterrcnn": 200.0}


class ResourceUnavailable(RuntimeError):
    pass


def _mb_to_bytes(mb: float) -> int:
    return int(round(float(mb) * 1024 * 1024))


class ModelPool:
    def __init__(self, budget_mb: float = 5000.0, *, ledger: ReservationLedger | None = None,
                 holder: str = "model_pool") -> None:   # 6 GB minus 1 GB headroom
        self.budget_mb = float(budget_mb)
        self._holder = holder
        if ledger is None:
            ledger = ReservationLedger(ram_total=0, vram_total=_mb_to_bytes(self.budget_mb))
        self.ledger = ledger
        # entries: name -> (model, need_bytes, reservation)
        self._m: OrderedDict[str, tuple[Any, int, Reservation]] = OrderedDict()
        self.loads: dict[str, int] = {}

    @property
    def used_mb(self) -> float:
        return sum(v for _, v, _ in self._m.values()) / (1024 * 1024)

    @property
    def used_bytes(self) -> int:
        return sum(v for _, v, _ in self._m.values())

    @property
    def capacity_bytes(self) -> int:
        return self.ledger.state().vram_total

    def loaded(self) -> list[str]:
        return list(self._m)

    def _evict_one(self) -> None:
        name, (model, _, reservation) = self._m.popitem(last=False)
        unload = getattr(model, "unload", None)
        if callable(unload):
            unload()
        self.ledger.release(reservation)

    @contextmanager
    def acquire(self, name: str, loader: Callable[[str], Any], vram_mb: float | None = None) -> Iterator[Any]:
        if name in self._m:
            self._m.move_to_end(name)
            yield self._m[name][0]
            return
        need_mb = vram_mb if vram_mb is not None else MEASURED_VRAM_MB.get(name)
        if need_mb is None:
            raise ResourceUnavailable(f"no measured VRAM for {name!r}; pass vram_mb")
        need_bytes = _mb_to_bytes(need_mb)
        if need_bytes <= 0:
            raise ResourceUnavailable(f"{name} needs 0 VRAM; nothing to admit")
        capacity = self.ledger.state().vram_total
        if need_bytes > capacity:
            raise ResourceUnavailable(f"{name} needs {need_mb:.0f} MB, whole budget is {capacity / (1024*1024):.0f} MB")
        # evict until it fits (or nothing left to evict)
        while True:
            committed = self.ledger.state().committed_vram
            if committed + need_bytes <= capacity:
                break
            if not self._m:
                break
            self._evict_one()
        committed = self.ledger.state().committed_vram
        if committed + need_bytes > capacity:
            raise ResourceUnavailable(f"{name} needs {need_mb:.0f} MB but only { (capacity - committed)/(1024*1024):.0f} MB free")
        reservation = self.ledger.try_reserve(ResourceRequest(vram_bytes=need_bytes), holder=self._holder)
        if reservation is None:
            raise ResourceUnavailable(f"admission denied for {name!r} (capacity {capacity} bytes, committed {committed} bytes)")
        try:
            model = loader(name)
        except Exception:
            self.ledger.release(reservation)
            raise
        self.loads[name] = self.loads.get(name, 0) + 1
        self._m[name] = (model, need_bytes, reservation)
        yield model
        # reservation stays held while the model is cached; released on eviction or teardown

    def release_all(self) -> int:
        """Release every cached model and its reservation. For teardown."""
        n = 0
        while self._m:
            name, (model, _, reservation) = self._m.popitem(last=False)
            unload = getattr(model, "unload", None)
            if callable(unload):
                unload()
            if self.ledger.release(reservation):
                n += 1
        return n
