"""LRU model pool under a VRAM budget (BUILD_SPEC B13).

``acquire(name, loader, vram_mb)`` yields a loaded model, evicting least-recently-used ones until it fits.
If it cannot fit even alone it raises ``ResourceUnavailable`` (callers mark the stage ``skipped``) -- never an OOM crash.
"""
from __future__ import annotations

import json
import threading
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

#: persisted supplement to MEASURED_VRAM_MB; written the first time a model's
#: size is observed (torch.cuda measurement or explicit declaration).
VRAM_MEASURED_PATH = Path(__file__).resolve().parent / "vram_measured.json"


def _load_persisted() -> dict[str, float]:
    try:
        with VRAM_MEASURED_PATH.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    return {str(k): float(v) for k, v in (data or {}).items()}


class ResourceUnavailable(RuntimeError):
    pass


class ModelPool:
    def __init__(self, budget_mb: float = 5000.0) -> None:   # 6 GB minus 1 GB headroom
        self.budget_mb = float(budget_mb)
        self._m: OrderedDict[str, tuple[Any, float]] = OrderedDict()
        self._active: dict[str, int] = {}
        self._clear_on_idle = False
        self._lock = threading.Lock()
        self.loads: dict[str, int] = {}
        self._persisted: dict[str, float] = _load_persisted()

    @property
    def _current_mb(self) -> float:
        return sum(v for _, v in self._m.values())

    def _close(self, model: Any) -> None:
        unload = getattr(model, "unload", None)
        if callable(unload):
            unload()

    def _empty_cache(self) -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _persist(self) -> None:
        try:
            with VRAM_MEASURED_PATH.open("w", encoding="utf-8") as fh:
                json.dump(self._persisted, fh)
        except OSError:
            pass

    @property
    def used_mb(self) -> float:
        with self._lock:
            return sum(v for _, v in self._m.values())

    def loaded(self) -> list[str]:
        with self._lock:
            return list(self._m)

    def _evict_one(self) -> bool:
        for k in list(self._m.keys()):
            if self._active.get(k, 0) == 0:
                model, _ = self._m.pop(k)
                self._close(model)
                self._empty_cache()
                return True
        return False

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
                    need = self._persisted.get(name)
                if need is None:
                    raise ResourceUnavailable(f"no measured VRAM for {name!r}; pass vram_mb")
                need = float(need)
                if need > self.budget_mb:
                    raise ResourceUnavailable(
                        f"{name} needs {need:.0f} MB, whole budget is {self.budget_mb:.0f} MB"
                    )
                while self._current_mb + need > self.budget_mb:
                    if not self._evict_one():
                        raise ResourceUnavailable(
                            f"cannot free {need:.0f} MB for {name!r}: active models hold VRAM"
                        )
                model = loader(name)
                self.loads[name] = self.loads.get(name, 0) + 1
                self._m[name] = (model, need)
                self._active[name] = self._active.get(name, 0) + 1
                if name not in MEASURED_VRAM_MB and name not in self._persisted:
                    self._persisted[name] = need
                    self._persist()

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
