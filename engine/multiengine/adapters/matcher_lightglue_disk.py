"""DISK + LightGlue matching as an engine (wraps the ``engine_groups`` model adapter).

``sources`` are image ids; ``payload['image_paths']`` maps them to files (an id that is itself a path needs no entry).
``payload['pairs']`` picks the pairs to match; the default is each source with the next one.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from pathlib import Path

from engine.multiengine.adapters.base import BaseModelEngineAdapter
from engine.multiengine.contract import (
    Availability,
    AvailabilityStatus,
    CheckpointRequirement,
    Device,
    EngineError,
    EngineErrorKind,
    EngineRequest,
    EngineSpec,
    HardwareRequirement,
    Task,
)
from engine.multiengine.observation import ObservationDraft
from perception.model_registry import _TORCH_HOME

#: the files kornia's DISK.from_pretrained("depth") and LightGlue(features="disk") load from the torch hub cache
_WEIGHTS = ("depth-save.pth", "disk_lightglue_v0-1_arxiv-pth")


def _probe() -> Availability:
    missing = [m for m in ("torch", "kornia", "cv2") if importlib.util.find_spec(m) is None]
    if missing:
        return Availability(AvailabilityStatus.BLOCKED, f"missing dependencies: {', '.join(missing)}", "install the perception extra")
    absent = [w for w in _WEIGHTS if not (_TORCH_HOME / w).is_file()]
    if absent:
        return Availability(AvailabilityStatus.BLOCKED, f"checkpoint not in the torch hub cache: {', '.join(absent)}",
                            "run kornia DISK and LightGlue once with network access")
    return Availability(AvailabilityStatus.AVAILABLE, "kornia and cached DISK + LightGlue weights found",
                        evidence=tuple(str(_TORCH_HOME / w) for w in _WEIGHTS))


class LightGlueDiskEngineAdapter(BaseModelEngineAdapter):
    @staticmethod
    def _paths(request: EngineRequest) -> dict[str, str]:
        given = request.payload.get("image_paths") or {}
        return {s: str(given.get(s, s)) for s in request.sources}

    @staticmethod
    def _pairs(request: EngineRequest) -> list[tuple[str, str]]:
        # ponytail: consecutive pairs only; pass payload["pairs"] for wider or retrieval-driven pairing
        return [tuple(p) for p in request.payload.get("pairs") or zip(request.sources, request.sources[1:])]

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        pairs, paths = self._pairs(request), self._paths(request)
        if not pairs:
            raise EngineError(EngineErrorKind.INVALID_INPUT, "matching needs at least two images")
        bad = sorted({i for p in pairs for i in p if i not in paths or not Path(paths[i]).is_file()})
        if bad:
            raise EngineError(EngineErrorKind.INVALID_INPUT, f"no image file for source(s): {', '.join(bad)}")

    def _load_model_weights(self, device: Device) -> None:
        from engine_groups.feature_matching.models.lightglue_disk.adapter import (
            LightGlueDiskModelAdapter,
        )

        self._model = LightGlueDiskModelAdapter(device=str(device))
        self._model.load()

    def _unload_model_weights(self) -> None:
        if self._model is not None:
            self._model.unload()

    def infer(self, request: EngineRequest) -> Sequence[ObservationDraft]:
        from engine_contracts.model_io import ModelInput

        paths, drafts = self._paths(request), []
        for a, b in self._pairs(request):
            payload = {"image_a": paths[a], "image_b": paths[b], "eid_a": a, "eid_b": b}
            out = self._model.run(ModelInput(model_id=self._model.model_id(), payload=payload, format="image_pair"))
            if not out.ok():
                raise EngineError(EngineErrorKind.MODEL_ERROR, "; ".join(out.errors))
            got = out.results.items[0].payload
            drafts.append(ObservationDraft(
                task=Task.FEATURE_MATCHING.value,
                quantity="correspondences",
                source_id=a,
                coordinate_system="image_pixels",
                predicted={k: v for k, v in got.items() if k != "image_a"},
            ))
        return drafts


SPEC = EngineSpec(
    engine_id="lightglue_disk",
    name="DISK + LightGlue (kornia)",
    version="1.0.0",
    tasks=frozenset({Task.FEATURE_MATCHING}),
    input_schema="image_pairs",
    output_schema="verified_correspondences",
    probe=_probe,
    family="lightglue",
    dependencies=("torch", "kornia", "cv2"),
    checkpoints=tuple(CheckpointRequirement(w, path=str(_TORCH_HOME / w)) for w in _WEIGHTS),
    hardware=HardwareRequirement(cpu_supported=True),
    licence="Apache-2.0",
    commercial_ok=True,
    tests=("tests/test_engine_groups_registry.py",),
    integration="adapter",
)
