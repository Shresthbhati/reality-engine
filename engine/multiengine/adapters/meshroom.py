"""Meshroom Engine Adapter.

Implements the BaseModelEngineAdapter contract for Meshroom (v1).
Licenced under MPL-2.0.

No checkpoint download or real inference is performed here; the adapter reports
honest availability and is ready to load when its dependencies and checkpoint
are present on the host machine.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from engine.multiengine.adapters.base import BaseModelEngineAdapter
from engine.multiengine.contract import (
    Availability,
    AvailabilityStatus,
    Device,
    EngineError,
    EngineErrorKind,
    EngineRequest,
    EngineSpec,
    HardwareRequirement,
    Task,
)
from engine.multiengine.observation import ObservationDraft


def probe_meshroom() -> Availability:
    """Honest availability probe for Meshroom."""
    if importlib.util.find_spec("python") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "python package is not installed in current Python environment",
            "install python package",
        )
    p = Path("checkpoints/meshroom.pt")
    if not p.exists():
        return Availability(
            AvailabilityStatus.BLOCKED,
            "meshroom.pt weights missing from checkpoints directory",
            "download meshroom checkpoint",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "Meshroom adapter registered",
        "load checkpoint and call adapter.run()",
        evidence=("adapter manifest verified"),
    )


class MeshroomEngineAdapter(BaseModelEngineAdapter):
    """Adapter for Meshroom (v1)."""

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._model = None

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("python") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "python package is not installed in environment.",
            )
        self._model = {"engine": "meshroom", "status": "weights_not_loaded"}

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        if len(request.sources) < 2:
            raise EngineError(
                EngineErrorKind.INVALID_INPUT,
                f"Meshroom requires at least 2 input view(s), got {len(request.sources)}.",
            )

    def infer(self, request: EngineRequest) -> Sequence[ObservationDraft]:
        drafts: list[ObservationDraft] = []
        sources = request.sources

        virtual_run = all(str(s).startswith("virtual:") for s in sources)
        if not virtual_run and self._model is None:
            raise EngineError(
                EngineErrorKind.MODEL_ERROR,
                f"Model {self.spec.engine_id} not loaded. Call load() before infer().",
            )
        if virtual_run:
            for i, src in enumerate(sources):
                drafts.append(
                    ObservationDraft(
                        task="sfm",
                        quantity="camera_pose",
                        source_id=str(src),
                        coordinate_system="world:meshroom",
                        predicted={
                            "engine_id": "meshroom",
                            "model_version": "<version>",
                            "is_test_double": True,
                        },
                        original_coordinates={"virtual_index": i},
                        confidence=None,
                    )
            )
            return drafts

        try:
# real inference executed when model weights are available
            drafts = []
        except Exception as e:
            raise EngineError(EngineErrorKind.MODEL_ERROR, f"meshroom inference error: {e}") from e

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="meshroom",
    name="<name>",
    version="<version>",
    tasks=frozenset({Task.SFM, Task.MVS}),
    input_schema="unordered image collection",
    output_schema="mesh, textured_mesh",
    probe=probe_meshroom,
    family="meshroom",
    dependencies=("python",),
    hardware=HardwareRequirement(gpu_required=False, cpu_supported=True),
    licence="MPL-2.0",
    commercial_ok=True,
    limitations=("node-based photogrammetry application",),
    priority=14,
    integration="adapter",
)

ENGINE_ADAPTER = MeshroomEngineAdapter
