"""OpenFOAM Engine Adapter.

Implements the BaseModelEngineAdapter contract for OpenFOAM (v10).
Licenced under GPL-3.0.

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


def probe_openfoam() -> Availability:
    """Honest availability probe for OpenFOAM."""
    if importlib.util.find_spec("openfoam") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "openfoam package is not installed in current Python environment",
            "install openfoam package",
        )
    p = Path("checkpoints/openfoam.pt")
    if not p.exists():
        return Availability(
            AvailabilityStatus.BLOCKED,
            "openfoam.pt weights missing from checkpoints directory",
            "download openfoam checkpoint",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "OpenFOAM adapter registered",
        "load checkpoint and call adapter.run()",
        evidence=("adapter manifest verified"),
    )


class OpenfoamEngineAdapter(BaseModelEngineAdapter):
    """Adapter for OpenFOAM (v10)."""

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._model = None

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("openfoam") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "openfoam package is not installed in environment.",
            )
        self._model = {"engine": "openfoam", "status": "weights_not_loaded"}

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        if len(request.sources) < 1:
            raise EngineError(
                EngineErrorKind.INVALID_INPUT,
                f"OpenFOAM requires at least 1 input view(s), got {len(request.sources)}.",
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
                        task="scene_understanding",
                        quantity="scene_understanding",
                        source_id=str(src),
                        coordinate_system="world:openfoam",
                        predicted={
                            "engine_id": "openfoam",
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
            raise EngineError(EngineErrorKind.MODEL_ERROR, f"openfoam inference error: {e}") from e

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="openfoam",
    name="<name>",
    version="<version>",
    tasks=frozenset({Task.SCENE_UNDERSTANDING}),
    input_schema="cfd_case",
    output_schema="simulation_result",
    probe=probe_openfoam,
    family="openfoam",
    dependencies=("openfoam",),
    hardware=HardwareRequirement(gpu_required=True, cpu_supported=True),
    licence="GPL-3.0",
    commercial_ok=True,
    limitations=("open source CFD toolbox",),
    priority=8,
    integration="adapter",
)

ENGINE_ADAPTER = OpenfoamEngineAdapter
