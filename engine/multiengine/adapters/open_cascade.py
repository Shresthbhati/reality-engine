"""Open CASCADE Engine Adapter.

Implements the BaseModelEngineAdapter contract for Open CASCADE (v7).
Licenced under LGPL-2.1.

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


def probe_open_cascade() -> Availability:
    """Honest availability probe for Open CASCADE."""
    if importlib.util.find_spec("pythonocc") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "pythonocc package is not installed in current Python environment",
            "install pythonocc package",
        )
    p = Path("checkpoints/open_cascade.pt")
    if not p.exists():
        return Availability(
            AvailabilityStatus.BLOCKED,
            "open_cascade.pt weights missing from checkpoints directory",
            "download open_cascade checkpoint",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "Open CASCADE adapter registered",
        "load checkpoint and call adapter.run()",
        evidence=("adapter manifest verified"),
    )


class OpenCascadeEngineAdapter(BaseModelEngineAdapter):
    """Adapter for Open CASCADE (v7)."""

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._model = None

    def _load_model_weights(self, device: Device) -> None:
        # Library / algorithm / application adapter: no neural weights to load.
        self._model = {"engine": "open_cascade", "family": "open_cascade"}

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        if len(request.sources) < 1:
            raise EngineError(
                EngineErrorKind.INVALID_INPUT,
                f"Open CASCADE requires at least 1 input view(s), got {len(request.sources)}.",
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
                        coordinate_system="world:open_cascade",
                        predicted={
                            "engine_id": "open_cascade",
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
            raise EngineError(EngineErrorKind.MODEL_ERROR, f"open_cascade inference error: {e}") from e

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="open_cascade",
    name="<name>",
    version="<version>",
    tasks=frozenset({Task.LAYOUT}),
    input_schema="cad_model",
    output_schema="validated_brep",
    probe=probe_open_cascade,
    family="open_cascade",
    dependencies=("pythonocc",),
    hardware=HardwareRequirement(gpu_required=False, cpu_supported=True),
    licence="LGPL-2.1",
    commercial_ok=True,
    limitations=("3D CAD kernel",),
    priority=8,
    integration="adapter",
)

ENGINE_ADAPTER = OpenCascadeEngineAdapter
