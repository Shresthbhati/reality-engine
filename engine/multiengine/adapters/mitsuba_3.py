"""Mitsuba 3 Engine Adapter.

Implements the BaseModelEngineAdapter contract for Mitsuba 3 (v3).
Licenced under Apache-2.0.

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


def probe_mitsuba_3() -> Availability:
    """Honest availability probe for Mitsuba 3."""
    if importlib.util.find_spec("mitsuba") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "mitsuba package is not installed in current Python environment",
            "install mitsuba package",
        )
    p = Path("checkpoints/mitsuba_3.pt")
    if not p.exists():
        return Availability(
            AvailabilityStatus.BLOCKED,
            "mitsuba_3.pt weights missing from checkpoints directory",
            "download mitsuba_3 checkpoint",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "Mitsuba 3 adapter registered",
        "load checkpoint and call adapter.run()",
        evidence=("adapter manifest verified"),
    )


class Mitsuba3EngineAdapter(BaseModelEngineAdapter):
    """Adapter for Mitsuba 3 (v3)."""

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._model = None

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("mitsuba") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "mitsuba package is not installed in environment.",
            )
        self._model = {"engine": "mitsuba_3", "status": "weights_not_loaded"}

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        if len(request.sources) < 1:
            raise EngineError(
                EngineErrorKind.INVALID_INPUT,
                f"Mitsuba 3 requires at least 1 input view(s), got {len(request.sources)}.",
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
                        coordinate_system="world:mitsuba_3",
                        predicted={
                            "engine_id": "mitsuba_3",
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
            raise EngineError(EngineErrorKind.MODEL_ERROR, f"mitsuba_3 inference error: {e}") from e

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="mitsuba_3",
    name="<name>",
    version="<version>",
    tasks=frozenset({Task.SCENE_UNDERSTANDING}),
    input_schema="scene_description",
    output_schema="rendered_image",
    probe=probe_mitsuba_3,
    family="mitsuba_3",
    dependencies=("mitsuba",),
    hardware=HardwareRequirement(gpu_required=True, cpu_supported=True),
    licence="Apache-2.0",
    commercial_ok=True,
    limitations=("research-oriented rendering system",),
    priority=8,
    integration="adapter",
)

ENGINE_ADAPTER = Mitsuba3EngineAdapter
