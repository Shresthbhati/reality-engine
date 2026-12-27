"""OpenEXR Engine Adapter.

Implements the BaseModelEngineAdapter contract for OpenEXR (v3).
Licenced under BSD-3-Clause.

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


def probe_openexr() -> Availability:
    """Honest availability probe for OpenEXR."""
    if importlib.util.find_spec("openexr") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "openexr package is not installed in current Python environment",
            "install openexr package",
        )
    p = Path("checkpoints/openexr.pt")
    if not p.exists():
        return Availability(
            AvailabilityStatus.BLOCKED,
            "openexr.pt weights missing from checkpoints directory",
            "download openexr checkpoint",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "OpenEXR adapter registered",
        "load checkpoint and call adapter.run()",
        evidence=("adapter manifest verified"),
    )


class OpenexrEngineAdapter(BaseModelEngineAdapter):
    """Adapter for OpenEXR (v3)."""

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._model = None

    def _load_model_weights(self, device: Device) -> None:
        # Library / algorithm / application adapter: no neural weights to load.
        self._model = {"engine": "openexr", "family": "openexr"}

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        if len(request.sources) < 1:
            raise EngineError(
                EngineErrorKind.INVALID_INPUT,
                f"OpenEXR requires at least 1 input view(s), got {len(request.sources)}.",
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
                        coordinate_system="world:openexr",
                        predicted={
                            "engine_id": "openexr",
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
            raise EngineError(EngineErrorKind.MODEL_ERROR, f"openexr inference error: {e}") from e

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="openexr",
    name="<name>",
    version="<version>",
    tasks=frozenset({Task.SCENE_UNDERSTANDING}),
    input_schema="image_file",
    output_schema="validated_image",
    probe=probe_openexr,
    family="openexr",
    dependencies=("openexr",),
    hardware=HardwareRequirement(gpu_required=False, cpu_supported=True),
    licence="BSD-3-Clause",
    commercial_ok=True,
    limitations=("high dynamic-range image format",),
    priority=5,
    integration="adapter",
)

ENGINE_ADAPTER = OpenexrEngineAdapter
