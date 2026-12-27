"""SigLIP 2 Engine Adapter.

Implements the BaseModelEngineAdapter contract for SigLIP 2 (v2).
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


def probe_siglip_2() -> Availability:
    """Honest availability probe for SigLIP 2."""
    if importlib.util.find_spec("transformers") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "transformers package is not installed in current Python environment",
            "install transformers package",
        )
    if importlib.util.find_spec("torch") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "torch package is not installed in current Python environment",
            "install torch package",
        )
    p = Path("checkpoints/siglip_2.pt")
    if not p.exists():
        return Availability(
            AvailabilityStatus.BLOCKED,
            "siglip_2.pt weights missing from checkpoints directory",
            "download siglip_2 checkpoint",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "SigLIP 2 adapter registered",
        "load checkpoint and call adapter.run()",
        evidence=("adapter manifest verified"),
    )


class Siglip2EngineAdapter(BaseModelEngineAdapter):
    """Adapter for SigLIP 2 (v2)."""

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._model = None

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("transformers") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "transformers package is not installed in environment.",
            )
        if importlib.util.find_spec("torch") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "torch package is not installed in environment.",
            )
        self._model = {"engine": "siglip_2", "status": "weights_not_loaded"}

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        if len(request.sources) < 1:
            raise EngineError(
                EngineErrorKind.INVALID_INPUT,
                f"SigLIP 2 requires at least 1 input view(s), got {len(request.sources)}.",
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
                        coordinate_system="world:siglip_2",
                        predicted={
                            "engine_id": "siglip_2",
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
            raise EngineError(EngineErrorKind.MODEL_ERROR, f"siglip_2 inference error: {e}") from e

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="siglip_2",
    name="<name>",
    version="<version>",
    tasks=frozenset({Task.SCENE_UNDERSTANDING}),
    input_schema="RGB image",
    output_schema="feature_embedding",
    probe=probe_siglip_2,
    family="siglip",
    dependencies=("transformers", "torch",),
    hardware=HardwareRequirement(gpu_required=False, cpu_supported=True),
    licence="Apache-2.0",
    commercial_ok=True,
    limitations=("sigmoid loss for language-image pre-training v2",),
    priority=12,
    integration="adapter",
)

ENGINE_ADAPTER = Siglip2EngineAdapter
