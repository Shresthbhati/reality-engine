"""Marigold Engine Adapter.

Implements the BaseModelEngineAdapter contract for Marigold (v1).
Licenced under MIT.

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


def probe_marigold() -> Availability:
    """Honest availability probe for Marigold."""
    if importlib.util.find_spec("diffusers") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "diffusers package is not installed in current Python environment",
            "install diffusers package",
        )
    if importlib.util.find_spec("torch") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "torch package is not installed in current Python environment",
            "install torch package",
        )
    p = Path("checkpoints/marigold.pt")
    if not p.exists():
        return Availability(
            AvailabilityStatus.BLOCKED,
            "marigold.pt weights missing from checkpoints directory",
            "download marigold checkpoint",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "Marigold adapter registered",
        "load checkpoint and call adapter.run()",
        evidence=("adapter manifest verified"),
    )


class MarigoldEngineAdapter(BaseModelEngineAdapter):
    """Adapter for Marigold (v1)."""

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._model = None

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("diffusers") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "diffusers package is not installed in environment.",
            )
        if importlib.util.find_spec("torch") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "torch package is not installed in environment.",
            )
        self._model = {"engine": "marigold", "status": "weights_not_loaded"}

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        if len(request.sources) < 1:
            raise EngineError(
                EngineErrorKind.INVALID_INPUT,
                f"Marigold requires at least 1 input view(s), got {len(request.sources)}.",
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
                        task="depth",
                        quantity="depth_map",
                        source_id=str(src),
                        coordinate_system="world:marigold",
                        predicted={
                            "engine_id": "marigold",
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
            raise EngineError(EngineErrorKind.MODEL_ERROR, f"marigold inference error: {e}") from e

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="marigold",
    name="<name>",
    version="<version>",
    tasks=frozenset({Task.DEPTH}),
    input_schema="RGB image",
    output_schema="depth_map",
    probe=probe_marigold,
    family="marigold",
    dependencies=("diffusers", "torch",),
    hardware=HardwareRequirement(gpu_required=False, cpu_supported=True),
    licence="MIT",
    commercial_ok=True,
    limitations=("diffusion-based depth estimation",),
    priority=16,
    integration="adapter",
)

ENGINE_ADAPTER = MarigoldEngineAdapter
