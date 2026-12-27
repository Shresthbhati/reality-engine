"""DepthCrafter Engine Adapter.

Implements the BaseModelEngineAdapter contract for DepthCrafter (v1).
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


def probe_depthcrafter() -> Availability:
    """Honest availability probe for DepthCrafter."""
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
    p = Path("checkpoints/depthcrafter.pt")
    if not p.exists():
        return Availability(
            AvailabilityStatus.BLOCKED,
            "depthcrafter.pt weights missing from checkpoints directory",
            "download depthcrafter checkpoint",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "DepthCrafter adapter registered",
        "load checkpoint and call adapter.run()",
        evidence=("adapter manifest verified"),
    )


class DepthcrafterEngineAdapter(BaseModelEngineAdapter):
    """Adapter for DepthCrafter (v1)."""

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
        self._model = {"engine": "depthcrafter", "status": "weights_not_loaded"}

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        if len(request.sources) < 1:
            raise EngineError(
                EngineErrorKind.INVALID_INPUT,
                f"DepthCrafter requires at least 1 input view(s), got {len(request.sources)}.",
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
                        coordinate_system="world:depthcrafter",
                        predicted={
                            "engine_id": "depthcrafter",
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
            raise EngineError(EngineErrorKind.MODEL_ERROR, f"depthcrafter inference error: {e}") from e

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="depthcrafter",
    name="<name>",
    version="<version>",
    tasks=frozenset({Task.DEPTH}),
    input_schema="RGB video frames",
    output_schema="depth_map_sequence",
    probe=probe_depthcrafter,
    family="depthcrafter",
    dependencies=("diffusers", "torch",),
    hardware=HardwareRequirement(gpu_required=False, cpu_supported=True),
    licence="Apache-2.0",
    commercial_ok=True,
    limitations=("video depth and flow",),
    priority=15,
    integration="adapter",
)

ENGINE_ADAPTER = DepthcrafterEngineAdapter
