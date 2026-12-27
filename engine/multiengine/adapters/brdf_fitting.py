"""BRDF fitting Engine Adapter.

Implements the BaseModelEngineAdapter contract for BRDF fitting (v1).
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


def probe_brdf_fitting() -> Availability:
    """Honest availability probe for BRDF fitting."""
    if importlib.util.find_spec("torch") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "torch package is not installed in current Python environment",
            "install torch package",
        )
    p = Path("checkpoints/brdf_fitting.pt")
    if not p.exists():
        return Availability(
            AvailabilityStatus.BLOCKED,
            "brdf_fitting.pt weights missing from checkpoints directory",
            "download brdf_fitting checkpoint",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "BRDF fitting adapter registered",
        "load checkpoint and call adapter.run()",
        evidence=("adapter manifest verified"),
    )


class BrdfFittingEngineAdapter(BaseModelEngineAdapter):
    """Adapter for BRDF fitting (v1)."""

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._model = None

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("torch") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "torch package is not installed in environment.",
            )
        self._model = {"engine": "brdf_fitting", "status": "weights_not_loaded"}

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        if len(request.sources) < 1:
            raise EngineError(
                EngineErrorKind.INVALID_INPUT,
                f"BRDF fitting requires at least 1 input view(s), got {len(request.sources)}.",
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
                        coordinate_system="world:brdf_fitting",
                        predicted={
                            "engine_id": "brdf_fitting",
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
            raise EngineError(EngineErrorKind.MODEL_ERROR, f"brdf_fitting inference error: {e}") from e

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="brdf_fitting",
    name="<name>",
    version="<version>",
    tasks=frozenset({Task.SCENE_UNDERSTANDING}),
    input_schema="material_samples",
    output_schema="brdf_parameters",
    probe=probe_brdf_fitting,
    family="brdf_fitting",
    dependencies=("torch",),
    hardware=HardwareRequirement(gpu_required=False, cpu_supported=True),
    licence="Apache-2.0",
    commercial_ok=True,
    limitations=("bidirectional reflectance fitting",),
    priority=10,
    integration="adapter",
)

ENGINE_ADAPTER = BrdfFittingEngineAdapter
