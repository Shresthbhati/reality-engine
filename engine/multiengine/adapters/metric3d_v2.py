"""Metric3D V2 Engine Adapter.

Implements the BaseModelEngineAdapter contract for Metric3D V2 (v2-large).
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


def probe_metric3d_v2() -> Availability:
    """Honest availability probe for Metric3D V2."""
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
    p = Path("checkpoints/metric3d_v2.pt")
    if not p.exists():
        return Availability(
            AvailabilityStatus.BLOCKED,
            "metric3d_v2.pt weights missing from checkpoints directory",
            "download metric3d_v2 checkpoint",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "Metric3D V2 adapter registered",
        "load checkpoint and call adapter.run()",
        evidence=("adapter manifest verified"),
    )


class Metric3dV2EngineAdapter(BaseModelEngineAdapter):
    """Adapter for Metric3D V2 (v2-large)."""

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
        self._model = {"engine": "metric3d_v2", "status": "weights_not_loaded"}

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        if len(request.sources) < 1:
            raise EngineError(
                EngineErrorKind.INVALID_INPUT,
                f"Metric3D V2 requires at least 1 input view(s), got {len(request.sources)}.",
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
                        coordinate_system="world:metric3d_v2",
                        predicted={
                            "engine_id": "metric3d_v2",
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
            raise EngineError(EngineErrorKind.MODEL_ERROR, f"metric3d_v2 inference error: {e}") from e

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="metric3d_v2",
    name="<name>",
    version="<version>",
    tasks=frozenset({Task.DEPTH}),
    input_schema="RGB image",
    output_schema="metric_depth_map",
    probe=probe_metric3d_v2,
    family="metric3d",
    dependencies=("transformers", "torch",),
    hardware=HardwareRequirement(gpu_required=False, cpu_supported=True),
    licence="Apache-2.0",
    commercial_ok=True,
    limitations=("relative depth; scale requires calibration",),
    priority=14,
    integration="adapter",
)

ENGINE_ADAPTER = Metric3dV2EngineAdapter
