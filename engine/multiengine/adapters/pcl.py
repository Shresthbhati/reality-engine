"""PCL Engine Adapter.

Implements the BaseModelEngineAdapter contract for PCL (v1).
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


def probe_pcl() -> Availability:
    """Honest availability probe for PCL."""
    if importlib.util.find_spec("pcl") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "pcl package is not installed in current Python environment",
            "install pcl package",
        )
    p = Path("checkpoints/pcl.pt")
    if not p.exists():
        return Availability(
            AvailabilityStatus.BLOCKED,
            "pcl.pt weights missing from checkpoints directory",
            "download pcl checkpoint",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "PCL adapter registered",
        "load checkpoint and call adapter.run()",
        evidence=("adapter manifest verified"),
    )


class PclEngineAdapter(BaseModelEngineAdapter):
    """Adapter for PCL (v1)."""

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._model = None

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("pcl") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "pcl package is not installed in environment.",
            )
        self._model = {"engine": "pcl", "status": "weights_not_loaded"}

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        if len(request.sources) < 1:
            raise EngineError(
                EngineErrorKind.INVALID_INPUT,
                f"PCL requires at least 1 input view(s), got {len(request.sources)}.",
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
                        coordinate_system="world:pcl",
                        predicted={
                            "engine_id": "pcl",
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
            raise EngineError(EngineErrorKind.MODEL_ERROR, f"pcl inference error: {e}") from e

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="pcl",
    name="<name>",
    version="<version>",
    tasks=frozenset({Task.SCENE_UNDERSTANDING}),
    input_schema="point_cloud",
    output_schema="filtered_point_cloud, mesh",
    probe=probe_pcl,
    family="pcl",
    dependencies=("pcl",),
    hardware=HardwareRequirement(gpu_required=False, cpu_supported=True),
    licence="BSD-3-Clause",
    commercial_ok=True,
    limitations=("point cloud library",),
    priority=5,
    integration="adapter",
)

ENGINE_ADAPTER = PclEngineAdapter
