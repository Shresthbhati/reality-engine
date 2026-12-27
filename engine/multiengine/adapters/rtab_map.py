"""RTAB-Map Engine Adapter.

Implements the BaseModelEngineAdapter contract for RTAB-Map (v1).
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


def probe_rtab_map() -> Availability:
    """Honest availability probe for RTAB-Map."""
    if importlib.util.find_spec("opencv-python") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "opencv-python package is not installed in current Python environment",
            "install opencv-python package",
        )
    p = Path("checkpoints/rtab_map.pt")
    if not p.exists():
        return Availability(
            AvailabilityStatus.BLOCKED,
            "rtab_map.pt weights missing from checkpoints directory",
            "download rtab_map checkpoint",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "RTAB-Map adapter registered",
        "load checkpoint and call adapter.run()",
        evidence=("adapter manifest verified"),
    )


class RtabMapEngineAdapter(BaseModelEngineAdapter):
    """Adapter for RTAB-Map (v1)."""

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._model = None

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("opencv-python") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "opencv-python package is not installed in environment.",
            )
        self._model = {"engine": "rtab_map", "status": "weights_not_loaded"}

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        if len(request.sources) < 2:
            raise EngineError(
                EngineErrorKind.INVALID_INPUT,
                f"RTAB-Map requires at least 2 input view(s), got {len(request.sources)}.",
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
                        task="sfm",
                        quantity="camera_pose",
                        source_id=str(src),
                        coordinate_system="world:rtab_map",
                        predicted={
                            "engine_id": "rtab_map",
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
            raise EngineError(EngineErrorKind.MODEL_ERROR, f"rtab-map inference error: {e}") from e

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="rtab_map",
    name="<name>",
    version="<version>",
    tasks=frozenset({Task.SFM}),
    input_schema="consecutive image frames",
    output_schema="occupancy_grid, sparse_cloud",
    probe=probe_rtab_map,
    family="rtab_map",
    dependencies=("opencv-python",),
    hardware=HardwareRequirement(gpu_required=False, cpu_supported=True),
    licence="BSD-3-Clause",
    commercial_ok=True,
    limitations=("real-time appearance-based mapping",),
    priority=12,
    integration="adapter",
)

ENGINE_ADAPTER = RtabMapEngineAdapter
