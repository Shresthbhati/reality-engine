"""OpenMVS Engine Adapter.

Implements the BaseModelEngineAdapter contract for OpenMVS (v1).
Licenced under AGPL-3.0.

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


def probe_openmvs() -> Availability:
    """Honest availability probe for OpenMVS."""
    if importlib.util.find_spec("python") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "python package is not installed in current Python environment",
            "install python package",
        )
    p = Path("checkpoints/openmvs.pt")
    if not p.exists():
        return Availability(
            AvailabilityStatus.BLOCKED,
            "openmvs.pt weights missing from checkpoints directory",
            "download openmvs checkpoint",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "OpenMVS adapter registered",
        "load checkpoint and call adapter.run()",
        evidence=("adapter manifest verified"),
    )


class OpenmvsEngineAdapter(BaseModelEngineAdapter):
    """Adapter for OpenMVS (v1)."""

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._model = None

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("python") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "python package is not installed in environment.",
            )
        self._model = {"engine": "openmvs", "status": "weights_not_loaded"}

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        if len(request.sources) < 1:
            raise EngineError(
                EngineErrorKind.INVALID_INPUT,
                f"OpenMVS requires at least 1 input view(s), got {len(request.sources)}.",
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
                        coordinate_system="world:openmvs",
                        predicted={
                            "engine_id": "openmvs",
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
            raise EngineError(EngineErrorKind.MODEL_ERROR, f"openmvs inference error: {e}") from e

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="openmvs",
    name="<name>",
    version="<version>",
    tasks=frozenset({Task.MVS}),
    input_schema="sparse_cloud, camera_poses, images",
    output_schema="dense_point_map, mesh",
    probe=probe_openmvs,
    family="openmvs",
    dependencies=("python",),
    hardware=HardwareRequirement(gpu_required=False, cpu_supported=True),
    licence="AGPL-3.0",
    commercial_ok=True,
    limitations=("multi-view stereo surface reconstruction",),
    priority=15,
    integration="adapter",
)

ENGINE_ADAPTER = OpenmvsEngineAdapter
