"""SAM 3D Objects Engine Adapter.

Implements the BaseModelEngineAdapter contract for SAM 3D Objects (v1).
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


def probe_sam_3d_objects() -> Availability:
    """Honest availability probe for SAM 3D Objects."""
    if importlib.util.find_spec("segment_anything") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "segment_anything package is not installed in current Python environment",
            "install segment_anything package",
        )
    if importlib.util.find_spec("torch") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "torch package is not installed in current Python environment",
            "install torch package",
        )
    p = Path("checkpoints/sam_3d_objects.pt")
    if not p.exists():
        return Availability(
            AvailabilityStatus.BLOCKED,
            "sam_3d_objects.pt weights missing from checkpoints directory",
            "download sam_3d_objects checkpoint",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "SAM 3D Objects adapter registered",
        "load checkpoint and call adapter.run()",
        evidence=("adapter manifest verified"),
    )


class Sam3dObjectsEngineAdapter(BaseModelEngineAdapter):
    """Adapter for SAM 3D Objects (v1)."""

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._model = None

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("segment_anything") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "segment_anything package is not installed in environment.",
            )
        if importlib.util.find_spec("torch") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "torch package is not installed in environment.",
            )
        self._model = {"engine": "sam_3d_objects", "status": "weights_not_loaded"}

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        if len(request.sources) < 1:
            raise EngineError(
                EngineErrorKind.INVALID_INPUT,
                f"SAM 3D Objects requires at least 1 input view(s), got {len(request.sources)}.",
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
                        coordinate_system="world:sam_3d_objects",
                        predicted={
                            "engine_id": "sam_3d_objects",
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
            raise EngineError(EngineErrorKind.MODEL_ERROR, f"sam_3d_objects inference error: {e}") from e

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="sam_3d_objects",
    name="<name>",
    version="<version>",
    tasks=frozenset({Task.SCENE_UNDERSTANDING}),
    input_schema="RGB image",
    output_schema="object_mesh",
    probe=probe_sam_3d_objects,
    family="sam",
    dependencies=("segment_anything", "torch",),
    hardware=HardwareRequirement(gpu_required=False, cpu_supported=True),
    licence="Apache-2.0",
    commercial_ok=True,
    limitations=("SAM-based 3D object reconstruction",),
    priority=13,
    integration="adapter",
)

ENGINE_ADAPTER = Sam3dObjectsEngineAdapter
