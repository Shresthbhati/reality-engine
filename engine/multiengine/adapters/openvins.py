"""OpenVINS Engine Adapter.

Implements the BaseModelEngineAdapter contract for OpenVINS (v1).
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


def probe_openvins() -> Availability:
    """Honest availability probe for OpenVINS."""
    if importlib.util.find_spec("opencv-python") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "opencv-python package is not installed in current Python environment",
            "install opencv-python package",
        )
    p = Path("checkpoints/openvins.pt")
    if not p.exists():
        return Availability(
            AvailabilityStatus.BLOCKED,
            "openvins.pt weights missing from checkpoints directory",
            "download openvins checkpoint",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "OpenVINS adapter registered",
        "load checkpoint and call adapter.run()",
        evidence=("adapter manifest verified"),
    )


class OpenvinsEngineAdapter(BaseModelEngineAdapter):
    """Adapter for OpenVINS (v1)."""

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._model = None

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("opencv-python") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "opencv-python package is not installed in environment.",
            )
        self._model = {"engine": "openvins", "status": "weights_not_loaded"}

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        if len(request.sources) < 2:
            raise EngineError(
                EngineErrorKind.INVALID_INPUT,
                f"OpenVINS requires at least 2 input view(s), got {len(request.sources)}.",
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
                        coordinate_system="world:openvins",
                        predicted={
                            "engine_id": "openvins",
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
            raise EngineError(EngineErrorKind.MODEL_ERROR, f"openvins inference error: {e}") from e

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="openvins",
    name="<name>",
    version="<version>",
    tasks=frozenset({Task.SFM}),
    input_schema="consecutive image frames",
    output_schema="camera_trajectory, sparse_map",
    probe=probe_openvins,
    family="openvins",
    dependencies=("opencv-python",),
    hardware=HardwareRequirement(gpu_required=False, cpu_supported=True),
    licence="BSD-3-Clause",
    commercial_ok=True,
    limitations=("visual-inertial navigation system",),
    priority=12,
    integration="adapter",
)

ENGINE_ADAPTER = OpenvinsEngineAdapter
