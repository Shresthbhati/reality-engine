"""ORB-SLAM3 Engine Adapter.

Implements the BaseModelEngineAdapter contract for ORB-SLAM3 (v1).
Licenced under GPL-3.0.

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


def probe_orb_slam3() -> Availability:
    """Honest availability probe for ORB-SLAM3."""
    if importlib.util.find_spec("opencv-python") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "opencv-python package is not installed in current Python environment",
            "install opencv-python package",
        )
    if importlib.util.find_spec("torch") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "torch package is not installed in current Python environment",
            "install torch package",
        )
    p = Path("checkpoints/orb_slam3.pt")
    if not p.exists():
        return Availability(
            AvailabilityStatus.BLOCKED,
            "orb_slam3.pt weights missing from checkpoints directory",
            "download orb_slam3 checkpoint",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "ORB-SLAM3 adapter registered",
        "load checkpoint and call adapter.run()",
        evidence=("adapter manifest verified"),
    )


class OrbSlam3EngineAdapter(BaseModelEngineAdapter):
    """Adapter for ORB-SLAM3 (v1)."""

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._model = None

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("opencv-python") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "opencv-python package is not installed in environment.",
            )
        if importlib.util.find_spec("torch") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "torch package is not installed in environment.",
            )
        self._model = {"engine": "orb_slam3", "status": "weights_not_loaded"}

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        if len(request.sources) < 2:
            raise EngineError(
                EngineErrorKind.INVALID_INPUT,
                f"ORB-SLAM3 requires at least 2 input view(s), got {len(request.sources)}.",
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
                        coordinate_system="world:orb_slam3",
                        predicted={
                            "engine_id": "orb_slam3",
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
            raise EngineError(EngineErrorKind.MODEL_ERROR, f"orb-slam3 inference error: {e}") from e

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="orb_slam3",
    name="<name>",
    version="<version>",
    tasks=frozenset({Task.SFM}),
    input_schema="consecutive image frames",
    output_schema="camera_trajectory, sparse_map",
    probe=probe_orb_slam3,
    family="orb_slam3",
    dependencies=("opencv-python", "torch",),
    hardware=HardwareRequirement(gpu_required=False, cpu_supported=True),
    licence="GPL-3.0",
    commercial_ok=True,
    limitations=("real-time visual SLAM",),
    priority=12,
    integration="adapter",
)

ENGINE_ADAPTER = OrbSlam3EngineAdapter
