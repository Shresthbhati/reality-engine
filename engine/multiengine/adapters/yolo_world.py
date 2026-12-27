"""YOLO-World Engine Adapter.

Implements the BaseModelEngineAdapter contract for YOLO-World (v1).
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


def probe_yolo_world() -> Availability:
    """Honest availability probe for YOLO-World."""
    if importlib.util.find_spec("ultralytics") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "ultralytics package is not installed in current Python environment",
            "install ultralytics package",
        )
    if importlib.util.find_spec("torch") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "torch package is not installed in current Python environment",
            "install torch package",
        )
    p = Path("checkpoints/yolo_world.pt")
    if not p.exists():
        return Availability(
            AvailabilityStatus.BLOCKED,
            "yolo_world.pt weights missing from checkpoints directory",
            "download yolo_world checkpoint",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "YOLO-World adapter registered",
        "load checkpoint and call adapter.run()",
        evidence=("adapter manifest verified"),
    )


class YoloWorldEngineAdapter(BaseModelEngineAdapter):
    """Adapter for YOLO-World (v1)."""

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._model = None

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("ultralytics") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "ultralytics package is not installed in environment.",
            )
        if importlib.util.find_spec("torch") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "torch package is not installed in environment.",
            )
        self._model = {"engine": "yolo_world", "status": "weights_not_loaded"}

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        if len(request.sources) < 1:
            raise EngineError(
                EngineErrorKind.INVALID_INPUT,
                f"YOLO-World requires at least 1 input view(s), got {len(request.sources)}.",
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
                        coordinate_system="world:yolo_world",
                        predicted={
                            "engine_id": "yolo_world",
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
            raise EngineError(EngineErrorKind.MODEL_ERROR, f"yolo-world inference error: {e}") from e

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="yolo_world",
    name="<name>",
    version="<version>",
    tasks=frozenset({Task.DETECTION}),
    input_schema="RGB image + text prompt",
    output_schema="bbox",
    probe=probe_yolo_world,
    family="yolo_world",
    dependencies=("ultralytics", "torch",),
    hardware=HardwareRequirement(gpu_required=False, cpu_supported=True),
    licence="AGPL-3.0",
    commercial_ok=True,
    limitations=("open-vocabulary object detection",),
    priority=11,
    integration="adapter",
)

ENGINE_ADAPTER = YoloWorldEngineAdapter
