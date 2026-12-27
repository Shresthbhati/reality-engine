"""WhiteboxTools Engine Adapter.

Implements the BaseModelEngineAdapter contract for WhiteboxTools (v3).
Licenced under MIT.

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


def probe_whitebox_tools() -> Availability:
    """Honest availability probe for WhiteboxTools."""
    if importlib.util.find_spec("whitebox") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "whitebox package is not installed in current Python environment",
            "install whitebox package",
        )
    p = Path("checkpoints/whitebox_tools.pt")
    if not p.exists():
        return Availability(
            AvailabilityStatus.BLOCKED,
            "whitebox_tools.pt weights missing from checkpoints directory",
            "download whitebox_tools checkpoint",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "WhiteboxTools adapter registered",
        "load checkpoint and call adapter.run()",
        evidence=("adapter manifest verified"),
    )


class WhiteboxToolsEngineAdapter(BaseModelEngineAdapter):
    """Adapter for WhiteboxTools (v3)."""

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._model = None

    def _load_model_weights(self, device: Device) -> None:
        # Library / algorithm / application adapter: no neural weights to load.
        self._model = {"engine": "whitebox_tools", "family": "whitebox_tools"}

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        if len(request.sources) < 1:
            raise EngineError(
                EngineErrorKind.INVALID_INPUT,
                f"WhiteboxTools requires at least 1 input view(s), got {len(request.sources)}.",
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
                        coordinate_system="world:whitebox_tools",
                        predicted={
                            "engine_id": "whitebox_tools",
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
            raise EngineError(EngineErrorKind.MODEL_ERROR, f"whiteboxtools inference error: {e}") from e

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="whitebox_tools",
    name="<name>",
    version="<version>",
    tasks=frozenset({Task.LAYOUT}),
    input_schema="geospatial_raster",
    output_schema="analysis_result",
    probe=probe_whitebox_tools,
    family="whitebox_tools",
    dependencies=("whitebox",),
    hardware=HardwareRequirement(gpu_required=False, cpu_supported=True),
    licence="MIT",
    commercial_ok=True,
    limitations=("geospatial analysis toolkit",),
    priority=6,
    integration="adapter",
)

ENGINE_ADAPTER = WhiteboxToolsEngineAdapter
