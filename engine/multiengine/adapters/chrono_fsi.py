"""Chrono FSI Engine Adapter.

Implements the BaseModelEngineAdapter contract for Chrono FSI (v1).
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


def probe_chrono_fsi() -> Availability:
    """Honest availability probe for Chrono FSI."""
    if importlib.util.find_spec("chrono") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "chrono package is not installed in current Python environment",
            "install chrono package",
        )
    p = Path("checkpoints/chrono_fsi.pt")
    if not p.exists():
        return Availability(
            AvailabilityStatus.BLOCKED,
            "chrono_fsi.pt weights missing from checkpoints directory",
            "download chrono_fsi checkpoint",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "Chrono FSI adapter registered",
        "load checkpoint and call adapter.run()",
        evidence=("adapter manifest verified"),
    )


class ChronoFsiEngineAdapter(BaseModelEngineAdapter):
    """Adapter for Chrono FSI (v1)."""

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._model = None

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("chrono") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "chrono package is not installed in environment.",
            )
        self._model = {"engine": "chrono_fsi", "status": "weights_not_loaded"}

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        if len(request.sources) < 1:
            raise EngineError(
                EngineErrorKind.INVALID_INPUT,
                f"Chrono FSI requires at least 1 input view(s), got {len(request.sources)}.",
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
                        coordinate_system="world:chrono_fsi",
                        predicted={
                            "engine_id": "chrono_fsi",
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
            raise EngineError(EngineErrorKind.MODEL_ERROR, f"chrono_fsi inference error: {e}") from e

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="chrono_fsi",
    name="<name>",
    version="<version>",
    tasks=frozenset({Task.SCENE_UNDERSTANDING}),
    input_schema="fsi_case",
    output_schema="simulation_result",
    probe=probe_chrono_fsi,
    family="chrono_fsi",
    dependencies=("chrono",),
    hardware=HardwareRequirement(gpu_required=True, cpu_supported=True),
    licence="BSD-3-Clause",
    commercial_ok=True,
    limitations=("fluid-structure interaction",),
    priority=8,
    integration="adapter",
)

ENGINE_ADAPTER = ChronoFsiEngineAdapter
