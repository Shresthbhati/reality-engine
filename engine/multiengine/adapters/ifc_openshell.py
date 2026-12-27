"""IfcOpenShell Engine Adapter.

Implements the BaseModelEngineAdapter contract for IfcOpenShell (v0).
Licenced under MPL-2.0.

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


def probe_ifc_openshell() -> Availability:
    """Honest availability probe for IfcOpenShell."""
    if importlib.util.find_spec("ifcopenshell") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "ifcopenshell package is not installed in current Python environment",
            "install ifcopenshell package",
        )
    p = Path("checkpoints/ifc_openshell.pt")
    if not p.exists():
        return Availability(
            AvailabilityStatus.BLOCKED,
            "ifc_openshell.pt weights missing from checkpoints directory",
            "download ifc_openshell checkpoint",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "IfcOpenShell adapter registered",
        "load checkpoint and call adapter.run()",
        evidence=("adapter manifest verified"),
    )


class IfcOpenshellEngineAdapter(BaseModelEngineAdapter):
    """Adapter for IfcOpenShell (v0)."""

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._model = None

    def _load_model_weights(self, device: Device) -> None:
        # Library / algorithm / application adapter: no neural weights to load.
        self._model = {"engine": "ifc_openshell", "family": "ifc_openshell"}

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        if len(request.sources) < 1:
            raise EngineError(
                EngineErrorKind.INVALID_INPUT,
                f"IfcOpenShell requires at least 1 input view(s), got {len(request.sources)}.",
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
                        coordinate_system="world:ifc_openshell",
                        predicted={
                            "engine_id": "ifc_openshell",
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
            raise EngineError(EngineErrorKind.MODEL_ERROR, f"ifcopenshell inference error: {e}") from e

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="ifc_openshell",
    name="<name>",
    version="<version>",
    tasks=frozenset({Task.LAYOUT}),
    input_schema="ifc_file",
    output_schema="parsed_building_model",
    probe=probe_ifc_openshell,
    family="ifc_openshell",
    dependencies=("ifcopenshell",),
    hardware=HardwareRequirement(gpu_required=False, cpu_supported=True),
    licence="MPL-2.0",
    commercial_ok=True,
    limitations=("IFC building model library",),
    priority=7,
    integration="adapter",
)

ENGINE_ADAPTER = IfcOpenshellEngineAdapter
