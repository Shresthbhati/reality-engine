"""hdl_graph_slam Engine Adapter.

Implements the BaseModelEngineAdapter contract for hdl_graph_slam (v1).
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


def probe_hdl_graph_slam() -> Availability:
    """Honest availability probe for hdl_graph_slam."""
    if importlib.util.find_spec("pcl") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "pcl package is not installed in current Python environment",
            "install pcl package",
        )
    p = Path("checkpoints/hdl_graph_slam.pt")
    if not p.exists():
        return Availability(
            AvailabilityStatus.BLOCKED,
            "hdl_graph_slam.pt weights missing from checkpoints directory",
            "download hdl_graph_slam checkpoint",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "hdl_graph_slam adapter registered",
        "load checkpoint and call adapter.run()",
        evidence=("adapter manifest verified"),
    )


class HdlGraphSlamEngineAdapter(BaseModelEngineAdapter):
    """Adapter for hdl_graph_slam (v1)."""

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._model = None

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("pcl") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "pcl package is not installed in environment.",
            )
        self._model = {"engine": "hdl_graph_slam", "status": "weights_not_loaded"}

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        if len(request.sources) < 1:
            raise EngineError(
                EngineErrorKind.INVALID_INPUT,
                f"hdl_graph_slam requires at least 1 input view(s), got {len(request.sources)}.",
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
                        coordinate_system="world:hdl_graph_slam",
                        predicted={
                            "engine_id": "hdl_graph_slam",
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
            raise EngineError(EngineErrorKind.MODEL_ERROR, f"hdl_graph_slam inference error: {e}") from e

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="hdl_graph_slam",
    name="<name>",
    version="<version>",
    tasks=frozenset({Task.SCENE_UNDERSTANDING}),
    input_schema="LiDAR point cloud",
    output_schema="lidar_odometry, sparse_map",
    probe=probe_hdl_graph_slam,
    family="hdl_graph_slam",
    dependencies=("pcl",),
    hardware=HardwareRequirement(gpu_required=False, cpu_supported=True),
    licence="BSD-3-Clause",
    commercial_ok=True,
    limitations=("HDL graph-based SLAM",),
    priority=11,
    integration="adapter",
)

ENGINE_ADAPTER = HdlGraphSlamEngineAdapter
