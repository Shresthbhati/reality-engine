"""Calibration engine group.

Wraps camera calibration and coordinate-system tooling
(reconstruction/calibration/camera.py + transforms.py, OpenCV, COLMAP,
GTSAM, Ceres, PROJ, GeographicLib) as individually registered model adapters
on typed ports. Real evidence (intrinsics, extrinsics, reprojection error)
passes through independent adapters + group orchestration.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from engine_contracts.base_engine import BaseEngine
from engine_contracts.base_group_adapter import BaseGroupAdapter
from engine_contracts.core_contracts import ExecutionRequest, ExecutionResult
from engine_contracts.engine_io import EngineInput, EngineOutput
from engine_contracts.evidence_contract import Evidence, EvidenceBundle
from engine_contracts.provenance_contract import EvidenceState, Provenance


class CalibrationGroup(BaseEngine):
    group_id = "calibration"
    group_version = "1.0.0"

    def __init__(self) -> None:
        self._adapters: Dict[str, Any] = {}
        self._ports: Dict[str, str] = {}

    def capabilities(self) -> Dict[str, Any]:
        return {
            "group_id": self.group_id,
            "discipline": "camera_calibration",
            "tasks": [
                "intrinsic_calibration",
                "extrinsic_calibration",
                "distortion_estimation",
                "coordinate_transform",
                "reprojection_error",
            ],
            "input_formats": ["image", "image_pair", "point_correspondence"],
            "output_types": ["camera_intrinsics", "camera_extrinsics", "distortion_model"],
            "adapters": list(self._adapters.keys()),
        }

    def health(self) -> Dict[str, Any]:
        return {
            "group_id": self.group_id,
            "adapters": {aid: getattr(a, "health", lambda: {"status": "unknown"})() for aid, a in self._adapters.items()},
        }

    def register_adapter(self, model_id: str, adapter: Any, port_id: str) -> None:
        self._adapters[model_id] = adapter
        self._ports[model_id] = port_id

    def adapter_for(self, model_id: str) -> Optional[Any]:
        return self._adapters.get(model_id)

    def port_for(self, model_id: str) -> Optional[str]:
        return self._ports.get(model_id)
