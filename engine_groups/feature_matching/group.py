"""Feature matching engine group.

Wraps real feature extractors+matchers
(reconstruction/matching/lightglue.py, sift.py, dedode.py, classical.py,
xfeat.py, mast3r.py) as individually registered model adapters on typed
ports. Real correspondence evidence (keypoints, matches, inlier ratio,
reprojection error) passes through independent adapters.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from engine_contracts.base_engine import BaseEngine
from engine_contracts.base_group_adapter import BaseGroupAdapter
from engine_contracts.core_contracts import ExecutionRequest, ExecutionResult
from engine_contracts.engine_io import EngineInput, EngineOutput
from engine_contracts.evidence_contract import Evidence, EvidenceBundle
from engine_contracts.provenance_contract import EvidenceState, Provenance


class FeatureMatchingGroup(BaseEngine):
    group_id = "feature_matching"
    group_version = "1.0.0"

    def __init__(self) -> None:
        self._adapters: Dict[str, Any] = {}
        self._ports: Dict[str, str] = {}

    def capabilities(self) -> Dict[str, Any]:
        return {
            "group_id": self.group_id,
            "discipline": "feature_matching",
            "tasks": [
                "feature_extraction",
                "feature_matching",
                "optical_flow",
                "stereo_matching",
            ],
            "input_formats": ["image_pair"],
            "output_types": ["keypoints", "descriptors", "correspondences"],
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
