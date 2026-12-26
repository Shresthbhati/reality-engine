"""Depth Intelligence engine group.

Wraps the existing monocular depth estimators in ``engine.adapters``
(depth_anything_v2, midas_dpt) as individually registered model adapters,
each on its own typed port, publishing evidence to the global assembly line.
Implements BaseEngine / BaseGroupAdapter without rewriting the adapters.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from engine_contracts.base_engine import BaseEngine


class DepthIntelligenceGroup(BaseEngine):
    """Engine group for monocular depth estimation."""

    group_id = "depth_intelligence"
    group_version = "1.0.0"

    def __init__(self) -> None:
        self._adapters: Dict[str, Any] = {}
        self._ports: Dict[str, str] = {}  # model_id -> port_id

    def capabilities(self) -> Dict[str, Any]:
        return {
            "group_id": self.group_id,
            "discipline": "depth_estimation",
            "tasks": ["monocular_depth_estimation", "relative_depth", "metric_depth"],
            "input_formats": ["image"],
            "output_types": ["depth_map"],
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
