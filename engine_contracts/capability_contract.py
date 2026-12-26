"""Capability declarations for models and adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class Capability:
    task: str  # e.g. "depth_estimation", "feature_matching", "camera_estimation"
    output_types: List[str] = field(default_factory=list)
    input_formats: List[str] = field(default_factory=list)
    supported_backends: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CapabilityDeclaration:
    capabilities: List[Capability] = field(default_factory=list)
    known_limitations: List[str] = field(default_factory=list)
    failure_modes: List[str] = field(default_factory=list)

    def supports(self, task: str) -> bool:
        return any(cap.task == task for cap in self.capabilities)
