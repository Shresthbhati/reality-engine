"""Hardware compatibility: evaluates model/runtime compatibility."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .hardware_scanner import HardwareProfile


@dataclass
class CompatibilityResult:
    compatible: bool
    reason: Optional[str] = None
    constraints: Optional[List[str]] = None


class HardwareCompatibility:
    def evaluate(self, model_backends: List[str], profile: HardwareProfile) -> CompatibilityResult:
        available = set(profile.detected_backends)
        requested = set(model_backends)
        common = available & requested
        if not common:
            return CompatibilityResult(
                compatible=False,
                reason=f"no shared backend: model wants {sorted(requested)}, machine has {sorted(available)}",
                constraints=["install a supported backend or use a CPU-only variant"],
            )
        constraints: Optional[List[str]] = None
        if "cuda" in common and profile.gpu is None:
            constraints = ["CUDA requested but no GPU detected"]
        return CompatibilityResult(compatible=True, constraints=constraints)
