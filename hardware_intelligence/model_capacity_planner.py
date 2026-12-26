"""Model capacity planner: which models fit the machine's resource budget."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from .hardware_scanner import HardwareProfile


@dataclass
class CapacityVerdict:
    model_id: str
    fits: bool
    limiting_factor: Optional[str] = None
    notes: Optional[List[str]] = None


class ModelCapacityPlanner:
    def plan(self, model_id: str, requirements: Dict[str, Any], profile: HardwareProfile) -> CapacityVerdict:
        notes: List[str] = []
        mem_req = requirements.get("ram_mb")
        if mem_req is not None and profile.memory is not None and profile.memory.available_mb is not None:
            if mem_req > profile.memory.available_mb:
                return CapacityVerdict(
                    model_id=model_id, fits=False,
                    limiting_factor="memory",
                    notes=[f"requires {mem_req}MB, {profile.memory.available_mb}MB available"],
                )
            notes.append(f"memory OK ({mem_req}MB <= {profile.memory.available_mb}MB available)")
        vram_req = requirements.get("vram_mb")
        if vram_req is not None and profile.gpu is not None and profile.gpu.memory_mb is not None:
            if vram_req > profile.gpu.memory_mb:
                return CapacityVerdict(
                    model_id=model_id, fits=False,
                    limiting_factor="vram",
                    notes=[f"requires {vram_req}MB VRAM, {profile.gpu.memory_mb}MB available"],
                )
            notes.append(f"VRAM OK ({vram_req}MB <= {profile.gpu.memory_mb}MB available)")
        return CapacityVerdict(model_id=model_id, fits=True, notes=notes)
