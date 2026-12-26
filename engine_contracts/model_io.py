"""Standardized input/output structures for individual model adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .evidence_contract import EvidenceBundle
from .provenance_contract import Provenance


@dataclass
class ModelInput:
    model_id: str
    payload: Any
    format: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    provenance: Optional[Provenance] = None


@dataclass
class ModelOutput:
    model_id: str
    adapter_id: str
    adapter_version: str
    results: EvidenceBundle
    provenance: Provenance
    runtime_seconds: Optional[float] = None
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def ok(self) -> bool:
        return len(self.errors) == 0
