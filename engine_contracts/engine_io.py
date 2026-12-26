"""Standardized input/output structures for engine groups."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .evidence_contract import EvidenceBundle
from .provenance_contract import Provenance


@dataclass
class EngineInput:
    source_id: str
    payload: Any
    format: str
    provenance: Optional[Provenance] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EngineOutput:
    group_id: str
    results: EvidenceBundle
    schema_version: str
    provenance: Provenance
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def ok(self) -> bool:
        return len(self.errors) == 0
