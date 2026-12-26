"""Provenance and evidence-state contracts.

Every engine output carries a provenance record and an evidence state that
distinguishes observed reality from inference, prediction and simulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional


class EvidenceState(str, Enum):
    OBSERVED = "OBSERVED"
    INFERRED = "INFERRED"
    DERIVED = "DERIVED"
    PREDICTED = "PREDICTED"
    SIMULATED = "SIMULATED"
    PROCEDURAL = "PROCEDURAL"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class Provenance:
    source: str
    source_version: Optional[str] = None
    configuration: Dict[str, Any] = field(default_factory=dict)
    execution_id: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "source_version": self.source_version,
            "configuration": self.configuration,
            "execution_id": self.execution_id,
            "timestamp": self.timestamp,
        }
