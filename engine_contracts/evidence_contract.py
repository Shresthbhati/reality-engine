"""Evidence contract.

Distinguishes observed evidence, direct measurements, reconstructed geometry,
model predictions, semantic inference, generated geometry and unknown regions.
Never treats model agreement as ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .confidence_contract import ConfidenceScore
from .provenance_contract import EvidenceState, Provenance


@dataclass
class Evidence:
    state: EvidenceState
    payload: Any
    provenance: Provenance
    confidence: Optional[ConfidenceScore] = None
    uncertainty: Optional[Any] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_observed(self) -> bool:
        return self.state is EvidenceState.OBSERVED

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state": self.state.value,
            "provenance": self.provenance.to_dict(),
            "confidence": None
            if self.confidence is None
            else {"value": self.confidence.value, "source": self.confidence.source},
            "metadata": self.metadata,
        }


@dataclass
class EvidenceBundle:
    items: List[Evidence] = field(default_factory=list)

    def add(self, evidence: Evidence) -> None:
        self.items.append(evidence)

    def observed(self) -> List[Evidence]:
        return [item for item in self.items if item.is_observed()]

    def to_dict(self) -> Dict[str, Any]:
        return {"items": [item.to_dict() for item in self.items]}
