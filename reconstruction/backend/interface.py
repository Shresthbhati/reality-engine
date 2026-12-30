"""Reconstruction backend abstraction (Goal C, see docs/RECONSTRUCTION_BACKEND_DECISION.md).

Mirrors engine/physics/backend/interface.py's pattern: the canonical
architecture depends on this interface, never on a specific CV library.
COLMAP was the backend decided on (BSD license, RECONSTRUCTED-provenance
output maps onto Observation/Measurement) -- nothing here calls it yet.
This is the interface only; no backend implements it in this pass.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from evidence.session import (  # noqa: F401 -- EvidenceKind is re-exported to the backends
    EvidenceItem,
    EvidenceKind,
)
from evidence.types import (  # noqa: F401 -- reconstruction result types live in evidence (correct dep direction)
    ReconstructionResult,
    ReconstructedCameraPose,
    ReconstructedPoint,
)
from provenance import Uncertainty


class IReconstructionBackend(ABC):
    @abstractmethod
    def reconstruct(self, evidence: List[EvidenceItem]) -> ReconstructionResult:
        """Run structure-from-motion/MVS over a batch of PHOTO/VIDEO evidence.

        Must raise, not fabricate output, if the evidence is insufficient
        (too few images, no overlap) -- registration_status exists so
        partial results are reported honestly rather than silently.
        """
        ...
