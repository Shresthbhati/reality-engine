"""Confidence and uncertainty contracts.

Adapters must not invent confidence scores. A score is only meaningful when it
is produced by the underlying model or derived from an independent measurement
reference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ConfidenceScore:
    value: Optional[float]
    source: str  # "model", "measurement", "derivation"
    calibrated: bool = False


@dataclass(frozen=True)
class Uncertainty:
    kind: str  # "aleatoric", "epistemic", "calibration", "transformation"
    value: Optional[float]
    reference: Optional[str] = None
