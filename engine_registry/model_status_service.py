"""Lifecycle status for every registered model.

A downloaded model is not an integrated model. An integrated model is not
necessarily production-approved. Each stage carries a status, evidence and
timestamp.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional


class LifecycleStatus(str, Enum):
    DISCOVERED = "DISCOVERED"
    SOURCE_VERIFIED = "SOURCE_VERIFIED"
    LICENSE_VERIFIED = "LICENSE_VERIFIED"
    CHECKPOINT_VERIFIED = "CHECKPOINT_VERIFIED"
    INSTALLED = "INSTALLED"
    DEPENDENCIES_VERIFIED = "DEPENDENCIES_VERIFIED"
    LOAD_VERIFIED = "LOAD_VERIFIED"
    INFERENCE_VERIFIED = "INFERENCE_VERIFIED"
    OUTPUT_VALIDATED = "OUTPUT_VALIDATED"
    ADAPTER_IMPLEMENTED = "ADAPTER_IMPLEMENTED"
    PIPELINE_INTEGRATED = "PIPELINE_INTEGRATED"
    BENCHMARKED = "BENCHMARKED"
    PRODUCTION_APPROVED = "PRODUCTION_APPROVED"


@dataclass
class StatusRecord:
    status: LifecycleStatus
    evidence: Dict[str, Any]
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ModelStatusService:
    """Tracks the actual lifecycle status of every registered model."""

    def __init__(self) -> None:
        self._records: Dict[str, StatusRecord] = {}

    def status_for(self, model_id: str) -> Optional[LifecycleStatus]:
        record = self._records.get(model_id)
        return record.status if record is not None else None

    def record(self, model_id: str, status: LifecycleStatus, evidence: Optional[Dict[str, Any]] = None) -> StatusRecord:
        record = StatusRecord(status=status, evidence=evidence or {})
        self._records[model_id] = record
        return record

    def all_statuses(self) -> Dict[str, LifecycleStatus]:
        return {model_id: record.status for model_id, record in self._records.items()}

    def production_approved(self) -> List[str]:
        return [model_id for model_id, record in self._records.items()
                if record.status is LifecycleStatus.PRODUCTION_APPROVED]
