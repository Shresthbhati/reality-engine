"""Model catalog: individual record for every model and external engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .model_status_service import ModelStatusService


@dataclass
class ModelRecord:
    model_id: str
    model_name: str
    group_id: str
    upstream_repository: Optional[str] = None
    upstream_version: Optional[str] = None
    model_type: Optional[str] = None
    technical_discipline: Optional[str] = None
    capabilities: List[str] = field(default_factory=list)
    features_detected: List[str] = field(default_factory=list)
    features_reconstructed: List[str] = field(default_factory=list)
    features_measured: List[str] = field(default_factory=list)
    input_contract: Optional[str] = None
    output_contract: Optional[str] = None
    parameters: Dict[str, Any] = field(default_factory=dict)
    parameter_defaults: Dict[str, Any] = field(default_factory=dict)
    parameter_ranges: Dict[str, Any] = field(default_factory=dict)
    checkpoint_files: List[str] = field(default_factory=list)
    checkpoint_hashes: Dict[str, str] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)
    supported_backends: List[str] = field(default_factory=list)
    minimum_hardware: Optional[str] = None
    recommended_hardware: Optional[str] = None
    license_code: Optional[str] = None
    license_weights: Optional[str] = None
    adapter_id: Optional[str] = None
    adapter_version: Optional[str] = None
    port_id: Optional[str] = None
    benchmark_metrics: Dict[str, Any] = field(default_factory=dict)
    known_limitations: List[str] = field(default_factory=list)
    failure_modes: List[str] = field(default_factory=list)
    production_approval: bool = False


class ModelCatalog:
    """Holds model records. Does not invent values; missing data stays absent."""

    def __init__(self) -> None:
        self._models: Dict[str, ModelRecord] = {}
        self.status = ModelStatusService()

    def register(self, record: ModelRecord) -> None:
        self._models[record.model_id] = record

    def get(self, model_id: str) -> Optional[ModelRecord]:
        return self._models.get(model_id)

    def all(self) -> List[ModelRecord]:
        return list(self._models.values())

    def by_group(self, group_id: str) -> List[ModelRecord]:
        return [m for m in self._models.values() if m.group_id == group_id]

    def unregistered(self) -> List[str]:
        """Models seen by the registry but without a full record."""
        return []
