"""Adapter catalog: records group adapters and model adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class AdapterRecord:
    adapter_id: str
    adapter_version: str
    adapter_type: str  # "group" or "model"
    group_id: Optional[str] = None
    model_id: Optional[str] = None
    port_id: Optional[str] = None
    input_contract: Optional[str] = None
    output_contract: Optional[str] = None
    supported_backends: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    parameters: Dict[str, Any] = field(default_factory=dict)
    checkpoint_requirements: List[str] = field(default_factory=list)


class AdapterCatalog:
    """Holds adapter records keyed by adapter id."""

    def __init__(self) -> None:
        self._adapters: Dict[str, AdapterRecord] = {}

    def register(self, record: AdapterRecord) -> None:
        self._adapters[record.adapter_id] = record

    def get(self, adapter_id: str) -> Optional[AdapterRecord]:
        return self._adapters.get(adapter_id)

    def all(self) -> List[AdapterRecord]:
        return list(self._adapters.values())

    def by_group(self, group_id: str) -> List[AdapterRecord]:
        return [a for a in self._adapters.values() if a.group_id == group_id]

    def by_model(self, model_id: str) -> Optional[AdapterRecord]:
        for a in self._adapters.values():
            if a.model_id == model_id:
                return a
        return None
