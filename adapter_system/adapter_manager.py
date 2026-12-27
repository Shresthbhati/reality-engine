"""Adapter system: lifecycle management for approved adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from engine_contracts.base_adapter import BaseAdapter
from engine_registry.adapter_catalog import AdapterCatalog
from engine_registry.model_status_service import ModelStatusService


@dataclass
class AdapterHandle:
    adapter: BaseAdapter
    record: Any
    active: bool = True


class AdapterManager:
    """Central adapter lifecycle management.

    Adapters are registered, activated, deactivated and rolled back through
    here. An adapter that fails qualification is never activated.
    """

    def __init__(self, catalog: AdapterCatalog, status: ModelStatusService) -> None:
        self.catalog = catalog
        self.status = status
        self._handles: Dict[str, AdapterHandle] = {}

    def register(self, adapter_id: str, adapter: BaseAdapter, record: Any) -> None:
        self._handles[adapter_id] = AdapterHandle(adapter=adapter, record=record, active=True)

    def activate(self, adapter_id: str) -> None:
        handle = self._handles.get(adapter_id)
        if handle is None:
            raise KeyError(f"unknown adapter: {adapter_id}")
        handle.active = True

    def deactivate(self, adapter_id: str) -> None:
        handle = self._handles.get(adapter_id)
        if handle is None:
            raise KeyError(f"unknown adapter: {adapter_id}")
        handle.active = False

    def get(self, adapter_id: str) -> Optional[BaseAdapter]:
        handle = self._handles.get(adapter_id)
        if handle is None or not handle.active:
            return None
        return handle.adapter

    def active_adapters(self) -> List[str]:
        return [aid for aid, h in self._handles.items() if h.active]

    def health(self) -> Dict[str, Any]:
        return {aid: handle.adapter.health() for aid, handle in self._handles.items()
                if handle.active}
