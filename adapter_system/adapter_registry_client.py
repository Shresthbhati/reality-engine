"""Adapter registry client: communicates with the central adapter registry."""

from __future__ import annotations

from typing import List, Optional

from engine_registry.adapter_catalog import AdapterCatalog, AdapterRecord


class AdapterRegistryClient:
    """Read/write client for the adapter catalog."""

    def __init__(self, catalog: AdapterCatalog) -> None:
        self.catalog = catalog

    def register(self, record: AdapterRecord) -> None:
        self.catalog.register(record)

    def find_by_model(self, model_id: str) -> Optional[AdapterRecord]:
        return self.catalog.by_model(model_id)

    def list_for_group(self, group_id: str) -> List[AdapterRecord]:
        return self.catalog.by_group(group_id)

    def all(self) -> List[AdapterRecord]:
        return self.catalog.all()
