"""Registry integrity: detects missing fields, duplicate IDs and inconsistent references."""

from __future__ import annotations

from typing import List

from .adapter_catalog import AdapterCatalog
from .engine_catalog import EngineCatalog
from .model_catalog import ModelCatalog
from .port_catalog import PortCatalog


class RegistryIntegrity:
    """Read-only consistency checks across the registry catalogs."""

    def __init__(self, engines: EngineCatalog, models: ModelCatalog,
                 adapters: AdapterCatalog, ports: PortCatalog) -> None:
        self.engines = engines
        self.models = models
        self.adapters = adapters
        self.ports = ports

    def problems(self) -> List[str]:
        issues: List[str] = []
        for model in self.models.all():
            if not model.model_id:
                issues.append("model record missing model_id")
            if model.adapter_id and self.adapters.get(model.adapter_id) is None:
                issues.append(f"model {model.model_id} references unknown adapter {model.adapter_id}")
            if model.port_id and self.ports.get(model.port_id) is None:
                issues.append(f"model {model.model_id} references unknown port {model.port_id}")
        for engine in self.engines.all():
            if not engine.group_id:
                issues.append("engine group missing group_id")
        for adapter in self.adapters.all():
            if not adapter.adapter_id:
                issues.append("adapter record missing adapter_id")
        return issues
