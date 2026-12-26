"""Central registry facade composing the catalogs and status service."""

from __future__ import annotations

from .adapter_catalog import AdapterCatalog
from .engine_catalog import EngineCatalog
from .model_catalog import ModelCatalog
from .port_catalog import PortCatalog
from .registry_integrity import RegistryIntegrity


class RegistryService:
    """Central registry API for registration, lookup and status."""

    def __init__(self) -> None:
        self.engines = EngineCatalog()
        self.models = ModelCatalog()
        self.adapters = AdapterCatalog()
        self.ports = PortCatalog()
        self.integrity = RegistryIntegrity(self.engines, self.models, self.adapters, self.ports)

    def register_engine(self, group) -> None:
        self.engines.register(group)

    def register_model(self, record) -> None:
        self.models.register(record)

    def register_adapter(self, record) -> None:
        self.adapters.register(record)

    def register_port(self, record) -> None:
        self.ports.register(record)

    def check_integrity(self) -> List[str]:
        return self.integrity.problems()
