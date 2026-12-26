"""Port connector: connects compatible adapters and ports."""

from __future__ import annotations

from typing import List

from .port_registry import PortRegistry


class PortConnector:
    """Connects compatible ports and validates connections."""

    def __init__(self, registry: PortRegistry) -> None:
        self.registry = registry

    def connect(self, source_port_id: str, target_port_id: str) -> bool:
        src = self.registry.get(source_port_id)
        dst = self.registry.get(target_port_id)
        if src is None or dst is None:
            return False
        try:
            self.registry.connect(source_port_id, target_port_id)
            return True
        except (KeyError, ValueError):
            return False

    def connections_for(self, port_id: str) -> List[str]:
        port = self.registry.get(port_id)
        if port is None:
            return []
        return list(port.connected_to)
