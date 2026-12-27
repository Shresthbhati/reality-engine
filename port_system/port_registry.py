"""Port system: typed ports that connect adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Port:
    port_id: str
    port_type: str  # "group" or "model"
    input_contract: Optional[str] = None
    output_contract: Optional[str] = None
    connected_to: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def can_connect_to(self, other: "Port") -> bool:
        """Ports connect when they share a compatible output->input contract."""
        if self.output_contract is None or other.input_contract is None:
            return False
        return self.output_contract == other.input_contract


@dataclass
class PortConnection:
    source_port: str
    target_port: str
    active: bool = True


class PortRegistry:
    """Registers all typed ports."""

    def __init__(self) -> None:
        self._ports: Dict[str, Port] = {}
        self._connections: Dict[str, PortConnection] = {}

    def register(self, port: Port) -> None:
        self._ports[port.port_id] = port

    def get(self, port_id: str) -> Optional[Port]:
        return self._ports.get(port_id)

    def all(self) -> List[Port]:
        return list(self._ports.values())

    def connect(self, source_port: str, target_port: str) -> None:
        src = self._ports.get(source_port)
        dst = self._ports.get(target_port)
        if src is None or dst is None:
            raise KeyError(f"unknown port: {source_port} or {target_port}")
        if not src.can_connect_to(dst):
            raise ValueError(f"incompatible ports: {source_port} -> {target_port}")
        key = f"{source_port}->{target_port}"
        self._connections[key] = PortConnection(source_port=source_port, target_port=target_port)
        src.connected_to.append(target_port)
