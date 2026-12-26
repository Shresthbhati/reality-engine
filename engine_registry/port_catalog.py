"""Port catalog: records group ports, model ports and connection contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class PortRecord:
    port_id: str
    port_type: str  # "group" or "model"
    group_id: Optional[str] = None
    model_id: Optional[str] = None
    input_contract: Optional[str] = None
    output_contract: Optional[str] = None
    connected_to: List[str] = field(default_factory=list)


class PortCatalog:
    """Holds port records keyed by port id."""

    def __init__(self) -> None:
        self._ports: Dict[str, PortRecord] = {}

    def register(self, record: PortRecord) -> None:
        self._ports[record.port_id] = record

    def get(self, port_id: str) -> Optional[PortRecord]:
        return self._ports.get(port_id)

    def all(self) -> List[PortRecord]:
        return list(self._ports.values())
