"""Port contracts: defines port input and output contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class PortContract:
    port_id: str
    input_schema: Optional[Dict[str, Any]] = None
    output_schema: Optional[Dict[str, Any]] = None
    accepted_types: List[str] = field(default_factory=list)
    produced_types: List[str] = field(default_factory=list)


@dataclass
class PortContracts:
    contracts: Dict[str, PortContract] = field(default_factory=dict)

    def register(self, contract: PortContract) -> None:
        self.contracts[contract.port_id] = contract

    def get(self, port_id: str) -> Optional[PortContract]:
        return self.contracts.get(port_id)
