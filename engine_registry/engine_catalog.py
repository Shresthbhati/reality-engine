"""Engine group catalog: complete list of engine groups and responsibilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class EngineGroup:
    group_id: str
    name: str
    discipline: str
    capabilities: List[str] = field(default_factory=list)
    input_contract: Optional[str] = None
    output_contract: Optional[str] = None
    adapter_id: Optional[str] = None
    port_ids: List[str] = field(default_factory=list)
    models: List[str] = field(default_factory=list)


class EngineCatalog:
    """Registry of engine groups."""

    def __init__(self) -> None:
        self._groups: Dict[str, EngineGroup] = {}

    def register(self, group: EngineGroup) -> None:
        self._groups[group.group_id] = group

    def get(self, group_id: str) -> Optional[EngineGroup]:
        return self._groups.get(group_id)

    def all(self) -> List[EngineGroup]:
        return list(self._groups.values())
