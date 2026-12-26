"""Runtime management: coordinates runtime execution."""

from __future__ import annotations

from typing import Any, Dict, Optional

from engine_contracts.core_contracts import ResourceDeclaration


class RuntimeManager:
    def __init__(self) -> None:
        self._runtimes: Dict[str, Any] = {}

    def register(self, name: str, runtime: Any) -> None:
        self._runtimes[name] = runtime

    def get(self, name: str) -> Optional[Any]:
        return self._runtimes.get(name)


class CPURuntime:
    """CPU execution backend. Always available."""

    def name(self) -> str:
        return "cpu"

    def supports(self, declaration: ResourceDeclaration) -> bool:
        return not declaration.gpu_required

    def estimate_resources(self, declaration: ResourceDeclaration) -> ResourceDeclaration:
        return declaration
