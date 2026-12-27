"""Standardized group-to-assembly-line adapter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from .base_adapter import BaseAdapter
from .core_contracts import ExecutionRequest, ExecutionResult
from .engine_io import EngineInput, EngineOutput
from .evidence_contract import EvidenceBundle


class BaseGroupAdapter(BaseAdapter, ABC):
    """Every engine group has exactly one primary group adapter."""

    @abstractmethod
    def group_id(self) -> str:
        ...

    @abstractmethod
    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        ...

    @abstractmethod
    def accept_input(self, engine_input: EngineInput) -> EngineInput:
        ...

    @abstractmethod
    def emit_output(self, results: EvidenceBundle) -> EngineOutput:
        ...

    @abstractmethod
    def model_ports(self) -> List[str]:
        ...
