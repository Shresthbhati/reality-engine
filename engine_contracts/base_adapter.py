"""Base adapter contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

from .core_contracts import ResourceDeclaration


class BaseAdapter(ABC):
    """Contract shared by group adapters and model adapters."""

    @property
    @abstractmethod
    def adapter_id(self) -> str:
        ...

    @property
    @abstractmethod
    def adapter_version(self) -> str:
        ...

    @abstractmethod
    def declare_capabilities(self) -> Dict[str, Any]:
        ...

    @abstractmethod
    def declare_resources(self) -> ResourceDeclaration:
        ...

    @abstractmethod
    def health(self) -> Dict[str, Any]:
        ...
