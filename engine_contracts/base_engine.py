"""Base interfaces for engine groups and individual model integrations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

from .core_contracts import ResourceDeclaration


class BaseEngine(ABC):
    """Every engine group implements this interface."""

    @property
    @abstractmethod
    def group_id(self) -> str:
        ...

    @property
    @abstractmethod
    def group_version(self) -> str:
        ...

    @abstractmethod
    def capabilities(self) -> Dict[str, Any]:
        ...

    @abstractmethod
    def health(self) -> Dict[str, Any]:
        ...


class BaseModel(ABC):
    """Every independently integrated model implements this interface."""

    @property
    @abstractmethod
    def model_id(self) -> str:
        ...

    @property
    @abstractmethod
    def model_version(self) -> str:
        ...

    @abstractmethod
    def declare_capabilities(self) -> Dict[str, Any]:
        ...

    @abstractmethod
    def declare_resources(self) -> ResourceDeclaration:
        ...

    @abstractmethod
    def load(self) -> None:
        ...

    @abstractmethod
    def unload(self) -> None:
        ...

    @abstractmethod
    def is_loaded(self) -> bool:
        ...
