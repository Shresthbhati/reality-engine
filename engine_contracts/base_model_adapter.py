"""Standardized model-to-group adapter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from .base_adapter import BaseAdapter
from .model_io import ModelInput, ModelOutput


class BaseModelAdapter(BaseAdapter, ABC):
    """Every independently integrated model has its own model adapter."""

    @abstractmethod
    def model_id(self) -> str:
        ...

    @abstractmethod
    def port_id(self) -> str:
        ...

    @abstractmethod
    def run(self, model_input: ModelInput) -> ModelOutput:
        ...

    @abstractmethod
    def validate_output(self, model_output: ModelOutput) -> bool:
        ...
