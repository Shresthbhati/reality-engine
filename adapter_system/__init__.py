"""Adapter system package."""

from __future__ import annotations

from .adapter_manager import AdapterManager, AdapterHandle
from .adapter_loader import AdapterLoader
from .adapter_registry_client import AdapterRegistryClient

__all__ = ["AdapterManager", "AdapterHandle", "AdapterLoader", "AdapterRegistryClient"]
