"""Adapter loader: dynamically loads approved adapter packages."""

from __future__ import annotations

import importlib
from typing import Any, Optional


class AdapterLoader:
    """Loads adapter modules by import path. Only approved adapters are loadable."""

    def __init__(self, approved_paths: Optional[Dict[str, str]] = None) -> None:
        self.approved_paths = dict(approved_paths or {})

    def load(self, adapter_id: str) -> Any:
        path = self.approved_paths.get(adapter_id)
        if path is None:
            raise KeyError(f"adapter not approved for loading: {adapter_id}")
        module = importlib.import_module(path)
        return module
