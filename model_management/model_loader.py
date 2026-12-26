"""Model loader: loads and unloads models."""

from __future__ import annotations

from typing import Any, Dict, Optional


class ModelLoader:
    def __init__(self) -> None:
        self._loaded: Dict[str, Any] = {}

    def load(self, model_id: str, model: Any) -> None:
        self._loaded[model_id] = model

    def unload(self, model_id: str) -> bool:
        if model_id in self._loaded:
            del self._loaded[model_id]
            return True
        return False

    def get(self, model_id: str) -> Optional[Any]:
        return self._loaded.get(model_id)

    def is_loaded(self, model_id: str) -> bool:
        return model_id in self._loaded

    def loaded_models(self) -> list:
        return list(self._loaded.keys())
