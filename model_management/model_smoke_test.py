"""Model smoke test: basic inference checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional


@dataclass
class SmokeResult:
    model_id: str
    passed: bool
    error: Optional[str] = None


class ModelSmokeTest:
    def run(self, model_id: str, infer: Callable[[], Any]) -> SmokeResult:
        try:
            infer()
            return SmokeResult(model_id=model_id, passed=True)
        except Exception as exc:  # noqa: BLE001
            return SmokeResult(model_id=model_id, passed=False, error=str(exc))
