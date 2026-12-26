"""Group adapter for feature_matching."""

from __future__ import annotations

from typing import Any, Dict, List

from engine_contracts.base_group_adapter import BaseGroupAdapter
from engine_contracts.core_contracts import ExecutionRequest, ExecutionResult
from engine_contracts.engine_io import EngineInput, EngineOutput
from engine_contracts.evidence_contract import EvidenceBundle
from engine_contracts.provenance_contract import Provenance

from .group import FeatureMatchingGroup


class FeatureMatchingGroupAdapter(BaseGroupAdapter):
    adapter_id = "feature_matching_group_adapter"
    adapter_version = "1.0.0"

    def __init__(self, group: FeatureMatchingGroup) -> None:
        self._group = group

    def group_id(self) -> str:
        return self._group.group_id

    def declare_capabilities(self) -> Dict[str, Any]:
        return self._group.capabilities()

    def declare_resources(self) -> Dict[str, Any]:
        return {"vram_mb": None, "ram_mb": None, "gpu_required": False}

    def health(self) -> Dict[str, Any]:
        return self._group.health()

    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        model_id = request.model_id
        adapter = self._group.adapter_for(model_id)
        if adapter is None:
            return ExecutionResult(
                request_id=request.request_id or "",
                model_id=model_id,
                status="failed",
                error=f"no feature matching adapter registered for model {model_id}",
            )
        try:
            result = adapter.run(
                _ModelInputShim(model_id=model_id, payload=request.input, parameters=request.parameters)
            )
            return ExecutionResult(
                request_id=request.request_id or "",
                model_id=model_id,
                status="ok" if result.ok() else "failed",
                output=result,
                error=result.errors[0] if result.errors else None,
            )
        except Exception as exc:  # noqa: BLE001
            return ExecutionResult(
                request_id=request.request_id or "",
                model_id=model_id,
                status="failed",
                error=str(exc),
            )

    def accept_input(self, engine_input: EngineInput) -> EngineInput:
        return engine_input

    def emit_output(self, results: EvidenceBundle) -> EngineOutput:
        return EngineOutput(
            group_id=self._group.group_id,
            results=results,
            schema_version="1.0.0",
            provenance=Provenance(source="feature_matching_group"),
        )

    def model_ports(self) -> List[str]:
        return list(self._group._ports.values())


class _ModelInputShim:
    def __init__(self, model_id: str, payload: Any, parameters: Dict[str, Any]) -> None:
        self.model_id = model_id
        self.payload = payload
        self.parameters = parameters
        self.format = "image_pair"
        self.provenance = None
