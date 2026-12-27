"""Orchestrator for feature_matching."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from engine_contracts.evidence_contract import Evidence, EvidenceBundle
from engine_contracts.provenance_contract import EvidenceState, Provenance

from .group import FeatureMatchingGroup
from .ports import build_ports


class FeatureMatchingOrchestrator:
    def __init__(self, group: FeatureMatchingGroup) -> None:
        self.group = group
        self.ports = build_ports()

    def applicable_models(self, task: str) -> List[str]:
        caps = self.group.capabilities()
        if task not in caps.get("tasks", []):
            return []
        return list(self.group._adapters.keys())

    def run_all(
        self,
        model_ids: List[str],
        inputs: Any,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> EvidenceBundle:
        parameters = parameters or {}
        bundle = EvidenceBundle()
        for model_id in model_ids:
            adapter = self.group.adapter_for(model_id)
            if adapter is None:
                continue
            try:
                result = adapter.run(
                    _ModelInputShim(model_id=model_id, payload=inputs, parameters=parameters)
                )
            except Exception as exc:  # noqa: BLE001
                bundle.add(
                    Evidence(
                        state=EvidenceState.PREDICTED,
                        payload=None,
                        provenance=Provenance(source=model_id),
                        metadata={"error": str(exc), "model_id": model_id},
                    )
                )
                continue
            provenance = Provenance(source=model_id, configuration=parameters)
            bundle.add(
                Evidence(
                    state=EvidenceState.PREDICTED,
                    payload=result.results if result.ok() else None,
                    provenance=provenance,
                    metadata={"model_id": model_id, "adapter_id": result.adapter_id, "runtime_seconds": result.runtime_seconds},
                )
            )
        return bundle


class _ModelInputShim:
    def __init__(self, model_id: str, payload: Any, parameters: Dict[str, Any]) -> None:
        self.model_id = model_id
        self.payload = payload
        self.parameters = parameters
        self.format = "image_pair"
        self.provenance = None
