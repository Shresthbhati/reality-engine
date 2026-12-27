"""Depth Anything V2 model adapter.

Thin adapter around the real implementation in ``engine.adapters.depth_anything_v2``.
No model code is copied; this adapter only maps the group port contract onto the
existing adapter and reports real inference results as evidence.
"""

from __future__ import annotations

from typing import Any, Optional

from engine.adapters.depth_anything_v2 import DepthAnythingV2Adapter
from engine_contracts.base_model_adapter import BaseModelAdapter
from engine_contracts.core_contracts import ResourceDeclaration
from engine_contracts.evidence_contract import Evidence, EvidenceBundle
from engine_contracts.model_io import ModelInput, ModelOutput
from engine_contracts.provenance_contract import EvidenceState, Provenance


class DepthAnythingV2ModelAdapter(BaseModelAdapter):
    """Model adapter for Depth Anything V2 Small monocular depth estimation."""

    adapter_id = "depth_anything_v2_adapter"
    adapter_version = "1.0.0"
    _model_id = "depth_anything_v2"
    _port_id = "depth_port_001"

    def __init__(self, checkpoint: Optional[str] = None, device: Optional[str] = None) -> None:
        self._wrapped = DepthAnythingV2Adapter(checkpoint=checkpoint or self._wrapped_checkpoint(), device=device)
        self._loaded = False

    @staticmethod
    def _wrapped_checkpoint() -> str:
        return DepthAnythingV2Adapter.DEFAULT_CHECKPOINT

    def model_id(self) -> str:
        return self._model_id

    def port_id(self) -> str:
        return self._port_id

    def declare_capabilities(self) -> dict:
        return {
            "task": "monocular_depth_estimation",
            "output_types": ["depth_map"],
            "input_formats": ["image"],
            "supported_backends": ["cpu", "cuda"],
            "is_metric": False,
            "notes": "Relative inverse depth; scale must be resolved by a downstream depth_scale_resolver.",
        }

    def declare_resources(self) -> ResourceDeclaration:
        return ResourceDeclaration(
            vram_mb=None,
            ram_mb=None,
            cpu_cores=None,
            gpu_required=False,
            preferred_backends=["cpu", "cuda"],
        )

    def load(self) -> None:
        self._wrapped.load_model()
        self._loaded = True

    def unload(self) -> None:
        self._wrapped.unload_model()
        self._loaded = False

    def is_loaded(self) -> bool:
        return self._loaded

    def health(self) -> dict:
        return {
            "adapter_id": self.adapter_id,
            "model_id": self.model_id(),
            "loaded": self._loaded,
            "checkpoint": self._wrapped.checkpoint,
            "licence": self._wrapped.licence,
        }

    def run(self, model_input: ModelInput) -> ModelOutput:
        if not self._loaded:
            self.load()
        images = self._coerce_images(model_input.payload)
        # The wrapped adapter's validate_inputs raises on bad input; let it propagate as a real error.
        self._wrapped.validate_inputs(images)
        predictions, _raw, diagnostics = self._wrapped._execute_inference(images, model_input.parameters or {})
        bundle = EvidenceBundle()
        for idx, pred in enumerate(predictions):
            provenance = Provenance(
                source="depth_anything_v2",
                configuration={"checkpoint": self._wrapped.checkpoint, "image_index": idx},
            )
            bundle.add(
                Evidence(
                    state=EvidenceState.PREDICTED,
                    payload={
                        "image_index": pred["image_index"],
                        "width": pred["width"],
                        "height": pred["height"],
                        "min_depth": pred["min_depth"],
                        "max_depth": pred["max_depth"],
                        "mean_depth": pred["mean_depth"],
                        "std_depth": pred["std_depth"],
                        "edge_gradient_mean": pred["edge_gradient_mean"],
                        "is_metric": pred["is_metric"],
                    },
                    provenance=provenance,
                    metadata={
                        "diagnostics": diagnostics,
                        "has_depth_array": "depth_array" in pred,
                    },
                )
            )
        return ModelOutput(
            model_id=self.model_id(),
            adapter_id=self.adapter_id,
            adapter_version=self.adapter_version,
            results=bundle,
            provenance=Provenance(source="depth_anything_v2_adapter"),
            runtime_seconds=None,
        )

    def validate_output(self, model_output: ModelOutput) -> bool:
        if not model_output.ok():
            return False
        return any(item.payload is not None for item in model_output.results.items)

    def _coerce_images(self, payload: Any) -> list:
        if isinstance(payload, (list, tuple)):
            return list(payload)
        return [payload]
