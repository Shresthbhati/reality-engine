"""LightGlue (DISK/ALIKED) feature matching model adapter.

Thin adapter around the real implementation in
``reconstruction.matching.lightglue.LightGlueMatcher``. Produces keypoint
correspondences, match confidence, and inlier ratio as
measured evidence -- never faked.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np

from engine_contracts.base_model_adapter import BaseModelAdapter
from engine_contracts.core_contracts import ResourceDeclaration
from engine_contracts.evidence_contract import Evidence, EvidenceBundle
from engine_contracts.model_io import ModelInput, ModelOutput
from engine_contracts.provenance_contract import EvidenceState, Provenance
from reconstruction.matching.lightglue import LightGlueMatcher
from reconstruction.matching.interface import MatchResult


class LightGlueDiskModelAdapter(BaseModelAdapter):
    """Model adapter for LightGlue with DISK features (Apache-2.0)."""

    adapter_id = "lightglue_disk_adapter"
    adapter_version = "1.0.0"
    _model_id = "lightglue_disk"
    _port_id = "feature_matching_port_001"

    def __init__(self, paths: Optional[dict] = None, max_side: int = 960, ransac_px: float = 1.0, device: Optional[str] = None) -> None:
        self._paths = {str(k): Path(v) for k, v in (paths or {}).items()}
        self._max_side = max_side
        self._ransac_px = ransac_px
        self._device = device
        self._wrapped: Optional[LightGlueMatcher] = None
        self._loaded = False

    def model_id(self) -> str:
        return self._model_id

    def port_id(self) -> str:
        return self._port_id

    def declare_capabilities(self) -> dict:
        return {
            "task": "feature_matching",
            "output_types": ["keypoints", "descriptors", "correspondences"],
            "input_formats": ["image_pair"],
            "supported_backends": ["cpu", "cuda"],
            "is_metric": False,
            "notes": "Learned correspondence confidence; inlier ratio measured.",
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
        self._wrapped = LightGlueMatcher(
            paths=self._paths,
            max_side=self._max_side,
            ransac_px=self._ransac_px,
            device=self._device,
            features="disk",
        )
        self._loaded = True

    def unload(self) -> None:
        if self._wrapped is not None:
            self._wrapped.unload()
        self._wrapped = None
        self._loaded = False

    def is_loaded(self) -> bool:
        return self._loaded

    def health(self) -> dict:
        return {
            "adapter_id": self.adapter_id,
            "model_id": self.model_id(),
            "loaded": self._loaded,
            "max_side": self._max_side,
            "ransac_px": self._ransac_px,
            "licence": "Apache-2.0",
        }

    def run(self, model_input: ModelInput) -> ModelOutput:
        if not self._loaded:
            self.load()
        assert self._wrapped is not None  # load() sets it
        payload = model_input.payload or {}
        image_a = payload.get("image_a")
        image_b = payload.get("image_b")
        if image_a is None or image_b is None:
            return ModelOutput(
                model_id=self.model_id(),
                adapter_id=self.adapter_id,
                adapter_version=self.adapter_version,
                results=EvidenceBundle(),
                provenance=Provenance(source="lightglue_disk_adapter"),
                errors=["image_a and image_b are required"],
            )
        eid_a, eid_b = str(payload.get("eid_a", image_a)), str(payload.get("eid_b", image_b))
        for eid, image in ((eid_a, image_a), (eid_b, image_b)):
            if self._wrapped.paths.get(eid) != Path(image):
                self._wrapped._feat.pop(eid, None)  # features are cached by id, not by file
                self._wrapped.paths[eid] = Path(image)
        result: MatchResult = self._wrapped.match(eid_a, eid_b)
        bundle = EvidenceBundle()
        provenance = Provenance(
            source="lightglue_disk",
            configuration={
                "max_side": self._max_side,
                "ransac_px": self._ransac_px,
                "features": "disk",
            },
        )
        bundle.add(
            Evidence(
                state=EvidenceState.PREDICTED,
                payload={
                    "image_a": eid_a,
                    "image_b": eid_b,
                    "num_matches": result.matches,
                    "num_inliers": result.inliers,
                    "inlier_ratio": result.inlier_ratio,
                    "keypoints_a": result.points_a.tolist(),
                    "keypoints_b": result.points_b.tolist(),
                },
                provenance=provenance,
                metadata={"matcher": self._wrapped.name},
            )
        )
        return ModelOutput(
            model_id=self.model_id(),
            adapter_id=self.adapter_id,
            adapter_version=self.adapter_version,
            results=bundle,
            provenance=Provenance(source="lightglue_disk_adapter"),
            runtime_seconds=None,
        )

    def validate_output(self, model_output: ModelOutput) -> bool:
        if not model_output.ok():
            return False
        return any(item.payload is not None for item in model_output.results.items)
