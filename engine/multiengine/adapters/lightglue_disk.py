"""Real DISK + LightGlue (Apache-2.0) feature-matching adapter.

The pinned ``ETH-CVG/lightglue_disk`` checkpoint provides both DISK keypoints/descriptors and
the LightGlue matcher trained for them. ``engine.multiengine.disk_lightglue`` loads every tensor
strictly into ``kornia.feature.DISK`` + ``transformers.LightGlueForKeypointMatching``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from engine.multiengine.adapters.base import BaseModelEngineAdapter
from engine.multiengine.contract import (
    Availability,
    AvailabilityStatus,
    Device,
    EngineError,
    EngineErrorKind,
    EngineRequest,
    EngineSpec,
    HardwareRequirement,
    Task,
)
from engine.multiengine.disk_lightglue import (
    COMMERCIAL_OK,
    LICENCE,
    REPO,
    REVISION,
    infer_pair,
    load,
    probe,
)
from engine.multiengine.observation import ObservationDraft

try:  # optional: without torch the probe reports the engine unavailable, so infer() is never reached
    import torch
except ImportError:
    torch = None


def probe_lightglue_disk() -> Availability:
    availability = probe()
    if not availability.ok:
        return Availability(
            AvailabilityStatus.BLOCKED,
            availability.reason,
            availability.remediation,
            evidence=availability.evidence,
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        availability.reason,
        availability.remediation,
        evidence=tuple(availability.evidence) + ("strict weight load verified by adapter",),
    )


class LightglueDiskEngineAdapter(BaseModelEngineAdapter):
    """DISK detector + LightGlue matcher on one overlapping photo pair."""

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._loaded: tuple[Any, Any, str] | None = None

    def _load_model_weights(self, device: Device) -> None:
        device_str = "cuda" if device.kind == "cuda" else "cpu"
        try:
            self._loaded = load(device_str)
        except Exception as exc:  # noqa: BLE001 -- preserve the real load error, never substitute weights
            raise EngineError(EngineErrorKind.MISSING_CHECKPOINT, f"{type(exc).__name__}: {exc}") from exc

    def _unload_model_weights(self) -> None:
        self._loaded = None

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        if len(request.sources) < 2:
            raise EngineError(
                EngineErrorKind.INVALID_INPUT,
                f"DISK + LightGlue requires 2 overlapping images, got {len(request.sources)}.",
            )
        for src in request.sources[:2]:
            if not Path(src).is_file():
                raise EngineError(EngineErrorKind.INVALID_INPUT, f"Source image does not exist: {src}")

    def infer(self, request: EngineRequest) -> Sequence[ObservationDraft]:
        if self._loaded is None:
            raise EngineError(
                EngineErrorKind.MODEL_ERROR,
                f"Model {self.spec.engine_id} not loaded. Call load() before infer().",
            )
        imgs = [Image.open(src).convert("RGB") for src in request.sources[:2]]
        result = infer_pair(self._loaded, imgs[0], imgs[1])
        kp0, kp1, scores = result["keypoints0"], result["keypoints1"], result["scores"]
        with torch.no_grad():
            if self._loaded[2].startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
        return [
            ObservationDraft(
                task=Task.FEATURE_MATCHING.value,
                quantity="correspondences",
                source_id=f"{request.sources[0]}+{request.sources[1]}",
                coordinate_system=f"image:{Path(request.sources[0]).stem}",
                predicted={
                    "num_matches": int(len(kp0)),
                    "num_keypoints0": int(result["num_keypoints0"]),
                    "num_keypoints1": int(result["num_keypoints1"]),
                    "mean_match_score": float(np.mean(scores)) if len(scores) else None,
                    "min_match_score": float(np.min(scores)) if len(scores) else None,
                    "max_match_score": float(np.max(scores)) if len(scores) else None,
                    "keypoints0": kp0.tolist(),
                    "keypoints1": kp1.tolist(),
                    "match_scores": scores.tolist(),
                    "checkpoint_sha256": self.checkpoint_sha256,
                },
                original_coordinates={
                    "convention": "pixel_correspondences",
                    "origin": "top_left",
                    "frame0": f"image:{Path(request.sources[0]).stem}",
                    "frame1": f"image:{Path(request.sources[1]).stem}",
                },
                confidence=None,  # matching score is not a calibrated probability
            )
        ]

    @property
    def checkpoint_sha256(self) -> str:
        from engine.multiengine.disk_lightglue import checkpoint_sha256

        return checkpoint_sha256()


ENGINE_SPEC = EngineSpec(
    engine_id="lightglue_disk",
    name="DISK + LightGlue (Apache-2.0)",
    version=REVISION[:12],
    tasks=frozenset({Task.FEATURE_MATCHING}),
    input_schema="2 overlapping RGB images",
    output_schema="pixel correspondences with raw LightGlue match scores",
    probe=probe_lightglue_disk,
    family="lightglue-disk",
    dependencies=("torch", "kornia", "transformers", "safetensors"),
    hardware=HardwareRequirement(gpu_required=False, cpu_supported=True, parallel_safe=False),
    licence=LICENCE,
    commercial_ok=COMMERCIAL_OK,
    config={"checkpoint": f"{REPO}@{REVISION}", "match_threshold": 0.2, "max_keypoints": 2048},
    limitations=(
        "Pairwise sparse matching only; no camera poses or metric scale. "
        "Match scores are uncalibrated and reported raw, not as confidence."
    ),
    priority=20,
    integration="wired",
)

ENGINE_ADAPTER = LightglueDiskEngineAdapter
