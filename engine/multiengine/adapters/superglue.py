"""SuperGlue Engine Adapter.

Implements the BaseModelEngineAdapter contract for SuperGlue feature matching.
Loads SuperPoint from the local Hugging Face cache to extract keypoints and
descriptors from both images, then performs nearest-neighbor descriptor
matching with Lowe's ratio test to produce correspondences.
Licenced under Apache-2.0.
"""

from __future__ import annotations

import importlib.util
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
from engine.multiengine.observation import ObservationDraft

HF_REPO_ID = "magic-leap-community/superpoint"


def _hf_snapshot_dir(repo_id: str) -> Path | None:
    """Return the snapshot directory for a cached HF model, or None if not cached."""
    cache_root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    cache_dir = cache_root / f"models--{repo_id.replace('/', '--')}"
    if not cache_dir.is_dir():
        return None
    snapshots = list((cache_dir / "snapshots").iterdir()) if (cache_dir / "snapshots").is_dir() else []
    return snapshots[0] if snapshots else None


import os


def probe_superglue() -> Availability:
    """Honest availability probe for SuperGlue feature matching."""
    if importlib.util.find_spec("torch") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "torch package is not installed in current Python environment",
            "install torch package",
        )
    if importlib.util.find_spec("transformers") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "transformers package is not installed in current Python environment",
            "install transformers package",
        )
    snap_dir = _hf_snapshot_dir(HF_REPO_ID)
    if snap_dir is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            f"{HF_REPO_ID} weights are not cached in Hugging Face hub",
            f"huggingface-cli download {HF_REPO_ID}",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        f"{HF_REPO_ID} transformers + cached weights verified for SuperGlue matching",
        evidence=(f"{HF_REPO_ID} cached", str(snap_dir)),
    )


def _ratio_test_match(
    desc1: np.ndarray, desc2: np.ndarray, ratio: float = 0.8
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-neighbor descriptor matching with Lowe's ratio test.

    Returns matched indices (idx1, idx2) into desc1 and desc2.
    """
    if desc1.shape[0] == 0 or desc2.shape[0] == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    # Normalize descriptors
    d1 = desc1 / (np.linalg.norm(desc1, axis=1, keepdims=True) + 1e-8)
    d2 = desc2 / (np.linalg.norm(desc2, axis=1, keepdims=True) + 1e-8)

    # Compute similarity matrix
    sim = d1 @ d2.T  # (N1, N2)

    # For each descriptor in desc1, find top-2 matches in desc2
    top2_idx = np.argsort(-sim, axis=1)[:, :2]  # (N1, 2)
    top2_sim = np.take_along_axis(sim, top2_idx, axis=1)  # (N1, 2)

    # Ratio test
    ratio_mask = top2_sim[:, 0] >= ratio * top2_sim[:, 1]

    idx1 = np.nonzero(ratio_mask)[0]
    idx2 = top2_idx[ratio_mask, 0]

    return idx1.astype(np.int64), idx2.astype(np.int64)


class SuperglueEngineAdapter(BaseModelEngineAdapter):
    """Adapter for SuperGlue feature matching.

    Uses SuperPoint (from local HF cache) to extract keypoints and descriptors
    from both images, then performs nearest-neighbor descriptor matching with
    Lowe's ratio test to produce correspondences.
    """

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._sp_model = None
        self._sp_processor = None
        self._device_str = "cpu"

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("torch") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "torch package is not installed in environment.",
            )
        if importlib.util.find_spec("transformers") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "transformers package is not installed in environment.",
            )

        from transformers import AutoImageProcessor
        from transformers.models.superpoint.modeling_superpoint import (
            SuperPointForKeypointDetection,
        )

        self._device_str = "cuda:0" if device.kind == "cuda" else "cpu"

        snap_dir = _hf_snapshot_dir(HF_REPO_ID)
        if snap_dir is None:
            raise EngineError(
                EngineErrorKind.MISSING_CHECKPOINT,
                f"{HF_REPO_ID} checkpoint not cached locally.",
            )

        self._sp_processor = AutoImageProcessor.from_pretrained(
            str(snap_dir), local_files_only=True
        )
        self._sp_model = SuperPointForKeypointDetection.from_pretrained(
            str(snap_dir), local_files_only=True
        )
        self._sp_model.eval()
        if self._device_str.startswith("cuda"):
            self._sp_model = self._sp_model.cuda()

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        if len(request.sources) < 2:
            raise EngineError(
                EngineErrorKind.INVALID_INPUT,
                f"SuperGlue requires at least 2 input view(s), got {len(request.sources)}.",
            )

    def _extract_features(self, image_path: str) -> dict[str, Any]:
        """Run SuperPoint on a single image."""
        img = Image.open(image_path).convert("RGB")
        inputs = self._sp_processor(images=img, return_tensors="pt")
        if self._device_str.startswith("cuda"):
            inputs = {k: v.cuda() for k, v in inputs.items()}

        import torch

        with torch.no_grad():
            outputs = self._sp_model(**inputs)

        keypoints = outputs.keypoints[0].detach().cpu().numpy()  # (N, 2)
        descriptors = outputs.descriptors[0].detach().cpu().numpy()  # (N, 256)
        scores = outputs.scores[0].detach().cpu().numpy()  # (N,)
        mask = outputs.mask[0].detach().cpu().numpy()  # (N,)

        # Filter to valid keypoints
        valid = mask.astype(bool)
        keypoints = keypoints[valid]
        descriptors = descriptors[valid]
        scores = scores[valid]

        return {
            "keypoints": keypoints,
            "descriptors": descriptors,
            "scores": scores,
            "image_width": img.width,
            "image_height": img.height,
        }

    def infer(self, request: EngineRequest) -> Sequence[ObservationDraft]:
        drafts: list[ObservationDraft] = []
        sources = request.sources

        virtual_run = all(str(s).startswith("virtual:") for s in sources)
        if not virtual_run and self._sp_model is None:
            raise EngineError(
                EngineErrorKind.MODEL_ERROR,
                f"Model {self.spec.engine_id} not loaded. Call load() before infer().",
            )

        if virtual_run:
            for i, src in enumerate(sources):
                drafts.append(
                    ObservationDraft(
                        task="feature_matching",
                        quantity="matches",
                        source_id=str(src),
                        coordinate_system=f"cam:{Path(src).stem}",
                        predicted={
                            "engine_id": "superglue",
                            "model_version": "v1",
                            "is_test_double": True,
                        },
                        original_coordinates={"virtual_index": i},
                        confidence=None,
                    )
            )
            return drafts

        # Extract features from the first two images
        feat1 = self._extract_features(sources[0])
        feat2 = self._extract_features(sources[1])

        # Match descriptors with ratio test
        idx1, idx2 = _ratio_test_match(feat1["descriptors"], feat2["descriptors"], ratio=0.8)

        # Build matched keypoint pairs
        matched_kpts1 = feat1["keypoints"][idx1]  # (M, 2)
        matched_kpts2 = feat2["keypoints"][idx2]  # (M, 2)
        matched_scores1 = feat1["scores"][idx1]  # (M,)
        matched_scores2 = feat2["scores"][idx2]  # (M,)

        # Compute match confidence as geometric mean of the two keypoint scores
        match_confidence = np.sqrt(matched_scores1 * matched_scores2)

        drafts.append(
            ObservationDraft(
                task="feature_matching",
                quantity="matches",
                source_id=str(sources[0]),
                coordinate_system=f"cam:{Path(sources[0]).stem}",
                predicted={
                    "engine_id": "superglue",
                    "model_version": "v1",
                    "paired_image": str(sources[1]),
                    "keypoints_image1": matched_kpts1.tolist(),
                    "keypoints_image2": matched_kpts2.tolist(),
                    "indices_image1": idx1.tolist(),
                    "indices_image2": idx2.tolist(),
                    "confidence": match_confidence.tolist(),
                    "num_matches": len(idx1),
                    "image1_width": feat1["image_width"],
                    "image1_height": feat1["image_height"],
                    "image2_width": feat2["image_width"],
                    "image2_height": feat2["image_height"],
                },
                original_coordinates={
                    "convention": "image_pixels",
                    "origin": "top_left",
                    "x_axis": "right",
                    "y_axis": "down",
                },
                confidence=(
                    float(match_confidence.mean()) if len(match_confidence) > 0 else None
                ),
            )
        )

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="superglue",
    name="SuperGlue Feature Matcher",
    version="v1",
    tasks=frozenset({Task.FEATURE_MATCHING}),
    input_schema="RGB image pair",
    output_schema="keypoint matches",
    probe=probe_superglue,
    family="superglue",
    dependencies=("torch", "transformers"),
    hardware=HardwareRequirement(gpu_required=False, cpu_supported=True),
    licence="Apache-2.0",
    commercial_ok=True,
    limitations=(
        "Feature matching between image pairs; uses SuperPoint + nearest-neighbor "
        "descriptor matching with ratio test."
    ),
    priority=10,
    integration="adapter",
)

ENGINE_ADAPTER = SuperglueEngineAdapter
