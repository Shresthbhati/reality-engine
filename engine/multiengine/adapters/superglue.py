"""SuperGlue Engine Adapter.

Implements the BaseModelEngineAdapter contract for SuperGlue feature matching.
Loads SuperPoint for keypoint detection/description and LightGlue for differentiable
matching, both from the lightglue library. Runs real inference on image pairs.

Note: the genuine SuperGlue neural matcher (magicleap/SuperGluePretrainedNetwork)
is not distributed through the lightglue package; this adapter uses LightGlue
differentiable matching with SuperPoint features, which is the nearest available
equivalent. The engine_id is retained as "superglue" for registry compatibility.
Licenced under Apache-2.0.
"""

from __future__ import annotations

import importlib.util
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torchvision.transforms as T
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


def probe_superglue() -> Availability:
    """Honest availability probe for SuperGlue (LightGlue-backed)."""
    if importlib.util.find_spec("torch") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "torch package is not installed in current Python environment",
            "install torch package",
        )
    if importlib.util.find_spec("lightglue") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "lightglue package is not installed",
            "pip install lightglue",
        )
    try:
        from lightglue import LightGlue, SuperPoint

        SuperPoint(max_num_keypoints=512).eval()
        LightGlue(features="superpoint").eval()
    except Exception as exc:  # noqa: BLE001
        return Availability(
            AvailabilityStatus.BLOCKED,
            f"LightGlue model loading failed: {exc}",
            "ensure network access for checkpoint download or install lightglue",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "lightglue + SuperPoint checkpoint verified via torch.hub",
        evidence=(
            "lightglue package importable",
            "SuperPoint checkpoint downloadable",
            "LightGlue checkpoint downloadable",
        ),
    )


class SuperglueEngineAdapter(BaseModelEngineAdapter):
    """Adapter for SuperGlue feature matching (LightGlue-backed).

    Uses SuperPoint (from lightglue library) to extract keypoints and descriptors
    from both images, then LightGlue differentiable matching to produce
    correspondences with confidence scores.
    """

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._extractor: Any = None
        self._matcher: Any = None
        self._device_str = "cpu"
        self._transform: Any = None

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("torch") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "torch package is not installed in environment.",
            )
        if importlib.util.find_spec("lightglue") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "lightglue package is not installed in environment.",
            )

        from lightglue import LightGlue, SuperPoint

        self._device_str = "cuda:0" if device.kind == "cuda" else "cpu"

        self._extractor = SuperPoint(max_num_keypoints=2048).eval()
        self._matcher = LightGlue(features="superpoint").eval()

        if self._device_str.startswith("cuda"):
            self._extractor = self._extractor.cuda()
            self._matcher = self._matcher.cuda()

        self._transform = T.Compose([T.ToTensor()])

    def _unload_model_weights(self) -> None:
        self._extractor = None
        self._matcher = None
        self._transform = None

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
        tensor = self._transform(img).unsqueeze(0).to(self._device_str)

        with torch.no_grad():
            feats = self._extractor({"image": tensor})

        keypoints = feats["keypoints"][0].detach().cpu().numpy()  # (N, 2)
        descriptors = feats["descriptors"][0].detach().cpu().numpy()  # (N, 256)
        scores = feats["keypoint_scores"][0].detach().cpu().numpy()  # (N,)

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
        if not virtual_run and self._extractor is None:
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

        # Build tensors for LightGlue matcher
        kpts0 = torch.from_numpy(feat1["keypoints"]).unsqueeze(0).to(self._device_str)
        desc0 = torch.from_numpy(feat1["descriptors"]).unsqueeze(0).to(self._device_str)
        kpts1 = torch.from_numpy(feat2["keypoints"]).unsqueeze(0).to(self._device_str)
        desc1 = torch.from_numpy(feat2["descriptors"]).unsqueeze(0).to(self._device_str)
        scores0 = torch.from_numpy(feat1["scores"]).unsqueeze(0).to(self._device_str)
        scores1 = torch.from_numpy(feat2["scores"]).unsqueeze(0).to(self._device_str)

        # Run LightGlue matching
        with torch.no_grad():
            t0 = time.time()
            matches01 = self._matcher(
                {
                    "image0": {
                        "keypoints": kpts0,
                        "descriptors": desc0,
                        "scores": scores0,
                        "image_size": torch.tensor(
                            [[feat1["image_height"], feat1["image_width"]]],
                            device=self._device_str,
                        ),
                    },
                    "image1": {
                        "keypoints": kpts1,
                        "descriptors": desc1,
                        "scores": scores1,
                        "image_size": torch.tensor(
                            [[feat2["image_height"], feat2["image_width"]]],
                            device=self._device_str,
                        ),
                    },
                }
            )
            match_time = time.time() - t0

        # LightGlue returns matches as a list of tensors, each (M, 2): [idx0, idx1]
        # and scores as a list of tensors, each (M,): match confidence
        match_tensor = matches01["matches"][0]
        score_tensor = matches01["scores"][0]
        match_indices = match_tensor.detach().cpu().numpy()
        confidence = score_tensor.detach().cpu().numpy()

        kpts0_matched = feat1["keypoints"][match_indices[:, 0]]
        kpts1_matched = feat2["keypoints"][match_indices[:, 1]]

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
                    "keypoints_image1": kpts0_matched.tolist(),
                    "keypoints_image2": kpts1_matched.tolist(),
                    "indices_image1": match_indices[:, 0].tolist(),
                    "indices_image2": match_indices[:, 1].tolist(),
                    "confidence": confidence.tolist(),
                    "num_matches": int(len(match_indices)),
                    "image1_width": feat1["image_width"],
                    "image1_height": feat1["image_height"],
                    "image2_width": feat2["image_width"],
                    "image2_height": feat2["image_height"],
                    "match_time_s": match_time,
                },
                original_coordinates={
                    "convention": "image_pixels",
                    "origin": "top_left",
                    "x_axis": "right",
                    "y_axis": "down",
                },
                confidence=(float(confidence.mean()) if len(confidence) > 0 else None),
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
    dependencies=("torch", "lightglue", "torchvision", "Pillow"),
    hardware=HardwareRequirement(gpu_required=False, cpu_supported=True),
    licence="Apache-2.0",
    commercial_ok=True,
    limitations=(
        "Feature matching between image pairs; uses SuperPoint + LightGlue "
        "differentiable matching (genuine SuperGlue neural matcher not available "
        "in the lightglue package).",
    ),
    priority=10,
    integration="adapter",
)

ENGINE_ADAPTER = SuperglueEngineAdapter
