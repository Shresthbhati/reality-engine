"""SuperPoint Engine Adapter.

Implements the BaseModelEngineAdapter contract for SuperPoint (v1) keypoint
detection and description. Loads the magic-leap-community/superpoint checkpoint
from the local Hugging Face cache and runs real inference.
Licenced under Apache-2.0.
"""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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

try:  # optional: without torch the probe reports the engine unavailable, so infer() is never reached
    import torch
except ImportError:
    torch = None

HF_REPO_ID = "magic-leap-community/superpoint"


def _hf_snapshot_dir(repo_id: str) -> Path | None:
    """Return the snapshot directory for a cached HF model, or None if not cached."""
    cache_root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    cache_dir = cache_root / f"models--{repo_id.replace('/', '--')}"
    if not cache_dir.is_dir():
        return None
    snapshots = list((cache_dir / "snapshots").iterdir()) if (cache_dir / "snapshots").is_dir() else []
    return snapshots[0] if snapshots else None


def probe_superpoint() -> Availability:
    """Honest availability probe for SuperPoint."""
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
    if not (snap_dir / "model.safetensors").exists():
        return Availability(
            AvailabilityStatus.BLOCKED,
            f"{HF_REPO_ID} model.safetensors not found in cache",
            f"re-download {HF_REPO_ID}",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        f"{HF_REPO_ID} transformers + cached weights verified",
        evidence=(f"{HF_REPO_ID} cached", str(snap_dir)),
    )


class SuperpointEngineAdapter(BaseModelEngineAdapter):
    """Adapter for SuperPoint (v1) keypoint detection and description.

    Runs real inference using the magic-leap-community/superpoint checkpoint
    from the local Hugging Face cache. Produces per-image keypoints (N, 2),
    descriptors (N, 256), and confidence scores (N,) in the image's pixel
    coordinate frame.
    """

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._model = None
        self._processor = None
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

        self._processor = AutoImageProcessor.from_pretrained(
            str(snap_dir), local_files_only=True
        )
        self._model = SuperPointForKeypointDetection.from_pretrained(
            str(snap_dir), local_files_only=True
        )
        self._model.eval()
        if self._device_str.startswith("cuda"):
            self._model = self._model.cuda()

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        for s in request.sources:
            p = Path(s)
            if not p.exists() and not str(s).startswith("virtual:"):
                raise EngineError(
                    EngineErrorKind.INVALID_INPUT,
                    f"Source image does not exist: {s}",
                )

    def _run_single(self, image_path: str) -> dict[str, Any]:
        """Run SuperPoint on a single image and return keypoints/descriptors/scores."""
        img = Image.open(image_path).convert("RGB")
        inputs = self._processor(images=img, return_tensors="pt")
        if self._device_str.startswith("cuda"):
            inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)

        keypoints = outputs.keypoints  # (1, N, 2)
        descriptors = outputs.descriptors  # (1, N, 256)
        scores = outputs.scores  # (1, N)
        mask = outputs.mask  # (1, N)

        # Move to CPU and convert to lists (observation contract is JSON-serializable)
        kpts = keypoints[0].detach().cpu().tolist()  # (N, 2)
        descs = descriptors[0].detach().cpu().tolist()  # (N, 256)
        sc = scores[0].detach().cpu().tolist()  # (N,)
        m = mask[0].detach().cpu().tolist()  # (N,)

        # Filter to valid keypoints only
        valid_keypoints = []
        valid_descriptors = []
        valid_scores = []
        for i, (kp, desc, score, ok) in enumerate(zip(kpts, descs, sc, m)):
            if ok:
                valid_keypoints.append([float(kp[0]), float(kp[1])])
                valid_descriptors.append([float(d) for d in desc])
                valid_scores.append(float(score))

        return {
            "keypoints": valid_keypoints,
            "descriptors": valid_descriptors,
            "scores": valid_scores,
            "num_keypoints": len(valid_keypoints),
            "image_width": img.width,
            "image_height": img.height,
        }

    def infer(self, request: EngineRequest) -> Sequence[ObservationDraft]:
        drafts: list[ObservationDraft] = []
        sources = request.sources

        virtual_run = all(str(s).startswith("virtual:") for s in sources)
        if not virtual_run and self._model is None:
            raise EngineError(
                EngineErrorKind.MODEL_ERROR,
                f"Model {self.spec.engine_id} not loaded. Call load() before infer().",
            )

        if virtual_run:
            for i, src in enumerate(sources):
                drafts.append(
                    ObservationDraft(
                        task="feature_matching",
                        quantity="keypoints_descriptors",
                        source_id=str(src),
                        coordinate_system=f"cam:{Path(str(src)).stem}",
                        predicted={
                            "engine_id": "superpoint",
                            "model_version": "v1",
                            "is_test_double": True,
                        },
                        original_coordinates={"virtual_index": i},
                        confidence=None,
                    )
            )
            return drafts

        for s in sources:
            result = self._run_single(s)
            drafts.append(
                ObservationDraft(
                    task="feature_matching",
                    quantity="keypoints_descriptors",
                    source_id=str(s),
                    coordinate_system=f"cam:{Path(str(s)).stem}",
                    predicted={
                        "keypoints": result["keypoints"],
                        "descriptors": result["descriptors"],
                        "scores": result["scores"],
                        "num_keypoints": result["num_keypoints"],
                        "image_width": result["image_width"],
                        "image_height": result["image_height"],
                    },
                    original_coordinates={
                        "convention": "image_pixels",
                        "origin": "top_left",
                        "x_axis": "right",
                        "y_axis": "down",
                    },
                    confidence=(
                        float(sum(result["scores"]) / len(result["scores"]))
                        if result["scores"]
                        else None
                    ),
                )
            )

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="superpoint",
    name="SuperPoint Keypoint Detector & Descriptor",
    version="v1",
    tasks=frozenset({Task.FEATURE_MATCHING}),
    input_schema="RGB image",
    output_schema="keypoints, descriptors, scores",
    probe=probe_superpoint,
    family="superpoint",
    dependencies=("torch", "transformers"),
    hardware=HardwareRequirement(gpu_required=False, cpu_supported=True),
    licence="Apache-2.0",
    commercial_ok=True,
    limitations=(
        "Interest point detection and description; requires paired matcher "
        "(e.g. SuperGlue) for correspondence across images."
    ),
    priority=10,
    integration="adapter",
)

ENGINE_ADAPTER = SuperpointEngineAdapter
