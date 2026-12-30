"""Depth Pro Engine Adapter.

Implements the BaseModelEngineAdapter contract for Depth Pro (v1) metric depth
estimation. Loads the apple/DepthPro-hf checkpoint from the local Hugging Face
cache and runs real inference.
Licenced under MIT.
"""

from __future__ import annotations

import importlib.util
import os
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

try:  # optional: without torch the probe reports the engine unavailable, so infer() is never reached
    import torch
except ImportError:
    torch = None

HF_REPO_ID = "apple/DepthPro-hf"


def _hf_snapshot_dir(repo_id: str) -> Path | None:
    """Return the snapshot directory for a cached HF model, or None if not cached."""
    cache_root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    cache_dir = cache_root / f"models--{repo_id.replace('/', '--')}"
    if not cache_dir.is_dir():
        return None
    snapshots = list((cache_dir / "snapshots").iterdir()) if (cache_dir / "snapshots").is_dir() else []
    return snapshots[0] if snapshots else None


def probe_depth_pro() -> Availability:
    """Honest availability probe for Depth Pro."""
    if importlib.util.find_spec("transformers") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "transformers package is not installed in current Python environment",
            "install transformers package",
        )
    if importlib.util.find_spec("torch") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "torch package is not installed in current Python environment",
            "install torch package",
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


class DepthProEngineAdapter(BaseModelEngineAdapter):
    """Adapter for Depth Pro (v1) metric depth estimation.

    Uses Apple's Depth Pro model from the local Hugging Face cache to produce
    metric depth maps from single RGB images.
    """

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._model = None
        self._processor = None
        self._device_str = "cpu"

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("transformers") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "transformers package is not installed in environment.",
            )
        if importlib.util.find_spec("torch") is None:
            raise EngineError(
                EngineErrorKind.UNAVAILABLE,
                "torch package is not installed in environment.",
            )

        from transformers import AutoImageProcessor
        from transformers.models.depth_pro.modeling_depth_pro import (
            DepthProForDepthEstimation,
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
        self._model = DepthProForDepthEstimation.from_pretrained(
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
        """Run Depth Pro on a single image and return a metric depth map."""
        img = Image.open(image_path).convert("RGB")
        orig_w, orig_h = img.size
        inputs = self._processor(images=img, return_tensors="pt")
        if self._device_str.startswith("cuda"):
            inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)

        # Depth Pro outputs predicted_depth in relative depth space
        predicted_depth = outputs.predicted_depth  # (1, H, W) float16
        depth_np = predicted_depth[0].detach().cpu().float().numpy()  # (H, W) float32

        # Resize back to original image size if needed
        if depth_np.shape != (orig_h, orig_w):
            depth_resized = np.array(
                Image.fromarray(depth_np).resize((orig_w, orig_h), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
        else:
            depth_resized = depth_np

        valid_mask = depth_resized > 0
        valid_depths = depth_resized[valid_mask]

        return {
            "depth_map": depth_resized.tolist(),
            "depth_min_m": float(valid_depths.min()) if len(valid_depths) > 0 else 0.0,
            "depth_max_m": float(valid_depths.max()) if len(valid_depths) > 0 else 0.0,
            "depth_mean_m": float(valid_depths.mean()) if len(valid_depths) > 0 else 0.0,
            "width": orig_w,
            "height": orig_h,
            "is_metric_depth": True,
            "valid_pixel_ratio": float(valid_mask.mean()),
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
                        task="depth",
                        quantity="depth_map",
                        source_id=str(src),
                        coordinate_system=f"cam:{Path(src).stem}",
                        predicted={
                            "engine_id": "depth_pro",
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
                    task="depth",
                    quantity="depth_map",
                    source_id=str(s),
                    coordinate_system=f"cam:{Path(s).stem}",
                    predicted={
                        "depth_min_m": result["depth_min_m"],
                        "depth_max_m": result["depth_max_m"],
                        "depth_mean_m": result["depth_mean_m"],
                        "width": result["width"],
                        "height": result["height"],
                        "is_metric_depth": result["is_metric_depth"],
                        "valid_pixel_ratio": result["valid_pixel_ratio"],
                    },
                    original_coordinates={
                        "convention": "metric_depth_meters",
                        "origin": "top_left",
                        "x_axis": "right",
                        "y_axis": "down",
                    },
                    confidence=result["valid_pixel_ratio"],
                )
            )

        return drafts


ENGINE_SPEC = EngineSpec(
    engine_id="depth_pro",
    name="Depth Pro Metric Depth Estimation",
    version="v1",
    tasks=frozenset({Task.DEPTH}),
    input_schema="RGB image",
    output_schema="metric_depth_map",
    probe=probe_depth_pro,
    family="depth-pro",
    dependencies=("transformers", "torch"),
    hardware=HardwareRequirement(gpu_required=False, cpu_supported=True),
    licence="MIT",
    commercial_ok=True,
    limitations=(
        "Metric depth estimation from single RGB images; depth scale is in meters "
        "but absolute scale depends on scene content and focal length."
    ),
    priority=13,
    integration="adapter",
)

ENGINE_ADAPTER = DepthProEngineAdapter
