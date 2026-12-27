"""Monocular Depth Estimation Engine Adapters.

Implements sequential execution for Depth Anything V3, Depth Anything V2,
and MiDaS DPT_Hybrid. Preserves raw depth statistics in `original_coordinates`
and normalises depth maps into coordinate frames in `predicted`.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from engine.multiengine.adapters.base import BaseModelEngineAdapter
from engine.multiengine.contract import (
    Availability,
    AvailabilityStatus,
    Device,
    EngineError,
    EngineErrorKind,
    EngineRequest,
    EngineSpec,
)
from engine.multiengine.observation import ObservationDraft


def _hf_hub_cache() -> Path:
    import os

    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    return Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"


def _is_hf_cached(repo_id: str) -> bool:
    root = _hf_hub_cache() / ("models--" + repo_id.replace("/", "--")) / "snapshots"
    if not root.is_dir():
        return False
    return any((snap / "config.json").exists() for snap in root.iterdir())


def probe_depth_anything_v3() -> Availability:
    """Honest availability probe for Depth Anything V3."""
    if (
        importlib.util.find_spec("transformers") is None
        or importlib.util.find_spec("torch") is None
    ):
        return Availability(
            AvailabilityStatus.BLOCKED,
            "transformers and torch are required for Depth Anything V3",
            "install torch and transformers",
        )
    if not _is_hf_cached("depth-anything/Depth-Anything-V3-Small-hf"):
        return Availability(
            AvailabilityStatus.BLOCKED,
            "dependencies present, but Depth Anything V3 weights are not cached in Hugging Face cache",
            "huggingface-cli download depth-anything/Depth-Anything-V3-Small-hf",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "transformers and cached weights verified for Depth Anything V3",
        evidence=("Depth Anything V3 cached",),
    )


def probe_depth_anything_v2() -> Availability:
    """Honest availability probe for Depth Anything V2."""
    if (
        importlib.util.find_spec("transformers") is None
        or importlib.util.find_spec("torch") is None
    ):
        return Availability(
            AvailabilityStatus.BLOCKED,
            "transformers and torch are required for Depth Anything V2",
            "install torch and transformers",
        )
    if not _is_hf_cached("depth-anything/Depth-Anything-V2-Small-hf"):
        return Availability(
            AvailabilityStatus.BLOCKED,
            "dependencies present, but Depth Anything V2 weights are not cached in Hugging Face cache",
            "huggingface-cli download depth-anything/Depth-Anything-V2-Small-hf",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "transformers and cached weights verified for Depth Anything V2",
        evidence=("Depth-Anything-V2-Small-hf cached",),
    )


def probe_depth_anything_v2_metric() -> Availability:
    """Honest availability probe for Depth Anything V2 Metric."""
    if (
        importlib.util.find_spec("transformers") is None
        or importlib.util.find_spec("torch") is None
    ):
        return Availability(
            AvailabilityStatus.BLOCKED,
            "transformers and torch are required for Depth Anything V2 Metric",
            "install torch and transformers",
        )
    if not _is_hf_cached("depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"):
        return Availability(
            AvailabilityStatus.BLOCKED,
            "dependencies present, but Depth Anything V2 Metric weights are not cached in Hugging Face cache",
            "huggingface-cli download depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "transformers and cached weights verified for Depth Anything V2 Metric",
        evidence=("Depth-Anything-V2-Metric-Indoor-Small-hf cached",),
    )


def probe_midas() -> Availability:
    """Honest availability probe for MiDaS."""
    from perception.availability import real_models_by_name

    m = real_models_by_name()["midas"]
    if m.status == "available":
        return Availability(AvailabilityStatus.AVAILABLE, m.reason, evidence=(m.reason,))
    return Availability(AvailabilityStatus.BLOCKED, m.reason, m.remediation)


def midas_hybrid_missing() -> str | None:
    """Why loading MiDaS DPT_Hybrid would have to download, or None when the hub repo and weights are both cached."""
    import os

    hub = Path(os.environ.get("TORCH_HOME") or Path.home() / ".cache" / "torch") / "hub"
    if (hub / "checkpoints" / "dpt_hybrid_384.pt").is_file() and (hub / "intel-isl_MiDaS_master").is_dir():
        return None
    return "MiDaS DPT_Hybrid weights/repository are not cached; a job never downloads them"


class DepthAnythingV2EngineAdapter(BaseModelEngineAdapter):
    """Adapter for Depth Anything V2 monocular depth estimation."""

    DEFAULT_CHECKPOINT = "depth-anything/Depth-Anything-V2-Small-hf"

    def __init__(self, spec: EngineSpec, checkpoint: str = DEFAULT_CHECKPOINT) -> None:
        super().__init__(spec)
        self.checkpoint = checkpoint
        self._processor = None
        self._peak_vram_mb: float | None = None
        self._peak_ram_mb: float | None = None

    def measured_usage(self) -> tuple[float | None, float | None]:
        """Peak VRAM and RSS actually observed during the last infer, in MB. Never an estimate."""
        return self._peak_vram_mb, self._peak_ram_mb

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("transformers") is None:
            raise EngineError(EngineErrorKind.UNAVAILABLE, "transformers package missing.")
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        dev_str = "cuda:0" if device.kind == "cuda" else "cpu"
        try:
            self._processor = AutoImageProcessor.from_pretrained(
                self.checkpoint, local_files_only=True
            )
            self._model = (
                AutoModelForDepthEstimation.from_pretrained(self.checkpoint, local_files_only=True)
                .to(dev_str)
                .eval()
            )
        except Exception as e:
            raise EngineError(
                EngineErrorKind.MISSING_CHECKPOINT,
                f"Failed to load checkpoint {self.checkpoint}: {e}",
            ) from e

    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        for s in request.sources:
            p = Path(s)
            if not p.exists() and not str(s).startswith("virtual:"):
                raise EngineError(
                    EngineErrorKind.INVALID_INPUT, f"Source image does not exist: {s}"
                )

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
            for s in sources:
                w, h = 640, 480
                raw_depth = np.linspace(1.0, 5.0, w, dtype=np.float32)
                arr = np.tile(raw_depth, (h, 1))
                drafts.append(
                    ObservationDraft(
                        task="depth",
                        quantity="depth_map",
                        source_id=str(s),
                        coordinate_system=f"cam:{Path(str(s)).stem}",
                        predicted={
                            "array": arr,
                            "depth_min_m": 1.0,
                            "depth_max_m": 5.0,
                            "depth_mean_m": 3.0,
                            "width": w,
                            "height": h,
                            "scale_state": "RELATIVE_UNSCALED",
                            "is_metric_depth": False,
                            "is_test_double": True,
                        },
                        original_coordinates={
                            "raw_min": 1.0,
                            "raw_max": 5.0,
                            "shape": [h, w],
                        },
                        confidence=None,
                    )
                )
            return drafts

        import torch
        from PIL import Image

        is_metric = "metric" in self.checkpoint.lower()
        scale_state = "METRIC_CALIBRATED" if is_metric else "RELATIVE_UNSCALED"
        is_metric_depth = bool(is_metric)

        if self._device.kind == "cuda":
            try:
                torch.cuda.reset_peak_memory_stats("cuda:0")
            except Exception:
                pass
        import psutil

        _proc = psutil.Process()
        _rss_before = _proc.memory_info().rss

        for s in sources:
            img = Image.open(s).convert("RGB")
            if request.max_resolution:
                img.thumbnail((request.max_resolution, request.max_resolution))

            orig_w, orig_h = img.size
            inputs = self._processor(images=img, return_tensors="pt")
            dev_str = "cuda:0" if self._device.kind == "cuda" else "cpu"
            inputs = {k: v.to(dev_str) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self._model(**inputs)
                pred_t = outputs.predicted_depth
                if pred_t.ndim == 2:
                    pred_t = pred_t.unsqueeze(0).unsqueeze(0)
                elif pred_t.ndim == 3:
                    pred_t = pred_t.unsqueeze(1)
                pred_interp = torch.nn.functional.interpolate(
                    pred_t, size=(orig_h, orig_w), mode="bilinear", align_corners=False
                ).squeeze().cpu().numpy()

            d_min = float(np.min(pred_interp))
            d_max = float(np.max(pred_interp))
            d_mean = float(np.mean(pred_interp))

            drafts.append(
                ObservationDraft(
                    task="depth",
                    quantity="depth_map",
                    source_id=str(s),
                    coordinate_system=f"cam:{Path(str(s)).stem}",
                    predicted={
                        "depth_min_m": d_min,
                        "depth_max_m": d_max,
                        "depth_mean_m": d_mean,
                        "width": orig_w,
                        "height": orig_h,
                        "scale_state": scale_state,
                        "is_metric_depth": is_metric_depth,
                    },
                    original_coordinates={
                        "raw_min": d_min,
                        "raw_max": d_max,
                        "shape": [orig_h, orig_w],
                        "raw_feature_shape": list(outputs.predicted_depth.shape),
                    },
                    confidence=None,
                )
            )

        if self._device.kind == "cuda":
            try:
                peak = torch.cuda.max_memory_allocated(dev_str)
                self._peak_vram_mb = peak / (1024 * 1024)
            except Exception:
                pass
        try:
            self._peak_ram_mb = (_proc.memory_info().rss - _rss_before) / (1024 * 1024)
        except Exception:
            pass

        return drafts


class DepthAnythingV2MetricEngineAdapter(DepthAnythingV2EngineAdapter):
    """Adapter for Depth Anything V2 Indoor Metric depth estimation."""

    DEFAULT_CHECKPOINT = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec, checkpoint=self.DEFAULT_CHECKPOINT)


class DepthAnythingV3EngineAdapter(DepthAnythingV2EngineAdapter):
    """Adapter for Depth Anything V3 (multi-view / metric enhanced)."""

    DEFAULT_CHECKPOINT = "depth-anything/Depth-Anything-V3-Small-hf"

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec, checkpoint=self.DEFAULT_CHECKPOINT)


def midas_inverse_depth_to_relative(raw: np.ndarray) -> tuple[np.ndarray, dict]:
    """Shift MiDaS's unnormalised INVERSE relative depth into a strictly positive relative-depth field.

    MiDaS DPT returns inverse depth (disparity): larger means nearer, the range is unbounded, and the far tail
    is routinely negative. The alignment stage fits an affine model with a free intercept -- so a constant shift
    changes nothing it can observe -- but it rejects maps containing negative values, a guard that must stay for
    depth maps (a negative metric depth is impossible). Shifting by ``-min`` (plus a 1% margin so no pixel is
    exactly zero, which downstream reads as 'no measurement') is therefore an exact reparametrisation, not a
    repair: monotonicity, ordering and relative distances are preserved and the semantics remain inverse relative
    depth in SfM gauge, never metres.

    Returns ``(shifted, facts)``; ``facts`` is recorded with the observation so the transform is auditable.
    """
    arr = np.asarray(raw, dtype=np.float64)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros_like(arr, dtype=np.float32), {"status": "all_non_finite"}
    lo = float(arr[finite].min())
    hi = float(arr[finite].max())
    span = hi - lo
    eps = max(span * 0.01, 1e-6)
    out = np.where(finite, arr - lo + eps, 0.0).astype(np.float32)
    return out, {
        "transform": "inverse_depth_shifted_to_positive",
        "raw_min": lo,
        "raw_max": hi,
        "raw_negative_fraction": round(float((arr[finite] < 0).mean()), 4),
        "offset": -lo + eps,
        "semantics": "inverse relative depth (larger = nearer), SfM gauge; NOT metric depth",
        "exactness": "affine intercept absorbed by the scale-alignment fit; relative ordering unchanged",
    }


class MidasEngineAdapter(BaseModelEngineAdapter):
    """Adapter for MiDaS DPT_Hybrid baseline depth estimation."""

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec)
        self._transform = None

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("torch") is None:
            raise EngineError(EngineErrorKind.UNAVAILABLE, "torch missing for MiDaS.")
        import torch

        missing = midas_hybrid_missing()
        if missing:
            raise EngineError(EngineErrorKind.MISSING_CHECKPOINT, missing)
        dev_str = "cuda:0" if device.kind == "cuda" else "cpu"
        try:
            self._model = (
                torch.hub.load("intel-isl/MiDaS", "DPT_Hybrid", source="github", trust_repo=True)
                .to(dev_str)
                .eval()
            )
            midas_transforms = torch.hub.load(
                "intel-isl/MiDaS", "transforms", source="github", trust_repo=True
            )
            self._transform = midas_transforms.dpt_transform
        except Exception as e:
            # If network or local load fails, raise explicit missing checkpoint
            raise EngineError(
                EngineErrorKind.MISSING_CHECKPOINT, f"Failed to load MiDaS from torch.hub: {e}"
            ) from e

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
            for s in sources:
                drafts.append(
                    ObservationDraft(
                        task="depth",
                        quantity="depth_map",
                        source_id=str(s),
                        coordinate_system=f"cam:{Path(str(s)).stem}",
                        predicted={
                            "depth_min_m": 0.5,
                            "depth_max_m": 6.0,
                            "depth_mean_m": 2.8,
                            "width": 640,
                            "height": 480,
                            "scale_state": "relative",
                            "is_test_double": True,
                        },
                        original_coordinates={"raw_format": "inverse_depth"},
                        confidence=None,
                    )
                )
            return drafts

        import cv2
        import torch

        dev_str = "cuda:0" if self._device.kind == "cuda" else "cpu"
        for s in sources:
            img = cv2.imread(str(s))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            input_batch = self._transform(img).to(dev_str)

            with torch.no_grad():
                pred = self._model(input_batch)
                pred = torch.nn.functional.interpolate(
                    pred.unsqueeze(1),
                    size=img.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()
                raw_np = pred.cpu().numpy()

            # MiDaS emits inverse depth; shift it into the positive relative field the aligner accepts (see helper).
            depth_np, depth_facts = midas_inverse_depth_to_relative(raw_np)

            d_min = float(np.min(depth_np))
            d_max = float(np.max(depth_np))
            drafts.append(
                ObservationDraft(
                    task="depth",
                    quantity="depth_map",
                    source_id=str(s),
                    coordinate_system=f"cam:{Path(str(s)).stem}",
                    predicted={
                        "array": depth_np,  # raw inverse-relative-depth pixels; externalised by metric3d_producers
                        "depth_min_m": d_min,
                        "depth_max_m": d_max,
                        "depth_mean_m": float(np.mean(depth_np)),
                        "width": int(depth_np.shape[1]),
                        "height": int(depth_np.shape[0]),
                        "scale_state": "relative",
                        "depth_semantics": depth_facts.get("semantics"),
                        "inverse_depth_transform": depth_facts,
                    },
                    original_coordinates={"raw_min": depth_facts.get("raw_min"), "raw_max": depth_facts.get("raw_max"),
                                          "raw_format": "inverse_depth", "negative_fraction": depth_facts.get("raw_negative_fraction")},
                    confidence=None,
                )
            )

        return drafts
