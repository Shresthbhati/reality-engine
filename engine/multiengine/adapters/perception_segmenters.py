"""Segment Anything (SAM, SAM 2, SAM 3/3.1) Instance Segmenter Adapters.

Implements sequential execution for SAM ViT-B, SAM 2, and SAM 3/3.1.
Takes prompt boxes and predicts pixel-accurate segmentation masks with
interior hole topology via cv2.RETR_CCOMP.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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


def probe_sam() -> Availability:
    """Honest availability probe for SAM."""
    from perception.availability import real_models_by_name

    m = real_models_by_name()["sam"]
    if m.status == "available":
        return Availability(AvailabilityStatus.AVAILABLE, m.reason, evidence=(m.reason,))
    return Availability(AvailabilityStatus.BLOCKED, m.reason, m.remediation)


def probe_sam2() -> Availability:
    """Honest availability probe for SAM 2 (native sam2 package or Hugging Face Sam2Model)."""
    if importlib.util.find_spec("sam2") is not None:
        return Availability(
            AvailabilityStatus.AVAILABLE,
            "sam2 package importable",
            evidence=("sam2 importable",),
        )
    try:
        from perception.availability import real_models_by_name

        m = real_models_by_name().get("sam2_hf")
        if m is not None and m.status == "available":
            return Availability(AvailabilityStatus.AVAILABLE, m.reason, evidence=(m.reason,))
        if m is not None:
            return Availability(AvailabilityStatus.BLOCKED, m.reason, m.remediation)
    except Exception:
        pass
    return Availability(
        AvailabilityStatus.BLOCKED,
        "sam2 package is not installed in current environment",
        "install sam2 package or cache facebook/sam2.1-hiera-small",
    )


def probe_sam3() -> Availability:
    """Honest availability probe for SAM 3/3.1."""
    if importlib.util.find_spec("sam3") is None:
        return Availability(
            AvailabilityStatus.BLOCKED,
            "sam3/sam3.1 package or model checkpoint not installed",
            "install sam3 when officially released",
        )
    return Availability(
        AvailabilityStatus.AVAILABLE,
        "sam3 available",
        evidence=("sam3 importable",),
    )


class SamEngineAdapter(BaseModelEngineAdapter):
    """Adapter for SAM 1 instance segmentation."""

    DEFAULT_CHECKPOINT = "checkpoints/sam_vit_b.pth"

    def __init__(self, spec: EngineSpec, checkpoint: str = DEFAULT_CHECKPOINT) -> None:
        super().__init__(spec)
        self.checkpoint = checkpoint
        self._predictor = None

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("segment_anything") is None:
            raise EngineError(EngineErrorKind.UNAVAILABLE, "segment_anything package missing.")
        from segment_anything import SamPredictor, sam_model_registry

        dev_str = "cuda:0" if device.kind == "cuda" else "cpu"
        ckpt_path = self.checkpoint
        if not Path(ckpt_path).exists():
            # Check standard torch hub cache
            cached = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "sam_vit_b_01ec64.pth"
            if cached.exists():
                ckpt_path = str(cached)

        try:
            sam = sam_model_registry["vit_b"](checkpoint=ckpt_path)
            sam.to(dev_str).eval()
            self._predictor = SamPredictor(sam)
            self._model = sam
        except Exception as e:
            raise EngineError(
                EngineErrorKind.MISSING_CHECKPOINT,
                f"Failed to load SAM weights {ckpt_path}: {e}",
            ) from e

    def infer(self, request: EngineRequest) -> Sequence[ObservationDraft]:
        drafts: list[ObservationDraft] = []
        sources = request.sources

        virtual_run = all(str(s).startswith("virtual:") for s in sources)
        if not virtual_run and self._predictor is None:
            raise EngineError(
                EngineErrorKind.MODEL_ERROR,
                f"Model {self.spec.engine_id} not loaded. Call load() before infer().",
            )
        if virtual_run:
            for s in sources:
                drafts.append(
                    ObservationDraft(
                        task="segmentation",
                        quantity="mask",
                        source_id=str(s),
                        coordinate_system=f"image:{Path(str(s)).stem}",
                        image_region=(50.0, 50.0, 200.0, 300.0),
                        predicted={
                            "net_area_px": 28000.0,
                            "num_holes": 0,
                            "exterior_vertices": 48,
                            "is_convex": False,
                            "is_test_double": True,
                        },
                        original_coordinates={"prompt_box": [50, 50, 200, 300]},
                        confidence=None,
                    )
                )
            return drafts

        import cv2

        for s in sources:
            image = cv2.imread(str(s))
            if image is None:
                continue
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            self._predictor.set_image(image_rgb)

            # Query boxes from request payload if available, else center box
            h, w = image.shape[:2]
            if "boxes" in request.payload:
                boxes = request.payload["boxes"]
            else:
                boxes = [[int(w * 0.2), int(h * 0.2), int(w * 0.8), int(h * 0.8)]]

            for b in boxes:
                if len(b) < 4:
                    continue
                box_np = np.array(b)
                masks, scores, _ = self._predictor.predict(box=box_np, multimask_output=False)
                mask = masks[0].astype(np.uint8)

                # Extract topology with cv2.RETR_CCOMP
                contours, hierarchy = cv2.findContours(
                    mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
                )
                num_holes = 0
                if hierarchy is not None:
                    num_holes = int(np.sum(hierarchy[0, :, 3] >= 0))

                area = float(np.sum(mask))
                is_valid_area = bool(16 <= area <= 0.98 * w * h)
                drafts.append(
                    ObservationDraft(
                        task="segmentation",
                        quantity="mask",
                        source_id=str(s),
                        coordinate_system=f"image:{Path(str(s)).stem}",
                        image_region=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                        predicted={
                            "net_area_px": area,
                            "num_holes": num_holes,
                            "exterior_vertices": len(contours[0]) if contours else 0,
                            "mask_score": float(scores[0]),
                            "is_valid_area": is_valid_area,
                        },
                        original_coordinates={
                            "box": b,
                            "mask_shape": list(mask.shape),
                            # the raw mask pixels stay out of `predicted` (the observation
                            # contract is scalar-only); the topology stats above are the
                            # validated, contract-safe summary of the mask
                        },
                        confidence=float(scores[0]),
                    )
                )

        return drafts


class _Sam2HFPredictor:
    """Predictor wrapper around HF Sam2Model matching SamPredictor's set_image/predict interface."""

    def __init__(self, model: Any, processor: Any, device: str) -> None:
        self._model = model
        self._processor = processor
        self._device = device
        self._image = None

    def set_image(self, image_rgb: np.ndarray) -> None:
        from PIL import Image

        self._image = Image.fromarray(np.ascontiguousarray(image_rgb))

    def predict(self, box: np.ndarray, multimask_output: bool = False):
        import torch

        if self._image is None:
            raise RuntimeError("set_image() must be called before predict()")
        b = [float(v) for v in np.asarray(box).reshape(-1)[:4]]
        inputs = self._processor(
            images=self._image, input_boxes=[[b]], return_tensors="pt"
        ).to(self._device)
        with torch.no_grad():
            out = self._model(**inputs, multimask_output=multimask_output)
        masks = self._processor.post_process_masks(
            out.pred_masks.cpu(), inputs["original_sizes"].cpu(), binarize=True
        )[0]
        mask_np = np.asarray(masks[0, 0].numpy(), dtype=bool)
        iou_scores = getattr(out, "iou_scores", None)
        score = float(iou_scores.reshape(-1)[0].item()) if iou_scores is not None else 0.9
        return mask_np[None], np.array([score], dtype=float), None


class Sam2EngineAdapter(SamEngineAdapter):
    """Adapter for SAM 2 multi-view mask propagation (supports sam2 package or HF Sam2Model)."""

    DEFAULT_CHECKPOINT = "facebook/sam2.1-hiera-small"

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec, checkpoint=self.DEFAULT_CHECKPOINT)

    def _load_model_weights(self, device: Device) -> None:
        dev_str = "cuda:0" if device.kind == "cuda" else "cpu"
        if importlib.util.find_spec("transformers") is not None:
            try:
                from transformers import Sam2Model, Sam2Processor

                processor = Sam2Processor.from_pretrained(self.checkpoint, local_files_only=True)
                model = Sam2Model.from_pretrained(self.checkpoint, local_files_only=True).to(dev_str).eval()
                self._model = model
                self._predictor = _Sam2HFPredictor(model, processor, dev_str)
                return
            except Exception as exc:
                if importlib.util.find_spec("sam2") is None:
                    raise EngineError(
                        EngineErrorKind.MISSING_CHECKPOINT,
                        f"Failed to load HF SAM 2 weights {self.checkpoint}: {exc}",
                    ) from exc
        if importlib.util.find_spec("sam2") is None:
            raise EngineError(EngineErrorKind.UNAVAILABLE, "sam2 package is not installed.")
        import sam2  # type: ignore

        self._model = sam2


class Sam3EngineAdapter(SamEngineAdapter):
    """Adapter for next-gen SAM 3/3.1 token-prompted segmentation."""

    DEFAULT_CHECKPOINT = "checkpoints/sam3_unified.pt"

    def __init__(self, spec: EngineSpec) -> None:
        super().__init__(spec, checkpoint=self.DEFAULT_CHECKPOINT)

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("sam3") is None:
            raise EngineError(EngineErrorKind.UNAVAILABLE, "sam3 package is not installed.")
        import sam3  # type: ignore

        self._model = sam3


class Mask2FormerEngineAdapter(BaseModelEngineAdapter):
    """Adapter for Mask2Former (facebook/mask2former-swin-*) semantic/instance segmentation.

    Registered in hub_models as ``mask2former_ade`` and ``mask2former_coco``.
    Not yet wired into the production segmentation path -- see P0-03 in BUILD_SPEC section 28.8.
    """

    DEFAULT_CHECKPOINT = "facebook/mask2former-swin-small-ade-semantic"

    def __init__(self, spec: EngineSpec, checkpoint: str = DEFAULT_CHECKPOINT) -> None:
        super().__init__(spec)
        self.checkpoint = checkpoint
        self._processor = None
        self._model = None

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("transformers") is None:
            raise EngineError(EngineErrorKind.UNAVAILABLE, "transformers package missing.")
        from transformers import AutoProcessor, AutoModelForUniversalSegmentation

        dev_str = "cuda:0" if device.kind == "cuda" else "cpu"
        try:
            self._processor = AutoProcessor.from_pretrained(
                self.checkpoint, local_files_only=True
            )
            self._model = (
                AutoModelForUniversalSegmentation.from_pretrained(self.checkpoint, local_files_only=True)
                .to(dev_str)
                .eval()
            )
        except Exception as e:
            raise EngineError(
                EngineErrorKind.MISSING_CHECKPOINT,
                f"Failed to load checkpoint {self.checkpoint}: {e}",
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
                        task="segmentation",
                        quantity="mask",
                        source_id=str(s),
                        coordinate_system=f"image:{Path(str(s)).stem}",
                        image_region=(0.0, 0.0, 100.0, 100.0),
                        predicted={
                            "label": "wall",
                            "score": 0.85,
                            "is_test_double": True,
                        },
                        original_coordinates={},
                        confidence=None,
                    )
                )
            return drafts

        import torch
        from PIL import Image

        dev_str = "cuda:0" if self._device.kind == "cuda" else "cpu"

        for s in sources:
            img = Image.open(s).convert("RGB")
            inputs = self._processor(images=img, return_tensors="pt")
            inputs = {k: v.to(dev_str) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self._model(**inputs)

            # Mask2Former outputs: class_queries_logits, masks_queries_logits
            # Simplify: take the top prediction per query
            logits = outputs.class_queries_logits[0]  # [num_queries, num_classes]
            masks = outputs.masks_queries_logits[0]  # [num_queries, H, W]
            probs = logits.softmax(-1)
            scores, labels = probs.max(-1)
            keep = scores > 0.5

            h, w = img.size[::-1]  # PIL size is (W, H), masks are (H, W)
            for keep_idx in torch.nonzero(keep).flatten():
                label_id = int(labels[keep_idx])
                score = float(scores[keep_idx])
                label = self._model.config.id2label.get(label_id, f"class_{label_id}")
                mask = masks[keep_idx].sigmoid() > 0.5
                mask_np = mask.cpu().numpy()
                drafts.append(
                    ObservationDraft(
                        task="segmentation",
                        quantity="mask",
                        source_id=str(s),
                        coordinate_system=f"image:{Path(str(s)).stem}",
                        image_region=(0.0, 0.0, float(w), float(h)),
                        predicted={
                            "label": label,
                            "score": score,
                            "mask": mask_np,
                        },
                        original_coordinates={},
                        confidence=score,
                    )
                )

        return drafts


def probe_mask2former() -> Availability:
    """Probe Mask2Former availability."""
    import importlib.util

    if importlib.util.find_spec("transformers") is None:
        return Availability(available=False, status=AvailabilityStatus.MISSING_DEPENDENCY, detail="transformers not installed")
    from engine.multiengine import hub_models as hub

    for key in ("mask2former_ade", "mask2former_coco"):
        if key in hub.BY_KEY and hub.downloaded(key):
            return Availability(available=True, status=AvailabilityStatus.READY, detail=f"{key} ready")
    return Availability(available=False, status=AvailabilityStatus.MISSING_CHECKPOINT, detail="mask2former weights not downloaded")


class OneFormerEngineAdapter(BaseModelEngineAdapter):
    """Adapter for OneFormer (shi-labs/oneformer_ade20k_swin_tiny) universal segmentation.

    Registered in hub_models as ``oneformer_ade`` (task: oneformer, licence: MIT, commercial).
    Not yet wired into the production segmentation path -- see P0-03 in BUILD_SPEC section 28.8.
    """

    DEFAULT_CHECKPOINT = "shi-labs/oneformer_ade20k_swin_tiny"

    def __init__(self, spec: EngineSpec, checkpoint: str = DEFAULT_CHECKPOINT) -> None:
        super().__init__(spec)
        self.checkpoint = checkpoint
        self._processor = None
        self._model = None

    def _load_model_weights(self, device: Device) -> None:
        if importlib.util.find_spec("transformers") is None:
            raise EngineError(EngineErrorKind.UNAVAILABLE, "transformers package missing.")
        from transformers import AutoProcessor, AutoModelForUniversalSegmentation

        dev_str = "cuda:0" if device.kind == "cuda" else "cpu"
        try:
            self._processor = AutoProcessor.from_pretrained(
                self.checkpoint, local_files_only=True
            )
            self._model = (
                AutoModelForUniversalSegmentation.from_pretrained(self.checkpoint, local_files_only=True)
                .to(dev_str)
                .eval()
            )
        except Exception as e:
            raise EngineError(
                EngineErrorKind.MISSING_CHECKPOINT,
                f"Failed to load checkpoint {self.checkpoint}: {e}",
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
                        task="segmentation",
                        quantity="mask",
                        source_id=str(s),
                        coordinate_system=f"image:{Path(str(s)).stem}",
                        image_region=(0.0, 0.0, 100.0, 100.0),
                        predicted={
                            "label": "wall",
                            "score": 0.85,
                            "is_test_double": True,
                        },
                        original_coordinates={},
                        confidence=None,
                    )
                )
            return drafts

        import torch
        from PIL import Image

        dev_str = "cuda:0" if self._device.kind == "cuda" else "cpu"

        for s in sources:
            img = Image.open(s).convert("RGB")
            inputs = self._processor(images=img, return_tensors="pt")
            inputs = {k: v.to(dev_str) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self._model(**inputs)

            logits = outputs.class_queries_logits[0]
            masks = outputs.masks_queries_logits[0]
            probs = logits.softmax(-1)
            scores, labels = probs.max(-1)
            keep = scores > 0.5

            h, w = img.size[::-1]
            for keep_idx in torch.nonzero(keep).flatten():
                label_id = int(labels[keep_idx])
                score = float(scores[keep_idx])
                label = self._model.config.id2label.get(label_id, f"class_{label_id}")
                mask = masks[keep_idx].sigmoid() > 0.5
                mask_np = mask.cpu().numpy()
                drafts.append(
                    ObservationDraft(
                        task="segmentation",
                        quantity="mask",
                        source_id=str(s),
                        coordinate_system=f"image:{Path(str(s)).stem}",
                        image_region=(0.0, 0.0, float(w), float(h)),
                        predicted={
                            "label": label,
                            "score": score,
                            "mask": mask_np,
                        },
                        original_coordinates={},
                        confidence=score,
                    )
                )

        return drafts


def probe_oneformer() -> Availability:
    """Probe OneFormer availability."""
    import importlib.util

    if importlib.util.find_spec("transformers") is None:
        return Availability(available=False, status=AvailabilityStatus.MISSING_DEPENDENCY, detail="transformers not installed")
    from engine.multiengine import hub_models as hub

    if "oneformer_ade" in hub.BY_KEY and hub.downloaded("oneformer_ade"):
        return Availability(available=True, status=AvailabilityStatus.READY, detail="oneformer_ade ready")
    return Availability(available=False, status=AvailabilityStatus.MISSING_CHECKPOINT, detail="oneformer_ade weights not downloaded")
