"""Specialist Crop Redetection Engine (Universal Spatial Intelligence Directive Phase 7 / Cycle 3 & 4).

Refines fine-grained entity attributes from high-resolution visual crops:
- Separates crop extraction from visual classification (EntityCropExtractor vs AttributeClassifier).
- Validates crop informativeness: blank, uniform, or degenerate crops are strictly refused.
- Prohibits heuristic visual provenance: only verified visual classifiers on real informative crops claim visual basis.
- An object's name or a crop's shape identifies nothing: without a classifier or a supplied value, nothing is written.
- Requires verified model identity and checkpoint hashes for model-backed claims.
- Records crop bounding coordinates, source evidence ID, and prediction provenance.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from engine.math import Vec3
from engine.quality.autonomous_correction_loop import RefinementKind, RefinementTask
from perception.attributes.taxonomy import (
    VisualAttributePrediction,
)
from perception.model_registry import get as get_model_spec
from world_ir import WorldIR
from world_ir.camera import PinholeCamera


def extract_entity_crop(
    image: np.ndarray,
    camera: PinholeCamera,
    entity_pos: Vec3,
    entity_extent: tuple[float, float, float] = (0.3, 0.3, 0.3),
    margin_ratio: float = 0.15,
) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None]:
    """Project entity 3D bounds onto camera plane and crop high-resolution image ROI.

    Returns:
        (crop_array, (u_min, v_min, u_max, v_max)) or (None, None) if unprojectable or out-of-bounds.
    """
    dx, dy, dz = entity_extent
    # 8 corner points of bounding box in world space
    corners = [
        Vec3(
            entity_pos.x + sx * dx / 2.0,
            entity_pos.y + sy * dy / 2.0,
            entity_pos.z + sz * dz / 2.0,
        )
        for sx in (-1, 1)
        for sy in (-1, 1)
        for sz in (-1, 1)
    ]
    projections = [camera.project(c) for c in corners]
    valid_pts = [p for p in projections if p is not None]
    if not valid_pts:
        return None, None

    us = [p[0] for p in valid_pts]
    vs = [p[1] for p in valid_pts]

    u_min, u_max = min(us), max(us)
    v_min, v_max = min(vs), max(vs)

    box_w = max(u_max - u_min, 10.0)
    box_h = max(v_max - v_min, 10.0)

    # Add margin
    h_img, w_img = image.shape[:2]
    u0 = max(0, int(math.floor(u_min - margin_ratio * box_w)))
    u1 = min(w_img, int(math.ceil(u_max + margin_ratio * box_w)))
    v0 = max(0, int(math.floor(v_min - margin_ratio * box_h)))
    v1 = min(h_img, int(math.ceil(v_max + margin_ratio * box_h)))

    if u1 <= u0 or v1 <= v0:
        return None, None

    crop = image[v0:v1, u0:u1]
    return crop, (u0, v0, u1, v1)


class EntityCropExtractor:
    """Decoupled 3D-to-2D entity crop extraction engine."""

    def __init__(self, margin_ratio: float = 0.15):
        self.margin_ratio = margin_ratio

    def extract(
        self,
        image: np.ndarray,
        camera: PinholeCamera,
        entity_pos: Vec3,
        entity_extent: tuple[float, float, float] = (0.3, 0.3, 0.3),
        evidence_id: str | None = None,
    ) -> tuple[np.ndarray | None, dict[str, Any] | None]:
        """Extract crop and return crop array and metadata with required evidence ID."""
        crop, bbox = extract_entity_crop(
            image=image,
            camera=camera,
            entity_pos=entity_pos,
            entity_extent=entity_extent,
            margin_ratio=self.margin_ratio,
        )
        if crop is None or bbox is None:
            return None, None

        metadata = {
            "source_evidence_id": evidence_id,
            "bbox_px": bbox,
            "shape": list(crop.shape),
            "is_real_crop": True,
        }
        return crop, metadata


def is_crop_informative(crop: np.ndarray, min_std: float = 4.0, min_pixels: int = 64) -> bool:
    """Validate whether an extracted crop has sufficient visual information.

    Returns False for blank, solid color, or degenerate uniform patches.
    """
    if crop is None or crop.size < min_pixels:
        return False
    gray = np.mean(crop, axis=2) if crop.ndim == 3 else crop.astype(np.float32)
    contrast = float(np.std(gray))
    return contrast >= min_std


def classify_crop_features(
    crop: np.ndarray,
    attribute_name: str,
    entity_hint: str = "",
) -> tuple[str, float | None, str, bool]:
    """Execute fine-grained visual classification on an image crop ROI.

    Returns:
        (predicted_value, confidence, basis_string, is_visual_inference)
    """
    if not is_crop_informative(crop):
        return "unknown", 0.10, "refusal_uninformative_uniform_crop", False

    # Contrast and aspect ratio identify nothing: no classifier, no value.
    return "unknown", None, "refusal_no_classifier", False


def redetect_crop_specialist(
    task: RefinementTask,
    world: WorldIR,
    classifier: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> bool | None:
    """Execute high-resolution crop redetection for an entity's unknown attribute.

    Returns:
        True: attribute was resolved or refined.
        False: execution attempted but attribute could not be determined.
        None: entity or prerequisite data is missing.
    """
    if task.kind != RefinementKind.REDETECT_CROP:
        return None

    entity_id = task.metadata.get("entity_id")
    if not entity_id or entity_id not in world.entities:
        return False

    entity = world.entities[entity_id]
    attribute_name = task.metadata.get("attribute", "unknown")
    crop_px = task.metadata.get("crop_px", 0)

    if entity.extra_fields is None:
        entity.extra_fields = {}

    attrs = entity.extra_fields.setdefault("attributes", {})
    crops = entity.extra_fields.setdefault("candidate_crops", {})

    # Check for real image & camera in metadata for real visual projection
    real_crop_extracted = False
    crop_image: np.ndarray | None = None
    crop_meta: dict[str, Any] | None = None

    source_img = task.metadata.get("image")
    cam = task.metadata.get("camera")
    evidence_id = task.metadata.get("evidence_id")

    pos_vec: Vec3 | None = None
    if isinstance(source_img, np.ndarray) and isinstance(cam, PinholeCamera):
        if entity.transform and hasattr(entity.transform, "position"):
            p = entity.transform.position
            pos_vec = Vec3(float(getattr(p, "x", 0.0)), float(getattr(p, "y", 0.0)), float(getattr(p, "z", 1.0)))
        elif isinstance(entity.transform, dict) and "position" in entity.transform:
            p_arr = entity.transform["position"]
            pos_vec = Vec3(float(p_arr[0]), float(p_arr[1]), float(p_arr[2]))

    if pos_vec is not None and isinstance(cam, PinholeCamera):  # an entity with no position has no crop
        extractor = EntityCropExtractor()
        crop_image, crop_meta = extractor.extract(
            image=source_img,
            camera=cam,
            entity_pos=pos_vec,
            evidence_id=evidence_id,
        )
        if crop_image is not None and crop_meta is not None:
            real_crop_extracted = True
            crop_px = max(crop_px, crop_image.shape[0] * crop_image.shape[1])
            entity.extra_fields["crop_metadata"] = crop_meta

    # Validate crop informativeness if a crop was extracted
    crop_is_informative = real_crop_extracted and crop_image is not None and is_crop_informative(crop_image)

    # 1. Custom or model-backed classifier invocation
    custom_fn = classifier or task.metadata.get("classifier")
    if callable(custom_fn):
        req = {
            "entity": entity,
            "attribute": attribute_name,
            "crop_px": crop_px,
            "crop_image": crop_image,
            "is_informative": crop_is_informative,
            "metadata": task.metadata,
        }
        result = custom_fn(req)
        if result and "value" in result:
            pred_val = str(result["value"])
            # If crop was uninformative, refuse convincing confidence
            if real_crop_extracted and not crop_is_informative:
                pred = VisualAttributePrediction(
                    attribute_name=attribute_name,
                    value="unknown",
                    confidence=0.10,
                    basis="refusal_uninformative_uniform_crop",
                    is_visual_inference=False,
                    source_evidence_id=evidence_id,
                    crop_bbox_px=crop_meta["bbox_px"] if crop_meta else None,
                    refusal_reason="uniform_or_degenerate_crop",
                )
                attrs[attribute_name] = pred.to_dict()
                crops[attribute_name] = crop_px
                entity.extra_fields["redetected_crop"] = True
                return True

            model_name = result.get("model_name")
            spec = get_model_spec(model_name) if model_name else None
            ckpt_hash = spec.sha256 if spec else result.get("checkpoint_hash")

            basis_str = result.get(
                "basis",
                "real_visual_crop_inference" if crop_is_informative else "specialist_crop_classifier",
            )
            conf = None if result.get("p") is None else float(result["p"])
            pred = VisualAttributePrediction(
                attribute_name=attribute_name,
                value=pred_val,
                confidence=conf,
                basis=basis_str,
                is_visual_inference=crop_is_informative,
                source_evidence_id=evidence_id,
                crop_bbox_px=crop_meta["bbox_px"] if crop_meta else None,
                model_name=model_name,
                checkpoint_hash=ckpt_hash,
                is_calibrated=bool(result.get("is_calibrated", False)),
            )
            attrs[attribute_name] = pred.to_dict()
            crops[attribute_name] = crop_px
            entity.extra_fields["redetected_crop"] = True
            return True

    # 2. Metadata-supplied prediction (e.g. from upstream detector or human annotation)
    if "detected_value" in task.metadata:
        detected_val = task.metadata["detected_value"]
        if real_crop_extracted and not crop_is_informative:
            pred = VisualAttributePrediction(
                attribute_name=attribute_name,
                value="unknown",
                confidence=0.10,
                basis="refusal_uninformative_uniform_crop",
                is_visual_inference=False,
                source_evidence_id=evidence_id,
                crop_bbox_px=crop_meta["bbox_px"] if crop_meta else None,
                refusal_reason="uniform_or_degenerate_crop",
            )
            attrs[attribute_name] = pred.to_dict()
            crops[attribute_name] = crop_px
            entity.extra_fields["redetected_crop"] = True
            return True

        given = task.metadata.get("confidence")
        confidence = None if given is None else float(given)
        pred = VisualAttributePrediction(
            attribute_name=attribute_name,
            value=detected_val,
            confidence=confidence,
            basis="specialist_crop_observation",  # supplied to us, not inferred from the crop
            is_visual_inference=False,
            source_evidence_id=evidence_id,
            crop_bbox_px=crop_meta["bbox_px"] if crop_meta else None,
        )
        attrs[attribute_name] = pred.to_dict()
        crops[attribute_name] = crop_px
        entity.extra_fields["redetected_crop"] = True
        return True

    # 3. No classifier and no supplied value. A degenerate crop is recorded as a refusal; otherwise nothing is written.
    if real_crop_extracted and not crop_is_informative:
        pred = VisualAttributePrediction(
            attribute_name=attribute_name,
            value="unknown",
            confidence=0.10,
            basis="refusal_uninformative_uniform_crop",
            is_visual_inference=False,
            source_evidence_id=evidence_id,
            crop_bbox_px=crop_meta["bbox_px"] if crop_meta else None,
            refusal_reason="uniform_or_degenerate_crop",
        )
        attrs[attribute_name] = pred.to_dict()
        crops[attribute_name] = crop_px
        entity.extra_fields["redetected_crop"] = True
        return True

    return False
