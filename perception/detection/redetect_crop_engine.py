"""Real Grounding DINO ``redetect_crop`` specialist engine for RERES (S5-22).

Unlike heuristic fallbacks, this engine refuses with ``None`` (unavailable) unless:
1. A real visual detector (Grounding DINO or an injected scorer) is available, AND
2. Real image + crop bounding-box evidence is attached to the task or entity.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from engine.quality.autonomous_correction_loop import RefinementKind, RefinementTask
from engine.quality.refinement_engines import register_engine, registered_kinds
from perception.availability import real_models_by_name
from perception.detection.attribute_pass import attribute_phrase, grounded_scorer
from perception.detection.attributes import classify_attribute_from_crop
from perception.model_registry import LicenceNotAllowedError, assert_production_licences
from perception.model_registry import get as get_model_spec
from perception.ontology import get_default_ontology


def _load_crop_evidence(
    task: RefinementTask, entity: Any
) -> tuple[np.ndarray, tuple[float, float, float, float], str | None] | None:
    """Return ``(image_rgb, bbox_xyxy, obs_id)`` from task metadata or entity ``extra_fields``, else None."""
    ef = getattr(entity, "extra_fields", None) or {}
    meta = task.metadata or {}

    image = meta.get("image")
    if not isinstance(image, np.ndarray):
        img_path = meta.get("image_path") or ef.get("crop_image_path") or ef.get("image_path")
        if isinstance(img_path, str) and img_path.strip():
            p = Path(img_path)
            if p.is_file():
                from PIL import Image

                with Image.open(p) as im:
                    image = np.asarray(im.convert("RGB"))
    if not isinstance(image, np.ndarray) or image.ndim < 2 or image.size == 0:
        return None

    bbox = meta.get("bbox_px") or ef.get("crop_bbox_px") or ef.get("bbox_px")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    x0, y0, x1, y1 = (float(v) for v in bbox)
    if x1 <= x0 or y1 <= y0:
        return None

    obs_id = meta.get("obs_id") or ef.get("source_obs_id")
    return image, (x0, y0, x1, y1), str(obs_id) if obs_id is not None else None


def _unload_grounding_dino() -> None:
    try:
        from engine.pipeline.open_vocab_furniture import unload_open_vocab_furniture

        unload_open_vocab_furniture()
    except Exception:
        pass


def grounded_redetect_crop_engine(
    task: RefinementTask,
    world: Any,
    *,
    scorer_factory: Callable[[], Callable[[object, str], float]] | None = None,
    availability_probe: Callable[[], bool] | None = None,
    box_threshold: float = 0.35,
) -> bool | None:
    """Run Grounding DINO attribute classification on a real entity crop.

    Returns:
        ``True`` if the unknown attribute was resolved, ``False`` if the detector ran
        and remained uncertain (or no vetted phrases exist), or ``None`` if the model
        or real image/bbox evidence is unavailable.
    """
    if task.kind != RefinementKind.REDETECT_CROP:
        return None

    entity_id = (task.metadata or {}).get("entity_id", "")
    ent = world.entities.get(entity_id)
    if ent is None:
        return False

    if scorer_factory is None:
        available = (
            availability_probe()
            if availability_probe is not None
            else (real_models_by_name().get("grounding_dino") is not None
                  and real_models_by_name()["grounding_dino"].status == "available")
        )
        if not available:
            return None

    evidence = _load_crop_evidence(task, ent)
    if evidence is None:
        return None
    image, bbox_xyxy, obs_id = evidence

    attr_name = str((task.metadata or {}).get("attribute", "")).strip()
    if not attr_name:
        return False

    ontology = get_default_ontology()
    ef = ent.extra_fields if getattr(ent, "extra_fields", None) else {}
    class_path = str(ef.get("ontology_path") or getattr(ent.type, "value", ent.type) or "")
    node = ontology.get(class_path)
    allowed_vals: Sequence[str] = (node.attributes or {}).get(attr_name, []) if node is not None else []

    if not allowed_vals:
        # Collect vetted phrases across ontology nodes declaring this attribute.
        for candidate_node in ontology.nodes.values():
            if candidate_node.attributes and attr_name in candidate_node.attributes:
                allowed_vals = candidate_node.attributes[attr_name]
                break

    phrases = {v: attribute_phrase(attr_name, v) for v in allowed_vals if v != "unknown"}
    phrases = {v: p for v, p in phrases.items() if p}
    if len(phrases) < 2:
        return False

    scorer = (scorer_factory or grounded_scorer)()
    values = list(phrases)
    res = classify_attribute_from_crop(
        image,
        bbox_xyxy,
        values,
        phrases,
        scorer,
        box_threshold,
        obs_id=obs_id or "",
        detector_many=getattr(scorer, "many", None),
    )

    if res.get("value") is None:
        return False

    if ent.extra_fields is None:
        ent.extra_fields = {}
    attrs = ent.extra_fields.setdefault("attributes", {})
    attrs[attr_name] = res
    ent.extra_fields["redetected_crop"] = True
    return True


def register_default_refinement_engines() -> list[str]:
    """Register available, licence-checked specialist engines (``redetect_crop``, ``segment``)."""
    models = real_models_by_name()
    if RefinementKind.REDETECT_CROP.value not in registered_kinds():
        gd = models.get("grounding_dino")
        gd_spec = get_model_spec("grounding_dino_tiny")
        gd_lic_ok = True
        try:
            if gd_spec is not None:
                assert_production_licences(["grounding_dino_tiny"])
        except (LicenceNotAllowedError, KeyError):
            gd_lic_ok = False
        if gd is not None and gd.status == "available" and gd_lic_ok:
            lic = gd_spec.license if gd_spec is not None else "Apache-2.0"
            register_engine(
                RefinementKind.REDETECT_CROP,
                grounded_redetect_crop_engine,
                model_name="grounding_dino_tiny_fp16",
                unload=_unload_grounding_dino,
                license=lic,
                code_license=lic,
                checkpoint_license=lic,
                weight_available=True,
                hardware_supported=True,
            )
    if RefinementKind.SEGMENT.value not in registered_kinds():
        sam2 = models.get("sam2_hf")
        sam2_spec = get_model_spec("sam2_1_hiera_small_hf")
        sam2_lic_ok = True
        try:
            if sam2_spec is not None:
                assert_production_licences(["sam2_1_hiera_small_hf"])
        except (LicenceNotAllowedError, KeyError):
            sam2_lic_ok = False
        if sam2 is not None and sam2.status == "available" and sam2_lic_ok:
            from perception.segmentation.sam2_segment_engine import (
                sam2_segment_engine,
                unload_shared_sam2_prompter,
            )

            lic = sam2_spec.license if sam2_spec is not None else "Apache-2.0"
            register_engine(
                RefinementKind.SEGMENT,
                sam2_segment_engine,
                model_name="sam2_1_hiera_small_fp32",
                unload=unload_shared_sam2_prompter,
                license=lic,
                code_license=lic,
                checkpoint_license=lic,
                weight_available=True,
                hardware_supported=True,
            )
    return registered_kinds()
