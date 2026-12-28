"""Real SAM 2 ``segment`` specialist engine for RERES (S5-22).

Uses ``Sam2BoxPrompter`` (``facebook/sam2.1-hiera-small``) on real image + bounding-box
evidence. Never fabricates geometric approximation masks: returns ``None`` (unavailable)
if SAM 2 or real image/bbox evidence is missing.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PIL import Image

from engine.hardware.model_pool import JOB_UNLOADERS
from engine.quality.autonomous_correction_loop import RefinementKind, RefinementTask
from perception.availability import real_models_by_name
from perception.detection.redetect_crop_engine import _load_crop_evidence
from perception.model_registry import LicenceNotAllowedError, assert_production_licences
from perception.segmentation.sam2_box_prompter import Sam2BoxPrompter, Sam2Unavailable
from perception.specialists.segment import MaskState, extract_mask_topology

_PROMPTER: Sam2BoxPrompter | None = None


def get_shared_sam2_prompter() -> Sam2BoxPrompter:
    global _PROMPTER
    if _PROMPTER is None:
        _PROMPTER = Sam2BoxPrompter()
    return _PROMPTER


def unload_shared_sam2_prompter() -> None:
    global _PROMPTER
    if _PROMPTER is not None:
        _PROMPTER.unload()


JOB_UNLOADERS.append(unload_shared_sam2_prompter)


def sam2_segment_engine(
    task: RefinementTask,
    world: Any,
    *,
    prompter_factory: Callable[[], Any] | None = None,
    availability_probe: Callable[[], bool] | None = None,
) -> bool | None:
    """Run SAM 2 box-prompted segmentation on real entity image + bbox evidence.

    Returns:
        ``True`` if a valid visual mask was produced and attached, ``False`` if the
        entity was already masked / missing / produced an empty mask, or ``None`` if
        SAM 2 or real image/bbox evidence is unavailable.
    """
    if task.kind != RefinementKind.SEGMENT:
        return None

    entity_id = (task.metadata or {}).get("entity_id", "")
    ent = world.entities.get(entity_id)
    if ent is None:
        return False

    ef = ent.extra_fields if getattr(ent, "extra_fields", None) is not None else {}
    _mask_ref = ef.get("mask_ref")
    has_mask = (isinstance(_mask_ref, (int, float)) and not isinstance(_mask_ref, bool) and _mask_ref >= 0) or bool(ef.get("has_mask", False))
    if has_mask and ef.get("is_visual_mask") is not False:  # an approximate outline is not a mask
        return False

    if prompter_factory is None:
        try:
            assert_production_licences(["sam2_1_hiera_small_hf"])
        except (LicenceNotAllowedError, KeyError):
            return None
        available = (
            availability_probe()
            if availability_probe is not None
            else (real_models_by_name().get("sam2_hf") is not None
                  and real_models_by_name()["sam2_hf"].status == "available")
        )
        if not available:
            return None

    evidence = _load_crop_evidence(task, ent)
    if evidence is None:
        return None
    image_rgb, bbox_xyxy, obs_id = evidence

    prompter = (prompter_factory or get_shared_sam2_prompter)()
    try:
        masks = prompter.masks_for_boxes(Image.fromarray(image_rgb), [bbox_xyxy])
    except Sam2Unavailable:
        return None

    if not masks:
        return False

    contour, area_px, topo = extract_mask_topology(masks[0])
    if not contour or not topo.is_valid or topo.total_area_px <= 0:
        return False

    if ent.extra_fields is None:
        ent.extra_fields = {}
    ef = ent.extra_fields
    ef["mask_state"] = MaskState.VISUAL_MASK.value
    ef["has_mask"] = True
    ef["mask_ref"] = (task.metadata or {}).get("mask_ref")
    ef["is_visual_mask"] = True
    ef["segmentation"] = {
        "mask_state": MaskState.VISUAL_MASK.value,
        "contour": contour,
        "num_vertices": len(contour),
        "area_px": round(area_px, 2),
        "backend": "sam2.1-hiera-small",
        "source_evidence_id": obs_id,
        "is_visual_mask": True,
        "topology": topo.to_dict(),
    }
    attrs = ef.setdefault("attributes", {})
    attrs["segmentation"] = {
        "value": "segmented",
        "basis": "sam2_box_prompter",
        "mask_state": MaskState.VISUAL_MASK.value,
    }
    return True
