"""BUILD_SPEC FX04 / S.3 in the refinement specialists: unknown stays unknown."""

from __future__ import annotations

import numpy as np
import pytest

from engine.math import Quat, Vec3
from engine.quality.autonomous_correction_loop import (
    AutonomousCorrectionLoop,
    RefinementKind,
    RefinementTask,
)
from perception.segmentation.sam2_segment_engine import sam2_segment_engine
from perception.specialists.more_views import more_views_specialist
from perception.specialists.reassociate import reassociate_specialist
from perception.specialists.redetect_crop import classify_crop_features, redetect_crop_specialist
from perception.specialists.segment import segment_specialist
from world_ir import Entity, EntityType, WorldIR
from world_ir.camera import CameraExtrinsics, CameraIntrinsics, PinholeCamera


def _one(name: str = "Thing", **kwargs) -> tuple[WorldIR, Entity]:
    world = WorldIR(id="w")
    ent = Entity(id="e", name=name, type=EntityType.FURNITURE, **kwargs)
    world.entities[ent.id] = ent
    return world, ent


def _task(kind: RefinementKind, **metadata) -> RefinementTask:
    return RefinementTask(kind=kind, target="e", expected_gain=1.0, cost_s=1.0, metadata={"entity_id": "e", **metadata})


@pytest.mark.parametrize(
    "name,attribute",
    [
        ("Oak Desk", "material"),
        ("Window", "material"),
        ("Radiator", "material_finish"),
        ("Stool", "material"),
        ("Stool", "lock_type"),
        ("Safe", "lock_type"),
        ("Stool", "handle_type"),
        ("Window", "handle_type"),
        ("Kitchen Cabinet", "handle_type"),
        ("Wall", "switch_configuration"),
        ("Wall", "socket_type"),
    ],
)
def test_a_name_does_not_say_what_an_object_is_made_of(name, attribute):
    world, ent = _one(name)
    assert redetect_crop_specialist(_task(RefinementKind.REDETECT_CROP, attribute=attribute), world) is False
    assert attribute not in ent.extra_fields.get("attributes", {})


@pytest.mark.parametrize("attribute", ["lock_type", "material", "socket_type", "switch_configuration", "handle_type", "colour"])
def test_crop_contrast_does_not_identify_a_detail(attribute):
    crop = np.zeros((80, 80, 3), dtype=np.uint8)
    crop[35:45, 10:70] = 220
    value, _, _, is_visual = classify_crop_features(crop, attribute, entity_hint="stool")
    assert (value, is_visual) == ("unknown", False)


def test_a_supplied_value_without_confidence_has_none_and_is_not_visual_inference():
    world, ent = _one()
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    image[200:260, 280:360] = 230
    camera = PinholeCamera(
        intrinsics=CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480),
        extrinsics=CameraExtrinsics(position=Vec3(0.0, 0.0, 0.0), rotation=Quat.identity()),
    )
    ent.transform = {"position": [0.0, 0.0, 2.5]}
    task = _task(RefinementKind.REDETECT_CROP, attribute="handle_type", detected_value="knob", image=image, camera=camera)
    assert redetect_crop_specialist(task, world) is True
    got = ent.extra_fields["attributes"]["handle_type"]
    assert got["p"] is None and got["confidence"] is None
    assert got["is_visual_inference"] is False
    assert got["basis"] == "specialist_crop_observation"


def test_no_position_means_no_crop():
    world, ent = _one()
    camera = PinholeCamera(
        intrinsics=CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480),
        extrinsics=CameraExtrinsics(position=Vec3(0.0, 0.0, 0.0), rotation=Quat.identity()),
    )
    task = _task(
        RefinementKind.REDETECT_CROP, attribute="material",
        image=np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8), camera=camera,
    )
    redetect_crop_specialist(task, world)
    assert "crop_metadata" not in ent.extra_fields


def test_a_segmenter_result_keeps_unstated_values_unknown():
    world, ent = _one()
    result = segment_specialist(
        _task(RefinementKind.SEGMENT), world, segmenter=lambda _: {"contour": [[0, 0], [4, 0], [4, 4]]}
    )
    assert result is True
    seg = ent.extra_fields["segmentation"]
    assert (seg["area_px"], seg["confidence"], seg["backend"]) == (None, None, None)
    assert ent.extra_fields["mask_ref"] is None


def test_a_segmenter_that_returns_no_mask_leaves_the_entity_unmasked():
    world, ent = _one()
    assert segment_specialist(_task(RefinementKind.SEGMENT), world, segmenter=lambda _: {"success": True}) is False
    assert not ent.extra_fields.get("has_mask")


def test_a_real_mask_without_a_score_or_store_row_has_neither():
    world, ent = _one()
    mask = np.zeros((20, 20), dtype=bool)
    mask[5:15, 5:15] = True
    assert segment_specialist(_task(RefinementKind.SEGMENT, mask=mask), world) is True
    assert ent.extra_fields["segmentation"]["confidence"] is None
    assert ent.extra_fields["attributes"]["segmentation"]["p"] is None
    assert ent.extra_fields["mask_ref"] is None


def test_an_approximate_outline_does_not_block_a_real_mask():
    world, ent = _one(custom_properties={"eligible_for_mask": True})
    outline = lambda _: {"contour": [[0, 0], [4, 0], [4, 4]], "is_visual_mask": False}
    assert segment_specialist(_task(RefinementKind.SEGMENT), world, segmenter=outline) is True  # outline only

    queued = AutonomousCorrectionLoop.formulate_refinement_tasks
    priors = {kind: type("P", (), {"probability": 1.0})() for kind in RefinementKind}
    assert [t.kind for t in queued(world, priors, {})] == [RefinementKind.SEGMENT]

    class _Prompter:
        def masks_for_boxes(self, _image, _boxes):
            mask = np.zeros((40, 40), dtype=bool)
            mask[10:30, 10:30] = True
            return [mask]

    task = _task(RefinementKind.SEGMENT, image=np.zeros((40, 40, 3), dtype=np.uint8), bbox_px=[5, 5, 35, 35])
    assert sam2_segment_engine(task, world, prompter_factory=_Prompter) is True
    assert ent.extra_fields["is_visual_mask"] is True
    assert ent.extra_fields["mask_ref"] is None


def test_an_unbroken_vote_tie_stays_unresolved():
    world, ent = _one()
    task = _task(RefinementKind.REASSOCIATE, votes={"chair": 2, "stool": 2})
    assert reassociate_specialist(task, world) is False
    assert "resolved_class" not in ent.extra_fields


def test_a_vote_count_is_not_a_confidence():
    world, ent = _one()
    assert reassociate_specialist(_task(RefinementKind.REASSOCIATE, votes={"chair": 3, "stool": 1}), world) is True
    assert ent.extra_fields["attributes"]["semantic_class"]["p"] is None


def test_observations_without_evidence_claim_none():
    world, ent = _one()
    observations = [{"evidence_id": "a", "label": "chair"}, {"evidence_id": "b", "label": "chair"}]
    assert reassociate_specialist(_task(RefinementKind.REASSOCIATE, observations=observations), world) is True
    got = ent.extra_fields["attributes"]["semantic_class"]
    assert got["p"] is None
    assert got["basis"] == ent.extra_fields["reassociated_by"] == "class_vote_majority"
    assert ent.extra_fields["class_votes"] == {"chair": 2}


def test_capture_guidance_has_no_confidence():
    world, ent = _one(transform={"position": [1.0, 1.0, 1.0]})
    assert more_views_specialist(_task(RefinementKind.MORE_VIEWS), world) is True
    assert ent.extra_fields["attributes"]["coverage"]["p"] is None


@pytest.mark.parametrize(
    "name,attribute",
    [("Front Door", "lock_type"), ("Kitchen Cabinet", "lock_type"), ("Oak Wardrobe", "lock_type"), ("Front Door", "handle_type")],
)
def test_a_name_does_not_say_which_lock_or_handle_is_fitted(name, attribute):
    world, ent = _one(name)
    assert redetect_crop_specialist(_task(RefinementKind.REDETECT_CROP, attribute=attribute), world) is False
    assert attribute not in ent.extra_fields.get("attributes", {})


def test_a_wide_crop_of_a_door_does_not_show_a_lever():
    crop = np.zeros((100, 100, 3), dtype=np.uint8)
    crop[30:70, 20:80] = 200
    assert classify_crop_features(crop, "handle_type", entity_hint="front door") == (
        "unknown", None, "refusal_no_classifier", False,
    )


def test_with_no_mask_source_nothing_is_written():
    world, ent = _one()
    assert segment_specialist(_task(RefinementKind.SEGMENT), world) is False
    assert not {"mask_state", "has_mask", "mask_ref", "is_visual_mask", "segmentation"} & set(ent.extra_fields)
    assert "segmentation" not in ent.extra_fields.get("attributes", {})


@pytest.mark.parametrize("transform", [None, {"rotation": [0.0, 0.0, 0.0, 1.0]}])
def test_an_object_with_no_position_gets_a_request_but_no_poses(transform):
    world, ent = _one(transform=transform, custom_properties={"needs_more_views": True})
    assert more_views_specialist(_task(RefinementKind.MORE_VIEWS), world) is True
    assert world.metadata["capture_requests"] == [{"entity_id": "e", "reason": "more_views_needed"}]
    assert ent.extra_fields["needs_more_views"] is False
    assert "capture_guidance_provided" not in ent.extra_fields
    assert "coverage" not in ent.extra_fields.get("attributes", {})
