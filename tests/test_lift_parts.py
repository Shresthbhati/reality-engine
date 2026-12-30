"""B04/B06: hierarchy-detected parts become world entities ``part_of`` their whole, with stored SAM 2 masks."""
from types import SimpleNamespace as N

import numpy as np
import pytest
from PIL import Image

from engine.math.math3 import Vec3
from engine.pipeline.lift_parts import lift_parts
from perception.depth.interface import DepthMap
from reconstruction.calibration.camera import CameraIntrinsics, camera_from_pose
from world_ir import Entity, EntityType, Geometry, GeometryType, Observation, Vector3, WorldIR
from world_ir.observation_table import ObservationTable

SIZE = (200, 200)


class _Sam:
    def masks_for_boxes(self, image, boxes):
        out = []
        for x0, y0, x1, y1 in boxes:
            m = np.zeros((SIZE[1], SIZE[0]), bool)
            m[int(y0):int(y1), int(x0):int(x1) - 2] = True  # 2 px inside the detector box
            out.append(m)
        return out


class _NoSam:
    def masks_for_boxes(self, image, boxes):
        from perception.segmentation.sam2_box_prompter import Sam2Unavailable

        raise Sam2Unavailable("no checkpoint")


def _scene(tmp_path, images=("im1", "im2")):
    world = WorldIR()
    world.geometries["g"] = Geometry(
        id="g", type=GeometryType.BOX, bounds_min=Vector3(-0.8, -0.8, 1.9), bounds_max=Vector3(0.8, 0.8, 2.5),
        observations=[Observation(id="o", sensor_type="object_lifting_and_resolution",
                                  metadata={"region_ids": [f"seg-{i}-000" for i in images]})])
    world.entities["whole"] = Entity(id="whole", name="wardrobe", type=EntityType.UNKNOWN, geometry_ids=["g"])
    items, depth, cameras, det2d = [], {}, {}, {}
    intr = CameraIntrinsics(fx=200.0, fy=200.0, cx=100.0, cy=100.0, width=200, height=200)
    for i in images:
        Image.new("RGB", SIZE).save(tmp_path / f"{i}.png")
        items.append(N(id=i, source_uri=str(tmp_path / f"{i}.png")))
        depth[i] = DepthMap(evidence_id=i, width=200, height=200, values=np.full((200, 200), 2.0), unit="meters")
        cameras[i] = camera_from_pose(intr, N(position=(0.0, 0.0, 0.0), rotation=(1.0, 0.0, 0.0, 0.0)))
        det2d[i] = [{"region_id": f"seg-{i}-000", "label": "wardrobe", "confidence": 0.9, "bbox_px": [20, 20, 180, 180]}]
    t = ObservationTable.empty(2 * len(images))
    for k, i in enumerate(images):
        for off, (path, comp_box, parent, score) in enumerate(
                [("furniture/wardrobe", (22, 22, 178, 178), -1, 0.9), ("furniture/wardrobe/handle", (90, 90, 110, 130), 2 * k, 0.8)]):
            r = 2 * k + off
            t.obs_id[r], t.image_id[r], t.class_path[r] = f"{i}#{off}", i, path
            t.bbox_px[r], t.parent_obs[r], t.score[r] = comp_box, parent, score
    t.reindex()
    return world, t, det2d, items, cameras, depth


def _run(tmp_path, sam=None, **kw):
    world, t, det2d, items, cameras, depth = _scene(tmp_path, **kw)
    masks, fact = lift_parts(world, t, det2d, items, cameras, depth, SIZE, prompter=sam or _Sam())
    return world, t, masks, fact


def test_one_part_entity_per_physical_part_linked_part_of_its_whole(tmp_path):
    world, t, masks, fact = _run(tmp_path)
    parts = [e for e in world.entities.values() if e.id != "whole"]
    assert len(parts) == 1 and fact["parts_promoted"] == 1
    assert [(r.kind.value, r.target_id) for r in parts[0].relationships] == [("part_of", "whole")]
    assert parts[0].custom_properties["observation_rows"] == [1, 3]
    assert parts[0].custom_properties["class_path"] == "furniture/wardrobe/handle"
    box = world.geometries[parts[0].geometry_ids[0]]
    assert "dimension_fusion" in parts[0].custom_properties
    for axis, key in zip("xyz", ("width_m", "height_m", "depth_m")):   # exporters read the box: same numbers
        assert getattr(box.bounds_max, axis) - getattr(box.bounds_min, axis) == pytest.approx(parts[0].custom_properties[key])


def test_masks_are_stored_and_referenced_and_boxes_tightened(tmp_path):
    _, t, masks, fact = _run(tmp_path)
    assert fact["masks"] == {"sam2": 4}
    assert [masks.get(int(r)).shape for r in t.mask_ref] == [(200, 200)] * 4
    assert t.bbox_px[1].tolist() == [90, 90, 108, 130]


def test_without_sam2_parts_still_lift_but_no_mask_is_claimed(tmp_path):
    _, t, masks, fact = _run(tmp_path, sam=_NoSam())
    assert len(masks) == 0 and (t.mask_ref == -1).all()
    assert fact["parts_promoted"] == 1 and "no checkpoint" in fact["mask_fallback"]


def test_part_whose_whole_is_not_in_the_world_is_not_promoted(tmp_path):
    world, t, det2d, items, cameras, depth = _scene(tmp_path)
    del world.entities["whole"], world.geometries["g"]
    _, fact = lift_parts(world, t, det2d, items, cameras, depth, SIZE, prompter=_Sam())
    assert not world.entities and fact["parts_promoted"] == 0 and fact["parts_without_whole"] == 2


def test_stage_lifts_parts_only_when_the_flag_produced_them(tmp_path, monkeypatch):
    from engine.core import gpu_lock
    from engine.pipeline import hierarchy_record, lift_parts as lp, vertical_slice as vs
    from engine.pipeline.stages import s09_perception
    from engine.pipeline.stages.base import StageContext

    world, table, det2d, items, _, depth = _scene(tmp_path)
    monkeypatch.setattr(gpu_lock, "LOCK", tmp_path / "gpu.lock")
    monkeypatch.setattr(lp, "Sam2BoxPrompter", _Sam)
    monkeypatch.setattr(vs, "run_perception",
                        lambda *a: vs.PerceptionOutcome(facts={"status": "ran", "detections_2d": det2d}))
    monkeypatch.setattr(hierarchy_record, "observe_hierarchy", lambda e: (table, {"status": "ran"}))
    monkeypatch.setattr(s09_perception, "persist_observation_table", lambda a: ("abc", "sha256://abc"))
    poses = [N(evidence_id=i.id, position=(0.0, 0.0, 0.0), rotation=(1.0, 0.0, 0.0, 0.0)) for i in items]

    def run(flag):
        options = vs.VerticalSliceOptions(perception_hierarchy=flag, intrinsics=(200.0, 200.0, 100.0, 100.0), image_size=SIZE)
        ctx = StageContext(job_id="", workdir=tmp_path, artifacts={}, params={}, state={
            "pose": N(result=N(camera_poses=poses), evidence_items=items), "layout": N(world=world),
            "depth": N(metric_maps=list(depth.values())), "vertical_slice_options": options})
        return s09_perception.Perception().run(ctx), ctx.state["perception"].facts

    result, facts = run(False)
    assert list(world.entities) == ["whole"] and "parts" not in facts and not result.outputs
    result, facts = run(True)
    assert facts["parts"]["parts_promoted"] == 1 and len(world.entities) == 2
    assert result.outputs["masks"] == "abc" and result.outputs["observations"] == "abc"


def test_opted_in_object_lifting_lifts_every_detection_and_gauge_depth_stays_non_metric(tmp_path, monkeypatch):
    """CAP-OBJ-01 referenced an undefined ``Detection``/``r``; unscaled depth must not export metric objects."""
    from dataclasses import replace

    from engine.capability.toggle import CapabilityToggleSystem
    from engine.pipeline import vertical_slice as vs
    from engine.pipeline.stages import s09_perception
    from engine.pipeline.stages.base import StageContext

    world, _, _, items, _, depth = _scene(tmp_path)
    eid = items[0].id
    det2d = {eid: [{"label": "chair", "confidence": 0.9, "bbox_px": [10.0, 10.0, 60.0, 60.0]},
                   {"label": "table", "confidence": 0.8, "bbox_px": [70.0, 70.0, 150.0, 150.0]}]}
    monkeypatch.setattr(vs, "run_perception",
                        lambda *a: vs.PerceptionOutcome(facts={"status": "ran", "detections_2d": det2d}))
    toggle = CapabilityToggleSystem()
    for cap, deps in (("CAP-GEO-01", ()), ("CAP-OBJ-01", ("CAP-GEO-01",)), ("CAP-OBJ-02", ("CAP-OBJ-01",)),
                      ("CAP-OBJ-03", ("CAP-OBJ-01",))):
        toggle.declare_capability(cap, depends_on=deps)
    poses = [N(evidence_id=i.id, position=(0.0, 0.0, 0.0), rotation=(1.0, 0.0, 0.0, 0.0)) for i in items]
    ctx = StageContext(job_id="", workdir=tmp_path, artifacts={}, params={}, state={
        "capability_toggle": toggle, "pose": N(result=N(camera_poses=poses), evidence_items=items),
        "layout": N(world=world), "depth": N(metric_maps=[replace(d, unit="sfm_gauge") for d in depth.values()]),
        "vertical_slice_options": vs.VerticalSliceOptions(intrinsics=(200.0, 200.0, 100.0, 100.0), image_size=SIZE)})
    before = set(world.geometries)
    s09_perception.Perception().run(ctx)
    facts = ctx.state["perception"].facts
    assert facts["object_lifting"]["n_exported"] == 2, facts
    new = [world.geometries[g] for g in set(world.geometries) - before if g.startswith("geom-export_")]
    assert new and all(g.metric_status == "relative" and g.units == "relative" for g in new)
