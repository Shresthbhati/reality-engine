"""M2 integration: solid room surfaces -> image-projected appearance, and the honest "no photo" state.

SYNTHETIC: a real compiled fidelity room plus a photo rendered from inside it. Asserts wiring and the measured colour,
not real-room accuracy.
"""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from evidence.session import EvidenceItem, EvidenceKind
from perception.materials.room_surfaces import (
    ASSUMED_HFOV_DEG, INTRINSICS_SOURCE_ASSUMED, INTRINSICS_SOURCE_METADATA, NON_METRIC_MAX_TEXELS, choose_texel_m,
    measure_world_appearance, surfaces_from_world, views_from_photos, _measure_per_surface,
)
from perception.materials import room_surfaces
from perception.materials.surface_appearance import measure_surface_appearance
from tests.test_room_fidelity_fixture import _compiled
from world_ir import EntityType
from world_ir.artifact_store import MemoryArtifactStore

W, H = 160, 120
GREEN = (30, 200, 30)


def _quat_looking_at(pos, target, up=(0, 0, 1)):
    """Camera (x right, y down, z forward) at pos looking at target -> (w, x, y, z)."""
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    z = target - pos
    z /= np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, float))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=1)
    qx, qy, qz, qw = Rotation.from_matrix(R).as_quat()
    return (float(qw), float(qx), float(qy), float(qz))


def test_surfaces_come_from_the_solid_slabs_not_the_evidence_planes():
    _obs, world, _diag = _compiled("albedo", False)
    surfaces, by_id, warnings = surfaces_from_world(world)
    assert not warnings
    walls = [s for s in surfaces if s.kind == "wall"]
    assert len(walls) == 4 and len(surfaces) == 6        # 4 wall slabs + floor + ceiling
    for s in surfaces:
        assert s.surface_id in by_id
        assert s.interior_point is not None, s.surface_id
        assert np.isfinite(s.polygon).all() and len(s.polygon) >= 3
    ids = {s.surface_id for s in surfaces}
    assert all(e.custom_properties.get("wall_slab") for e in by_id.values()
               if e.type == EntityType.WALL and e.id in ids)


def test_no_photo_is_reported_and_never_invents_colour():
    _obs, world, _diag = _compiled("albedo", False)
    before = {e.id: tuple(e.custom_properties.get("mean_color_rgb") or ())
              for e in world.entities.values() if e.type in (EntityType.WALL, EntityType.FLOOR, EntityType.CEILING)}
    summary = measure_world_appearance(world, [])
    assert summary["available"] is False and "no posed photo" in summary["reason"]
    after = {e.id: tuple(e.custom_properties.get("mean_color_rgb") or ())
             for e in world.entities.values() if e.type in (EntityType.WALL, EntityType.FLOOR, EntityType.CEILING)}
    assert before == after, "an unavailable measurement must not change a surface colour"


def test_views_use_metadata_intrinsics_and_skip_unreadable_photos(tmp_path):
    import cv2

    img_path = tmp_path / "inside.png"
    cv2.imwrite(str(img_path), np.full((H, W, 3), (GREEN[2], GREEN[1], GREEN[0]), np.uint8))
    item = EvidenceItem(id="ev-1", kind=EvidenceKind.PHOTO, source_uri=str(img_path),
                        metadata={"intrinsics": {"fx": 110.0, "fy": 110.0, "cx": W / 2, "cy": H / 2}})
    pose = ("ev-1", (2.5, 2.0, 1.3), _quat_looking_at((2.5, 2.0, 1.3), (2.5, 0.0, 1.3)))
    views, sources, skipped = views_from_photos([pose], {"ev-1": item})
    assert len(views) == 1 and sources == [INTRINSICS_SOURCE_METADATA] and not skipped
    assert views[0].image_rgb.shape == (H, W, 3)
    # a missing file is skipped with a reason, never a fabricated camera
    views2, _, skipped2 = views_from_photos([("ev-missing", (0, 0, 0), (1, 0, 0, 0))],
                                            {"ev-missing": EvidenceItem("ev-missing", EvidenceKind.PHOTO, str(tmp_path / "nope.png"))})
    assert views2 == [] and skipped2 and "not locally readable" in skipped2[0]


def test_assumed_intrinsics_are_labelled_when_metadata_is_absent(tmp_path):
    import cv2

    img_path = tmp_path / "plain.png"
    cv2.imwrite(str(img_path), np.full((H, W, 3), 128, np.uint8))
    item = EvidenceItem(id="e", kind=EvidenceKind.PHOTO, source_uri=str(img_path))
    views, sources, _ = views_from_photos([("e", (0, 0, 0), (1, 0, 0, 0))], {"e": item})
    assert len(views) == 1 and sources == [INTRINSICS_SOURCE_ASSUMED]
    f = (W / 2.0) / math.tan(math.radians(ASSUMED_HFOV_DEG / 2.0))
    assert views[0].camera.intrinsics.fx == pytest.approx(f)


def test_measured_colour_reaches_the_wall_entity(tmp_path):
    import cv2

    _obs, world, _diag = _compiled("albedo", False)
    img_path = tmp_path / "green.png"
    cv2.imwrite(str(img_path), np.full((H, W, 3), (GREEN[2], GREEN[1], GREEN[0]), np.uint8))
    item = EvidenceItem(id="ev-g", kind=EvidenceKind.PHOTO, source_uri=str(img_path),
                        metadata={"intrinsics": {"fx": 110.0, "fy": 110.0}})
    pose = ("ev-g", (2.5, 2.0, 1.3), _quat_looking_at((2.5, 2.0, 1.3), (2.5, 0.0, 1.3)))
    views, sources, _ = views_from_photos([pose], {"ev-g": item})
    store = MemoryArtifactStore()
    summary = measure_world_appearance(world, views, artifact_store=store, intrinsics_sources=sources)
    assert summary["available"] is True and summary["measured"] >= 1 and summary["textured"] >= 1
    measured = [e for e in world.entities.values()
                if (e.custom_properties or {}).get("color_source") == "image_projected"]
    assert measured
    for e in measured:
        assert str(e.custom_properties["color_state"]).startswith("measured") or e.custom_properties["color_state"] == "weak"
        assert "appearance" in e.custom_properties
        rgb = e.custom_properties["mean_color_rgb"]
        assert abs(rgb[1] - GREEN[1]) < 12 and rgb[1] > rgb[0] and rgb[1] > rgb[2], rgb
        tex = e.custom_properties["appearance"]["texture"]
        assert tex and tex.get("hash") and tex.get("observed_fraction", 0) > 0


def test_choose_texel_is_1cm_at_best_and_never_finer_than_the_photo():
    assert choose_texel_m(4.0, 0.002) == 0.01                          # the floor
    assert choose_texel_m(4.0, 0.03) == 0.03                           # never finer than the photo saw
    assert choose_texel_m(40.0, 0.002) == pytest.approx(40 / 2048)     # the atlas side is capped
    assert choose_texel_m(4.0, None) == 0.05                           # unknown -> the old value


def _sharp_photo_of_a_wall(tmp_path, scale_state):
    """One flat photo with a long focal length (fx=1000 px) from about 2 units in front of the y=0 wall."""
    import cv2

    _obs, world, _diag = _compiled("albedo", False)
    world.metadata["scale"] = {"state": scale_state}
    img_path = tmp_path / "sharp.png"
    cv2.imwrite(str(img_path), np.full((H, W, 3), (GREEN[2], GREEN[1], GREEN[0]), np.uint8))
    item = EvidenceItem(id="ev-s", kind=EvidenceKind.PHOTO, source_uri=str(img_path),
                        metadata={"intrinsics": {"fx": 1000.0, "fy": 1000.0}})
    pose = ("ev-s", (2.5, 2.0, 1.3), _quat_looking_at((2.5, 2.0, 1.3), (2.5, 0.0, 1.3)))
    views, _, _ = views_from_photos([pose], {"ev-s": item})
    summary = measure_world_appearance(world, views, artifact_store=MemoryArtifactStore())
    seen = {k: v for k, v in summary["per_surface"].items() if v["median_gsd_m"] is not None}
    unseen = {k: v for k, v in summary["per_surface"].items() if v["median_gsd_m"] is None}
    assert seen and unseen and len(summary["per_surface"]) == 6
    for v in unseen.values():
        assert v == {"texel_m": None, "median_gsd_m": None}, "unseen is unknown, never 0"
    for sid, v in seen.items():
        # independent sum: distance / focal length, the camera being 1.5 to 3 units from what it sees
        assert 1.5 / 1000 < v["median_gsd_m"] < 3.0 / 1000, v
        assert world.entities[sid].custom_properties["appearance"]["texture"]["texel_m"] == v["texel_m"]
    return summary, seen


def test_metric_world_texels_stop_at_1cm_and_are_recorded_per_surface(tmp_path):
    summary, seen = _sharp_photo_of_a_wall(tmp_path, "metric")
    assert summary["length_unit"] == "m"
    assert all(v["texel_m"] == 0.01 for v in seen.values()), seen


def test_world_without_metric_scale_has_no_metre_floor_and_is_bounded(tmp_path):
    summary, seen = _sharp_photo_of_a_wall(tmp_path, "relative")
    assert summary["length_unit"] == "model_units"
    expected_floor = 5.0 / NON_METRIC_MAX_TEXELS
    assert all(v["texel_m"] == pytest.approx(max(v["median_gsd_m"], expected_floor), rel=1e-3)
               for v in seen.values()), seen  # 5 m wall bounded by NON_METRIC_MAX_TEXELS, not 2048


def test_non_metric_texel_bound_scales_with_surface_size_not_metres(tmp_path):
    """A 0.5-unit wall in a relative world gets texels below 0.01 (no metre floor) while staying bounded."""
    import copy

    import cv2

    _obs, base_world, _diag = _compiled("albedo", False)
    world = copy.deepcopy(base_world)
    world.metadata["scale"] = {"state": "relative"}
    # Shrink the compiled room geometry by 10x so the longest wall is 0.5 model units
    for ent in world.entities.values():
        cp = ent.custom_properties or {}
        if cp.get("wall_slab"):
            s = cp["wall_slab"]
            s["start_xyz_m"] = [v * 0.1 for v in s["start_xyz_m"]]
            s["end_xyz_m"] = [v * 0.1 for v in s["end_xyz_m"]]
            s["height_m"] = s["height_m"] * 0.1
        if cp.get("slab") and cp["slab"].get("polygon_xyz_m"):
            cp["slab"]["polygon_xyz_m"] = [[v * 0.1 for v in p] for p in cp["slab"]["polygon_xyz_m"]]
        if cp.get("footprint_polygon_xyz_m"):
            cp["footprint_polygon_xyz_m"] = [[v * 0.1 for v in p] for p in cp["footprint_polygon_xyz_m"]]
        if cp.get("height_m"):
            cp["height_m"] = cp["height_m"] * 0.1
    img_path = tmp_path / "sharp_small.png"
    cv2.imwrite(str(img_path), np.full((H, W, 3), (GREEN[2], GREEN[1], GREEN[0]), np.uint8))
    item = EvidenceItem(id="ev-sm", kind=EvidenceKind.PHOTO, source_uri=str(img_path),
                        metadata={"intrinsics": {"fx": 1000.0, "fy": 1000.0}})
    pose = ("ev-sm", (0.25, 0.2, 0.13), _quat_looking_at((0.25, 0.2, 0.13), (0.25, 0.0, 0.13)))
    views, _, _ = views_from_photos([pose], {"ev-sm": item})
    summary = measure_world_appearance(world, views, artifact_store=MemoryArtifactStore())
    assert summary["length_unit"] == "model_units"
    seen = {k: v for k, v in summary["per_surface"].items() if v["texel_m"] is not None}
    assert seen
    assert all(v["texel_m"] < 0.01 for v in seen.values()), seen
    for sid in seen:
        tex = world.entities[sid].custom_properties["appearance"]["texture"]
        assert max(tex["width"], tex["height"]) <= NON_METRIC_MAX_TEXELS, tex


def _two_exposures_of_a_wall(tmp_path):
    """Two textured photos of the y=0 wall from different places, one twice as bright."""
    import cv2

    _obs, world, _diag = _compiled("albedo", False)
    items, poses = {}, []
    for i, (eye, gain) in enumerate((((1.8, 2.5, 1.3), 1.0), ((3.2, 2.5, 1.3), 0.5))):
        img = (np.linspace(60, 220, W)[None, :, None] * gain + np.arange(H)[:, None, None] % 30).repeat(3, axis=2)
        path = tmp_path / f"e{i}.png"
        cv2.imwrite(str(path), img.clip(0, 255).astype(np.uint8))
        items[f"e{i}"] = EvidenceItem(id=f"e{i}", kind=EvidenceKind.PHOTO, source_uri=str(path))
        poses.append((f"e{i}", eye, _quat_looking_at(eye, (2.5, 0.0, 1.3))))
    views, _, _ = views_from_photos(poses, items)
    return surfaces_from_world(world)[0], views


def test_per_surface_path_matches_measure_surface_appearance_at_one_texel(tmp_path):
    """Drift guard: ``_measure_per_surface`` repeats ``measure_surface_appearance``'s steps; same texel, same result."""
    surfaces, views = _two_exposures_of_a_wall(tmp_path)
    store = MemoryArtifactStore()
    got, per_surface = _measure_per_surface(surfaces, views, store, 2048, floor=0.1)    # 0.1 beats every GSD here
    want = measure_surface_appearance(surfaces, views, artifact_store=store, texel_m=0.1, max_texels=2048)
    assert {v["texel_m"] for v in per_surface.values()} - {None} == {0.1}
    assert any(want.gain_estimated.values()), "the shared gain fit must be exercised"
    assert {k: a.to_property() for k, a in got.appearances.items()} == \
        {k: a.to_property() for k, a in want.appearances.items()}
    assert (got.view_gains, got.gain_estimated, got.notes) == \
        (want.view_gains, want.gain_estimated, want.notes)


def test_unknown_gsd_stays_unknown_per_surface(tmp_path, monkeypatch):
    surfaces, views = _two_exposures_of_a_wall(tmp_path)
    monkeypatch.setattr(room_surfaces, "_median_gsd", lambda *a: None)    # a sliver the coarse probe misses
    for floor in (0.01, 0.0):
        _, per_surface = _measure_per_surface(surfaces, views, MemoryArtifactStore(), 2048, floor=floor)
        assert all(v["texel_m"] is None and v["median_gsd_m"] is None for v in per_surface.values()), per_surface


def test_something_in_front_of_the_wall_is_not_painted_onto_it(tmp_path):
    """TX03. A red box 1 m in front of the y=0 wall, seen by one photo taken 2 m from the wall."""
    import cv2

    _obs, world, _diag = _compiled("albedo", False)
    img = np.full((H, W, 3), (GREEN[2], GREEN[1], GREEN[0]), np.uint8)
    img[40:80, 60:100] = (0, 0, 255)
    path = tmp_path / "boxed.png"
    cv2.imwrite(str(path), img)
    item = EvidenceItem(id="ev-b", kind=EvidenceKind.PHOTO, source_uri=str(path),
                        metadata={"intrinsics": {"fx": 110.0, "fy": 110.0}})
    pose = ("ev-b", (2.5, 2.0, 1.3), _quat_looking_at((2.5, 2.0, 1.3), (2.5, 0.0, 1.3)))
    depth = np.full((H // 2, W // 2), 2.0, np.float32)          # depth is smaller than the photo, as from a real backend
    depth[20:40, 30:50] = 1.0

    def measure(depth_by_id):
        views, _, _ = views_from_photos([pose], {"ev-b": item}, depth_by_id=depth_by_id)
        store = MemoryArtifactStore()
        summary = measure_world_appearance(world, views, artifact_store=store)
        red = 0
        for e in world.entities.values():
            tex = ((e.custom_properties or {}).get("appearance") or {}).get("texture")
            if tex:
                bgra = cv2.imdecode(np.frombuffer(store.get(tex["uri"]), np.uint8), cv2.IMREAD_UNCHANGED)
                red += int(((bgra[..., 3] > 0) & (bgra[..., 2] > 150) & (bgra[..., 1] < 100)).sum())
        return views, summary, red

    views, summary, red = measure({"ev-b": depth})
    assert views[0].depth_z.shape == (H, W)
    assert set(np.unique(views[0].depth_z)) == {1.0, 2.0}, "nearest neighbour: no depth invented at the box edge"
    assert red == 0
    assert summary["occlusion"] == "tested"

    _, summary, red = measure(None)
    assert summary["occlusion"] == "not_tested" and red > 0

    for unusable in (depth.T, np.zeros_like(depth)):            # a rotated map, or one without a single measurement
        views, summary, _ = measure({"ev-b": unusable})
        assert views[0].depth_z is None and summary["occlusion"] == "not_tested"


def test_one_view_without_depth_is_partly_tested(tmp_path):
    surfaces, views = _two_exposures_of_a_wall(tmp_path)
    _obs, world, _diag = _compiled("albedo", False)
    views = [dataclasses.replace(views[0], depth_z=np.full((H, W), 5.0, np.float32)), views[1]]
    summary = measure_world_appearance(world, views, artifact_store=MemoryArtifactStore())
    assert summary["occlusion"] == "partly"


def test_the_slice_result_hands_back_the_metric_depth_maps_outside_the_world():
    from types import SimpleNamespace as NS

    from engine.pipeline.vertical_slice import run_finalize
    from world_ir.depth import DepthMap

    _obs, world, diag = _compiled("albedo", False)
    values = np.array([[2.0, 3.0], [4.0, 5.0]], np.float32)
    maps = [DepthMap("ev-d", 2, 2, values.copy(), unit="meters", valid_mask=np.array([[True, False], [True, True]])),
            DepthMap("ev-r", 2, 2, values.copy(), unit="relative")]
    out = run_finalize(
        [], None, NS(diagnostics=NS(backend_name="fake", duration_s=0.0)),
        NS(points=[], camera_poses=[], registration_status="success", registration_stats=None),
        NS(meters_per_unit=1.0, scale_state="metric", scale_error=None, device_depth_facts=None, calibration=None),
        NS(frame_record=NS(to_dict=dict), unit_k=1.0, unit_facts=None, scale_note=""), None,
        NS(facts=None, metric_maps=maps), None, None,
        NS(world=world, diagnostics=diag, dense_mvs_facts=None, dense_gate_facts=None, structure_facts=None,
           plane_sweep_facts={}, fusion_facts={}),
        None, clock={}, lap=lambda name: None)
    assert list(out.metric_depth_by_id) == ["ev-d"], "relative depth is not metric depth"
    assert out.metric_depth_by_id["ev-d"].tolist() == [[2.0, 0.0], [4.0, 5.0]], "a hole stays unknown"
    assert "metric_depth" not in repr(out)
    assert "metric_depth" not in json.dumps(out.world.metadata, default=str)
