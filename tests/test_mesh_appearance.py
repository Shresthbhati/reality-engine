"""TX06: photo texture on the faces of GM04's box-built furniture. Unseen stays unseen; occluders are not painted on."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest
from perception.materials.mesh_appearance import attach_mesh_appearance, surfaces_from_box_parts
from perception.materials.surface_appearance import SurfaceView, linear_to_lab, srgb_to_linear
from scipy.spatial.transform import Rotation

from world_ir import Entity, EntityType, Geometry, GeometryType, Vector3, WorldIR
from world_ir.artifact_store import MemoryArtifactStore
from world_ir.camera import CameraExtrinsics, CameraIntrinsics, PinholeCamera
from engine.math import Quat, Vec3
from world_ir.geometry_data import MeshData

W, H = 320, 240
INTR = CameraIntrinsics(fx=260, fy=260, cx=160, cy=120, width=W, height=H)
BLUE, WHITE, RED, GREY = (30, 60, 180), (225, 225, 220), (200, 20, 20), (90, 90, 90)

CABINET = ((0.0, 0.0, 0.0), (1.0, 0.5, 1.0))          # local frame, z up; the back (y = 0.5) is against a wall
BLOCKER = ((-0.1, -0.5, 0.0), (0.5, -0.35, 1.2))      # stands in front of the left half of the front
FRONT_CAM = (0.5, -2.0, 0.6)
CAMS = [FRONT_CAM, (-1.2, -1.5, 1.5), (2.2, -1.5, 1.5), (0.5, -1.5, 2.2), (-1.8, 0.0, 1.3), (2.8, 0.0, 1.3)]


def _render(pos, blocker):
    """Ray-cast the cabinet, the wall behind it and optionally the blocker. Returns (pose, image, z-depth)."""
    pos = np.array(pos)
    z = np.array([0.5, 0.25, 0.5]) - pos
    z /= np.linalg.norm(z)
    x = np.cross(z, (0, 0, 1))
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z], axis=1)
    uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    d = np.stack([(uu - INTR.cx) / INTR.fx, (vv - INTR.cy) / INTR.fy, np.ones_like(uu)], axis=-1) @ R.T
    with np.errstate(divide="ignore", invalid="ignore"):
        wall = (0.5 - pos[1]) / d[..., 1]
        depth = np.where(wall > 0, wall, 100.0)
        img = np.full((H, W, 3), GREY, np.uint8)
        for (lo, hi), colour, front in [(CABINET, WHITE, BLUE)] + ([(BLOCKER, RED, RED)] if blocker else []):
            a, b = (np.array(lo) - pos) / d, (np.array(hi) - pos) / d
            near = np.minimum(a, b)
            t = near.max(axis=-1)
            hit = (t > 0) & (t <= np.maximum(a, b).min(axis=-1)) & (t < depth)
            depth[hit] = t[hit]
            img[hit] = colour
            img[hit & (near.argmax(axis=-1) == 1)] = front
    return (pos, R), img, depth


def _turn_world(up):
    """A proper rotation from the local z-up frame into the world: the images do not change, only the poses do."""
    yaw = Rotation.from_euler("z", 30, degrees=True).as_matrix()
    return (np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]) if up == "y" else np.eye(3)) @ yaw


def _views(up, cams=CAMS, blocker=False, depth=True):
    M, out = _turn_world(up), []
    for i, pos in enumerate(cams):
        (p, R), img, dep = _render(pos, blocker)
        qx, qy, qz, qw = Rotation.from_matrix(M @ R).as_quat()
        cam = PinholeCamera(INTR, CameraExtrinsics(Vec3(*(M @ p).tolist()), Quat(w=qw, x=qx, y=qy, z=qz)))
        out.append(SurfaceView(f"v{i}", cam, img, dep if depth else None))
    return out


def _corners(lo, hi, M):
    return np.array([[(hi if i >> a & 1 else lo)[a] for a in range(3)] for i in range(8)]) @ M.T


def _world(up, boxes=(CABINET,)):
    store = MemoryArtifactStore()
    v = np.vstack([_corners(lo, hi, _turn_world(up)) for lo, hi in boxes])
    uri, digest = store.put(MeshData(vertices=tuple(map(tuple, v.tolist())), faces=((0, 1, 2),)).to_bytes())
    geom = Geometry(id="geom-obj-fit", type=GeometryType.MESH, bounds_min=Vector3(*v.min(0).tolist()),
                    bounds_max=Vector3(*v.max(0).tolist()), data_uri=uri, data_hash=digest)
    world = WorldIR(id="w", name="w")
    world.geometries[geom.id] = geom
    world.entities["obj"] = Entity(id="obj", name="cabinet", type=EntityType.UNKNOWN, geometry_ids=[geom.id])
    world.entities["obj"].custom_properties["furniture_fit"] = {
        "status": "fitted", "geometry_id": geom.id, "parts": [f"part{i}" for i in range(len(boxes))]}
    return world, store


def _faces(world):
    return world.entities["obj"].custom_properties["furniture_appearance"]["faces"]


def _atlas(store, face):
    import io

    from PIL import Image

    return np.array(Image.open(io.BytesIO(store.get(face["texture"]["uri"]))))


def _de(a, b):
    return float(np.linalg.norm(linear_to_lab(srgb_to_linear(np.array(a))) - linear_to_lab(srgb_to_linear(np.array(b)))))


@pytest.mark.parametrize("up", ["y", "z"])
def test_blue_front_white_sides_and_nothing_on_the_faces_no_camera_saw(up):
    world, store = _world(up)
    report = attach_mesh_appearance(world, _views(up), artifact_store=store)
    faces = _faces(world)
    assert report["available"] and report["textured_objects"] == 1
    assert _de(faces["part0/y0"]["color_rgb"], BLUE) < 6
    for side in ("part0/x0", "part0/x1", "part0/z1"):
        assert _de(faces[side]["color_rgb"], WHITE) < 6, side
    for side in ("part0/x0", "part0/x1", "part0/y0"):             # each side atlas stands upright in either world
        assert np.allclose(faces[side]["texture"]["frame"]["v_axis"], (0, 1, 0) if up == "y" else (0, 0, 1), atol=1e-5), side
    for unseen in ("part0/y1", "part0/z0"):                      # against the wall, and on the floor
        assert faces[unseen]["color_state"] == "not_measured" and faces[unseen]["color_rgb"] is None
        assert faces[unseen]["texture"] is None                    # no image at all, not a filled one
    assert world.entities["obj"].custom_properties["furniture_appearance"]["shape"] == "estimated"
    for face in faces.values():
        assert any("estimated shape" in n for n in face["notes"])
        assert face["texture"] is None or face["texture"]["surface"] == "estimated shape"


@pytest.mark.parametrize("up", ["y", "z"])
def test_something_in_front_is_not_painted_on_and_the_hidden_part_stays_empty(up):
    world, store = _world(up)
    attach_mesh_appearance(world, _views(up, cams=[FRONT_CAM], blocker=True), artifact_store=store)
    front = _faces(world)["part0/y0"]
    atlas = _atlas(store, front)
    seen = atlas[..., 3] > 0
    assert 0.2 < seen.mean() < 0.8 and front["coverage"] < 0.8
    assert max(_de(c, BLUE) for c in np.unique(atlas[seen][:, :3], axis=0)) < 8
    assert not atlas[~seen].any()


def test_without_depth_nothing_is_textured_and_the_reason_is_given():
    world, store = _world("z")
    report = attach_mesh_appearance(world, _views("z", depth=False), artifact_store=store)
    assert not report["available"] and "occlusion" in report["reason"]
    assert world.metadata["furniture_appearance"] == report
    assert "furniture_appearance" not in world.entities["obj"].custom_properties


def test_a_photo_without_depth_is_left_out_and_named():
    world, store = _world("z")
    views = _views("z")
    views[0] = SurfaceView("v0", views[0].camera, views[0].image_rgb, None)
    report = attach_mesh_appearance(world, views, artifact_store=store)
    assert report["views_without_depth"] == ["v0"]
    assert all("v0" not in f["views_used"] for f in _faces(world).values())


def test_pixels_with_no_depth_measurement_paint_nothing():
    world, store = _world("z")
    views = [SurfaceView(v.view_id, v.camera, v.image_rgb, np.zeros((H, W))) for v in _views("z")]
    attach_mesh_appearance(world, views, artifact_store=store)
    assert all(f["color_state"] == "not_measured" for f in _faces(world).values())


def test_a_face_buried_against_another_part_is_not_a_surface():
    leg, top = ((0.0, 0.0, 0.0), (0.05, 0.05, 0.7)), ((0.0, 0.0, 0.7), (1.0, 0.5, 0.74))
    parts = [_corners(lo, hi, np.eye(3)) for lo, hi in (top, leg)]
    ids = [s.surface_id for s in surfaces_from_box_parts(Entity(id="obj", name="t", type=EntityType.UNKNOWN), parts)]
    assert "obj/1/z1" not in ids and "obj/0/z0" in ids and len(ids) == 11


def test_memory_stays_bounded_for_twelve_large_photos():
    world, store = _world("z")
    intr = CameraIntrinsics(fx=1400, fy=1400, cx=800, cy=600, width=1600, height=1200)
    cam = PinholeCamera(intr, _views("z", cams=[FRONT_CAM])[0].camera.extrinsics)
    img, dep = np.full((1200, 1600, 3), 128, np.uint8), np.full((1200, 1600), 100.0, np.float32)
    tracemalloc.start()
    try:
        attach_mesh_appearance(world, [SurfaceView(f"v{i}", cam, img, dep) for i in range(12)], artifact_store=store)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 350e6, f"{peak / 1e6:.0f} MB"          # all twelve in linear float64 at once is over 550 MB
    assert len(_faces(world)["part0/y0"]["views_used"]) == 12
