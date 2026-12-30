"""Registration diagnostics (program phase 2).

The measured defect these lock down: a capture reports "25/32 cameras registered" and three of the placed cameras
sit 104-129 deg wrong against the reference while showing 76-78 observations and 0.25 px reprojection. A per-camera
residual alone cannot see that; covisibility can. Every test below runs on a tiny synthetic model whose geometry is
known exactly, so each number the module reports is checkable by hand.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from reconstruction.registration_diagnostics import (
    BRIDGE_MIN_SHARED_POINTS,
    STATUS_REGISTERED,
    STATUS_THIN,
    STATUS_UNREGISTERED,
    STATUS_WEAK,
    ColmapModel,
    classify,
    measure,
)

pytestmark = [pytest.mark.requires("dataset:south_building")]

# A pinhole camera far enough away that a 1-unit point grid is comfortably in front of every camera.
W, H = 640, 480
F, CX, CY = 500.0, 320.0, 240.0


def _project(qvec, tvec, params, xyz):
    """SIMPLE_PINHOLE projection of one world point with a world->camera pose (writes exact model observations)."""
    from reconstruction.registration_diagnostics import ColmapCamera, _qvec_to_rotmat

    cam = ColmapCamera(1, "SIMPLE_PINHOLE", W, H, params)
    x_cam = _qvec_to_rotmat(qvec) @ np.array(xyz, float) + np.array(tvec, float)
    uv = cam.project(x_cam)
    return uv if uv is not None else (CX, CY)


def _write_model(root: Path, cameras, images, points, obs_override=None) -> Path:
    """cameras [(id, model, params)], images [(id, name, cam_id, qvec, tvec)], points {id: (xyz, err, track)}.

    By default each observation is written at its EXACT projection through the pose (so a consistent model measures
    0 px). ``obs_override={(image_id, point_id): (u, v)}`` writes a chosen pixel instead, which is how a deliberately
    inconsistent model is built.
    """
    obs_override = obs_override or {}
    root.mkdir(parents=True, exist_ok=True)
    lines = ["# Camera list", "# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]"]
    for cid, model, params in cameras:
        lines.append(f"{cid} {model} {W} {H} " + " ".join(f"{p:g}" for p in params))
    (root / "cameras.txt").write_text("\n".join(lines) + "\n")

    lines = ["# Image list", "# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME"]
    params_by_cam = {cid: p for cid, _m, p in cameras}
    for iid, name, cid, qvec, tvec in images:
        lines.append(f"{iid} " + " ".join(f"{v:.10g}" for v in qvec) + " " +
                     " ".join(f"{v:.10g}" for v in tvec) + f" {cid} {name}")
        obs = []
        for pid, (xyz, _err, track) in points.items():
            for (ti, _idx) in track:
                if ti == iid:
                    u, v = obs_override.get((iid, pid)) or _project(qvec, tvec, params_by_cam[cid], xyz)
                    obs.extend([f"{u:.3f}", f"{v:.3f}", str(pid)])
        lines.append(" ".join(obs))
    (root / "images.txt").write_text("\n".join(lines) + "\n")

    lines = ["# 3D point list", "# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]"]
    for pid, (xyz, err, track) in points.items():
        lines.append(f"{pid} " + " ".join(f"{v:.10g}" for v in xyz) + f" 128 128 128 {err:.6f} " +
                     " ".join(f"{i} {k}" for i, k in track))
    (root / "points3D.txt").write_text("\n".join(lines) + "\n")
    return root


def _identity_pose(z=6.0):
    """COLMAP convention (camera looks along +Z): R=I, t=(0,0,-z) means the camera sits at world z on the +Z axis."""
    return (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, -z)


def _facing_camera(name, angle):
    """A camera on a circle at radius 8 around the point grid, looking at the origin (world->camera)."""
    c = np.array([8.0 * math.cos(angle), 8.0 * math.sin(angle), 3.0])
    fwd = -c / np.linalg.norm(c)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(fwd, right)
    R_wc = np.column_stack([right, up, fwd])      # camera->world, camera looks along its +Z at the grid
    R = R_wc.T                                     # world->camera
    t = -R @ c
    # matrix -> quaternion (w,x,y,z)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    s = 0.5 / math.sqrt(max(tr + 1.0, 1e-12))
    q = (0.25 / s, (R[2, 1] - R[1, 2]) * s, (R[0, 2] - R[2, 0]) * s, (R[1, 0] - R[0, 1]) * s)
    return tuple(float(v) for v in q), tuple(float(v) for v in t)


def test_reprojection_residual_is_zero_when_the_model_is_consistent(tmp_path):
    """A point placed exactly where its own projection lands measures 0 px; the module must report ~0, not a fit."""
    q, t = _identity_pose()
    # The pose is R=I, t=(0,0,-6), so x_cam = x, y_cam = y, z_cam = z - 6. Pixel (100,100) at depth 1 needs z = 7.
    xyz = ((100.0 - CX) / F * 1.0, (100.0 - CY) / F * 1.0, 7.0)
    m = ColmapModel.read(_write_model(
        tmp_path / "m", [(1, "SIMPLE_PINHOLE", [F, CX, CY])],
        [(1, "a.jpg", 1, q, t)],
        {7: (xyz, 0.0, [(1, 0)])}, obs_override={(1, 7): (100.0, 100.0)}))
    rep = measure(m, ["a.jpg"])
    photo = rep["photos"][0]
    assert photo["status"] == STATUS_THIN          # one point is thin evidence, and says so
    assert photo["triangulated_points"] == 1
    assert photo["median_reprojection_px"] is not None
    assert photo["median_reprojection_px"] < 1e-6


def test_a_shifted_point_shows_the_actual_residual(tmp_path):
    """Move the 3D point by 0.001 world units at depth 1: that is 0.5 px at f=500, and must be reported as such."""
    q, t = _identity_pose()
    xyz = ((100.0 - CX) / F * 1.0 + 0.001, (100.0 - CY) / F * 1.0, 7.0)
    m = ColmapModel.read(_write_model(
        tmp_path / "m", [(1, "SIMPLE_PINHOLE", [F, CX, CY])],
        [(1, "a.jpg", 1, q, t)], {7: (xyz, 0.0, [(1, 0)])}, obs_override={(1, 7): (100.0, 100.0)}))
    px = measure(m, ["a.jpg"])["photos"][0]["median_reprojection_px"]
    assert abs(px - 0.5) < 1e-6


def test_point_behind_the_camera_is_not_counted_as_an_observation(tmp_path):
    q, t = _identity_pose()
    behind = (0.0, 0.0, 5.0)          # z_cam = -1: behind the camera
    m = ColmapModel.read(_write_model(
        tmp_path / "m", [(1, "SIMPLE_PINHOLE", [F, CX, CY])],
        [(1, "a.jpg", 1, q, t)], {7: (behind, 0.0, [(1, 0)])}, obs_override={(1, 7): (100.0, 100.0)}))
    r = m.residuals()[1]
    assert r["n_observations"] == 1 and r["n_points"] == 1
    assert r["median_px"] is None, "a point behind the camera has no projection; it must not become a residual"


def test_unsupported_camera_model_reports_unavailable_not_zero(tmp_path):
    q, t = _identity_pose()
    m = ColmapModel.read(_write_model(
        tmp_path / "m", [(1, "OPENCV_FISHEYE", [F, F, CX, CY, 0.1, 0.1, 0.0, 0.0])],
        [(1, "a.jpg", 1, q, t)], {7: ((0.0, 0.0, 5.0), 0.0, [(1, 0)])}))
    photo = measure(m, ["a.jpg"])["photos"][0]
    assert photo["residual_unavailable"].startswith("camera model OPENCV_FISHEYE")
    assert "median_reprojection_px" in photo and photo["median_reprojection_px"] is None


def test_offered_photographs_never_placed_are_listed_without_a_guessed_reason(tmp_path):
    q, t = _identity_pose()
    pts = {i: ((0.01 * i, 0.015 * i, 5.0), 0.0, [(1, i)]) for i in range(1, 41)}
    m = ColmapModel.read(_write_model(
        tmp_path / "m", [(1, "SIMPLE_PINHOLE", [F, CX, CY])],
        [(1, "a.jpg", 1, q, t)], pts))
    rep = measure(m, ["a.jpg", "b.jpg", "c.jpg"])
    assert rep["summary"]["input"] == 3 and rep["summary"]["registered"] == 1
    assert [u["image"] for u in rep["unregistered"]] == ["b.jpg", "c.jpg"]
    assert all(u["status"] == STATUS_UNREGISTERED for u in rep["unregistered"])
    assert "unavailable" in rep["unregistered"][0]["match_evidence"]


def test_a_group_tied_only_to_itself_is_named_though_every_residual_is_perfect(tmp_path):
    """The measured failure: 3 cameras sharing many points with each other and few with the rest.

    Each camera's own residual is 0 px, and each has plenty of triangulated points. Only the covisibility check
    can distinguish them, so the report must mark them weak and name the group.
    """
    n_main, n_group = 4, 3
    cams = [(1, "SIMPLE_PINHOLE", [F, CX, CY])]
    images, points = [], {}
    pid = 1
    for i in range(n_main):
        name = f"main{i}.jpg"
        images.append((i + 1, name, 1, *_facing_camera(name, 2 * math.pi * i / n_main)))
    for i in range(n_group):
        name = f"grp{i}.jpg"
        images.append((n_main + i + 1, name, 1, *_facing_camera(name, 2 * math.pi * i / n_group)))
    # main cameras share `BRIDGE_MIN_SHARED_POINTS * 2` points among themselves
    for _ in range(BRIDGE_MIN_SHARED_POINTS * 2):
        xyz = tuple(np.round(np.random.default_rng(pid).normal(0.0, 0.5, 3) + [0, 0, 3], 6))
        points[pid] = (xyz, 0.0, [(i + 1, 0) for i in range(n_main)])
        pid += 1
    # the group's cameras share many points among themselves and only two with a main camera
    for k in range(BRIDGE_MIN_SHARED_POINTS * 3):
        track = [(n_main + i + 1, 0) for i in range(n_group)]
        if k < 2:
            track.append((1, 0))
        xyz = tuple(np.round(np.random.default_rng(pid).normal(0.0, 0.5, 3) + [1, 1, 3], 6))
        points[pid] = (xyz, 0.0, track)
        pid += 1
    m = ColmapModel.read(_write_model(tmp_path / "m", cams, images, points))
    rep = measure(m, [im[1] for im in images])
    groups = rep["weakly_bridged_groups"]
    assert len(groups) == 1
    assert sorted(groups[0]["images"]) == [f"grp{i}.jpg" for i in range(n_group)]
    assert groups[0]["to_rest_max_shared"] < BRIDGE_MIN_SHARED_POINTS
    by_name = {p["image"]: p for p in rep["photos"]}
    assert all(by_name[f"grp{i}.jpg"]["status"] == STATUS_WEAK for i in range(n_group))
    assert any("tied to the rest of the model" in r for r in by_name["grp0.jpg"]["reasons"])
    assert by_name["main0.jpg"]["status"] in (STATUS_REGISTERED, STATUS_THIN)


def test_classify_thresholds_are_stated_in_the_record():
    assert classify(100, 0.4, False)[0] == STATUS_REGISTERED
    assert classify(10, 0.4, False)[0] == STATUS_THIN
    assert classify(100, 9.0, False)[0] == STATUS_WEAK
    assert classify(100, 0.4, True)[0] == STATUS_WEAK
    rep = measure(ColmapModel.read(Path("datasets/south_building/sparse")), None) \
        if Path("datasets/south_building/sparse/images.txt").exists() else None
    if rep is not None:
        assert rep["thresholds"]["ransac_px"] == 4.0


def test_registered_partners_counts_only_placed_photographs(tmp_path):
    """A verified-match neighbour that the mapper never placed is not a placed photograph.

    The field is named registered_partners_ge_15 and the report reason says "to a placed
    photograph". Counting all database neighbours inflated the count with unplaced ones.
    """
    import sqlite3

    from reconstruction.registration_diagnostics import _verified_pairs

    db = tmp_path / "database.db"
    con = sqlite3.connect(db)
    con.execute("create table images (image_id integer primary key, name text)")
    con.execute("create table two_view_geometries (pair_id integer primary key, rows integer)")
    con.executemany(
        "insert into images values (?, ?)",
        [(1, "a.jpg"), (2, "b.jpg"), (3, "c.jpg"), (4, "d.jpg")],
    )
    p = 2147483647
    con.executemany(
        "insert into two_view_geometries values (?, ?)",
        [
            (1 * p + 3, 50),  # a(placed) - c(unplaced)
            (3 * p + 4, 60),  # c(unplaced) - d(unplaced)
            (2 * p + 4, 40),  # b(placed) - d(unplaced)
        ],
    )
    con.commit()
    con.close()

    name_of = {1: "a.jpg", 2: "b.jpg"}  # only a and b were placed
    per = _verified_pairs(db, name_of)

    assert per["c.jpg"]["partners"] == [("d.jpg", 60), ("a.jpg", 50)]
    assert per["c.jpg"]["registered_partners_ge_15"] == 1  # only a.jpg is placed
    assert per["d.jpg"]["registered_partners_ge_15"] == 1  # only b.jpg is placed
    assert per["a.jpg"]["registered_partners_ge_15"] == 0  # c.jpg is unplaced
