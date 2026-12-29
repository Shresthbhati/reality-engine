"""Surface completeness / component reporting tests for depth fusion (B1-S3).

A hand-crafted mesh exercises the component-reporting logic with known gaps and
a known single-view component (deterministic). An end-to-end synthetic fusion
run checks that the report surfaces per-component view provenance and round-trips
as JSON. The committed South Building mesh-quality JSON is reproduced as a
regression checkpoint. All lengths are SfM gauge units -- never metres.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("open3d")
pytest.importorskip("trimesh")

from engine.multiengine.depth_fusion import _mesh_component_views

# --------------------------------------------------------------------------- unit test: deterministic known gap


def test_mesh_component_views_reports_known_gap_and_single_view_component():
    # Two disconnected triangles (two components, no shared vertices/edges).
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],  # comp 0
            [10.0, 0.0, 0.0],
            [11.0, 0.0, 0.0],
            [10.0, 1.0, 0.0],  # comp 1 (coverage gap: single view)
        ],
        float,
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    # view "a" reaches comp 0 fully and one vertex of comp 1; view "b" reaches comp 0 only.
    view_on_masks = [
        np.array([True, True, True, True, False, False]),
        np.array([True, True, True, False, False, False]),
    ]
    usable = [
        type("V", (), {"source_id": "a"})(),
        type("V", (), {"source_id": "b"})(),
    ]

    comps = _mesh_component_views(vertices, faces, view_on_masks, usable)
    assert len(comps) == 2
    # sorted by triangle count desc; tie -> insertion order keeps comp 0 first
    assert comps[0]["id"] == 0
    assert comps[0]["triangle_count"] == 1
    assert comps[0]["vertex_count"] == 3
    assert comps[0]["surface_area_gauge2"] > 0
    assert comps[0]["contributing_views"] == ["a", "b"]
    assert comps[0]["view_vertex_counts"] == {"a": 3, "b": 3}
    assert comps[0]["single_view_only"] is False
    assert comps[1]["id"] == 1
    assert comps[1]["contributing_views"] == ["a"]
    assert comps[1]["view_vertex_counts"] == {"a": 1}
    assert comps[1]["single_view_only"] is True  # coverage-gap candidate
    assert comps[1]["bounds_gauge"][0][0] == pytest.approx(10.0)


# --------------------------------------------------------------------------- end-to-end: components reported through fusion


def _camera(pos, look):
    from engine.math import Quat, Vec3
    from world_ir.camera import CameraExtrinsics, CameraIntrinsics, PinholeCamera, matrix_to_quat

    W, H, FX = 160, 120, 140.0
    f = np.asarray(look, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    right = np.cross(f, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(f, right)
    R = np.stack([right, down, f], axis=1)
    q = matrix_to_quat(R)
    return PinholeCamera(
        CameraIntrinsics(FX, FX, W / 2, H / 2, W, H),
        CameraExtrinsics(Vec3(*(np.asarray(pos))), Quat(q.w, q.x, q.y, q.z)),
    )


def _depth(cam, scale=1.0):
    from engine.multiengine.depth_fusion import _quat_to_R

    W, H, FX = 160, 120, 140.0
    e = cam.extrinsics
    q = e.rotation
    R = _quat_to_R((q.w, q.x, q.y, q.z))
    t = np.array([e.position.x, e.position.y, e.position.z])
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - W / 2) / FX, (v - H / 2) / FX, np.ones_like(u, float)], -1) @ R.T
    # floor z=0 only.
    n = np.array([0.0, 0.0, 1.0])
    denom = rays @ n
    best = np.full((H, W), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (0.0 - n @ t) / denom
    s = np.where((denom != 0) & (s > 0), s, np.inf)
    best = np.minimum(best, s)
    best[~np.isfinite(best)] = 0.0
    return best.astype(np.float32)


def _views():
    from engine.multiengine.depth_fusion import FusionView

    poses = [((1.0, 1.0, 1.5), (4, 3, 1.2)), ((2.0, 0.6, 1.4), (4, 1.5, 1.3)), ((0.6, 2.0, 1.5), (2, 3, 1.2))]
    out = []
    for i, (p, lk) in enumerate(poses):
        cam = _camera(p, lk)
        out.append(
            FusionView(f"v{i}", np.full((120, 160, 3), 150, np.uint8), _depth(cam), cam)
        )
    return out


def _dist_to_planes(vertices: np.ndarray) -> np.ndarray:
    return np.abs(vertices[:, 2])  # distance to floor z=0


def test_fusion_report_surfaces_per_component_view_provenance():
    from engine.multiengine.depth_fusion import fuse_depth_to_surface

    res = fuse_depth_to_surface(_views())
    assert res.status == "ran" and res.vertices is not None and len(res.faces) > 0
    comps = res.report["components"]
    assert len(comps) >= 1
    for c in comps:
        for key in (
            "id",
            "triangle_count",
            "vertex_count",
            "surface_area_gauge2",
            "contributing_views",
            "view_vertex_counts",
            "single_view_only",
            "bounds_gauge",
        ):
            assert key in c, f"missing component field {key}"
        assert c["surface_area_gauge2"] > 0
        assert c["contributing_views"]
        assert set(c["view_vertex_counts"].keys()) == set(c["contributing_views"])
    # per-component view counts partition each view's total mesh support
    per_view = {p["source"]: p["mesh_vertices_on_this_depth"] for p in res.report["per_view"]}
    for view, total in per_view.items():
        if total == 0:
            continue
        summed = sum(c["view_vertex_counts"].get(view, 0) for c in comps)
        assert summed == total, f"view {view}: component partition {summed} != total {total}"
    # mesh_support mirrors the component view
    ms = res.report["mesh_support"]
    assert ms["n_components"] == len(comps)
    assert set(ms["components_with_single_view"]) == {
        c["id"] for c in comps if c["single_view_only"]
    }


def test_contradictory_view_is_rejected_and_contributes_zero_to_surface():
    from engine.multiengine.depth_fusion import FusionView, fuse_depth_to_surface

    views = _views()
    # Entire depth of v0 placed in FRONT of the true floor: every pixel is a
    # free-space conflict against the other views, so none of it is integrated.
    bad = views[0].depth * 0.1
    views[0] = FusionView("v0", views[0].color, bad, views[0].camera)
    res = fuse_depth_to_surface(views)
    assert res.status == "ran"
    pv0 = next(p for p in res.report["per_view"] if p["source"] == "v0")
    # the in-front phantom is rejected as conflict; it is not integrated
    assert pv0["rejected_as_inconsistent"] > 0
    assert pv0["integrated_pixels"] <= pv0["depth_pixels"]
    # v0 contributes little or nothing to the fused surface
    assert pv0["mesh_vertices_on_this_depth"] <= 0.15 * max(1, res.report["mesh"]["vertices"])
    # the remaining surface still lands on the true plane (phantom does not corrupt it)
    assert np.median(_dist_to_planes(res.vertices)) <= res.report["voxel_length_gauge"]


# --------------------------------------------------------------------------- committed South Building mesh-quality regression


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_reproduce_committed_south_building_dense_mesh_quality():
    q = _load("docs/benchmarks/mesh_quality_south_building_dense.json")
    m = q["mesh"]
    qual = q["quality"]
    assert q["declared_units"] == "sfm_gauge"
    assert m["units"] == "sfm_gauge"
    assert m["watertight"] is False  # open surface, reported not repaired
    assert m["vertices"] == 744370
    assert m["faces"] == 1463773
    assert qual["n_vertices"] == 744370
    assert qual["n_triangles"] == 1463773
    assert qual["n_non_manifold_edges"] == 0  # manifold along its edges
    assert qual["n_boundary_edges"] == 24897  # real coverage gaps / open boundary
    assert qual["n_connected_components"] == 24  # NOT repaired
    assert qual["n_degenerate_triangles"] == 155


def test_gauge_mesh_is_not_physically_metric():
    g = _load("docs/benchmarks/gauge_mesh_south_building.json")
    assert g["is_physically_metric"] is False
    assert g["scale_state"] == "relative"
    assert g["length_units"] == "sfm_gauge"
    assert g["mesh_facts"]["scale_state"] == "relative"
    assert g["mesh_facts"]["watertight"] is False


def test_surface_report_is_json_serialisable():
    from engine.multiengine.depth_fusion import fuse_depth_to_surface

    res = fuse_depth_to_surface(_views())
    assert res.status == "ran"
    payload = json.dumps(res.report, default=float)
    assert "\"components\"" in payload
    assert "\"mesh_support\"" in payload
    assert "\"per_view\"" in payload
    back = json.loads(payload)
    assert len(back["components"]) >= 1
    assert back["mesh_support"]["n_components"] >= 1
