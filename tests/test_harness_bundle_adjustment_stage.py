"""Harness BA stage report assembly (scripts/run_multi_engine_real_capture)."""

from __future__ import annotations

import numpy as np


def test_harness_machine_metadata_is_measured_not_estimated():
    """The harness report carries the machine/model metadata and the process
    memory it actually measured; an unmeasurable value is None, never a guess."""
    from scripts.run_multi_engine_real_capture import _process_memory_mb, _total_ram_mb

    mem = _process_memory_mb()
    assert set(mem) == {"rss_mb", "peak_rss_mb"}
    for value in mem.values():
        assert value is None or value > 0
    ram = _total_ram_mb()
    assert ram is None or ram > 0
    if mem["rss_mb"] is not None and mem["peak_rss_mb"] is not None:
        assert mem["peak_rss_mb"] >= mem["rss_mb"]


def test_harness_bundle_adjustment_stage_report_assembly():
    """The South Building harness stage must assemble its report from the
    perception adapter's result fields without crashing (regression: it
    read a core-only field name and died at assembly), and must label
    tree-propagated centres as initialisation, never as optimised centres.
    """
    from scripts.run_multi_engine_real_capture import _bundle_adjustment_stage

    images = ["img0.jpg", "img1.jpg", "img2.jpg"]
    centres = {"img0.jpg": np.array([-1.0, 0, 0]), "img1.jpg": np.array([0.0, 0, 0]),
               "img2.jpg": np.array([1.0, 0, 0])}
    intrinsics = {name: {"fx": 800.0, "fy": 800.0, "cx": 320.0, "cy": 240.0, "width": 640, "height": 480}
                  for name in images}
    points = [np.array([x, y, 4.0]) for x in (-1.0, 0.0, 1.0) for y in (-0.5, 0.5)]

    def proj(img, X):
        rel = X - centres[img]
        return [800.0 * rel[0] / rel[2] + 320.0, 800.0 * rel[1] / rel[2] + 240.0]

    rows = []
    for a, b in (("img0.jpg", "img1.jpg"), ("img1.jpg", "img2.jpg"), ("img0.jpg", "img2.jpg")):
        rows.append({
            "a": a, "b": b, "inliers": 100,
            "inlier_points_a": [proj(a, X) for X in points],
            "inlier_points_b": [proj(b, X) for X in points],
            "relative_pose": {"R": np.eye(3).tolist(), "t_unit": [-1.0, 0.0, 0.0]},  # x_b ~ x_a + t, cameras left->right
        })
    pose_graph = {
        "rotations": {img: np.eye(3).tolist() for img in images},
        "centres": {},
        "rejected_edges": [],
    }
    out = _bundle_adjustment_stage(images, rows, intrinsics, pose_graph, None)
    assert out["status"] == "optimised", out.get("message") or out.get("reason")
    for key in ("initial_median_reprojection_px", "final_median_reprojection_px", "final_rmse_px",
                "inlier_count", "outlier_count", "centre_initialisation",
                "score_vs_reference_before_ba", "score_vs_reference_after_ba"):
        assert key in out, key
    assert "not optimised" in out["centre_initialisation"]
    assert "NOT optimised" in out["score_vs_reference_before_ba"].get("centres_source", "")


def test_harness_ba_excludes_pairs_crossing_contradicted_bridge_cut():
    """Pairs crossing a contradicted bridge's cut must not form tracks or
    centre-propagation edges (regression: the wider pair set let BA link
    the second sequence on bogus cross tracks)."""
    from scripts.run_multi_engine_real_capture import _bundle_adjustment_stage

    images = ["img0.jpg", "img1.jpg", "img2.jpg"]
    centres = {"img0.jpg": np.array([-1.0, 0, 0]), "img1.jpg": np.array([0.0, 0, 0]),
               "img2.jpg": np.array([1.0, 0, 0])}
    intrinsics = {name: {"fx": 800.0, "fy": 800.0, "cx": 320.0, "cy": 240.0, "width": 640, "height": 480}
                  for name in images}
    points = [np.array([x, y, 4.0]) for x in (-1.0, 0.0, 1.0) for y in (-0.5, 0.5)]

    def proj(img, X):
        rel = X - centres[img]
        return [800.0 * rel[0] / rel[2] + 320.0, 800.0 * rel[1] / rel[2] + 240.0]

    rows = []
    for a, b in (("img0.jpg", "img1.jpg"), ("img1.jpg", "img2.jpg"), ("img0.jpg", "img2.jpg")):
        rows.append({
            "a": a, "b": b, "inliers": 100,
            "inlier_points_a": [proj(a, X) for X in points],
            "inlier_points_b": [proj(b, X) for X in points],
            "relative_pose": {"R": np.eye(3).tolist(), "t_unit": [-1.0, 0.0, 0.0]},
        })
    pose_graph = {
        "rotations": {img: np.eye(3).tolist() for img in images},
        "centres": {},
        "rejected_edges": [],
    }
    bc = {"status": "contradicted_bridges",
          "bridges": [{"a": "img0.jpg", "b": "img1.jpg", "status": "contradicted",
                       "side": ["img0.jpg"]}]}
    out = _bundle_adjustment_stage(images, rows, intrinsics, pose_graph, None, bc)
    assert out["status"] == "optimised", out.get("message") or out.get("reason")
    assert out["bridge_cuts_excluded"] == [
        {"a": "img0.jpg", "b": "img1.jpg", "status": "contradicted", "side": ["img0.jpg"]}]
    assert out["bridge_excluded_pairs"] == [["img0.jpg", "img1.jpg"], ["img0.jpg", "img2.jpg"]]
    # Track-level evidence is reported alongside: only 6 cross correspondences
    # here, below the corroboration floor, so the verdict stays insufficient.
    assert out["bridge_track_evidence"][0]["track_status"] == "insufficient_evidence"
    assert out["bridge_track_evidence"][0]["rotation_status"] == "contradicted"


def _bridge_scene(candidate_angle_deg):
    """Two clusters {a,b} and {c,d} linked by sole bridge b-c, plus one extra
    cross pair a-c whose measured rotation either agrees with the bridge
    placement (candidate_angle_deg=None-ish 0) or is rotated away from it."""
    from engine.core.rotations import rotation_exp
    from scripts.run_multi_engine_real_capture import _bridge_corroboration

    Rw = {"a.jpg": rotation_exp(np.array([0.0, 0.0, 0.0])),
          "b.jpg": rotation_exp(np.array([0.0, 0.10, 0.0])),
          "c.jpg": rotation_exp(np.array([0.0, 0.22, 0.0])),
          "d.jpg": rotation_exp(np.array([0.0, 0.30, 0.0]))}

    def rel(x, y):
        return (Rw[y] @ Rw[x].T).tolist()

    pairs = [
        {"a": "a.jpg", "b": "b.jpg", "R": rel("a.jpg", "b.jpg"), "inliers": 100},
        {"a": "b.jpg", "b": "c.jpg", "R": rel("b.jpg", "c.jpg"), "inliers": 52},   # the bridge
        {"a": "c.jpg", "b": "d.jpg", "R": rel("c.jpg", "d.jpg"), "inliers": 100},
    ]
    rejected = []
    if candidate_angle_deg is not None:
        R_ac = rotation_exp(np.array([0.0, candidate_angle_deg, 0.0])) @ (Rw["c.jpg"] @ Rw["a.jpg"].T)
        pairs.append({"a": "a.jpg", "b": "c.jpg", "R": R_ac.tolist(), "inliers": 80})
        # The candidate was measured but not accepted into the pose graph
        # (rejected), which is exactly the corroboration evidence pool.
        rejected = [{"a": "a.jpg", "b": "c.jpg"}]
    pose_graph = {
        "rotations": {k: v.tolist() for k, v in Rw.items()},
        "bridges": [{"a": "b.jpg", "b": "c.jpg"}],
        "rejected_edges": rejected,
    }
    return _bridge_corroboration(pose_graph, pairs)


def test_bridge_corroboration_sole_bridge_is_unverified():
    out = _bridge_scene(None)
    assert out["status"] == "unverified_bridges"
    assert out["bridges"][0]["status"] == "sole_bridge_unverified"


def test_bridge_corroboration_agreeing_candidate_verifies():
    import math

    out = _bridge_scene(math.radians(1.0))
    assert out["status"] == "verified"
    assert out["bridges"][0]["status"] == "corroborated"
    assert len(out["bridges"][0]["corroborators"]) == 1


def test_bridge_corroboration_disagreeing_candidate_contradicts():
    import math

    out = _bridge_scene(math.radians(120.0))
    assert out["status"] == "contradicted_bridges"
    assert out["bridges"][0]["status"] == "contradicted"


# --- track-level bridge evidence (_bridge_track_scores) --------------------
#
# Rotation residuals say whether cross pairs agree with the bridge-implied
# placement rotationally; track-level scoring triangulates independent
# cross-pair correspondences under that placement and checks cheirality +
# reprojection. The bridge pair itself never counts as its own evidence.

def _track_scene(cross_mode):
    """Cameras img0|img1,img2 with cut side={img0}; bridge pair img0-img1 and
    one independent cross pair img0-img2 (36 correspondences unless trimmed).
    cross_mode: 'consistent' | 'shuffled' | 'sparse' | 'absent'."""
    from scripts.run_multi_engine_real_capture import _bridge_track_scores

    centres_w = {"img0.jpg": np.array([-1.0, 0, 0]), "img1.jpg": np.array([0.0, 0, 0]),
                 "img2.jpg": np.array([1.0, 0, 0])}
    intr = {n: {"fx": 800.0, "fy": 800.0, "cx": 320.0, "cy": 240.0, "width": 640, "height": 480}
            for n in centres_w}
    poses = {n: (np.eye(3), -centres_w[n]) for n in centres_w}
    pts3d = [np.array([x, y, 4.0]) for x in np.linspace(-1.5, 1.5, 6)
             for y in np.linspace(-1, 1, 6)]

    def proj(img, X):
        rel = X - centres_w[img]
        return [800.0 * rel[0] / rel[2] + 320.0, 800.0 * rel[1] / rel[2] + 240.0]

    def row(a, b, pb=None, limit=None):
        pa = [proj(a, X) for X in pts3d]
        pb = [proj(b, X) for X in pts3d] if pb is None else pb
        if limit:
            pa, pb = pa[:limit], pb[:limit]
        return {"a": a, "b": b, "inlier_points_a": pa, "inlier_points_b": pb}

    rows = [row("img0.jpg", "img1.jpg")]  # the bridge pair itself
    if cross_mode == "consistent":
        rows.append(row("img0.jpg", "img2.jpg"))
    elif cross_mode == "shuffled":
        rows.append(row("img0.jpg", "img2.jpg",
                        pb=[proj("img2.jpg", X) for X in reversed(pts3d)]))
    elif cross_mode == "sparse":
        rows.append(row("img0.jpg", "img2.jpg", limit=5))
    cuts = [{"a": "img0.jpg", "b": "img1.jpg", "status": "contradicted", "side": ["img0.jpg"]}]
    return _bridge_track_scores(cuts, rows, poses, intr)[0]


def test_bridge_track_evidence_consistent_cross_pair_corroborates():
    out = _track_scene("consistent")
    assert out["track_status"] == "track_corroborated"
    cross = [p for p in out["pairs"] if p["role"] == "cross"]
    assert cross and cross[0]["n_triangulated"] >= 30
    assert cross[0]["median_reprojection_px"] <= 2.0


def test_bridge_track_evidence_shuffled_cross_pair_contradicts():
    out = _track_scene("shuffled")
    assert out["track_status"] == "track_contradicted"
    cross = [p for p in out["pairs"] if p["role"] == "cross"]
    assert cross and cross[0]["median_reprojection_px"] > 5.0


def test_bridge_track_evidence_sparse_or_absent_is_insufficient():
    assert _track_scene("sparse")["track_status"] == "insufficient_evidence"
    assert _track_scene("absent")["track_status"] == "insufficient_evidence"
