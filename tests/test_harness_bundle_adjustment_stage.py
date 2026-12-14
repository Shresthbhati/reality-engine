"""Harness BA stage report assembly (scripts/run_multi_engine_real_capture)."""

from __future__ import annotations

import numpy as np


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
