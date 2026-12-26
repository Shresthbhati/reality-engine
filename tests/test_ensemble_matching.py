"""Matching ensemble and region-aware fusion: geometry conventions, failures counted, held points never set weights."""

import numpy as np

from engine.multiengine import ensemble as ens
from engine.multiengine import ensemble_matching as em


def _scene():
    rng = np.random.default_rng(0)
    points = rng.uniform([-2, -2, 4], [2, 2, 9], (200, 3))
    angle = np.radians(8)
    rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
    t = np.array([-1.0, 0.1, 0.05])
    second = points @ rotation.T + t
    camera = (1000.0, 800.0, 500.0, 400.0, 0.0)
    pixels = [c[:, :2] / c[:, 2:] * 800 + [500, 400] for c in (points, second)]
    return rotation, t, camera, np.c_[pixels[0], pixels[1]]


def test_true_correspondences_give_the_reference_pose_and_no_residual():
    rotation, t, camera, matches = _scene()
    origin = (np.eye(3), np.zeros(3))
    scores = em.score_pair({"good": matches, "empty": np.zeros((0, 4))}, origin, (rotation, t), camera, 1000)
    good = scores["good"]
    assert good["inlier_ratio"] == 1.0 and good["median_residual_px"] < 0.01
    assert good["rotation_error_deg"] < 0.1 and good["translation_error_deg"] < 0.5
    assert scores["most_inliers"]["chosen"] == "good"
    assert scores["pooled"]["matches"] == 200
    # no pose is a failure that stays in the score, not a pair that disappears
    assert scores["empty"]["rotation_error_deg"] == 180.0
    assert em.summarise([scores])["empty"]["pose_under_10deg"] == 0.0


def test_wrong_correspondences_are_not_inliers():
    rotation, t, camera, matches = _scene()
    wrong = matches + [0, 0, 0, 40]
    scores = em.score_pair({"wrong": wrong}, (np.eye(3), np.zeros(3)), (rotation, t), camera, 1000)
    assert scores["wrong"]["inlier_ratio"] < 0.2


def test_flow_is_scaled_back_to_photo_pixels_and_inconsistent_flow_is_dropped():
    forward = np.zeros((2, 16, 24))
    forward[0] = 8
    matches = em.flow_matches(forward, -forward, (48, 32), (48, 32))
    assert len(matches) == 4 and np.allclose(matches[:, 2:] - matches[:, :2], [16, 0])
    assert len(em.flow_matches(forward, forward, (48, 32), (48, 32))) == 0


def test_region_weights_pick_the_model_that_is_right_there_using_fit_points_only():
    z = np.linspace(2, 20, 400)
    region = np.repeat([0, 1], 200)
    noise = np.random.default_rng(3).lognormal(0, 0.3, 400)
    aligned = {"zoedepth": np.where(region == 0, z, z * noise), "depth_pro": np.where(region == 1, z, z * noise),
               "dpt_large": z * noise}
    fit, held = np.arange(0, 400, 2), np.arange(1, 400, 2)
    flat = dict.fromkeys(aligned, 1.0)
    fused, best = ens.fuse_by_region(aligned, z, region, fit, held, flat)
    assert best == {0: "zoedepth", 1: "depth_pro"}
    assert ens.abs_rel(fused, z[held]) == 0.0
    spoiled = z.copy()
    spoiled[held] *= 5
    assert ens.fuse_by_region(aligned, spoiled, region, fit, held, flat)[1] == best
