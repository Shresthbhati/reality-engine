"""Deterministic synthetic recovery + negative tests for the canonical bundle
adjustment (engine.core) and its two adapters. All geometry is synthetic, in
arbitrary model units: nothing here is a metric or physical accuracy claim.

Run this file as a script to print the before/after error table.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from engine.core.bundle_adjustment import (  # noqa: E402
    BundleAdjustmentError,
    CoreCameraObservation,
    CoreCameraParams,
    CorePoint3D,
    PinholeIntrinsics,
    build_bundle_problem,
    camera_centre,
    run_bundle_adjustment,
)
from engine.core.rotations import rotation_angle_deg  # noqa: E402
from reconstruction.similarity import umeyama  # noqa: E402
from tests.test_bundle_adjustment import K, _gt_camera, _perturbed, _project_gt, _scene  # noqa: E402


def _errors(cam_Rt, pts, cams_gt, pts_gt):
    """Pose/landmark errors after a 7-DoF (similarity) alignment fitted on
    camera centres + landmarks. The alignment is refitted on the best 80% and
    the landmark error is the median: one bad two-view point must not skew it."""
    cids, pids = sorted(cam_Rt), sorted(pts)
    src = np.array([camera_centre(*cam_Rt[c]) for c in cids] + [pts[p] for p in pids])
    dst = np.array([camera_centre(*cams_gt[c]) for c in cids] + [pts_gt[p] for p in pids])
    s, R, t = umeyama(src, dst)
    d = np.linalg.norm((s * (R @ src.T)).T + t - dst, axis=1)
    keep = d <= np.quantile(d, 0.8) + 1e-12
    s, R, t = umeyama(src[keep], dst[keep])
    aligned = (s * (R @ src.T)).T + t
    d = np.linalg.norm(aligned - dst, axis=1)
    rot = [rotation_angle_deg(cam_Rt[c][0] @ R.T @ cams_gt[c][0].T) for c in cids]
    return {"trans": float(d[:len(cids)].mean()), "rot_deg": float(np.mean(rot)),
            "landmark": float(np.median(d[len(cids):]))}


def _noisy(obs, rng, sigma=0.5):
    return [CoreCameraObservation(o.camera_id, o.point_id, o.u + rng.normal(0, sigma),
                                  o.v + rng.normal(0, sigma), 1.0) for o in obs]


def _case(name):
    rng = np.random.default_rng(11)
    cams_gt, pts_gt, obs = _scene(rng, n_cams=6, n_points=60)
    cams, pts = _perturbed(cams_gt, pts_gt, rng, rot_deg=1.0, trans_frac=0.03)
    k_used = K
    if name != "exact":
        obs = _noisy(obs, rng)
    if name == "outliers_10pct":
        for i in rng.choice(len(obs), len(obs) // 10, replace=False):
            o = obs[i]
            obs[i] = CoreCameraObservation(o.camera_id, o.point_id, o.u + rng.uniform(30, 150), o.v - 60.0, 1.0)
    if name == "missing_50pct":
        obs = [o for o in obs if rng.random() < 0.5]
    if name == "focal_+5pct":
        k_used = PinholeIntrinsics(**{**K.__dict__, "fx": K.fx * 1.05, "fy": K.fy * 1.05})
        cams = {c: CoreCameraParams(c, k_used, p.R, p.t) for c, p in cams.items()}
    return cams_gt, pts_gt, cams, pts, obs, k_used


def _measure(name):
    cams_gt, pts_gt, cams, pts, obs, k_used = _case(name)
    out = run_bundle_adjustment(cams, pts, obs, max_nfev=200)
    ids_c = [c for c in out.cameras if out.cameras[c].optimised] or list(cams)
    ids_p = [p for p in out.points if out.points[p].optimised] or list(pts)
    before = _errors({c: (cams[c].R, cams[c].t) for c in ids_c}, {p: pts[p].position for p in ids_p}, cams_gt, pts_gt)
    after = _errors({c: (out.cameras[c].R, out.cameras[c].t) for c in ids_c},
                    {p: out.points[p].position for p in ids_p}, cams_gt, pts_gt)
    focal_err = abs(k_used.fx - K.fx) / K.fx
    return out, before, after, focal_err


@pytest.mark.parametrize("name,max_rot,max_trans,max_landmark,max_median_px", [
    ("exact", 1e-3, 1e-4, 1e-3, 1e-3),
    ("noise_0.5px", 0.6, 0.06, 0.04, 0.8),
    ("outliers_10pct", 0.4, 0.04, 0.04, 1.0),
    ("missing_50pct", 1.8, 0.2, 0.12, 0.8),
])
def test_synthetic_recovery(name, max_rot, max_trans, max_landmark, max_median_px):
    out, before, after, _ = _measure(name)
    assert out.status == "optimised", out.message
    assert out.final_median_reprojection_px < max_median_px < out.initial_median_reprojection_px
    assert after["rot_deg"] < max_rot
    assert after["trans"] < max_trans
    assert after["landmark"] < max_landmark
    # With half the observations gone (8-16 points per camera) the noise-limited
    # minimum is no better than this mild initialisation; the oracle test below
    # shows that is the data, not the solver.
    if name != "missing_50pct":
        assert after["rot_deg"] < before["rot_deg"] and after["trans"] < before["trans"]


@pytest.mark.parametrize("name", ["noise_0.5px", "outliers_10pct", "missing_50pct"])
def test_perturbed_start_reaches_the_same_minimum_as_a_truth_start(name):
    """With noise the truth is not the optimum; the oracle is the minimum
    reached when starting AT the truth."""
    cams_gt, pts_gt, cams, pts, obs, k = _case(name)
    a = run_bundle_adjustment(cams, pts, obs, max_nfev=500)
    b = run_bundle_adjustment({c: CoreCameraParams(c, k, R, t) for c, (R, t) in cams_gt.items()},
                              {p: CorePoint3D(p, X) for p, X in pts_gt.items()}, obs, max_nfev=500)
    cost = [sum(np.log1p(e * e) for e in o.observations.values()) for o in (a, b)]
    assert cost[0] == pytest.approx(cost[1], rel=1e-3)


def test_wrong_focal_is_not_absorbed_silently():
    out, _, after, _ = _measure("focal_+5pct")
    good, _, good_after, _ = _measure("noise_0.5px")
    assert after["landmark"] > 2 * good_after["landmark"]
    assert out.final_rmse_px > good.final_rmse_px


def _exact(n_cams, n_points, seed=5):
    rng = np.random.default_rng(seed)
    cams_gt, pts_gt, obs = _scene(rng, n_cams=n_cams, n_points=n_points)
    cams = {c: CoreCameraParams(c, K, R, t) for c, (R, t) in cams_gt.items()}
    pts = {p: CorePoint3D(p, X) for p, X in pts_gt.items()}
    return cams_gt, pts_gt, cams, pts, obs


def test_a_trial_step_behind_the_camera_is_never_cheaper():
    """Regression: a behind-camera observation used to contribute a ZERO
    residual, so the solver was rewarded for pushing bad points behind."""
    _, pts_gt, cams, pts, obs = _exact(3, 8)
    prob = build_bundle_problem(cams, pts, obs)
    x = prob["x0"].copy()
    x[prob["pt_start"]:prob["pt_start"] + 3] = (0.0, 0.0, -5.0)
    r = prob["residuals"](x)
    assert not np.isfinite(r).all()


def test_outlier_points_are_not_resolved_by_moving_behind_the_camera():
    """Grossly inconsistent correspondences must not cost the whole solve."""
    rng = np.random.default_rng(2)
    _, _, cams, pts, obs = _exact(4, 30)
    bad = {"p0", "p1", "p2", "p3"}
    obs = [CoreCameraObservation(o.camera_id, o.point_id, float(rng.uniform(0, 640)),
                                 float(rng.uniform(0, 480)), 1.0) if o.point_id in bad else o for o in obs]
    out = run_bundle_adjustment(cams, pts, obs, max_nfev=200)
    assert out.cheirality_violations_final == 0, out.message
    assert out.status == "optimised", out.message
    assert out.final_median_reprojection_px < 0.1


def test_scale_anchor_is_not_a_near_coincident_camera():
    """A near-duplicate frame next to the gauge must not carry the scale gauge:
    its baseline is noise, and rescaling by it wrecks the whole model."""
    rng = np.random.default_rng(13)
    cams_gt, pts_gt, obs = _scene(rng, n_cams=4, n_points=40)
    R0, t0 = cams_gt["c0"]
    R_d, t_d = _gt_camera("cdup", camera_centre(R0, t0) + np.array([1e-5, 0, 0]), [0.0, 0.0, 0.0])
    cams_gt["c0b"] = (R_d, t_d)
    for pid, X in pts_gt.items():
        uv = _project_gt(R_d, t_d, X)
        if uv is not None and 0 <= uv[0] < K.width and 0 <= uv[1] < K.height:
            obs.append(CoreCameraObservation("c0b", pid, uv[0], uv[1], 1.0))
    obs = _noisy(obs, rng)
    cams = {c: CoreCameraParams(c, K, R, t) for c, (R, t) in cams_gt.items()}
    pts = {p: CorePoint3D(p, X) for p, X in pts_gt.items()}
    out = run_bundle_adjustment(cams, pts, obs, max_nfev=200)
    assert out.status == "optimised", out.message
    assert out.gauge["scale_anchor"][1] != "c0b"
    assert abs(out.gauge["scale_normalisation_applied"] - 1.0) < 0.05
    err = _errors({c: (e.R, e.t) for c, e in out.cameras.items()},
                  {p: e.position for p, e in out.points.items() if e.optimised}
                  , cams_gt, pts_gt)
    assert err["trans"] < 0.02


@pytest.mark.parametrize("n_seen", [1, 2])
def test_underconstrained_camera_is_named_not_reported_optimised(n_seen):
    """6 pose unknowns cannot come from fewer than 3 points (2 rows each)."""
    _, _, cams, pts, obs = _exact(4, 30)
    mine = [o for o in obs if o.camera_id == "c3"][:n_seen]
    obs = [o for o in obs if o.camera_id != "c3"] + mine
    out = run_bundle_adjustment(cams, pts, obs)
    assert out.status == "optimised", out.message
    assert not out.cameras["c3"].optimised
    assert np.array_equal(out.cameras["c3"].t, cams["c3"].t)
    assert any(u["camera_id"] == "c3" for u in out.unobservable_cameras)


def test_unknown_gauge_camera_is_refused_not_silently_replaced():
    _, _, cams, pts, obs = _exact(3, 12)
    with pytest.raises(BundleAdjustmentError):
        run_bundle_adjustment(cams, pts, obs, gauge_camera_id="nope")


def test_near_zero_parallax_refuses_and_leaves_geometry_untouched():
    _, _, cams, _, _ = _exact(2, 4)
    far = {f"p{j}": CorePoint3D(f"p{j}", np.array([j * 1.0, 0.0, 1e6])) for j in range(6)}
    obs = [CoreCameraObservation(c, p, 320.0, 240.0) for c in cams for p in far]
    out = run_bundle_adjustment(cams, far, obs)
    assert out.status == "refused"
    assert len(out.parallax_excluded_points) == 6


def test_singular_collinear_landmarks_do_not_crash_or_move_nonphysically():
    """All landmarks on one line: rank-deficient normal equations."""
    cams_gt, _, cams, _, _ = _exact(3, 4)
    pts = {f"p{j}": CorePoint3D(f"p{j}", np.array([-1.0 + 0.25 * j, 0.0, 4.0])) for j in range(9)}
    obs = [CoreCameraObservation(c, p, *_project_gt(*cams_gt[c], pts[p].position)) for c in cams for p in pts]
    out = run_bundle_adjustment(cams, pts, obs)
    assert out.status in ("optimised", "refused", "failed")
    assert all(np.isfinite(e.t).all() for e in out.cameras.values())
    assert out.final_rmse_px <= out.initial_rmse_px + 1e-6


def test_divergent_start_never_returns_worse_geometry():
    rng = np.random.default_rng(17)
    cams_gt, pts_gt, obs = _scene(rng, n_cams=4, n_points=30)
    cams, pts = _perturbed(cams_gt, pts_gt, rng, rot_deg=25.0, trans_frac=0.6)
    out = run_bundle_adjustment(cams, pts, obs, max_nfev=30)
    if out.status == "optimised":
        assert out.final_median_reprojection_px <= out.initial_median_reprojection_px
    else:
        assert all(np.array_equal(out.cameras[c].t, cams[c].t) for c in cams)


@pytest.mark.parametrize("field,value", [("fx", 0.0), ("fy", -1.0), ("cx", float("nan")), ("width", 0)])
def test_invalid_intrinsics_raise_through_the_perception_adapter(field, value):
    """The adapter exports BundleAdjustmentError; it must be what is raised."""
    from perception import bundle_adjustment as pba

    bad = type("K", (), {**K.__dict__, field: value})()
    cams = {c: pba.CameraParams(c, bad, np.eye(3), np.zeros(3)) for c in ("a", "b")}
    with pytest.raises(pba.BundleAdjustmentError):
        pba.run_bundle_adjustment(cams, {}, [])


def test_sfm_adapter_matches_the_canonical_solver():
    from reconstruction.sfm.core_pipeline import BundleAdjustmentOptimizer, CameraModel

    rng = np.random.default_rng(3)
    K0 = PinholeIntrinsics(800.0, 800.0, 320.0, 240.0, 640, 480)
    pts = rng.uniform([-1, -1, 4], [1, 1, 6], size=(20, 3))
    poses = [(np.eye(3), np.zeros(3)), (np.eye(3), np.array([-0.8, 0.0, 0.0]))]
    obs = [(c, j, np.array([K0.fx, K0.fy]) * (R @ X + t)[:2] / (R @ X + t)[2] + [K0.cx, K0.cy])
           for c, (R, t) in enumerate(poses) for j, X in enumerate(pts)]
    _, out_pts, diag = BundleAdjustmentOptimizer.optimize(
        poses, pts + rng.normal(0, 0.05, pts.shape), obs, CameraModel(800, 800, 320, 240, 640, 480))
    assert diag.converged and diag.final_rmse_px < 0.01
    assert np.abs(out_pts - pts).max() < 1e-3


if __name__ == "__main__":
    print(f"{'case':16} {'status':9} {'rmse_px':>15} {'rot_deg':>17} {'trans':>17} {'landmark':>17} "
          f"{'focal':>6} {'nfev':>4} {'sec':>6}")
    for n in ("exact", "noise_0.5px", "outliers_10pct", "missing_50pct", "focal_+5pct"):
        o, b, a, f = _measure(n)
        print(f"{n:16} {o.status:9} {o.initial_rmse_px:6.2f}->{o.final_rmse_px:6.2f} "
              f"{b['rot_deg']:7.3f}->{a['rot_deg']:7.4f} {b['trans']:7.4f}->{a['trans']:7.4f} "
              f"{b['landmark']:7.4f}->{a['landmark']:7.4f} {f:6.1%} {o.nfev:4d} {o.seconds:6.3f}")
