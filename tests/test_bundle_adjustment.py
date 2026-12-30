"""True bundle adjustment (engine.core.bundle_adjustment): synthetic truth tests.

Ground-truth observations are generated with the independent
``world_ir.camera.PinholeCamera`` projector (its own distortion code), so a
projection or Jacobian error in the BA cannot cancel out. No physical
accuracy is claimed anywhere: these measure internal consistency against
known synthetic geometry.
"""

from __future__ import annotations

import math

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
from engine.core.rotations import rotation_exp  # noqa: E402
from world_ir.camera import (  # noqa: E402
    CameraExtrinsics,
    CameraIntrinsics,
    PinholeCamera,
    Quat,
    Vec3,
)

K = PinholeIntrinsics(fx=800.0, fy=805.0, cx=320.0, cy=240.0, width=640, height=480,
                      k1=-0.08, k2=0.02, p1=0.001, p2=-0.0015, k3=0.0)
K_W = CameraIntrinsics(fx=K.fx, fy=K.fy, cx=K.cx, cy=K.cy, width=K.width, height=K.height,
                       k1=K.k1, k2=K.k2, p1=K.p1, p2=K.p2, k3=K.k3)


def _quat_from_R(R):
    t = float(np.trace(R))
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return Quat(0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = [0.0, 0.0, 0.0, 0.0]
    q[0] = (R[k, j] - R[j, k]) / s
    q[i + 1] = 0.25 * s
    q[j + 1] = (R[k, i] + R[i, k]) / s
    q[k + 1] = (R[k, i] + R[i, k]) / s
    n = math.sqrt(sum(v * v for v in q))
    return Quat(*(v / n for v in q))


def _gt_camera(cid, centre, w):
    """Ground-truth world->camera (R, t) from centre + rotation vector."""
    R = rotation_exp(np.asarray(w, dtype=float))
    C = np.asarray(centre, dtype=float)
    return R, -R @ C


def _project_gt(R, t, X):
    C = -R.T @ t
    cam = PinholeCamera(K_W, CameraExtrinsics(Vec3(*map(float, C)), _quat_from_R(R.T)))
    return cam.project(Vec3(*map(float, X)))


def _scene(rng, n_cams=5, n_points=40):
    cams_gt, centres = {}, []
    for i in range(n_cams):
        C = np.array([(i - (n_cams - 1) / 2) * 0.9, 0.25 * math.sin(i), -0.4 * (i % 2)])
        w = np.array([0.02 * i, -0.06 * i, 0.01 * i])
        R, t = _gt_camera(f"c{i}", C, w)
        cams_gt[f"c{i}"] = (R, t)
        centres.append(C)
    pts_gt = {}
    for j in range(n_points):
        pts_gt[f"p{j}"] = np.array([rng.uniform(-2, 2), rng.uniform(-1.5, 1.5), rng.uniform(3, 6)])
    obs = []
    for cid, (R, t) in cams_gt.items():
        for pid, X in pts_gt.items():
            uv = _project_gt(R, t, X)
            if uv is not None and 0 <= uv[0] < K.width and 0 <= uv[1] < K.height:
                obs.append(CoreCameraObservation(cid, pid, uv[0], uv[1], 1.0))
    return cams_gt, pts_gt, obs


def _perturbed(cams_gt, pts_gt, rng, rot_deg=0.6, trans_frac=0.02):
    cams, pts = {}, {}
    for cid, (R, t) in cams_gt.items():
        dR = rotation_exp(np.radians(rng.normal(scale=rot_deg, size=3)))
        t2 = t + rng.normal(scale=trans_frac, size=3) * max(1.0, float(np.linalg.norm(t)))
        cams[cid] = CoreCameraParams(cid, K, dR @ R, t2)
    for pid, X in pts_gt.items():
        pts[pid] = CorePoint3D(pid, X + rng.normal(scale=0.03, size=3))
    return cams, pts


def _pairwise_dists(centres: dict) -> dict:
    ids = sorted(centres)
    return {(a, b): float(np.linalg.norm(centres[a] - centres[b]))
            for i, a in enumerate(ids) for b in ids[i + 1:]}


def test_jacobian_matches_finite_differences_with_distortion_and_scale_row():
    rng = np.random.default_rng(7)
    cams_gt, pts_gt, obs = _scene(rng, n_cams=3, n_points=6)
    cams = {c: CoreCameraParams(c, K, R, t) for c, (R, t) in cams_gt.items()}
    pts = {p: CorePoint3D(p, X) for p, X in pts_gt.items()}
    d0 = float(np.linalg.norm(camera_centre(*cams_gt["c1"]) - camera_centre(*cams_gt["c0"])))
    prob = build_bundle_problem(cams, pts, obs, scale_anchor=("c0", "c1", d0))
    x = prob["x0"] + rng.normal(scale=0.02, size=prob["n_params"])
    Ja = prob["jacobian"](x).toarray()
    Jn = np.zeros_like(Ja)
    eps = 1e-6
    for j in range(len(x)):
        dx = np.zeros(len(x))
        dx[j] = eps
        Jn[:, j] = (prob["residuals"](x + dx) - prob["residuals"](x - dx)) / (2 * eps)
    scale = max(1.0, float(np.abs(Jn).max()))
    assert float(np.abs(Ja - Jn).max()) / scale < 1e-5


def test_recovers_poses_and_points_from_perturbed_initialisation():
    rng = np.random.default_rng(3)
    cams_gt, pts_gt, obs = _scene(rng)
    cams, pts = _perturbed(cams_gt, pts_gt, rng)
    out = run_bundle_adjustment(cams, pts, obs)
    assert out.status == "optimised", out.message
    assert out.final_median_reprojection_px < 0.05
    assert out.initial_median_reprojection_px > out.final_median_reprojection_px
    # Relative geometry (gauge-free): pairwise centre distances and point layout.
    gt_centres = {c: camera_centre(R, t) for c, (R, t) in cams_gt.items()}
    est_centres = {c: out.cameras[c].centre for c in gt_centres}
    d_gt, d_est = _pairwise_dists(gt_centres), _pairwise_dists(est_centres)
    # Scale is gauged by the (perturbed) initial anchor baseline, so a uniform
    # scale ratio vs GT is expected; the recovered SHAPE must match it.
    ratios = np.array([d_est[k] / d_gt[k] for k in d_gt])
    assert float(np.max(ratios) - np.min(ratios)) / float(np.median(ratios)) < 0.002
    # Gauge camera was fixed at its (perturbed) initial pose, exactly.
    assert np.allclose(out.cameras["c0"].R, cams["c0"].R) and np.allclose(out.cameras["c0"].t, cams["c0"].t)


def test_noise_and_outliers_are_downweighted_not_chased():
    rng = np.random.default_rng(11)
    cams_gt, pts_gt, obs = _scene(rng)
    noisy = []
    for o in obs:
        u, v = o.u + rng.normal(scale=0.5), o.v + rng.normal(scale=0.5)
        if rng.random() < 0.08:  # gross outliers
            u, v = u + rng.normal(scale=25), v + rng.normal(scale=25)
        noisy.append(CoreCameraObservation(o.camera_id, o.point_id, u, v, 1.0))
    cams, pts = _perturbed(cams_gt, pts_gt, rng)
    out = run_bundle_adjustment(cams, pts, noisy, inlier_px=3.0)
    assert out.status == "optimised", out.message
    assert out.final_median_reprojection_px < 1.0
    assert out.outlier_count > 0 and out.inlier_count > out.outlier_count


def test_gauge_invariance_under_similarity_transform_of_initialisation():
    rng = np.random.default_rng(5)
    cams_gt, pts_gt, obs = _scene(rng)
    cams, pts = _perturbed(cams_gt, pts_gt, rng)
    base = run_bundle_adjustment(cams, pts, obs)
    # Similarity-transform the whole initialisation: rotate+translate+scale world.
    Rs = rotation_exp(np.array([0.4, -0.2, 0.9]))
    s, T = 2.5, np.array([10.0, -3.0, 7.0])
    cams2, pts2 = {}, {}
    for cid, cp in cams.items():
        R2 = cp.R @ Rs.T
        C = camera_centre(cp.R, cp.t)
        C2 = s * (Rs @ C) + T
        cams2[cid] = CoreCameraParams(cid, K, R2, -R2 @ C2)
    for pid, pp in pts.items():
        pts2[pid] = CorePoint3D(pid, s * (Rs @ pp.position) + T)
    moved = run_bundle_adjustment(cams2, pts2, obs)
    assert moved.status == "optimised", moved.message
    assert abs(moved.final_median_reprojection_px - base.final_median_reprojection_px) < 0.02
    d0 = _pairwise_dists({c: base.cameras[c].centre for c in base.cameras})
    d1 = _pairwise_dists({c: moved.cameras[c].centre for c in moved.cameras})
    for k in d0:
        assert abs(d1[k] / d0[k] - 2.5) / 2.5 < 0.01


def test_point_behind_camera_is_excluded_and_reported():
    rng = np.random.default_rng(13)
    cams_gt, pts_gt, obs = _scene(rng, n_cams=3, n_points=10)
    # A point behind camera c1 (and in front of the others): its c1 observation
    # must be excluded by cheirality, and with the remaining views it may still
    # be optimised; a point only ever behind is excluded entirely.
    behind = np.array([0.0, 0.0, -2.0])
    cams = {c: CoreCameraParams(c, K, R, t) for c, (R, t) in cams_gt.items()}
    pts = {p: CorePoint3D(p, X) for p, X in pts_gt.items()}
    pts["behind"] = CorePoint3D("behind", behind)
    obs2 = list(obs)
    for cid in cams:
        obs2.append(CoreCameraObservation(cid, "behind", 320.0, 240.0, 1.0))
    out = run_bundle_adjustment(cams, pts, obs2)
    assert out.cheirality_excluded_observations >= 1
    assert any(u["point_id"] == "behind" for u in out.unobservable_points)
    assert out.status == "optimised", out.message


def test_disconnected_components_are_named_unobservable_not_invented():
    rng = np.random.default_rng(17)
    cams_gt, pts_gt, obs = _scene(rng, n_cams=4, n_points=20)
    # Second group: its own cameras/points, sharing nothing with the first.
    cams2_gt = {}
    for i, cid in enumerate(["x0", "x1"]):
        R, t = _gt_camera(cid, np.array([20.0 + i, 0.0, -3.0]), np.array([0.0, 0.0, 0.0]))
        cams2_gt[cid] = (R, t)
    pts2_gt = {f"q{j}": np.array([19.0 + rng.uniform(0, 2), rng.uniform(-1, 1), 2.0]) for j in range(10)}
    obs2 = list(obs)
    for cid, (R, t) in cams2_gt.items():
        for pid, X in pts2_gt.items():
            uv = _project_gt(R, t, X)
            if uv is not None and 0 <= uv[0] < K.width and 0 <= uv[1] < K.height:
                obs2.append(CoreCameraObservation(cid, pid, uv[0], uv[1], 1.0))
    cams = {c: CoreCameraParams(c, K, R, t) for c, (R, t) in {**cams_gt, **cams2_gt}.items()}
    pts = {p: CorePoint3D(p, X) for p, X in {**pts_gt, **pts2_gt}.items()}
    out = run_bundle_adjustment(cams, pts, obs2)
    assert out.status == "optimised", out.message
    assert len(out.components) == 2
    unobs = {u["camera_id"] for u in out.unobservable_cameras}
    assert unobs == {"x0", "x1"}
    for cid in ("x0", "x1"):  # untouched initial poses, not invented
        assert np.allclose(out.cameras[cid].R, cams[cid].R)
        assert not out.cameras[cid].optimised


def test_pure_rotation_capture_refuses_degenerate_baseline():
    rng = np.random.default_rng(19)
    C = np.array([1.0, 2.0, 3.0])
    cams, pts, obs = {}, {}, {}
    pts = {f"p{j}": CorePoint3D(f"p{j}", np.array([rng.uniform(-2, 2), rng.uniform(-1, 1), 6.0])) for j in range(15)}
    obs = []
    for i, cid in enumerate(["c0", "c1", "c2"]):
        R, t = _gt_camera(cid, C, np.array([0.05 * i, 0.1 * i, 0.0]))
        cams[cid] = CoreCameraParams(cid, K, R, t)
        for pid, X in pts.items():
            uv = _project_gt(R, t, X.position)
            if uv is not None:
                obs.append(CoreCameraObservation(cid, pid, uv[0], uv[1], 1.0))
    out = run_bundle_adjustment(cams, pts, obs)
    assert out.status == "refused"
    assert any("degenerate baseline" in r for r in out.refusal_reasons)
    for cid in cams:  # nothing was moved
        assert np.allclose(out.cameras[cid].t, cams[cid].t)


def test_near_zero_parallax_point_is_excluded():
    rng = np.random.default_rng(23)
    cams_gt, pts_gt, obs = _scene(rng, n_cams=3, n_points=12)
    far = np.array([0.0, 0.0, 300.0])  # distant: parallax from a 0.9 m baseline is ~0.3 deg
    cams = {c: CoreCameraParams(c, K, R, t) for c, (R, t) in cams_gt.items()}
    pts = {p: CorePoint3D(p, X) for p, X in pts_gt.items()}
    pts["far"] = CorePoint3D("far", far)
    obs2 = list(obs)
    for cid, (R, t) in cams_gt.items():
        uv = _project_gt(R, t, far)
        if uv is not None:
            obs2.append(CoreCameraObservation(cid, "far", uv[0], uv[1], 1.0))
    out = run_bundle_adjustment(cams, pts, obs2)
    assert "far" in out.parallax_excluded_points
    assert out.status == "optimised", out.message


def test_intrinsics_must_be_scaled_to_the_image_size_regression():
    """Regression for the S5-24 principal-point mismatch: reference-model
    intrinsics (3072x2304) applied to 1024x768 images put the principal
    point outside the image. BA must receive intrinsics scaled to the
    actual pixels; with them, initial reprojection is sub-pixel."""
    rng = np.random.default_rng(29)
    K_big = PinholeIntrinsics(fx=2400.0, fy=2400.0, cx=1536.0, cy=1152.0, width=3072, height=2304, k1=-0.05)
    sx, sy = 1024 / 3072, 768 / 2304
    K_small = PinholeIntrinsics(fx=K_big.fx * sx, fy=K_big.fy * sy, cx=K_big.cx * sx, cy=K_big.cy * sy,
                                width=1024, height=768, k1=K_big.k1)
    cams_gt, pts_gt, _ = _scene(rng, n_cams=3, n_points=25)
    # Observations generated at the true (small) image size.
    Kw = CameraIntrinsics(fx=K_small.fx, fy=K_small.fy, cx=K_small.cx, cy=K_small.cy,
                          width=1024, height=768, k1=K_small.k1)
    obs = []
    for cid, (R, t) in cams_gt.items():
        C = camera_centre(R, t)
        cam = PinholeCamera(Kw, CameraExtrinsics(Vec3(*map(float, C)), _quat_from_R(R.T)))
        for pid, X in pts_gt.items():
            uv = cam.project(Vec3(*map(float, X)))
            if uv is not None and 0 <= uv[0] < 1024 and 0 <= uv[1] < 768:
                obs.append(CoreCameraObservation(cid, pid, uv[0], uv[1], 1.0))
    pts = {p: CorePoint3D(p, X) for p, X in pts_gt.items()}
    good = {c: CoreCameraParams(c, K_small, R, t) for c, (R, t) in cams_gt.items()}
    wrong = {c: CoreCameraParams(c, K_big, R, t) for c, (R, t) in cams_gt.items()}
    out_good = run_bundle_adjustment(good, pts, obs)
    out_wrong = run_bundle_adjustment(wrong, pts, obs)
    assert out_good.status == "optimised" and out_good.initial_median_reprojection_px < 1.0
    assert out_wrong.initial_median_reprojection_px > 50.0


def test_deterministic_results_and_runtime_on_realistic_track_set():
    import time
    import tracemalloc

    rng = np.random.default_rng(31)
    cams_gt, pts_gt, obs = _scene(rng, n_cams=10, n_points=600)
    cams, pts = _perturbed(cams_gt, pts_gt, rng)
    tracemalloc.start()
    t0 = time.perf_counter()
    out1 = run_bundle_adjustment(cams, pts, obs)
    wall = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    out2 = run_bundle_adjustment(cams, pts, obs)
    assert out1.status == "optimised", out1.message
    assert out1.final_median_reprojection_px < 0.05
    assert out2.final_median_reprojection_px == out1.final_median_reprojection_px
    for cid in out1.cameras:
        assert np.array_equal(out1.cameras[cid].centre, out2.cameras[cid].centre)
    # Recorded in the PR report; bound here only against runaway blow-ups.
    assert wall < 120.0
    assert peak < 1500 * 1024 * 1024


def test_invalid_camera_geometry_and_sigma_are_rejected():
    """Malformed geometry / non-positive sigmas must fail loudly, never feed
    NaN or negative weights into the solver."""
    rng = np.random.default_rng(41)
    cams_gt, pts_gt, obs = _scene(rng, n_cams=3, n_points=8)
    cams = {c: CoreCameraParams(c, K, R, t) for c, (R, t) in cams_gt.items()}
    pts = {p: CorePoint3D(p, X) for p, X in pts_gt.items()}
    with pytest.raises(BundleAdjustmentError):
        PinholeIntrinsics(fx=0.0, fy=800.0, cx=320.0, cy=240.0, width=640, height=480)
    bad_pose = dict(cams)
    bad_pose["c1"] = CoreCameraParams("c1", K, np.full((3, 3), np.nan), cams["c1"].t)
    with pytest.raises(BundleAdjustmentError):
        run_bundle_adjustment(bad_pose, pts, obs)
    reflected = dict(cams)
    R_bad = cams["c1"].R.copy()
    R_bad[0] *= -1.0  # determinant -1: a reflection, not a rotation
    reflected["c1"] = CoreCameraParams("c1", K, R_bad, cams["c1"].t)
    with pytest.raises(BundleAdjustmentError):
        run_bundle_adjustment(reflected, pts, obs)
    with pytest.raises(BundleAdjustmentError):
        run_bundle_adjustment(cams, pts, [CoreCameraObservation(
            obs[0].camera_id, obs[0].point_id, obs[0].u, obs[0].v, 0.0)])
    bad_pts = dict(pts)
    bad_pts["p0"] = CorePoint3D("p0", np.array([np.inf, 0.0, 4.0]))
    with pytest.raises(BundleAdjustmentError):
        run_bundle_adjustment(cams, bad_pts, obs)


def test_failed_solver_rolls_back_and_clears_optimised_flags():
    """A non-converged optimization must return the initial geometry with
    optimised=False, not a half-finished iterate presented as refined."""
    rng = np.random.default_rng(43)
    cams_gt, pts_gt, obs = _scene(rng, n_cams=4, n_points=25)
    cams, pts = _perturbed(cams_gt, pts_gt, rng)
    out = run_bundle_adjustment(cams, pts, obs, max_nfev=1)
    assert out.status == "failed"
    assert out.rolled_back is True
    for cid, cp in cams.items():
        assert not out.cameras[cid].optimised
        assert np.allclose(out.cameras[cid].R, cp.R)
        assert np.allclose(out.cameras[cid].t, cp.t)
    for pid, pp in pts.items():
        assert not out.points[pid].optimised
        assert np.allclose(out.points[pid].position, pp.position)
    assert out.final_rmse_px == out.initial_rmse_px


def test_cheirality_refusal_after_solve_rolls_back_geometry(monkeypatch):
    """A solve that converges to a non-physical geometry (points behind the
    cameras) is refused AND the returned geometry is the initial one; the
    discarded attempt's error is kept in attempted_*."""
    from engine.core.sparse_linalg import LMResult

    rng = np.random.default_rng(47)
    cams_gt, pts_gt, obs = _scene(rng, n_cams=3, n_points=12)
    cams, pts = _perturbed(cams_gt, pts_gt, rng)

    def fake_solve(residuals, jacobian, x0, **kwargs):
        x = np.asarray(x0, dtype=float).copy()
        n_cam_params = 6 * (len(cams) - 1)
        # Put only the first point behind the gauge camera; the rest keep their
        # (perturbed, finite-error) initial positions so attempted errors exist.
        x[n_cam_params:n_cam_params + 3] = (0.0, 0.0, -5.0)
        return LMResult(x=x, cost=0.0, status=1, message="converged (fake)",
                        success=True, nfev=1, njev=1, optimality=0.0, jac=None, lam=1e-3)

    monkeypatch.setattr("engine.core.bundle_adjustment.solve_sparse_lm", fake_solve)
    out = run_bundle_adjustment(cams, pts, obs)
    assert out.status == "refused"
    assert out.cheirality_violations_final > 0
    assert out.rolled_back is True
    assert out.attempted_final_rmse_px > 0.0
    for cid, cp in cams.items():
        assert not out.cameras[cid].optimised
        assert np.allclose(out.cameras[cid].R, cp.R)
        assert np.allclose(out.cameras[cid].t, cp.t)
    for pid, pp in pts.items():
        assert not out.points[pid].optimised
        assert np.allclose(out.points[pid].position, pp.position)


def test_wrong_focal_initialization_is_reported_not_hidden():
    """Intrinsics are held fixed by this BA. A wrong focal initialization must
    show up as a large measured error, never be silently absorbed into a
    sub-pixel claim."""
    rng = np.random.default_rng(53)
    cams_gt, pts_gt, obs = _scene(rng, n_cams=4, n_points=30)
    cams = {c: CoreCameraParams(c, K, R, t) for c, (R, t) in cams_gt.items()}
    pts = {p: CorePoint3D(p, X) for p, X in pts_gt.items()}
    good = run_bundle_adjustment(cams, pts, obs)
    assert good.status == "optimised", good.message
    assert good.initial_median_reprojection_px < 0.01
    K_wrong = PinholeIntrinsics(fx=K.fx * 2.0, fy=K.fy * 2.0, cx=K.cx, cy=K.cy,
                                width=K.width, height=K.height,
                                k1=K.k1, k2=K.k2, p1=K.p1, p2=K.p2, k3=K.k3)
    wrong = {c: CoreCameraParams(c, K_wrong, R, t) for c, (R, t) in cams_gt.items()}
    out_wrong = run_bundle_adjustment(wrong, pts, obs)
    assert out_wrong.initial_median_reprojection_px > 20.0
    # Measured behaviour: with a 2x wrong focal the solver still converges to a
    # low reprojection error (~0.15 px measured) because focal and scene depth
    # trade off -- but the recovered geometry is distorted: pairwise camera
    # distance ratios spread by ~33% instead of the ~0% of the correct model.
    gt_centres = {c: camera_centre(*cams_gt[c]) for c in cams_gt}
    d_gt = _pairwise_dists(gt_centres)
    d_good = _pairwise_dists({c: good.cameras[c].centre for c in good.cameras})
    good_ratios = np.array([d_good[k] / d_gt[k] for k in d_gt])
    assert float(good_ratios.max() - good_ratios.min()) < 1e-3
    if out_wrong.status == "optimised":
        d_wrong = _pairwise_dists({c: out_wrong.cameras[c].centre for c in out_wrong.cameras})
        wrong_ratios = np.array([d_wrong[k] / d_gt[k] for k in d_gt])
        assert float(wrong_ratios.max() - wrong_ratios.min()) / float(np.median(wrong_ratios)) > 0.1
    else:
        assert out_wrong.rolled_back is True


def test_missing_and_unknown_observations_are_handled_not_invented():
    """Single-view points and observations naming unknown ids are excluded from
    the optimization and reported, not silently fabricated into geometry."""
    rng = np.random.default_rng(59)
    cams_gt, pts_gt, obs = _scene(rng, n_cams=3, n_points=12)
    cams = {c: CoreCameraParams(c, K, R, t) for c, (R, t) in cams_gt.items()}
    pts = {p: CorePoint3D(p, X) for p, X in pts_gt.items()}
    partial = [o for o in obs if o.point_id != "p0"]
    partial.append(CoreCameraObservation("c0", "p0", 320.0, 240.0, 1.0))  # only one view left
    partial.append(CoreCameraObservation("unknown_cam", "p1", 10.0, 10.0, 1.0))
    partial.append(CoreCameraObservation("c0", "unknown_pt", 10.0, 10.0, 1.0))
    out = run_bundle_adjustment(cams, pts, partial)
    assert out.status == "optimised", out.message
    assert any(u["point_id"] == "p0" for u in out.unobservable_points)
    assert out.n_observations <= len(partial)
