"""Bundle adjustment benchmarks for engine.core.bundle_adjustment.

Measures wall time and the solver's internal ``seconds`` on synthetic scenes,
including a non-converged (refused) case where the dense covariance inverse is
now skipped. Run: ``python -m benchmarks.bundle_adjustment_bench``

Numbers are real (time.perf_counter); no model downloads, no COLMAP, no GPU.
"""
from __future__ import annotations

import math

import numpy as np

from benchmarks.harness import BenchmarkResult, run_benchmark
from engine.core.bundle_adjustment import (
    CoreCameraObservation,
    CoreCameraParams,
    CorePoint3D,
    PinholeIntrinsics,
    run_bundle_adjustment,
)
from engine.core.rotations import rotation_exp

K = PinholeIntrinsics(fx=800.0, fy=805.0, cx=320.0, cy=240.0, width=640, height=480,
                      k1=-0.08, k2=0.02, p1=0.001, p2=-0.0015, k3=0.0)


def _gt_camera(centre, w):
    R = rotation_exp(np.asarray(w, dtype=float))
    C = np.asarray(centre, dtype=float)
    return R, -R @ C


def _project_gt(R, t, X):
    x, y, z = float(X[0]), float(X[1]), float(X[2])
    if z <= 1e-6:
        return None
    xn, yn = x / z, y / z
    r2 = xn * xn + yn * yn
    radial = 1.0 + K.k1 * r2 + K.k2 * r2 ** 2 + K.k3 * r2 ** 3
    xd = xn * radial + 2.0 * K.p1 * xn * yn + K.p2 * (r2 + 2.0 * xn * xn)
    yd = yn * radial + K.p1 * (r2 + 2.0 * yn * yn) + 2.0 * K.p2 * xn * yn
    u = K.fx * xd + K.cx
    v = K.fy * yd + K.cy
    if not (0 <= u < K.width and 0 <= v < K.height):
        return None
    return (u, v)


def _make_scene(rng, n_cams, n_points):
    cams_gt, pts_gt = {}, {}
    for i in range(n_cams):
        C = np.array([(i - (n_cams - 1) / 2) * 0.9, 0.25 * math.sin(i), -0.4 * (i % 2)])
        w = np.array([0.02 * i, -0.06 * i, 0.01 * i])
        R, t = _gt_camera(C, w)
        cams_gt[f"c{i}"] = (R, t)
    for j in range(n_points):
        pts_gt[f"p{j}"] = np.array([rng.uniform(-2, 2), rng.uniform(-1.5, 1.5),
                                    rng.uniform(3, 6)])
    obs = []
    for cid, (R, t) in cams_gt.items():
        for pid, X in pts_gt.items():
            uv = _project_gt(R, t, X)
            if uv is not None:
                obs.append(CoreCameraObservation(cid, pid, uv[0], uv[1], 1.0))
    return cams_gt, pts_gt, obs


def _perturbed(cams_gt, pts_gt, rng):
    cams, pts = {}, {}
    for cid, (R, t) in cams_gt.items():
        dR = rotation_exp(np.radians(rng.normal(scale=0.6, size=3)))
        t2 = t + rng.normal(scale=0.02, size=3) * max(1.0, float(np.linalg.norm(t)))
        cams[cid] = CoreCameraParams(cid, K, dR @ R, t2)
    for pid, X in pts_gt.items():
        pts[pid] = CorePoint3D(pid, X + rng.normal(scale=0.03, size=3))
    return cams, pts


def _run_once(n_cams, n_points, max_nfev, seed):
    rng = np.random.default_rng(seed)
    cams_gt, pts_gt, obs = _make_scene(rng, n_cams, n_points)
    cams, pts = _perturbed(cams_gt, pts_gt, rng)
    out = run_bundle_adjustment(cams, pts, obs, max_nfev=max_nfev)
    return out


def bench_converged(n_cams=6, n_points=30, iterations=5) -> BenchmarkResult:
    """Well-conditioned small scene: solver converges, covariance computed."""

    def run_once():
        _run_once(n_cams, n_points, max_nfev=200, seed=11)

    return run_benchmark(f"ba_converged_c{n_cams}_p{n_points}", iterations, run_once,
                         metadata={"cams": n_cams, "points": n_points,
                                   "obs": n_cams * n_points, "covariance": "computed"})


def bench_refused(n_cams=25, n_points=150, iterations=3) -> BenchmarkResult:
    """Larger perturbed scene forced non-converged after many iterations
    (max_nfev=50): n_params=594 <= cov_max_params so the dense covariance
    inverse *would* be computed (expensive) but is now skipped on refusal."""

    def run_once():
        _run_once(n_cams, n_points, max_nfev=50, seed=3)

    return run_benchmark(f"ba_refused_c{n_cams}_p{n_points}", iterations, run_once,
                         metadata={"cams": n_cams, "points": n_points,
                                   "obs": n_cams * n_points, "covariance": "skipped"})


BENCHMARKS = [
    lambda: bench_converged(),
    lambda: bench_refused(),
]


def run():
    return [b() for b in BENCHMARKS]


def _print_table(results):
    header = f"{'name':<42} {'iters':>6} {'wall_s':>9} {'s/iter':>10} {'metadata'}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r.name:<42} {r.iterations:>6} {r.total_seconds:>9.4f} {r.seconds_per_iteration:>10.5f} {r.metadata}")


if __name__ == "__main__":
    results = run()
    _print_table(results)
