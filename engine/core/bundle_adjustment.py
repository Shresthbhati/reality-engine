"""Sparse bundle adjustment over camera poses and 3D points (engine.core).

Canonical bundle adjustment for the repository: joint Levenberg-Marquardt
optimisation of camera poses (6 DOF each) and 3D point positions (3 DOF
each) against per-observation reprojection residuals, on the exact sparse
solver in ``engine.core.sparse_linalg``. Both perception and reconstruction
may import engine.core; neither may import the other's internals, which is
why the implementation lives here with adapters at each seam
(``perception.bundle_adjustment``, ``reconstruction.sfm.core_pipeline``).

Conventions (the repository's established ones):
  * Camera pose is world->camera: ``x_cam = R @ X_world + t`` with
    ``R = exp(w)`` for rotation vector ``w``; camera centre ``C = -R^T t``.
  * Projection includes the full Brown-Conrady distortion model
    (k1, k2, p1, p2, k3) of ``PinholeIntrinsics``.
  * Residuals are pixels divided by the observation's ``sigma_px``; the
    robust loss (Cauchy by default) applies in those normalised units.

Gauge, handled explicitly -- never silently:
  * One camera's pose is fixed (the gauge camera); its world frame defines
    the coordinate system. Reported, not assumed.
  * Scale is fixed by an anchor baseline: the distance from the gauge
    centre to the farthest other optimisable centre (the best-conditioned
    baseline; a near-duplicate frame's baseline is noise) is held at its initial
    value (a tight prior row during optimisation, then an exact post-hoc
    similarity normalisation about the gauge centre). The resulting unit
    is whatever the initial geometry carried -- model units, never metres
    unless the initial reconstruction was metric.

When to use COLMAP's own bundle adjustment instead: whenever the model came
out of COLMAP. Its BA also refines intrinsics/distortion, shares cameras and
scales far beyond this solver (intrinsics are held FIXED here, so a wrong
focal bends the geometry), and re-running this one on top adds nothing shown
to help. This module is for the non-COLMAP python backend and perception seams.

Honesty rules (refuse rather than invent):
  * Observations whose point starts behind the camera are excluded and
    counted; a refined point behind any kept observing camera refuses the
    whole result.
  * Points seen by fewer than two cameras, or with near-zero parallax,
    are excluded as unobservable; cameras/points in disconnected
    components are returned at their initial values and named
    unobservable. Only the largest component is optimised.
  * Coincident centres (no anchor baseline) refuse: translation and scale
    are unobservable in a pure-rotation capture.
  * Diagnostics always separate initial from final error, count inliers
    against outliers at a stated pixel threshold, and name every refusal
    reason. No metric-scale or survey-accuracy claim is made here.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, identity

from engine.core.rotations import _skew, rotation_exp, rotation_log
from engine.core.sparse_linalg import LMResult, solve_sparse_lm

__all__ = [
    "BundleAdjustmentError",
    "PinholeIntrinsics",
    "CoreCameraObservation",
    "CoreCameraParams",
    "CorePoint3D",
    "CameraEstimate",
    "PointEstimate",
    "BundleAdjustmentOutcome",
    "build_bundle_problem",
    "run_bundle_adjustment",
    "project_pixel",
    "camera_centre",
]


class BundleAdjustmentError(ValueError):
    pass


MIN_CAMERA_POINTS = 3


@dataclass(frozen=True)
class PinholeIntrinsics:
    """Pinhole intrinsics + Brown-Conrady distortion, pixel units.

    Field-for-field the ``world_ir.camera.CameraIntrinsics`` shape (adapters
    convert by attribute, so engine.core never imports world_ir); the
    width/height are the size these intrinsics are scaled for -- applying
    them at any other resolution is a programming error the caller owns.
    """
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0

    def __post_init__(self):
        values = (self.fx, self.fy, self.cx, self.cy, self.k1, self.k2, self.p1, self.p2, self.k3)
        if any(not math.isfinite(float(v)) for v in values):
            raise BundleAdjustmentError(f"non-finite intrinsics/distortion value(s): {values}")
        if self.fx <= 0 or self.fy <= 0:
            raise BundleAdjustmentError(f"focal lengths must be positive, got fx={self.fx}, fy={self.fy}")
        if self.width <= 0 or self.height <= 0:
            raise BundleAdjustmentError(f"image dimensions must be positive, got {self.width}x{self.height}")


@dataclass(frozen=True)
class CoreCameraObservation:
    camera_id: str
    point_id: str
    u: float
    v: float
    sigma_px: float = 1.0


@dataclass(frozen=True)
class CoreCameraParams:
    camera_id: str
    intrinsics: PinholeIntrinsics
    R: np.ndarray  # world->camera rotation (3x3)
    t: np.ndarray  # world->camera translation (3,)


@dataclass(frozen=True)
class CorePoint3D:
    point_id: str
    position: np.ndarray  # (3,) world


def camera_centre(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return -np.asarray(R, dtype=np.float64).T @ np.asarray(t, dtype=np.float64).reshape(3)


def _right_jacobian(w: np.ndarray) -> np.ndarray:
    """Right Jacobian of SO(3) at rotation vector w."""
    theta = float(np.linalg.norm(w))
    W = _skew(np.asarray(w, dtype=np.float64))
    if theta < 1e-8:
        return np.eye(3) - 0.5 * W
    return (np.eye(3) - (1.0 - math.cos(theta)) / theta ** 2 * W
            + (theta - math.sin(theta)) / theta ** 3 * (W @ W))


def project_pixel(K: PinholeIntrinsics, X_cam: np.ndarray) -> tuple[float, float] | None:
    """Camera-frame point -> distorted pixel. None when behind/on the plane."""
    x, y, z = float(X_cam[0]), float(X_cam[1]), float(X_cam[2])
    if z <= 1e-6:
        return None
    xn, yn = x / z, y / z
    r2 = xn * xn + yn * yn
    radial = 1.0 + K.k1 * r2 + K.k2 * r2 ** 2 + K.k3 * r2 ** 3
    xd = xn * radial + 2.0 * K.p1 * xn * yn + K.p2 * (r2 + 2.0 * xn * xn)
    yd = yn * radial + K.p1 * (r2 + 2.0 * yn * yn) + 2.0 * K.p2 * xn * yn
    return (K.fx * xd + K.cx, K.fy * yd + K.cy)


def _dproj_dXc(K: PinholeIntrinsics, X_cam: np.ndarray) -> np.ndarray:
    """(2x3) derivative of distorted pixel wrt camera-frame point."""
    x, y, z = float(X_cam[0]), float(X_cam[1]), float(X_cam[2])
    xn, yn = x / z, y / z
    r2 = xn * xn + yn * yn
    radial = 1.0 + K.k1 * r2 + K.k2 * r2 ** 2 + K.k3 * r2 ** 3
    drad = 2.0 * K.k1 + 4.0 * K.k2 * r2 + 6.0 * K.k3 * r2 ** 2  # d(radial)/d(r2)
    dxd_dxn = radial + xn * xn * drad + 2.0 * K.p1 * yn + 6.0 * K.p2 * xn
    dxd_dyn = xn * yn * drad + 2.0 * K.p1 * xn + 2.0 * K.p2 * yn
    dyd_dxn = xn * yn * drad + 2.0 * K.p1 * xn + 2.0 * K.p2 * yn
    dyd_dyn = radial + yn * yn * drad + 6.0 * K.p1 * yn + 2.0 * K.p2 * xn
    d_norm = np.array([[1.0 / z, 0.0, -x / z ** 2],
                       [0.0, 1.0 / z, -y / z ** 2]])
    d_dist = np.array([[K.fx * dxd_dxn, K.fx * dxd_dyn],
                       [K.fy * dyd_dxn, K.fy * dyd_dyn]])
    return d_dist @ d_norm


@dataclass
class CameraEstimate:
    camera_id: str
    R: np.ndarray
    t: np.ndarray
    centre: np.ndarray
    cov: np.ndarray | None  # None for the gauge camera / when not computed
    n_observations: int
    median_reprojection_px: float
    optimised: bool = True


@dataclass
class PointEstimate:
    point_id: str
    position: np.ndarray
    cov: np.ndarray | None
    n_observations: int
    median_reprojection_px: float
    optimised: bool = True


@dataclass
class BundleAdjustmentOutcome:
    status: str  # "optimised" | "failed" | "refused" | "unavailable"
    cameras: dict[str, CameraEstimate]
    points: dict[str, PointEstimate]
    observations: dict[tuple[str, str], float]  # (camera_id, point_id) -> final reprojection px
    initial_median_reprojection_px: float
    initial_rmse_px: float
    final_median_reprojection_px: float
    final_rmse_px: float
    inlier_count: int
    outlier_count: int
    inlier_px: float
    n_cameras: int
    n_points: int
    n_observations: int  # kept observations entering the optimisation component
    seconds: float
    nfev: int
    optimality: float
    message: str
    lm_result: LMResult | None
    gauge: dict[str, Any] = field(default_factory=dict)
    components: list[dict[str, Any]] = field(default_factory=list)
    unobservable_cameras: list[dict[str, str]] = field(default_factory=list)
    unobservable_points: list[dict[str, str]] = field(default_factory=list)
    cheirality_excluded_observations: int = 0
    cheirality_violations_final: int = 0
    parallax_excluded_points: list[str] = field(default_factory=list)
    cov_status: str = "unavailable"
    refusal_reasons: list[str] = field(default_factory=list)
    #: True when a failed/refused solve was discarded and the returned geometry
    #: is the initial geometry (``attempted_*`` keeps the discarded solver errors).
    rolled_back: bool = False
    attempted_final_median_reprojection_px: float = 0.0
    attempted_final_rmse_px: float = 0.0


def build_bundle_problem(
    cameras: Mapping[str, CoreCameraParams],
    points: Mapping[str, CorePoint3D],
    observations: Sequence[CoreCameraObservation],
    *,
    gauge_camera_id: str | None = None,
    scale_anchor: tuple[str, str, float] | None = None,
    scale_sigma: float | None = None,
) -> dict[str, Any]:
    """Assemble residuals/Jacobian over the given cameras and points.

    The gauge camera's pose is fixed (not a parameter). ``scale_anchor``
    is ``(gauge_id, other_id, initial_distance)``: one extra prior residual
    row holds ``||C_other - C_gauge||`` at ``initial_distance`` with the
    given sigma (in scene units). Observations referencing unknown ids are
    dropped from ``kept``. Residuals/Jacobian are vectorised per camera
    group; the Jacobian is exact (finite-difference verified in tests).
    """
    cam_ids = sorted(cameras)
    pt_ids = sorted(points)
    if not cam_ids:
        raise BundleAdjustmentError("no cameras")
    gauge = gauge_camera_id or cam_ids[0]
    if gauge not in cameras:
        raise BundleAdjustmentError(f"gauge camera {gauge!r} not among cameras")
    opt_cam_ids = [c for c in cam_ids if c != gauge]
    opt_cam_idx = {cid: i for i, cid in enumerate(opt_cam_ids)}
    pt_idx = {pid: i for i, pid in enumerate(pt_ids)}
    kept = [o for o in observations if o.camera_id in cameras and o.point_id in pt_idx]
    n_obs = len(kept)
    pt_start = 6 * len(opt_cam_ids)
    n_params = pt_start + 3 * len(pt_ids)
    has_scale = scale_anchor is not None
    # (gauge, other, baseline) unpacked once so nested closures see plain values; only read when has_scale
    anchor_g, anchor_o, anchor_d = scale_anchor if scale_anchor is not None else ("", "", 0.0)
    n_residuals = 2 * n_obs + (1 if has_scale else 0)
    if has_scale and scale_sigma is None:
        # Loose enough not to ill-condition the normal equations; the exact
        # gauge is restored by post-hoc normalisation in run_bundle_adjustment.
        scale_sigma = max(abs(anchor_d) * 1e-3, 1e-12)

    x0 = np.zeros(n_params)
    for cid, i in opt_cam_idx.items():
        cp = cameras[cid]
        x0[6 * i:6 * i + 3] = rotation_log(np.asarray(cp.R, dtype=np.float64))
        x0[6 * i + 3:6 * i + 6] = np.asarray(cp.t, dtype=np.float64).reshape(3)
    for pid, i in pt_idx.items():
        x0[pt_start + 3 * i:pt_start + 3 * i + 3] = np.asarray(points[pid].position, dtype=np.float64).reshape(3)

    # Precomputed observation arrays + sparsity pattern (built once).
    obs_pt = np.array([pt_idx[o.point_id] for o in kept], dtype=np.int64)
    obs_uv = np.array([[o.u, o.v] for o in kept], dtype=np.float64).reshape(n_obs, 2)
    obs_sig = np.array([o.sigma_px for o in kept], dtype=np.float64)
    groups: dict[str, np.ndarray] = {}
    for cid in cam_ids:
        idx = np.array([k for k, o in enumerate(kept) if o.camera_id == cid], dtype=np.int64)
        if idx.size:
            groups[cid] = idx
    counts = np.array([18 if o.camera_id in opt_cam_idx else 6 for o in kept], dtype=np.int64)
    offsets = np.zeros(n_obs + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    n_vals = int(offsets[-1])
    rows_l, cols_l = [], []
    for k, obs in enumerate(kept):
        pt_cols = pt_start + 3 * pt_idx[obs.point_id] + np.arange(3)
        if obs.camera_id in opt_cam_idx:
            cam_cols = 6 * opt_cam_idx[obs.camera_id] + np.arange(6)
            block = np.concatenate([cam_cols, pt_cols])
        else:
            block = pt_cols
        rows_l.append(np.full(len(block), 2 * k))
        cols_l.append(block)
        rows_l.append(np.full(len(block), 2 * k + 1))
        cols_l.append(block)
    obs_rows = np.concatenate(rows_l) if rows_l else np.zeros(0, dtype=np.int64)
    obs_cols = np.concatenate(cols_l) if cols_l else np.zeros(0, dtype=np.int64)
    if has_scale:
        other = anchor_o
        if other in opt_cam_idx:
            scols = 6 * opt_cam_idx[other] + np.arange(6)
            obs_rows = np.concatenate([obs_rows, np.full(6, 2 * n_obs)])
            obs_cols = np.concatenate([obs_cols, scols])
    shape = (n_residuals, n_params)
    R0 = np.asarray(cameras[gauge].R, dtype=np.float64)
    t0 = np.asarray(cameras[gauge].t, dtype=np.float64).reshape(3)

    def _unpack(x):
        Rs = {gauge: R0}
        ts = {gauge: t0}
        for cid, i in opt_cam_idx.items():
            Rs[cid] = rotation_exp(x[6 * i:6 * i + 3])
            ts[cid] = x[6 * i + 3:6 * i + 6]
        Ps = x[pt_start:pt_start + 3 * len(pt_ids)].reshape(len(pt_ids), 3) if pt_ids else np.zeros((0, 3))
        return Rs, ts, Ps

    def _scale_residual(Rs, ts):
        g_id, o_id, d0 = anchor_g, anchor_o, anchor_d
        d = float(np.linalg.norm(camera_centre(Rs[o_id], ts[o_id]) - camera_centre(Rs[g_id], ts[g_id])))
        return (d - d0) / scale_sigma

    def _project_group(K: PinholeIntrinsics, Xc: np.ndarray):
        """Vectorised distorted projection; returns (uv (n,2), valid mask)."""
        z = Xc[:, 2]
        valid = z > 1e-6
        xn = np.where(valid, Xc[:, 0] / np.where(valid, z, 1.0), 0.0)
        yn = np.where(valid, Xc[:, 1] / np.where(valid, z, 1.0), 0.0)
        r2 = xn * xn + yn * yn
        radial = 1.0 + K.k1 * r2 + K.k2 * r2 ** 2 + K.k3 * r2 ** 3
        xd = xn * radial + 2.0 * K.p1 * xn * yn + K.p2 * (r2 + 2.0 * xn * xn)
        yd = yn * radial + K.p1 * (r2 + 2.0 * yn * yn) + 2.0 * K.p2 * xn * yn
        return np.stack([K.fx * xd + K.cx, K.fy * yd + K.cy], axis=1), valid

    def residuals(x: np.ndarray) -> np.ndarray:
        Rs, ts, Ps = _unpack(np.asarray(x, dtype=np.float64))
        # A point behind its camera has no projection: the residual is infinite so
        # the solver rejects the step. (Zero would make crossing the camera plane
        # the cheapest way to "explain" an outlier.)
        r = np.full(n_residuals, np.inf)
        for cid, idx in groups.items():
            Xc = Ps[obs_pt[idx]] @ Rs[cid].T + ts[cid]
            uv, valid = _project_group(cameras[cid].intrinsics, Xc)
            if not valid.any():
                continue
            rows = idx[valid]
            r[2 * rows] = (uv[valid, 0] - obs_uv[rows, 0]) / obs_sig[rows]
            r[2 * rows + 1] = (uv[valid, 1] - obs_uv[rows, 1]) / obs_sig[rows]
        if has_scale:
            r[2 * n_obs] = _scale_residual(Rs, ts)
        return r

    def jacobian(x: np.ndarray) -> csr_matrix:
        x = np.asarray(x, dtype=np.float64)
        Rs, ts, Ps = _unpack(x)
        jr_by_cam = {cid: _right_jacobian(x[6 * i:6 * i + 3]) for cid, i in opt_cam_idx.items()}
        vals = np.zeros(n_vals + (6 if has_scale and anchor_o in opt_cam_idx else 0))
        for cid, idx in groups.items():
            K = cameras[cid].intrinsics
            R = Rs[cid]
            P = Ps[obs_pt[idx]]
            Xc = P @ R.T + ts[cid]
            z = Xc[:, 2]
            valid = z > 1e-6
            if not valid.any():
                continue
            vi = idx[valid]
            Xv, Pv, zv = Xc[valid], P[valid], z[valid]
            xn, yn = Xv[:, 0] / zv, Xv[:, 1] / zv
            r2 = xn * xn + yn * yn
            radial = 1.0 + K.k1 * r2 + K.k2 * r2 ** 2 + K.k3 * r2 ** 3
            drad = 2.0 * K.k1 + 4.0 * K.k2 * r2 + 6.0 * K.k3 * r2 ** 2
            dxd_dxn = radial + xn * xn * drad + 2.0 * K.p1 * yn + 6.0 * K.p2 * xn
            dxd_dyn = xn * yn * drad + 2.0 * K.p1 * xn + 2.0 * K.p2 * yn
            dyd_dxn = dxd_dyn
            dyd_dyn = radial + yn * yn * drad + 6.0 * K.p1 * yn + 2.0 * K.p2 * xn
            n = len(vi)
            d_dist = np.empty((n, 2, 2))
            d_dist[:, 0, 0], d_dist[:, 0, 1] = K.fx * dxd_dxn, K.fx * dxd_dyn
            d_dist[:, 1, 0], d_dist[:, 1, 1] = K.fy * dyd_dxn, K.fy * dyd_dyn
            d_norm = np.zeros((n, 2, 3))
            d_norm[:, 0, 0] = 1.0 / zv
            d_norm[:, 0, 2] = -Xv[:, 0] / zv ** 2
            d_norm[:, 1, 1] = 1.0 / zv
            d_norm[:, 1, 2] = -Xv[:, 1] / zv ** 2
            Jp = np.matmul(d_dist, d_norm) / obs_sig[vi][:, None, None]
            dP = np.matmul(Jp, R)
            if cid in opt_cam_idx:
                S = np.zeros((n, 3, 3))
                S[:, 0, 1], S[:, 0, 2] = -Pv[:, 2], Pv[:, 1]
                S[:, 1, 0], S[:, 1, 2] = Pv[:, 2], -Pv[:, 0]
                S[:, 2, 0], S[:, 2, 1] = -Pv[:, 1], Pv[:, 0]
                A = np.matmul(np.matmul(R, S), jr_by_cam[cid])
                d_rot = np.matmul(Jp, -A)
                blocks_u = np.concatenate([d_rot[:, 0], Jp[:, 0], dP[:, 0]], axis=1)
                blocks_v = np.concatenate([d_rot[:, 1], Jp[:, 1], dP[:, 1]], axis=1)
            else:
                blocks_u, blocks_v = dP[:, 0], dP[:, 1]
            block_vals = np.stack([blocks_u, blocks_v], axis=1).reshape(n, -1)
            pos = offsets[vi][:, None] + np.arange(block_vals.shape[1])[None, :]
            vals[pos] = block_vals
        if has_scale and anchor_o in opt_cam_idx:
            g_id, o_id, _d0 = anchor_g, anchor_o, anchor_d
            w = x[6 * opt_cam_idx[o_id]:6 * opt_cam_idx[o_id] + 3]
            C_o = camera_centre(Rs[o_id], ts[o_id])
            diff = C_o - camera_centre(Rs[g_id], ts[g_id])
            dist = float(np.linalg.norm(diff))
            if dist > 1e-12:
                dC = np.concatenate([_skew(C_o) @ _right_jacobian(w), -Rs[o_id].T], axis=1)
                vals[n_vals:n_vals + 6] = (diff / dist) @ dC / scale_sigma
        return csr_matrix((vals, (obs_rows, obs_cols)), shape=shape)

    return {
        "x0": x0, "n_params": n_params, "residuals": residuals, "jacobian": jacobian,
        "shape": shape, "kept": kept, "cam_ids": cam_ids, "pt_ids": pt_ids,
        "opt_cam_idx": opt_cam_idx, "pt_idx": pt_idx, "pt_start": pt_start,
        "gauge_camera_id": gauge, "n_obs": n_obs, "n_residuals": n_residuals,
        "scale_anchor": scale_anchor,
    }


def _components(cam_ids, pt_ids, kept) -> list[dict[str, Any]]:
    """Connected components of the camera<->point bipartite graph over kept obs."""
    adj: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for c in cam_ids:
        adj[("c", c)] = []
    for p in pt_ids:
        adj[("p", p)] = []
    for o in kept:
        if ("c", o.camera_id) in adj and ("p", o.point_id) in adj:
            adj[("c", o.camera_id)].append(("p", o.point_id))
            adj[("p", o.point_id)].append(("c", o.camera_id))
    seen: set = set()
    comps: list[dict[str, Any]] = []
    for node in sorted(adj):
        if node in seen:
            continue
        stack, members = [node], []
        seen.add(node)
        while stack:
            cur = stack.pop()
            members.append(cur)
            for nb in adj[cur]:
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        cams = sorted(v for kind, v in members if kind == "c")
        pts = sorted(v for kind, v in members if kind == "p")
        _cs, _ps = set(cams), set(pts)
        n_obs_c = sum(1 for o in kept if o.point_id in _ps and o.camera_id in _cs)
        comps.append({"cameras": cams, "points": pts, "n_observations": n_obs_c})
    comps.sort(key=lambda c: (-c["n_observations"], c["cameras"][0] if c["cameras"] else ""))
    return comps


def _errors_px(cameras_Rt, points_pos, kept, intrinsics):
    errs: dict[tuple[str, str], float] = {}
    for o in kept:
        R, t = cameras_Rt[o.camera_id]
        proj = project_pixel(intrinsics[o.camera_id], R @ points_pos[o.point_id] + t)
        errs[(o.camera_id, o.point_id)] = float("inf") if proj is None else math.hypot(proj[0] - o.u, proj[1] - o.v)
    return errs


def _validate_inputs(
    cameras: Mapping[str, CoreCameraParams],
    points: Mapping[str, CorePoint3D],
    observations: Sequence[CoreCameraObservation],
) -> None:
    """Reject non-finite / malformed geometry up front instead of feeding NaN
    into the solver (a NaN residual can silently poison every iterate)."""
    for cid, cp in cameras.items():
        R = np.asarray(cp.R, dtype=np.float64)
        t = np.asarray(cp.t, dtype=np.float64)
        if R.shape != (3, 3) or not np.all(np.isfinite(R)):
            raise BundleAdjustmentError(f"camera {cid!r}: rotation must be a finite 3x3 matrix")
        if t.reshape(-1).shape != (3,) or not np.all(np.isfinite(t)):
            raise BundleAdjustmentError(f"camera {cid!r}: translation must be a finite 3-vector")
        det = float(np.linalg.det(R))
        ortho_err = float(np.max(np.abs(R @ R.T - np.eye(3))))
        if abs(det - 1.0) > 1e-3 or ortho_err > 1e-3:
            raise BundleAdjustmentError(
                f"camera {cid!r}: rotation is not a proper orthonormal matrix "
                f"(det={det:.6g}, orthonormality error={ortho_err:.3g})")
    for pid, pp in points.items():
        X = np.asarray(pp.position, dtype=np.float64)
        if X.reshape(-1).shape != (3,) or not np.all(np.isfinite(X)):
            raise BundleAdjustmentError(f"point {pid!r}: position must be a finite 3-vector")
    for o in observations:
        if not (math.isfinite(o.u) and math.isfinite(o.v)):
            raise BundleAdjustmentError(
                f"observation {o.camera_id!r}|{o.point_id!r}: non-finite pixel ({o.u!r}, {o.v!r})")
        if not (isinstance(o.sigma_px, (int, float)) and math.isfinite(o.sigma_px) and o.sigma_px > 0):
            raise BundleAdjustmentError(
                f"observation {o.camera_id!r}|{o.point_id!r}: sigma_px must be finite and > 0, "
                f"got {o.sigma_px!r}")


def run_bundle_adjustment(
    cameras: Mapping[str, CoreCameraParams],
    points: Mapping[str, CorePoint3D],
    observations: Sequence[CoreCameraObservation],
    *,
    gauge_camera_id: str | None = None,
    loss: str = "cauchy",
    f_scale: float = 1.0,
    max_nfev: int = 100,
    inlier_px: float = 4.0,
    min_parallax_deg: float = 0.5,
    cov_max_params: int = 800,
) -> BundleAdjustmentOutcome:
    """Optimise the largest observable component; refuse what cannot be observed.

    A failed or refused solve is rolled back: the returned cameras/points are
    the initial geometry with ``optimised=False`` and ``rolled_back=True``.
    The discarded attempt's error stays in ``attempted_final_*``.
    """
    t00 = time.perf_counter()
    _validate_inputs(cameras, points, observations)
    if gauge_camera_id is not None and gauge_camera_id not in cameras:
        raise BundleAdjustmentError(f"gauge camera {gauge_camera_id!r} not among cameras")
    cam_ids = sorted(cameras)
    pt_ids = sorted(points)
    intrinsics = {c: cameras[c].intrinsics for c in cam_ids}
    init_Rt = {c: (np.asarray(cameras[c].R, dtype=np.float64), np.asarray(cameras[c].t, dtype=np.float64).reshape(3)) for c in cam_ids}
    init_P = {p: np.asarray(points[p].position, dtype=np.float64).reshape(3) for p in pt_ids}
    init_centres = {c: camera_centre(*init_Rt[c]) for c in cam_ids}

    def _finish(status, *, cams_out, pts_out, kept_opt, obs_errors, init_errs, seconds_extra, reasons, gauge_info, comps, unobs_c, unobs_p, cheir_excl, cheir_final, parallax_excl, cov_status, sol, stats_errors=None):
        # Headline statistics describe the optimised component only; the
        # observations dict still carries every kept observation's error.
        if stats_errors is None:
            stats_errors = obs_errors
        finite_init = [v for v in init_errs.values() if math.isfinite(v)]
        finite_final = [v for v in stats_errors.values() if math.isfinite(v)]
        def _med(v):
            return round(float(np.median(v)), 4) if v else 0.0
        def _rmse(v):
            return round(float(np.sqrt(np.mean(np.square(v)))), 4) if v else 0.0
        cam_est, pt_est = {}, {}
        by_cam: dict[str, list[float]] = {}
        by_pt: dict[str, list[float]] = {}
        for (c, p), e in obs_errors.items():
            if math.isfinite(e):
                by_cam.setdefault(c, []).append(e)
                by_pt.setdefault(p, []).append(e)
        for c in cam_ids:
            R, t = cams_out[c][0], cams_out[c][1]
            cam_est[c] = CameraEstimate(c, R, t, camera_centre(R, t), cams_out[c][2],
                                        len(by_cam.get(c, [])), _med(by_cam.get(c, [])),
                                        optimised=bool(cams_out[c][3]))
        for p in pt_ids:
            pt_est[p] = PointEstimate(p, pts_out[p][0], pts_out[p][1],
                                      len(by_pt.get(p, [])), _med(by_pt.get(p, [])),
                                      optimised=pts_out[p][2])
        opt_errs = [stats_errors[o] for o in stats_errors if math.isfinite(stats_errors[o])]
        return BundleAdjustmentOutcome(
            status=status, cameras=cam_est, points=pt_est,
            observations={k: round(v, 4) for k, v in obs_errors.items()},
            initial_median_reprojection_px=_med(finite_init), initial_rmse_px=_rmse(finite_init),
            final_median_reprojection_px=_med(finite_final), final_rmse_px=_rmse(finite_final),
            inlier_count=sum(1 for e in opt_errs if e <= inlier_px),
            outlier_count=sum(1 for e in opt_errs if e > inlier_px),
            inlier_px=inlier_px, n_cameras=len(cam_ids), n_points=len(pt_ids),
            n_observations=len(kept_opt), seconds=round(seconds_extra, 4),
            nfev=int(sol.nfev) if sol else 0, optimality=float(sol.optimality) if sol else 0.0,
            message=("; ".join(reasons) if reasons else (str(sol.message) if sol else "")),
            lm_result=sol, gauge=gauge_info, components=comps,
            unobservable_cameras=unobs_c, unobservable_points=unobs_p,
            cheirality_excluded_observations=cheir_excl, cheirality_violations_final=cheir_final,
            parallax_excluded_points=parallax_excl, cov_status=cov_status, refusal_reasons=reasons,
        )

    def _initial_outcome(status, reasons, *, kept, comps=None, unobs_c=None, unobs_p=None, cheir_excl=0, parallax_excl=None, gauge_info=None):
        cams_out = {c: (init_Rt[c][0], init_Rt[c][1], None, False) for c in cam_ids}
        pts_out = {p: (init_P[p], None, False) for p in pt_ids}
        errs = _errors_px(init_Rt, init_P, kept, intrinsics)
        return _finish(status, cams_out=cams_out, pts_out=pts_out, kept_opt=kept, obs_errors=errs,
                       init_errs=errs, seconds_extra=time.perf_counter() - t00, reasons=reasons,
                       gauge_info=gauge_info or {}, comps=comps or [], unobs_c=unobs_c or [],
                       unobs_p=unobs_p or [], cheir_excl=cheir_excl, cheir_final=0,
                       parallax_excl=parallax_excl or [], cov_status="unavailable", sol=None)

    if not cameras or not points or not observations:
        return _initial_outcome("unavailable", ["no cameras, points, or observations"], kept=[])

    # --- pre-filter: known ids, then cheirality at the initial geometry
    known, unknown_n = [], 0
    for o in observations:
        if o.camera_id in cameras and o.point_id in points:
            known.append(o)
        else:
            unknown_n += 1
    kept, cheir_excl = [], 0
    for o in known:
        R, t = init_Rt[o.camera_id]
        if float((R @ init_P[o.point_id] + t)[2]) <= 1e-6:
            cheir_excl += 1
        else:
            kept.append(o)
    if not kept:
        return _initial_outcome("refused", ["no observations remain after cheirality filtering at the initial geometry"],
                                kept=[], cheir_excl=cheir_excl)

    # --- global degenerate baseline (pure-rotation capture): every centre
    # coincides, so no baseline/scale exists to anchor to. Checked before
    # parallax so the refusal names the actual cause.
    if len(cam_ids) >= 2:
        c0 = init_centres[cam_ids[0]]
        if all(float(np.linalg.norm(init_centres[c] - c0)) <= 1e-9 for c in cam_ids[1:]):
            return _initial_outcome("refused",
                                    ["degenerate baseline: every camera centre coincides; "
                                     "translation and scale are unobservable (pure-rotation capture)"],
                                    kept=kept, cheir_excl=cheir_excl)

    # --- observability: a point needs >=2 cameras and enough parallax; a camera
    # needs >= MIN_CAMERA_POINTS points (6 pose unknowns, 2 rows each). Dropping
    # a camera can unobserve points, so iterate until stable.
    weak_cams: dict[str, int] = {}
    while True:
        by_point: dict[str, list[CoreCameraObservation]] = {}
        for o in kept:
            by_point.setdefault(o.point_id, []).append(o)
        parallax_excl: list[str] = []
        unobs_p: list[dict[str, str]] = []
        usable_points: set[str] = set()
        for pid in pt_ids:
            obs_p = by_point.get(pid, [])
            cams_p = sorted({o.camera_id for o in obs_p})
            if len(cams_p) < 2:
                unobs_p.append({"point_id": pid,
                                "reason": f"observed by {len(cams_p)} camera(s); depth along a single ray is unobservable"})
                continue
            rays = []
            for c in cams_p:
                v = init_P[pid] - init_centres[c]
                n = float(np.linalg.norm(v))
                rays.append(v / n if n > 1e-12 else None)
            max_ang = 0.0
            for i in range(len(rays)):
                for j in range(i + 1, len(rays)):
                    if rays[i] is not None and rays[j] is not None:
                        cosang = float(np.clip(np.dot(rays[i], rays[j]), -1.0, 1.0))
                        max_ang = max(max_ang, math.degrees(math.acos(cosang)))
            if max_ang < min_parallax_deg:
                parallax_excl.append(pid)
                unobs_p.append({"point_id": pid,
                                "reason": f"max ray parallax {max_ang:.3f} deg < {min_parallax_deg} deg; depth is ill-conditioned"})
                continue
            usable_points.add(pid)
        kept = [o for o in kept if o.point_id in usable_points]
        seen: dict[str, set[str]] = {}
        for o in kept:
            seen.setdefault(o.camera_id, set()).add(o.point_id)
        weak = {c: len(p) for c, p in seen.items() if len(p) < MIN_CAMERA_POINTS}
        if not weak:
            break
        weak_cams.update(weak)
        kept = [o for o in kept if o.camera_id not in weak]
    if not kept:
        return _initial_outcome("refused", ["no observable points remain (every point is single-view or near-zero parallax)"],
                                kept=[], cheir_excl=cheir_excl, parallax_excl=parallax_excl, unobs_p=unobs_p)

    # --- components: optimise the largest; name the rest unobservable
    comps = _components(cam_ids, sorted(usable_points), kept)
    main: dict[str, Any] = comps[0] if comps else {"cameras": [], "points": [], "n_observations": 0}
    unobs_c: list[dict[str, str]] = []
    comp_of_cam = {c: i for i, comp in enumerate(comps) for c in comp["cameras"]}
    for c in cam_ids:
        if c in weak_cams:
            unobs_c.append({"camera_id": c,
                            "reason": (f"observes {weak_cams[c]} usable point(s); a 6-DOF pose needs at least "
                                       f"{MIN_CAMERA_POINTS}")})
        elif c not in main["cameras"]:
            unobs_c.append({"camera_id": c,
                            "reason": (f"in disconnected component {comp_of_cam.get(c)}; only the largest component "
                                       "is optimised, its gauge and scale are its own")})
    for i, comp in enumerate(comps[1:], start=1):
        for p in comp["points"]:
            unobs_p.append({"point_id": p, "reason": f"in disconnected component {i}, not optimised"})
    kept_main = [o for o in kept if o.camera_id in set(main["cameras"]) and o.point_id in set(main["points"])]
    if len(main["cameras"]) < 2:
        return _initial_outcome("refused",
                                ["the largest observable component has fewer than two cameras; "
                                 "pose and scale are unobservable"],
                                kept=kept, comps=comps, unobs_c=unobs_c, unobs_p=unobs_p,
                                cheir_excl=cheir_excl, parallax_excl=parallax_excl)

    # --- gauge + scale anchor inside the component
    gauge: str = (gauge_camera_id if (gauge_camera_id is not None and gauge_camera_id in main["cameras"])
                  else sorted(main["cameras"])[0])
    others = sorted((c for c in main["cameras"] if c != gauge),
                    key=lambda c: (-float(np.linalg.norm(init_centres[c] - init_centres[gauge])), c))
    anchor_cam: str | None = None
    d0 = 0.0
    for c in others:
        d = float(np.linalg.norm(init_centres[c] - init_centres[gauge]))
        if d > 1e-9:
            anchor_cam, d0 = c, d
            break
    if anchor_cam is None:
        return _initial_outcome("refused",
                                ["degenerate baseline: every camera centre coincides with the gauge centre; "
                                 "translation and scale are unobservable (pure-rotation capture)"],
                                kept=kept, comps=comps, unobs_c=unobs_c, unobs_p=unobs_p,
                                cheir_excl=cheir_excl, parallax_excl=parallax_excl)
    gauge_info = {"fixed_camera": gauge, "scale_anchor": [gauge, anchor_cam], "anchor_baseline": round(d0, 6),
                  "unit": "initial-model units (not metres unless the initial geometry was metric)",
                  "note": "only the largest connected component is optimised; other components keep their initial poses"}

    sub_cams = {c: cameras[c] for c in main["cameras"]}
    sub_pts = {p: points[p] for p in main["points"]}
    prob = build_bundle_problem(sub_cams, sub_pts, kept_main, gauge_camera_id=gauge,
                                scale_anchor=(gauge, anchor_cam, d0))

    sol = solve_sparse_lm(prob["residuals"], prob["jacobian"], prob["x0"],
                          loss=loss, f_scale=f_scale, max_nfev=max_nfev)
    x = sol.x
    Rs = {gauge: init_Rt[gauge][0]}
    ts = {gauge: init_Rt[gauge][1]}
    for cid, i in prob["opt_cam_idx"].items():
        Rs[cid] = rotation_exp(x[6 * i:6 * i + 3])
        ts[cid] = x[6 * i + 3:6 * i + 6]
    Ps = {pid: x[prob["pt_start"] + 3 * i:prob["pt_start"] + 3 * i + 3] for pid, i in prob["pt_idx"].items()}

    # Exact scale normalisation about the gauge centre (the prior row only
    # holds scale near d0 during optimisation; this makes the gauge exact).
    Cg = init_centres[gauge]
    d_now = float(np.linalg.norm(camera_centre(Rs[anchor_cam], ts[anchor_cam]) - Cg))
    scale_applied = (d0 / d_now) if d_now > 1e-12 else 1.0
    if abs(scale_applied - 1.0) > 1e-12:
        for cid in Rs:
            if cid == gauge:
                continue
            C = camera_centre(Rs[cid], ts[cid])
            C_new = Cg + scale_applied * (C - Cg)
            ts[cid] = -Rs[cid] @ C_new
        for pid in Ps:
            Ps[pid] = Cg + scale_applied * (Ps[pid] - Cg)
    gauge_info["scale_normalisation_applied"] = round(float(scale_applied), 8)

    # --- cheirality at the solution over every kept observation
    final_Rt_all = {c: (Rs.get(c, init_Rt[c][0]), ts.get(c, init_Rt[c][1])) for c in cam_ids}
    final_P_all = {p: (Ps.get(p, init_P[p])) for p in pt_ids}
    errs_all = _errors_px(final_Rt_all, final_P_all, kept, intrinsics)
    init_errs_all = _errors_px(init_Rt, init_P, kept, intrinsics)
    cheir_final = 0
    for o in kept_main:
        R, t = Rs[o.camera_id], ts[o.camera_id]
        if float((R @ Ps[o.point_id] + t)[2]) <= 1e-6:
            cheir_final += 1

    # --- covariances (dense inverse only for modest problems)
    cam_covs: dict[str, np.ndarray | None] = {gauge: None}
    pt_covs: dict[str, np.ndarray | None] = {}
    cov_status = "unavailable"
    if prob["n_params"] <= cov_max_params and sol.jac is not None:
        try:
            H = (sol.jac.T @ sol.jac).tocsc() + 1e-12 * identity(sol.jac.shape[1], format="csc")
            Hinv = np.linalg.inv(H.toarray())
            for cid, i in prob["opt_cam_idx"].items():
                cam_covs[cid] = Hinv[6 * i:6 * i + 6, 6 * i:6 * i + 6].copy()
            for pid, i in prob["pt_idx"].items():
                off = prob["pt_start"] + 3 * i
                pt_covs[pid] = Hinv[off:off + 3, off:off + 3].copy()
            cov_status = "computed"
        except (RuntimeError, np.linalg.LinAlgError):
            cov_status = "unavailable"
    elif prob["n_params"] > cov_max_params:
        cov_status = f"skipped_large (n_params={prob['n_params']} > {cov_max_params})"

    cams_out = {}
    for c in cam_ids:
        if c in Rs:
            cams_out[c] = (Rs[c], ts[c], cam_covs.get(c), True)
        else:
            cams_out[c] = (init_Rt[c][0], init_Rt[c][1], None, False)
    pts_out = {}
    for p in pt_ids:
        if p in Ps:
            pts_out[p] = (Ps[p], pt_covs.get(p), True)
        else:
            pts_out[p] = (init_P[p], None, False)

    reasons: list[str] = []
    status = "optimised" if sol.success else "failed"
    if not sol.success:
        reasons.append(f"solver did not converge: {sol.message} (status {sol.status})")
    if cheir_final:
        status = "refused"
        reasons.append(f"{cheir_final} kept observation(s) end with the point behind its camera; "
                       "the refined geometry is not physical and must not be adopted")
    attempted_errors = errs_all
    if status != "optimised":
        # Roll back: a non-converged or refused solve must never hand back
        # geometry that may be non-physical. Returned diagnostics then describe
        # the initial geometry; the discarded attempt stays in attempted_*.
        cams_out = {c: (init_Rt[c][0], init_Rt[c][1], None, False) for c in cam_ids}
        pts_out = {p: (init_P[p], None, False) for p in pt_ids}
        errs_all = _errors_px(init_Rt, init_P, kept, intrinsics)
        gauge_info["rolled_back"] = True
    else:
        gauge_info["rolled_back"] = False
    _main_keys = {(o.camera_id, o.point_id) for o in kept_main}
    outcome = _finish(status, cams_out=cams_out, pts_out=pts_out, kept_opt=kept_main,
                      obs_errors=errs_all, init_errs={k: init_errs_all[k] for k in _main_keys if k in init_errs_all},
                      stats_errors={k: errs_all[k] for k in _main_keys if k in errs_all},
                      seconds_extra=time.perf_counter() - t00, reasons=reasons,
                      gauge_info=gauge_info, comps=comps, unobs_c=unobs_c, unobs_p=unobs_p,
                      cheir_excl=cheir_excl, cheir_final=cheir_final,
                      parallax_excl=parallax_excl, cov_status=cov_status, sol=sol)
    if status != "optimised":
        att_vals = [attempted_errors[k] for k in _main_keys
                    if math.isfinite(attempted_errors.get(k, float("inf")))]
        outcome.rolled_back = True
        if att_vals:
            outcome.attempted_final_median_reprojection_px = round(float(np.median(att_vals)), 4)
            outcome.attempted_final_rmse_px = round(float(np.sqrt(np.mean(np.square(att_vals)))), 4)
    if cheir_final:
        outcome.refusal_reasons = reasons
    return outcome
