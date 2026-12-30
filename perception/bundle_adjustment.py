"""Bundle adjustment over 3D points and camera poses (perception adapter).

The canonical implementation lives in ``engine.core.bundle_adjustment``
(every layer may import engine.core; perception/reconstruction sibling
imports are forbidden). This module preserves the perception-facing API --
``CameraParams`` carrying ``world_ir`` intrinsics, ``CameraObservation``,
``Point3D``, ``run_bundle_adjustment`` -- by converting to the core types,
delegating, and converting results back. Semantics (gauge fixing, scale
anchor, cheirality/parallax/component refusals, diagnostics) are the core
module's; see its docstring.

Conventions: camera pose world->camera ``x_cam = R @ X_world + t``; camera
0 (first sorted, or ``gauge_camera_id``) is fixed as gauge; scale is held
at the initial gauge-to-anchor baseline. No accuracy claim is made.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from engine.core.bundle_adjustment import (
    CoreCameraObservation,
    CoreCameraParams,
    CorePoint3D,
    PinholeIntrinsics,
)
from engine.core.bundle_adjustment import (
    build_bundle_problem as _core_build,
)
from engine.core.bundle_adjustment import (
    run_bundle_adjustment as _core_run,
)
from engine.core.sparse_linalg import LMResult
from world_ir.camera import (  # noqa: F401  (re-exported names kept for existing importers)
    CameraIntrinsics,
    PinholeCamera,
    quat_to_matrix,
)


class BundleAdjustmentError(ValueError):
    pass


@dataclass(frozen=True)
class CameraObservation:
    """One 2D observation of one 3D point in one camera."""
    camera_id: str
    point_id: str
    u: float          # observed pixel column
    v: float          # observed pixel row
    sigma_px: float   # pixel noise estimate, > 0


@dataclass(frozen=True)
class CameraParams:
    """One camera's intrinsics and current pose estimate."""
    camera_id: str
    intrinsics: CameraIntrinsics
    # world->camera rotation (3x3) and translation (3,)
    R: np.ndarray
    t: np.ndarray


@dataclass(frozen=True)
class Point3D:
    """One 3D point estimate."""
    point_id: str
    position: np.ndarray   # (3,) in world coordinates


@dataclass
class CameraResult:
    """Refined result for one camera."""
    camera_id: str
    R: np.ndarray
    t: np.ndarray
    cov: np.ndarray | None      # 6x6 over (rot_log(3), t(3)); None for the gauge camera
    n_observations: int
    median_reprojection_px: float
    centre: np.ndarray | None = None
    optimised: bool = True


@dataclass
class PointResult:
    """Refined result for one 3D point."""
    point_id: str
    position: np.ndarray
    cov: np.ndarray | None      # 3x3
    n_observations: int
    median_reprojection_px: float
    optimised: bool = True


@dataclass
class BundleAdjustmentResult:
    """Full BA result (diagnostics mirror engine.core.bundle_adjustment)."""
    status: str                 # "optimised" | "failed" | "refused" | "unavailable"
    cameras: dict[str, CameraResult]
    points: dict[str, PointResult]
    observations: dict[str, float]   # "camera_id|point_id" -> reprojection_px
    median_reprojection_px: float
    n_cameras: int
    n_points: int
    n_observations: int
    n_kept: int               # observations kept after visibility filtering
    seconds: float
    nfev: int
    optimality: float
    message: str
    lm_result: LMResult | None
    initial_median_reprojection_px: float = 0.0
    initial_rmse_px: float = 0.0
    final_rmse_px: float = 0.0
    inlier_count: int = 0
    outlier_count: int = 0
    inlier_px: float = 4.0
    gauge: dict = field(default_factory=dict)
    components: list = field(default_factory=list)
    unobservable_cameras: list = field(default_factory=list)
    unobservable_points: list = field(default_factory=list)
    cheirality_excluded_observations: int = 0
    cheirality_violations_final: int = 0
    parallax_excluded_points: list = field(default_factory=list)
    cov_status: str = "unavailable"
    refusal_reasons: list = field(default_factory=list)
    rolled_back: bool = False
    attempted_final_median_reprojection_px: float = 0.0
    attempted_final_rmse_px: float = 0.0


def _core_intrinsics(k: Any) -> PinholeIntrinsics:
    return PinholeIntrinsics(
        fx=float(k.fx), fy=float(k.fy), cx=float(k.cx), cy=float(k.cy),
        width=int(k.width), height=int(k.height),
        k1=float(getattr(k, "k1", 0.0)), k2=float(getattr(k, "k2", 0.0)),
        p1=float(getattr(k, "p1", 0.0)), p2=float(getattr(k, "p2", 0.0)),
        k3=float(getattr(k, "k3", 0.0)),
    )


def _to_core(cameras, points, observations):
    core_cams = {
        cid: CoreCameraParams(cid, _core_intrinsics(cp.intrinsics),
                              np.asarray(cp.R, dtype=np.float64), np.asarray(cp.t, dtype=np.float64).reshape(3))
        for cid, cp in cameras.items()
    }
    core_pts = {pid: CorePoint3D(pid, np.asarray(p.position, dtype=np.float64).reshape(3))
                for pid, p in points.items()}
    core_obs = [CoreCameraObservation(o.camera_id, o.point_id, float(o.u), float(o.v), float(o.sigma_px))
                for o in observations]
    return core_cams, core_pts, core_obs


def build_bundle_problem(
    cameras: Mapping[str, CameraParams],
    points: Mapping[str, Point3D],
    observations: Sequence[CameraObservation],
) -> dict[str, Any]:
    """Assemble the sparse BA problem (delegates to engine.core)."""
    core_cams, core_pts, core_obs = _to_core(cameras, points, observations)
    prob = _core_build(core_cams, core_pts, core_obs)
    kept_ids = {(o.camera_id, o.point_id, o.u, o.v) for o in prob["kept"]}
    # Rebuild the perception-typed kept list in original order.
    kept = [o for o in observations
            if (o.camera_id, o.point_id, float(o.u), float(o.v)) in kept_ids]
    cam_ids = prob["cam_ids"]
    return {
        "x0": prob["x0"],
        "n_params": prob["n_params"],
        "residuals": prob["residuals"],
        "jacobian": prob["jacobian"],
        "shape": prob["shape"],
        "kept": kept,
        "cam_ids": cam_ids,
        "pt_ids": prob["pt_ids"],
        "cam_idx": {cid: i for i, cid in enumerate(cam_ids)},
        "pt_idx": prob["pt_idx"],
        "opt_cam_idx": prob["opt_cam_idx"],
        "cam_param_start": 0,
        "pt_param_start": prob["pt_start"],
        "n_obs": prob["n_obs"],
        "n_residuals": prob["n_residuals"],
        "gauge_camera_id": prob["gauge_camera_id"],
    }


def run_bundle_adjustment(
    cameras: Mapping[str, CameraParams],
    points: Mapping[str, Point3D],
    observations: Sequence[CameraObservation],
    *,
    loss: str = "cauchy",
    f_scale: float = 1.0,
    max_nfev: int = 100,
    inlier_px: float = 4.0,
    min_parallax_deg: float = 0.5,
) -> BundleAdjustmentResult:
    """Run bundle adjustment: optimise camera poses and 3D point positions.

    Delegates to ``engine.core.bundle_adjustment``; see its docstring for
    gauge, scale-anchor, cheirality and component handling. Cameras/points
    outside the optimised component are returned at their initial values
    and named in ``unobservable_*``.
    """
    core_cams, core_pts, core_obs = _to_core(cameras, points, observations)
    out = _core_run(core_cams, core_pts, core_obs, loss=loss, f_scale=f_scale,
                    max_nfev=max_nfev, inlier_px=inlier_px, min_parallax_deg=min_parallax_deg)
    cam_results = {
        cid: CameraResult(cid, c.R, c.t, c.cov, c.n_observations,
                          c.median_reprojection_px, centre=c.centre, optimised=c.optimised)
        for cid, c in out.cameras.items()
    }
    pt_results = {
        pid: PointResult(pid, p.position, p.cov, p.n_observations,
                         p.median_reprojection_px, optimised=p.optimised)
        for pid, p in out.points.items()
    }
    return BundleAdjustmentResult(
        status=out.status,
        cameras=cam_results,
        points=pt_results,
        observations={f"{c}|{p}": v for (c, p), v in out.observations.items()},
        median_reprojection_px=out.final_median_reprojection_px,
        n_cameras=out.n_cameras,
        n_points=out.n_points,
        n_observations=out.n_observations,
        n_kept=out.n_observations,
        seconds=out.seconds,
        nfev=out.nfev,
        optimality=out.optimality,
        message=out.message,
        lm_result=out.lm_result,
        initial_median_reprojection_px=out.initial_median_reprojection_px,
        initial_rmse_px=out.initial_rmse_px,
        final_rmse_px=out.final_rmse_px,
        inlier_count=out.inlier_count,
        outlier_count=out.outlier_count,
        inlier_px=out.inlier_px,
        gauge=dict(out.gauge),
        components=list(out.components),
        unobservable_cameras=list(out.unobservable_cameras),
        unobservable_points=list(out.unobservable_points),
        cheirality_excluded_observations=out.cheirality_excluded_observations,
        cheirality_violations_final=out.cheirality_violations_final,
        parallax_excluded_points=list(out.parallax_excluded_points),
        cov_status=out.cov_status,
        refusal_reasons=list(out.refusal_reasons),
        rolled_back=out.rolled_back,
        attempted_final_median_reprojection_px=out.attempted_final_median_reprojection_px,
        attempted_final_rmse_px=out.attempted_final_rmse_px,
    )


__all__ = [
    "BundleAdjustmentError",
    "CameraObservation",
    "CameraParams",
    "Point3D",
    "CameraResult",
    "PointResult",
    "BundleAdjustmentResult",
    "build_bundle_problem",
    "run_bundle_adjustment",
]
