"""Native Rust point-cloud registration kernel.

Provides high-performance CPU kernels for point-cloud processing,
registration, and geometric operations via the reality_engine_native Rust extension.

Falls back to pure-Python/numpy implementations when the Rust extension
is not available, preserving correctness (with reduced performance).

This module is the production integration point for the Rust geometry core.
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)

# Try to import the Rust native extension
try:
    import reality_engine_native as _ren
    _RUST_AVAILABLE = True
except ImportError:
    _ren = None
    _RUST_AVAILABLE = False
    logger.warning("reality_engine_native Rust extension not available; using Python fallback")


def is_rust_available() -> bool:
    """Return True if the Rust native extension is loaded."""
    return _RUST_AVAILABLE


def transform_pointcloud(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Transform a point cloud by a 4x4 matrix.

    Args:
        points: (N, 3) array of 3D points.
        matrix: (4, 4) transformation matrix.

    Returns:
        (N, 3) transformed points.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    mat = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
    if _RUST_AVAILABLE:
        flat_mat = mat.flatten().tolist()
        pts_list = pts.tolist()
        pc = _ren.PointCloud(pts_list)
        result = pc.transform(flat_mat)
        return np.asarray(result.points, dtype=np.float64)
    # Python fallback
    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    homogeneous = np.hstack([pts, ones])
    transformed = (mat @ homogeneous.T).T
    return transformed[:, :3]


def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """Downsample a point cloud using voxel grid.

    Args:
        points: (N, 3) array of 3D points.
        voxel_size: Voxel size in world units.

    Returns:
        (M, 3) downsampled points (one per voxel).
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if _RUST_AVAILABLE:
        result = _ren.voxel_downsample(pts.tolist(), float(voxel_size))
        return np.asarray(result, dtype=np.float64)
    # Python fallback
    if voxel_size <= 0:
        return pts.copy()
    inv = 1.0 / voxel_size
    seen = set()
    keep = []
    for i, p in enumerate(pts):
        key = (int(np.floor(p[0] * inv)), int(np.floor(p[1] * inv)), int(np.floor(p[2] * inv)))
        if key not in seen:
            seen.add(key)
            keep.append(i)
    return pts[keep]


def nearest_neighbors(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find nearest neighbor in target for each source point.

    Args:
        source: (N, 3) query points.
        target: (M, 3) reference points.

    Returns:
        (indices, distances) arrays of length N.
    """
    src = np.asarray(source, dtype=np.float64).reshape(-1, 3)
    tgt = np.asarray(target, dtype=np.float64).reshape(-1, 3)
    if _RUST_AVAILABLE:
        idx, dist = _ren.nearest_neighbors_parallel(src.tolist(), tgt.tolist())
        return np.asarray(idx, dtype=np.int64), np.asarray(dist, dtype=np.float64)
    # Python fallback
    from scipy.spatial import cKDTree
    tree = cKDTree(tgt)
    dist, idx = tree.query(src, k=1)
    return np.asarray(idx, dtype=np.int64), np.asarray(dist, dtype=np.float64)


def icp_registration(
    source: np.ndarray,
    target: np.ndarray,
    max_iterations: int = 50,
    tolerance: float = 1e-6,
) -> dict:
    """Iterative Closest Point registration (point-to-point).

    Args:
        source: (N, 3) source points.
        target: (M, 3) target points.
        max_iterations: Maximum ICP iterations.
        tolerance: Convergence tolerance on RMSE change.

    Returns:
        dict with keys: rotation (3,3), translation (3,), rmse (float), iterations (int).
    """
    src = np.asarray(source, dtype=np.float64).reshape(-1, 3)
    tgt = np.asarray(target, dtype=np.float64).reshape(-1, 3)
    if _RUST_AVAILABLE:
        rot_flat, trans, rmse, iters = _ren.icp_point_to_point(
            src.tolist(), tgt.tolist(), max_iterations, tolerance
        )
        rot = np.asarray(rot_flat, dtype=np.float64).reshape(3, 3)
        trans = np.asarray(trans, dtype=np.float64)
        return {
            "rotation": rot,
            "translation": trans,
            "rmse": float(rmse),
            "iterations": int(iters),
            "backend": "rust",
        }
    # Python fallback using scipy
    from scipy.spatial.transform import Rotation
    from scipy.spatial import cKDTree

    r = np.eye(3)
    t = np.zeros(3)
    prev_rmse = float("inf")

    for it in range(max_iterations):
        transformed = (r @ src.T).T + t
        tree = cKDTree(tgt)
        dist, idx = tree.query(transformed)
        rmse = float(np.sqrt(np.mean(dist ** 2)))

        if abs(prev_rmse - rmse) < tolerance:
            return {
                "rotation": r,
                "translation": t,
                "rmse": rmse,
                "iterations": it + 1,
                "backend": "python",
            }
        prev_rmse = rmse

        # Compute centroids
        src_centroid = transformed.mean(axis=0)
        tgt_centroid = tgt[idx].mean(axis=0)

        # Cross-covariance
        h = (transformed - src_centroid).T @ (tgt[idx] - tgt_centroid)
        u, s, vt = np.linalg.svd(h)
        r_new = vt.T @ u.T
        if np.linalg.det(r_new) < 0:
            vt[-1, :] *= -1
            r_new = vt.T @ u.T

        t_new = tgt_centroid - r_new @ src_centroid
        r = r_new @ r
        t = r_new @ t + t_new

    return {
        "rotation": r,
        "translation": t,
        "rmse": prev_rmse,
        "iterations": max_iterations,
        "backend": "python",
    }


def compute_rmse(
    source: np.ndarray,
    target: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> float:
    """Compute RMSE between source and target after applying transform."""
    src = np.asarray(source, dtype=np.float64).reshape(-1, 3)
    tgt = np.asarray(target, dtype=np.float64).reshape(-1, 3)
    rot = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    trans = np.asarray(translation, dtype=np.float64).reshape(3)
    if _RUST_AVAILABLE:
        return float(_ren.compute_rmse(src.tolist(), tgt.tolist(), rot.flatten().tolist(), trans.tolist()))
    # Python fallback
    transformed = (rot @ src.T).T + trans
    from scipy.spatial import cKDTree
    tree = cKDTree(tgt)
    dist, _ = tree.query(transformed)
    return float(np.sqrt(np.mean(dist ** 2)))


def voxel_stats(points: np.ndarray, voxel_size: float) -> dict:
    """Compute voxel grid statistics."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if _RUST_AVAILABLE:
        count, ratio, vs = _ren.voxel_stats(pts.tolist(), float(voxel_size))
        return {"kept_points": count, "ratio": ratio, "voxel_size": vs}
    # Python fallback
    keep = voxel_downsample(pts, voxel_size)
    return {"kept_points": len(keep), "ratio": len(keep) / len(pts), "voxel_size": voxel_size}


__all__ = [
    "is_rust_available",
    "transform_pointcloud",
    "voxel_downsample",
    "nearest_neighbors",
    "icp_registration",
    "compute_rmse",
    "voxel_stats",
]