"""Relative-to-metric depth scale anchor estimation.

Aligns monocular relative depth to metric scale using sparse SfM points as
the reference. Never claims metric accuracy without a measured baseline:
when no sparse reference exists or no valid matches are found,
``scale_factor`` is ``None`` with reason ``"no_scale_reference"``.

All geometry stays in CPU memory; no neural inference, no model downloads,
no COLMAP re-runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from engine.math import Quat, Vec3
from reconstruction.backend.interface import ReconstructedCameraPose


def _as_position(item) -> tuple[float, float, float]:
    """Extract an (x, y, z) position from a ReconstructedPoint-like object or a plain triple."""
    pos = getattr(item, "position", None)
    if pos is not None:
        return (float(pos[0]), float(pos[1]), float(pos[2]))
    return (float(item[0]), float(item[1]), float(item[2]))


def _sparse_evidence_ids(item) -> list[str]:
    """Return source evidence ids for a sparse point when available."""
    ids = getattr(item, "source_evidence_ids", None)
    if ids is not None:
        return [str(i) for i in ids]
    return []


def _camera_forward(pose: ReconstructedCameraPose) -> np.ndarray:
    """Unit vector of the camera's optical axis in world space (camera-to-world rotation applied to +Z)."""
    w, x, y, z = (float(c) for c in pose.rotation)
    quat = Quat(w=w, x=x, y=y, z=z).normalized()
    f = quat.rotate(Vec3(0.0, 0.0, 1.0))
    return np.array([f.x, f.y, f.z], dtype=float)


def _camera_depth(pose: ReconstructedCameraPose, point_world: np.ndarray) -> float:
    """Camera-relative depth of a world point along the optical axis. Non-positive = behind camera."""
    cam_center = np.array(pose.position, dtype=float)
    forward = _camera_forward(pose)
    return float(np.dot(point_world - cam_center, forward))


@dataclass(frozen=True)
class ScaleAnchorResult:
    """Outcome of relative-to-metric scale estimation."""

    scale_factor: Optional[float] = None
    scale_uncertainty: Optional[float] = None
    aligned_points: list[tuple[Vec3, Vec3]] = field(default_factory=list)
    matched_pairs: list[dict] = field(default_factory=list)
    quality: dict = field(default_factory=dict)
    reason: str = "no_scale_reference"


def estimate_scale_factor(
    dense_depth_points: list,
    sparse_points: list,
    sparse_camera_poses: list[ReconstructedCameraPose],
    max_nearest_distance_m: float = 0.5,
) -> ScaleAnchorResult:
    """Estimate the scale factor aligning relative depth to sparse SfM points.

    For each sparse point, find the nearest depth point; compute the ratio
    of camera-relative depths (sparse_depth / dense_depth); the median of
    ratios is the scale factor. Scale uncertainty is the robust MAD of the
    log ratios converted to a sigma estimate.

    Returns ``scale_factor=None`` with reason ``"no_scale_reference"`` when
    sparse points are empty, dense points are empty, or no valid matches
    exist within ``max_nearest_distance_m``.

    Raises ``ValueError`` on malformed input.
    """
    if dense_depth_points is None:
        raise ValueError("dense_depth_points must not be None")
    if sparse_points is None:
        raise ValueError("sparse_points must not be None")
    if sparse_camera_poses is None:
        raise ValueError("sparse_camera_poses must not be None")

    if len(sparse_points) == 0:
        return ScaleAnchorResult(reason="no_scale_reference")
    if len(dense_depth_points) == 0:
        return ScaleAnchorResult(reason="no_scale_reference")
    if len(sparse_camera_poses) == 0:
        return ScaleAnchorResult(reason="no_scale_reference")

    sparse_arr = np.array([_as_position(p) for p in sparse_points], dtype=float)
    dense_arr = np.array([_as_position(p) for p in dense_depth_points], dtype=float)

    if sparse_arr.ndim != 2 or sparse_arr.shape[1] != 3:
        raise ValueError("sparse_points must be a list of (x, y, z) triples")
    if dense_arr.ndim != 2 or dense_arr.shape[1] != 3:
        raise ValueError("dense_depth_points must be a list of (x, y, z) triples")

    # Nearest depth point for every sparse point.
    diff = sparse_arr[:, None, :] - dense_arr[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=2))
    nearest_idx = np.argmin(dist, axis=1)
    nearest_dist = dist[np.arange(len(sparse_arr)), nearest_idx]

    valid = nearest_dist <= max_nearest_distance_m
    if int(valid.sum()) == 0:
        return ScaleAnchorResult(reason="no_scale_reference")

    ratios: list[float] = []
    aligned: list[tuple[np.ndarray, np.ndarray]] = []
    pairs: list[dict] = []

    for i in range(len(sparse_arr)):
        if not valid[i]:
            continue
        s_pt = sparse_arr[i]
        d_pt = dense_arr[int(nearest_idx[i])]

        # Pick a camera: prefer one listing this sparse point in source_evidence_ids,
        # otherwise the camera whose centre is closest to the sparse point.
        chosen: Optional[ReconstructedCameraPose] = None
        sparse_item = sparse_points[i]
        ev_ids = _sparse_evidence_ids(sparse_item)
        for pose in sparse_camera_poses:
            if pose.evidence_id in ev_ids:
                chosen = pose
                break
        if chosen is None:
            cam_positions = np.array([p.position for p in sparse_camera_poses], dtype=float)
            cam_dist = np.sqrt(np.sum((cam_positions - s_pt) ** 2, axis=1))
            chosen = sparse_camera_poses[int(np.argmin(cam_dist))]

        sparse_depth = _camera_depth(chosen, s_pt)
        dense_depth = _camera_depth(chosen, d_pt)
        if not (np.isfinite(sparse_depth) and np.isfinite(dense_depth)):
            continue
        if sparse_depth <= 0.0 or dense_depth <= 0.0:
            continue

        ratio = sparse_depth / dense_depth
        ratios.append(ratio)
        aligned.append((s_pt, d_pt))
        pairs.append({
            "sparse_index": int(i),
            "dense_index": int(nearest_idx[i]),
            "sparse_depth": sparse_depth,
            "dense_depth": dense_depth,
            "ratio": ratio,
            "distance_m": float(nearest_dist[i]),
            "camera_evidence_id": chosen.evidence_id,
        })

    if len(ratios) == 0:
        return ScaleAnchorResult(reason="no_scale_reference")

    ratios_arr = np.array(ratios, dtype=float)
    scale_factor = float(np.median(ratios_arr))

    # Robust uncertainty: MAD of log ratios -> sigma (1.4826 * MAD is a consistent
    # estimator of std for normal data); folded into relative scale uncertainty.
    log_ratios = np.log(ratios_arr)
    median_log = float(np.median(log_ratios))
    mad = float(np.median(np.abs(log_ratios - median_log)))
    scale_uncertainty = float(scale_factor * mad * 1.4826)

    quality = {
        "n_matched": int(len(ratios)),
        "n_sparse": int(len(sparse_points)),
        "n_dense": int(len(dense_depth_points)),
        "scale_factor": scale_factor,
        "scale_uncertainty": scale_uncertainty,
        "ratio_min": float(np.min(ratios_arr)),
        "ratio_max": float(np.max(ratios_arr)),
        "ratio_std": float(np.std(ratios_arr)),
        "median_abs_deviation": mad,
        "nearest_distance_max": float(np.max(nearest_dist[valid])),
        "nearest_distance_mean": float(np.mean(nearest_dist[valid])),
        "matched_fraction": float(len(ratios)) / float(len(sparse_points)),
    }

    aligned_points = [(Vec3(float(a[0]), float(a[1]), float(a[2])),
                       Vec3(float(b[0]), float(b[1]), float(b[2]))) for a, b in aligned]

    return ScaleAnchorResult(
        scale_factor=scale_factor,
        scale_uncertainty=scale_uncertainty,
        aligned_points=aligned_points,
        matched_pairs=pairs,
        quality=quality,
        reason="ok",
    )


__all__ = [
    "ScaleAnchorResult",
    "estimate_scale_factor",
]
