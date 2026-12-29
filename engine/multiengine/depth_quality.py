"""Depth quality evaluation against sparse SfM reference points.

Aligns a depth map to sparse SfM points before computing errors using
scale-invariant alignment (median ratio of sparse depth to sampled depth).
Returns ``None`` for error metrics when no valid overlap exists between the
depth map and the sparse points -- never fabricates accuracy.

All geometry stays in CPU memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from engine.math import Quat, Vec3
from reconstruction.backend.interface import ReconstructedCameraPose
from reconstruction.calibration.camera import CameraIntrinsics, camera_from_pose
from world_ir.camera import PinholeCamera


def _default_intrinsics(width: int, height: int) -> CameraIntrinsics:
    """A neutral pinhole model derived from image dimensions when no real
    intrinsics are available. Focal length = max dimension; principal point
    at centre. Never claimed to be calibrated."""
    f = float(max(width, height))
    return CameraIntrinsics(fx=f, fy=f, cx=width / 2.0, cy=height / 2.0,
                            width=width, height=height)


def _camera_forward(pose: ReconstructedCameraPose) -> np.ndarray:
    w, x, y, z = (float(c) for c in pose.rotation)
    quat = Quat(w=w, x=x, y=y, z=z).normalized()
    f = quat.rotate(Vec3(0.0, 0.0, 1.0))
    return np.array([f.x, f.y, f.z], dtype=float)


def _camera_depth(pose: ReconstructedCameraPose, point_world: np.ndarray) -> float:
    cam_center = np.array(pose.position, dtype=float)
    forward = _camera_forward(pose)
    return float(np.dot(point_world - cam_center, forward))


@dataclass(frozen=True)
class DepthQualityResult:
    """Outcome of depth map quality evaluation."""

    abs_rel: Optional[float] = None
    rmse: Optional[float] = None
    delta1: Optional[float] = None
    delta2: Optional[float] = None
    delta3: Optional[float] = None
    completeness: float = 0.0
    valid_pixel_ratio: float = 0.0
    inlier_count: int = 0
    total_count: int = 0
    aligned_pairs: list[dict] = field(default_factory=list)
    reason: str = "no_overlap"


def evaluate_depth_quality(
    depth_map: np.ndarray,
    sparse_points: list,
    camera_poses: list[ReconstructedCameraPose],
    intrinsics: Optional[CameraIntrinsics] = None,
) -> DepthQualityResult:
    """Evaluate depth map quality against sparse SfM points.

    Projects each sparse point into each camera view, samples the depth map
    at the projected pixel, and collects (sparse_depth, sampled_depth) pairs.
    Aligns via the median ratio (scale-invariant), then computes abs_rel,
    rmse, delta1/2/3 on the aligned values.

    Returns None for all error metrics when there is no valid overlap.

    Raises ValueError on malformed input.
    """
    if depth_map is None:
        raise ValueError("depth_map must not be None")
    if not isinstance(depth_map, np.ndarray):
        raise ValueError(f"depth_map must be a numpy array, got {type(depth_map).__name__}")
    if depth_map.ndim != 2:
        raise ValueError(f"depth_map must be 2D, got shape {depth_map.shape}")
    if sparse_points is None:
        raise ValueError("sparse_points must not be None")
    if camera_poses is None:
        raise ValueError("camera_poses must not be None")

    height, width = depth_map.shape
    if intrinsics is None:
        intrinsics = _default_intrinsics(width, height)

    if len(sparse_points) == 0:
        return DepthQualityResult(reason="no_overlap")
    if len(camera_poses) == 0:
        return DepthQualityResult(reason="no_overlap")

    poses_by_id = {p.evidence_id: p for p in camera_poses}

    depth_valid = np.isfinite(depth_map) & (depth_map > 0.0)
    total_pixels = int(depth_map.size)
    valid_pixel_count = int(depth_valid.sum())
    valid_pixel_ratio = valid_pixel_count / total_pixels if total_pixels > 0 else 0.0

    pairs: list[dict] = []
    sparse_matched = 0

    for sparse_item in sparse_points:
        s_pt = np.array([float(v) for v in _as_position(sparse_item)], dtype=float)
        ev_ids = _sparse_evidence_ids(sparse_item)

        # Try cameras that observe this point first, then all cameras.
        candidate_poses = [poses_by_id[eid] for eid in ev_ids if eid in poses_by_id]
        if not candidate_poses:
            candidate_poses = list(camera_poses)

        best = None  # (abs(u-cx), abs(v-cy), pose, u, v, sparse_depth)
        for pose in candidate_poses:
            cam = camera_from_pose(intrinsics, pose)
            proj = cam.project(Vec3(float(s_pt[0]), float(s_pt[1]), float(s_pt[2])))
            if proj is None:
                continue
            u, v = proj
            ui, vi = int(round(u)), int(round(v))
            if not (0 <= ui < width and 0 <= vi < height):
                continue
            if not depth_valid[vi, ui]:
                continue
            sparse_depth = _camera_depth(pose, s_pt)
            if not np.isfinite(sparse_depth) or sparse_depth <= 0.0:
                continue
            # Prefer the projection nearest the principal point (most central).
            score = abs(u - intrinsics.cx) + abs(v - intrinsics.cy)
            if best is None or score < best[0]:
                best = (score, pose, ui, vi, sparse_depth)

        if best is None:
            continue

        _, pose, ui, vi, sparse_depth = best
        sampled_depth = float(depth_map[vi, ui])
        if not np.isfinite(sampled_depth) or sampled_depth <= 0.0:
            continue

        pairs.append({
            "sparse_depth": sparse_depth,
            "sampled_depth": sampled_depth,
            "pixel_u": ui,
            "pixel_v": vi,
            "camera_evidence_id": pose.evidence_id,
        })
        sparse_matched += 1

    total_count = len(sparse_points)
    completeness = sparse_matched / total_count if total_count > 0 else 0.0
    inlier_count = len(pairs)

    if inlier_count == 0:
        return DepthQualityResult(
            completeness=completeness,
            valid_pixel_ratio=valid_pixel_ratio,
            inlier_count=0,
            total_count=total_count,
            aligned_pairs=[],
            reason="no_overlap",
        )

    sparse_depths = np.array([p["sparse_depth"] for p in pairs], dtype=float)
    sampled_depths = np.array([p["sampled_depth"] for p in pairs], dtype=float)

    # Scale-invariant alignment: median ratio of sparse_depth / sampled_depth.
    ratios = sparse_depths / sampled_depths
    scale = float(np.median(ratios))
    aligned_pred = sampled_depths * scale

    # Error metrics on aligned values.
    abs_rel = float(np.mean(np.abs(sparse_depths - aligned_pred) / sparse_depths))
    rmse = float(np.sqrt(np.mean((sparse_depths - aligned_pred) ** 2)))

    ratio_clip = np.maximum(sparse_depths / aligned_pred, aligned_pred / sparse_depths)
    delta1 = float(np.mean(ratio_clip < 1.25))
    delta2 = float(np.mean(ratio_clip < 1.25 ** 2))
    delta3 = float(np.mean(ratio_clip < 1.25 ** 3))

    aligned_pairs = [
        {
            "sparse_depth": float(p["sparse_depth"]),
            "sampled_depth": float(p["sampled_depth"]),
            "aligned_depth": float(p["sampled_depth"] * scale),
            "pixel_u": p["pixel_u"],
            "pixel_v": p["pixel_v"],
            "camera_evidence_id": p["camera_evidence_id"],
        }
        for p in pairs
    ]

    return DepthQualityResult(
        abs_rel=abs_rel,
        rmse=rmse,
        delta1=delta1,
        delta2=delta2,
        delta3=delta3,
        completeness=completeness,
        valid_pixel_ratio=valid_pixel_ratio,
        inlier_count=inlier_count,
        total_count=total_count,
        aligned_pairs=aligned_pairs,
        reason="ok",
    )


def _as_position(item) -> tuple[float, float, float]:
    pos = getattr(item, "position", None)
    if pos is not None:
        return (float(pos[0]), float(pos[1]), float(pos[2]))
    return (float(item[0]), float(item[1]), float(item[2]))


def _sparse_evidence_ids(item) -> list[str]:
    ids = getattr(item, "source_evidence_ids", None)
    if ids is not None:
        return [str(i) for i in ids]
    return []


__all__ = [
    "DepthQualityResult",
    "evaluate_depth_quality",
]
