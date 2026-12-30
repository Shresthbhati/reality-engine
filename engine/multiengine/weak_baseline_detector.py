"""Weak-baseline detection for multi-view reconstruction.

Detects camera pairs with insufficient baseline separation, which leads to
poor triangulation and unreliable depth estimation.  A baseline is considered
weak when the angle between two camera viewing directions is small relative
to their separation distance, or when the baseline-to-depth ratio is too low.

All functions are CPU-only (NumPy + optional OpenCV) and do not require GPU.
No model weights are needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class BaselineInfo:
    """Result of baseline analysis for a pair of cameras."""

    camera_id_a: str
    camera_id_b: str
    baseline_angle_deg: float          # angle between viewing directions (degrees)
    baseline_distance_m: float | None  # physical baseline distance (metres), if scale known
    depth_m: float | None              # scene depth estimate (metres), if known
    baseline_to_depth_ratio: float | None  # baseline / depth, if both available
    is_weak: bool                      # True if baseline is weak for triangulation
    reason: str | None                 # reason for weak/strong classification


@dataclass(frozen=True)
class BaselineReport:
    """Aggregate baseline analysis for a set of camera pairs."""

    total_pairs: int
    weak_pairs: int
    strong_pairs: int
    weak_camera_ids: list[str]           # camera IDs participating in weak pairs
    min_angle_deg: float | None
    max_angle_deg: float | None
    mean_angle_deg: float | None
    mean_baseline_to_depth: float | None
    weak_pair_details: list[BaselineInfo]


# Default thresholds (tunable)
DEFAULT_MIN_ANGLE_DEG = 5.0      # below this angle, baseline is weak regardless of distance
DEFAULT_GOOD_ANGLE_DEG = 30.0    # above this angle, baseline is strong (assuming reasonable depth)
DEFAULT_MIN_BASELINE_TO_DEPTH = 0.05   # baseline/depth ratio below this is weak
DEFAULT_GOOD_BASELINE_TO_DEPTH = 0.1   # baseline/depth ratio above this is strong


def _angle_between(v1: tuple[float, float, float],
                   v2: tuple[float, float, float]) -> float:
    """Compute the angle (degrees) between two 3D vectors."""
    import numpy as np
    a = np.array(v1, dtype=np.float64)
    b = np.array(v2, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    cos_theta = float(np.dot(a, b) / (na * nb))
    cos_theta = max(-1.0, min(1.0, cos_theta))  # clamp for numerical safety
    return math.degrees(math.acos(cos_theta))


def classify_baseline(angle_deg: float,
                      baseline_to_depth: float | None,
                      min_angle_deg: float = DEFAULT_MIN_ANGLE_DEG,
                      good_angle_deg: float = DEFAULT_GOOD_ANGLE_DEG,
                      min_baseline_to_depth: float = DEFAULT_MIN_BASELINE_TO_DEPTH,
                      good_baseline_to_depth: float = DEFAULT_GOOD_BASELINE_TO_DEPTH) -> tuple[bool, str | None]:
    """Classify whether a baseline is weak or strong.

    Returns (is_weak, reason).  A baseline is weak if:
      - angle < min_angle (too little parallax), OR
      - baseline_to_depth < min_b2d (baseline too small relative to scene depth).

    Returns (False, None) if the baseline is acceptable.
    """
    if angle_deg < min_angle_deg:
        return True, f"angle {angle_deg:.1f}° < min {min_angle_deg:.1f}°"
    if baseline_to_depth is not None and baseline_to_depth < min_baseline_to_depth:
        return True, f"baseline/depth {baseline_to_depth:.3f} < min {min_baseline_to_depth:.3f}"
    return False, None


def analyze_baseline(camera_id_a: str,
                     camera_id_b: str,
                     viewing_dir_a: tuple[float, float, float],
                     viewing_dir_b: tuple[float, float, float],
                     position_a: tuple[float, float, float] | None = None,
                     position_b: tuple[float, float, float] | None = None,
                     depth_m: float | None = None,
                     min_angle_deg: float = DEFAULT_MIN_ANGLE_DEG,
                     good_angle_deg: float = DEFAULT_GOOD_ANGLE_DEG,
                     min_baseline_to_depth: float = DEFAULT_MIN_BASELINE_TO_DEPTH,
                     good_baseline_to_depth: float = DEFAULT_GOOD_BASELINE_TO_DEPTH) -> BaselineInfo:
    """Analyze the baseline between two cameras.

    Args:
        camera_id_a, camera_id_b: identifiers for the two cameras.
        viewing_dir_a, viewing_dir_b: viewing direction vectors (look direction) for each camera.
        position_a, position_b: camera positions (for baseline distance computation).
        depth_m: estimated scene depth (metres), if known.
        min_angle_deg: minimum acceptable angle between viewing directions.
        good_angle_deg: angle above which baseline is considered strong.
        min_baseline_to_depth: minimum baseline/depth ratio.
        good_baseline_to_depth: baseline/depth ratio above which baseline is strong.

    Returns:
        BaselineInfo with classification.
    """
    angle_deg = _angle_between(viewing_dir_a, viewing_dir_b)

    baseline_distance_m = None
    if position_a is not None and position_b is not None:
        import math as _math
        dx = position_b[0] - position_a[0]
        dy = position_b[1] - position_a[1]
        dz = position_b[2] - position_a[2]
        baseline_distance_m = _math.sqrt(dx*dx + dy*dy + dz*dz)

    baseline_to_depth_ratio = None
    if baseline_distance_m is not None and depth_m is not None and depth_m > 0:
        baseline_to_depth_ratio = baseline_distance_m / depth_m

    is_weak, reason = classify_baseline(
        angle_deg, baseline_to_depth_ratio,
        min_angle_deg, good_angle_deg, min_baseline_to_depth, good_baseline_to_depth)

    return BaselineInfo(
        camera_id_a=camera_id_a,
        camera_id_b=camera_id_b,
        baseline_angle_deg=angle_deg,
        baseline_distance_m=baseline_distance_m,
        depth_m=depth_m,
        baseline_to_depth_ratio=baseline_to_depth_ratio,
        is_weak=is_weak,
        reason=reason,
    )


def analyze_all_baselines(camera_poses: dict[str, tuple[float, float, float]],
                          viewing_dirs: dict[str, tuple[float, float, float]],
                          depth_m: float | None = None,
                          min_angle_deg: float = DEFAULT_MIN_ANGLE_DEG,
                          good_angle_deg: float = DEFAULT_GOOD_ANGLE_DEG,
                          min_baseline_to_depth: float = DEFAULT_MIN_BASELINE_TO_DEPTH,
                          good_baseline_to_depth: float = DEFAULT_GOOD_BASELINE_TO_DEPTH) -> BaselineReport:
    """Analyze baselines for all pairs of cameras.

    Args:
        camera_poses: dict mapping camera_id -> (x, y, z) position.
        viewing_dirs: dict mapping camera_id -> viewing direction vector.
        depth_m: estimated scene depth (metres), if known.
        min_angle_deg: minimum acceptable angle between viewing directions.
        good_angle_deg: angle above which baseline is considered strong.
        min_baseline_to_depth: minimum baseline/depth ratio.
        good_baseline_to_depth: baseline/depth ratio above which baseline is strong.

    Returns:
        BaselineReport with aggregate statistics.
    """
    camera_ids = sorted(camera_poses.keys())
    total_pairs = 0
    weak_pairs = 0
    strong_pairs = 0
    weak_camera_ids: set[str] = set()
    weak_details: list[BaselineInfo] = []
    all_angles: list[float] = []
    all_b2d: list[float] = []

    cam_ids = list(camera_ids)
    for i in range(len(cam_ids)):
        for j in range(i + 1, len(cam_ids)):
            id_a = cam_ids[i]
            id_b = cam_ids[j]
            total_pairs += 1

            if id_a not in viewing_dirs or id_b not in viewing_dirs:
                continue
            info = analyze_baseline(
                id_a, id_b,
                viewing_dirs[id_a], viewing_dirs[id_b],
                camera_poses.get(id_a), camera_poses.get(id_b),
                depth_m,
                min_angle_deg, good_angle_deg,
                min_baseline_to_depth, good_baseline_to_depth,
            )
            if info.is_weak:
                weak_pairs += 1
                weak_camera_ids.add(id_a)
                weak_camera_ids.add(id_b)
                weak_details.append(info)
            else:
                strong_pairs += 1
            all_angles.append(info.baseline_angle_deg)
            if info.baseline_to_depth_ratio is not None:
                all_b2d.append(info.baseline_to_depth_ratio)

    min_angle = min(all_angles) if all_angles else None
    max_angle = max(all_angles) if all_angles else None
    mean_angle = sum(all_angles) / len(all_angles) if all_angles else None
    mean_b2d = sum(all_b2d) / len(all_b2d) if all_b2d else None

    return BaselineReport(
        total_pairs=total_pairs,
        weak_pairs=weak_pairs,
        strong_pairs=strong_pairs,
        weak_camera_ids=sorted(weak_camera_ids),
        min_angle_deg=min_angle,
        max_angle_deg=max_angle,
        mean_angle_deg=mean_angle,
        mean_baseline_to_depth=mean_b2d,
        weak_pair_details=weak_details,
    )


def recommend_baseline_improvements(report: BaselineReport) -> list[str]:
    """Generate actionable recommendations based on baseline analysis."""
    recommendations: list[str] = []
    if report.weak_pairs > 0:
        recommendations.append(
            f"{len(report.weak_camera_ids)} camera(s) participate in weak baselines: "
            f"{', '.join(report.weak_camera_ids)}"
        )
        recommendations.append(
            "Increase camera separation or add views with wider viewing-angle separation "
            "to improve triangulation reliability."
        )
    if report.min_angle_deg is not None and report.min_angle_deg < DEFAULT_MIN_ANGLE_DEG:
        recommendations.append(
            f"Minimum camera angle {report.min_angle_deg:.1f}° is below recommended "
            f"{DEFAULT_MIN_ANGLE_DEG:.1f}°; add views with wider separation."
        )
    if report.mean_baseline_to_depth is not None and report.mean_baseline_to_depth < DEFAULT_MIN_BASELINE_TO_DEPTH:
        recommendations.append(
            f"Mean baseline/depth ratio {report.mean_baseline_to_depth:.3f} is below "
            f"recommended {DEFAULT_MIN_BASELINE_TO_DEPTH:.3f}; increase baseline or "
            "reduce depth scale."
        )
    if not recommendations:
        recommendations.append("Baseline configuration is acceptable for triangulation.")
    return recommendations


__all__ = [
    "BaselineInfo",
    "BaselineReport",
    "DEFAULT_MIN_ANGLE_DEG",
    "DEFAULT_GOOD_ANGLE_DEG",
    "DEFAULT_MIN_BASELINE_TO_DEPTH",
    "DEFAULT_GOOD_BASELINE_TO_DEPTH",
    "analyze_baseline",
    "analyze_all_baselines",
    "classify_baseline",
    "recommend_baseline_improvements",
]