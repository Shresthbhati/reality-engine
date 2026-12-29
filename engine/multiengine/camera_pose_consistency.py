"""Camera pose consistency checking.

Checks rotations for unit-norm validity, positions for finiteness, baselines for
extreme outliers, and duplicate camera ids. Pure math: no GPU, no COLMAP.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from engine.math import Quat, Vec3

_QUAT_UNIT_TOL = 1e-3
_BASELINE_OUTLIER_RATIO = 10.0


class CameraPoseError(ValueError):
    """Raised when ``validate_camera_poses`` receives malformed input."""


@dataclass(frozen=True)
class PoseConsistencyResult:
    valid: bool
    issues: list[str] = field(default_factory=list)
    consistency_score: float = 1.0


def _as_vec3(value: Any, label: str) -> Vec3:
    if isinstance(value, Vec3):
        v = value
    elif isinstance(value, (tuple, list)) and len(value) == 3:
        v = Vec3(float(value[0]), float(value[1]), float(value[2]))
    else:
        raise CameraPoseError(f"{label} position must be a Vec3 or 3-tuple, got {value!r}")
    if not v.is_finite():
        raise CameraPoseError(f"{label} has a non-finite position: {v}")
    return v


def _as_quat(value: Any, label: str) -> Quat:
    if isinstance(value, Quat):
        return value
    if isinstance(value, (tuple, list)) and len(value) == 4:
        return Quat(float(value[0]), float(value[1]), float(value[2]), float(value[3]))
    raise CameraPoseError(f"{label} rotation must be a Quat or 4-tuple, got {value!r}")


def _pose_id(pose: Any, index: int) -> str:
    for attr in ("evidence_id", "id", "camera_id", "name"):
        value = getattr(pose, attr, None)
        if value is not None:
            return str(value)
    return f"camera-{index}"


def validate_camera_poses(poses: Sequence[Any]) -> PoseConsistencyResult:
    """Validate camera poses for impossible rotations, extreme baselines, duplicate ids.

    Returns :class:`PoseConsistencyResult`. Raises :class:`CameraPoseError` only on
    malformed input (pose missing position or rotation).
    """
    pose_list = list(poses)
    issues: list[str] = []
    ids: list[str] = []
    positions: list[Vec3] = []

    for index, pose in enumerate(pose_list):
        pid = _pose_id(pose, index)
        ids.append(pid)
        position = getattr(pose, "position", None)
        rotation = getattr(pose, "rotation", None)
        if position is None:
            raise CameraPoseError(f"camera pose {pid} has no position")
        if rotation is None:
            raise CameraPoseError(f"camera pose {pid} has no rotation")
        pos = _as_vec3(position, f"camera {pid}")
        rot = _as_quat(rotation, f"camera {pid}")
        positions.append(pos)
        mag = math.sqrt(rot.w * rot.w + rot.x * rot.x + rot.y * rot.y + rot.z * rot.z)
        if not math.isfinite(mag):
            issues.append(f"camera {pid}: non-finite rotation {rot}")
        elif abs(mag - 1.0) > _QUAT_UNIT_TOL:
            issues.append(f"camera {pid}: non-unit quaternion (magnitude {mag:.4f})")

    if len(ids) != len(set(ids)):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        issues.append(f"duplicate camera ids: {dupes}")

    if len(positions) >= 2:
        dists = []
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                dists.append((positions[i] - positions[j]).length())
        if dists:
            max_d = max(dists)
            median = sorted(dists)[len(dists) // 2]
            if max_d <= 0.0:
                issues.append("all camera centres coincide (zero baseline everywhere)")
            else:
                if min(dists) == 0.0:
                    issues.append("coincident camera centres detected (zero baseline between a pair)")
                if median > 0.0 and max_d > _BASELINE_OUTLIER_RATIO * median:
                    issues.append(
                        f"extreme baseline: max {max_d:.3f} vs median {median:.3f} "
                        f"(ratio {max_d / median:.1f}x)"
                    )

    valid = len(issues) == 0
    total_checks = len(pose_list) * 2 + 2
    failed = len(issues)
    consistency_score = 1.0 if valid else max(0.0, 1.0 - failed / max(total_checks, 1))
    return PoseConsistencyResult(valid=valid, issues=issues, consistency_score=consistency_score)
