"""SO(3) rotation helpers shared across layers (engine.core).

Canonical home for the rotation-vector <-> matrix conversions: every layer
(perception, reconstruction, engine) may import engine.core, while sibling
imports between perception/reconstruction are forbidden. Moved verbatim
from ``perception.camera_pose_graph``, which still re-exports them.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _axis_angle(R: np.ndarray) -> tuple[np.ndarray, float]:
    """(unit rotation axis, angle in [0, pi]) via atan2, accurate near 0 and near pi.

    ``acos((tr(R) - 1) / 2)`` loses half its significant digits near identity because
    ``tr(R) - 1 ~ -theta^2``; ``atan2(||skew_vector||, tr(R) - 1)`` keeps full relative
    accuracy down to machine precision.
    """
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    sin_mag = 0.5 * float(np.linalg.norm(w))
    cos_mag = 0.5 * (float(np.trace(R)) - 1.0)
    return w, math.atan2(sin_mag, cos_mag)


def rotation_angle_deg(R: Any) -> float:
    """Geodesic angle of a rotation matrix, in degrees (atan2 form, stable near identity)."""
    R = np.asarray(R, dtype=np.float64)
    _, angle = _axis_angle(R)
    return math.degrees(angle)


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)


def rotation_log(R: Any) -> np.ndarray:
    """Axis-angle vector of a rotation matrix (angle in [0, pi])."""
    R = np.asarray(R, dtype=np.float64)
    w, angle = _axis_angle(R)
    if angle < 1e-9:
        # log(R) = 0.5 * [R32-R23, R13-R31, R21-R12] to first order.
        return 0.5 * w
    if abs(math.pi - angle) < 1e-5:
        # Near pi the skew part vanishes; recover the axis from R + I.
        A = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(A), 0.0, None))
        i = int(np.argmax(axis))
        if axis[i] < 1e-12:
            return np.zeros(3)
        axis = A[:, i] / axis[i]
        return axis / max(float(np.linalg.norm(axis)), 1e-12) * angle
    return (w / (2.0 * math.sin(angle))) * angle


def rotation_exp(w: Any) -> np.ndarray:
    """Rotation matrix of an axis-angle vector."""
    w = np.asarray(w, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        return np.eye(3) + _skew(w)
    k = w / theta
    K = _skew(k)
    return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)
