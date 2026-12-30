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


def _quaternion_from_matrix(R: np.ndarray) -> tuple[float, np.ndarray]:
    """Shepperd's method: (scalar w >= 0, vector v) of a unit quaternion for R in SO(3).

    Choosing w >= 0 gives the geodesic angle in [0, pi], and recovering the signed
    components from the largest diagonal avoids the sign loss of ``sqrt(diag((R+I)/2))``
    near pi (where that formula divides by ``|u_i|`` instead of ``u_i``).
    """
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s,
                      (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s], dtype=np.float64)
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * math.sqrt(max(0.0, 1.0 + R[i, i] - R[j, j] - R[k, k]))
        q = np.zeros(4, dtype=np.float64)
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    if q[0] < 0.0:
        q = -q
    return float(q[0]), q[1:]


def _axis_angle(R: np.ndarray) -> tuple[np.ndarray, float]:
    """(unit rotation axis, angle in [0, pi]) via atan2 on a Shepperd quaternion.

    ``acos((tr(R) - 1) / 2)`` loses half its significant digits near identity because
    ``tr(R) - 1 ~ -theta^2``; ``2*atan2(||v||, w)`` keeps full accuracy near both 0 and pi.
    """
    w, v = _quaternion_from_matrix(R)
    norm = float(np.linalg.norm(v))
    if norm < 1e-15:
        return np.zeros(3), 0.0
    return v / norm, 2.0 * math.atan2(norm, w)


def rotation_angle_deg(R: Any) -> float:
    """Geodesic angle of a rotation matrix, in degrees (atan2 form, stable near identity)."""
    R = np.asarray(R, dtype=np.float64)
    _, angle = _axis_angle(R)
    return math.degrees(angle)


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)


def rotation_log(R: Any) -> np.ndarray:
    """Axis-angle vector of a rotation matrix (angle in [0, pi]), signed-axis stable near pi."""
    R = np.asarray(R, dtype=np.float64)
    axis, angle = _axis_angle(R)
    return axis * angle


def rotation_exp(w: Any) -> np.ndarray:
    """Rotation matrix of an axis-angle vector."""
    w = np.asarray(w, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        return np.eye(3) + _skew(w)
    k = w / theta
    K = _skew(k)
    return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)
