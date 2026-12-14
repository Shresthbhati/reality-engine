"""Shared synthetic scenes and solver stubs for the adoption registration tests (not collected as tests)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from adoption.registration.pair_input import SessionCloud

L, W, H = 6.0, 5.0, 2.5


def room(seed: int, n: int = 20000) -> np.ndarray:
    """Floor, ceiling, four walls and a box, independently sampled per seed (deterministic)."""
    rng = np.random.default_rng(seed)
    p = np.array([L * W, L * W, L * H, L * H, W * H, W * H])
    face = rng.choice(6, n, p=p / p.sum())
    u, v = rng.random(n), rng.random(n)
    pts = np.zeros((n, 3))
    for f in range(6):
        m = face == f
        k = int(m.sum())
        if f < 2:
            pts[m] = np.c_[u[m] * L, v[m] * W, np.full(k, 0.0 if f == 0 else H)]
        elif f < 4:
            pts[m] = np.c_[u[m] * L, np.full(k, 0.0 if f == 2 else W), v[m] * H]
        else:
            pts[m] = np.c_[np.full(k, 0.0 if f == 4 else L), u[m] * W, v[m] * H]
    box = rng.random((n // 12, 3)) * [1.2, 0.8, 0.9] + [2.0, 2.0, 0.0]
    return np.vstack([pts, box])


def rot(yaw: float = 0.7, pitch: float = 0.2) -> np.ndarray:
    return Rotation.from_euler("zx", [yaw, pitch]).as_matrix()


def mat(r: np.ndarray, t, scale: float = 1.0) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = scale * r, t
    return m


def apply(pts: np.ndarray, m: np.ndarray) -> np.ndarray:
    return pts @ m[:3, :3].T + m[:3, 3]


def cloud(session: str, version: str, pts: np.ndarray, **kw) -> SessionCloud:
    return SessionCloud.create(session, version, pts, **kw)


def accepted_solver(m: np.ndarray, *, method: str = "icp"):
    """Solver stub returning ``m`` (rigid 4x4) as an accepted SessionAlignment-shaped result."""
    x, y, z, w = Rotation.from_matrix(m[:3, :3]).as_quat()
    tr = SimpleNamespace(rotation=SimpleNamespace(w=w, x=x, y=y, z=z), translation=SimpleNamespace(x=m[0, 3], y=m[1, 3], z=m[2, 3]))

    def solver(source, target, from_session, to_session):
        return SimpleNamespace(status="accepted", method=method, transform=tr, rmse=0.01, inlier_fraction=0.9, reason="stub accepted",
                               source_points=len(source), target_points=len(target), from_session=from_session, to_session=to_session)

    return solver


def refusing_solver(source, target, from_session, to_session):
    return SimpleNamespace(status="refused", method="none", transform=None, rmse=float("nan"), inlier_fraction=0.0,
                           reason="stub refused: insufficient overlap", source_points=len(source), target_points=len(target),
                           from_session=from_session, to_session=to_session)
