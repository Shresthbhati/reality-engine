"""Deterministic fixture generation for the test suite.

Every fixture here is reproducible from a fixed seed and contains no
randomness beyond that seed. Import this module instead of hand-rolling
`np.random.default_rng(...)` in each test file so a single seed change
re-seeds the whole suite.

Usage::

    from tests.fixtures.deterministic import seeded_rng, fixed_camera_poses, \
        canonical_world, deterministic_point_cloud

    rng = seeded_rng(0)                     # same sequence every run
    poses = fixed_camera_poses(n=6)         # fixed extrinsics, no solver
    world = canonical_world(seed=7)         # one wall, one floor, one box
    pts = deterministic_point_cloud(seed=3) # bounded, repeatable points

Nothing here touches the GPU, downloads, or the real datasets.
"""

from __future__ import annotations

import numpy as np

#: Single source of truth for the suite's deterministic seed.
DETERMINISTIC_SEED = 20261230


def seeded_rng(seed: int = DETERMINISTIC_SEED) -> np.random.Generator:
    """Return a ``np.random.Generator`` seeded from ``seed``.

    Always the same sequence for the same seed, so a test that uses this
    can never produce a different dataset between runs.
    """
    return np.random.default_rng(seed)


def fixed_camera_poses(n: int = 6, radius: float = 3.0, height: float = 2.0) -> list[dict]:
    """``n`` fixed camera extrinsics on a circle around the origin.

    Each entry has ``R`` (3x3 rotation, float64) and ``t`` (3-vector,
    float64) mapping world -> camera. The poses are deterministic: the
    same ``n`` always yields the same list, independent of the machine.
    """
    rng = seeded_rng(1001)
    poses: list[dict] = []
    for i in range(n):
        theta = 2.0 * np.pi * i / max(n, 1)
        cam_pos = np.array([radius * np.cos(theta), radius * np.sin(theta), height], dtype=np.float64)
        forward = -cam_pos / np.linalg.norm(cam_pos)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(world_up, forward)
        right = right / np.linalg.norm(right)
        up = np.cross(forward, right)
        R = np.stack([right, up, forward], axis=0).astype(np.float64)
        t = -R @ cam_pos
        # tiny deterministic jitter so poses are not perfectly symmetric
        t = t + rng.normal(0.0, 0.01, size=3).astype(np.float64)
        poses.append({"R": R, "t": t, "index": i})
    return poses


def canonical_world(seed: int = DETERMINISTIC_SEED) -> dict:
    """A minimal deterministic world: one floor plane, four walls, one box.

    Returns a dict with ``planes`` (list of (normal, offset)) and
    ``boxes`` (list of (centroid, half_extents)). All values derive from
    ``seed`` via :func:`seeded_rng`, so the geometry is reproducible but
    not hand-tuned to any one scene.
    """
    rng = seeded_rng(seed)
    # Floor at z = 0, walls forming a 4x4 room, box in the centre.
    planes = [
        (np.array([0.0, 0.0, 1.0], dtype=np.float64), 0.0),          # floor z = 0
        (np.array([0.0, 0.0, -1.0], dtype=np.float64), 3.0),         # ceiling z = 3
        (np.array([1.0, 0.0, 0.0], dtype=np.float64), 0.0),          # wall x = 0
        (np.array([-1.0, 0.0, 0.0], dtype=np.float64), 4.0),         # wall x = -4 (i.e. x=4 plane)
        (np.array([0.0, 1.0, 0.0], dtype=np.float64), 0.0),          # wall y = 0
        (np.array([0.0, -1.0, 0.0], dtype=np.float64), 4.0),         # wall y = -4 (i.e. y=4 plane)
    ]
    boxes = [
        (np.array([2.0, 2.0, 1.0], dtype=np.float64),
         np.array([0.6, 0.6, 1.0], dtype=np.float64)),                # box centroid + half extents
    ]
    # Deterministic jitter on the box so different seeds differ.
    box_c = boxes[0][0] + rng.normal(0.0, 0.05, size=3).astype(np.float64)
    boxes = [(box_c, boxes[0][1])]
    return {"planes": planes, "boxes": boxes, "seed": seed}


def deterministic_point_cloud(n: int = 200, seed: int = DETERMINISTIC_SEED,
                              bounds: tuple[float, float] = (0.0, 5.0)) -> np.ndarray:
    """``n`` deterministic 3D points inside ``bounds``, float64, z >= 0.

    Reproducible for a fixed ``n`` and ``seed``; no dependence on
    filesystem, clock, or hardware.
    """
    rng = seeded_rng(seed)
    lo, hi = bounds
    pts = rng.uniform(lo, hi, size=(n, 3)).astype(np.float64)
    pts[:, 2] = np.abs(pts[:, 2])  # z >= 0 (above the floor)
    return pts


def deterministic_camera_intrinsics(width: int = 640, height: int = 480,
                                    seed: int = DETERMINISTIC_SEED) -> dict:
    """Fixed pinhole intrinsics (fx, fy, cx, cy) derived from ``seed``."""
    rng = seeded_rng(seed)
    f = float((width + height) / 2.0) * 0.9 + rng.uniform(-5.0, 5.0)
    return {
        "width": width, "height": height,
        "fx": f, "fy": f,
        "cx": width / 2.0, "cy": height / 2.0,
    }


def assert_allclose_deterministic(actual: np.ndarray, expected: np.ndarray,
                                  rtol: float = 1e-6, atol: float = 1e-8,
                                  label: str = "") -> None:
    """Assert two arrays match within tolerance, with a clear message.

    Thin wrapper around ``np.testing.assert_allclose`` that attaches a
    label for easier failure diagnosis.
    """
    msg = f"{label}: " if label else ""
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol,
                               err_msg=msg + "arrays differ beyond tolerance")
