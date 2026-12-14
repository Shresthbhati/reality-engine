"""Validated point-cloud input for a registration pair.

Points are canonicalised (lexicographic x,y,z order) so every downstream figure is independent of the
caller's point order, and deterministically stride-downsampled above ``max_points`` with the original
count recorded in ``downsampled_from``. Storage is injected through the ``PointSource`` Protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from adoption.registration.errors import PointCloudError

MIN_POINTS = 3
DEFAULT_MAX_POINTS = 50_000


@dataclass(frozen=True, eq=False)
class SessionCloud:
    session_id: str
    world_version_id: str
    points: np.ndarray  # (N, 3) float64, read-only, canonical order
    units: str
    downsampled_from: int | None  # original point count when a stride downsample was applied

    @property
    def point_count(self) -> int:
        return int(self.points.shape[0])

    @classmethod
    def create(
        cls,
        session_id: str,
        world_version_id: str,
        points: object,
        *,
        units: str = "unspecified",
        min_points: int = MIN_POINTS,
        max_points: int = DEFAULT_MAX_POINTS,
    ) -> SessionCloud:
        if not session_id or not world_version_id:
            raise PointCloudError("session_id and world_version_id are required")
        try:
            arr = np.array(points, dtype=np.float64)  # copies: the caller's buffer is never aliased
        except (TypeError, ValueError) as exc:
            raise PointCloudError(f"points must be a numeric (N, 3) array: {exc}") from None
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise PointCloudError(f"points must have shape (N, 3), got {arr.shape}")
        if arr.shape[0] < min_points:
            raise PointCloudError(f"need >= {min_points} points, got {arr.shape[0]}")
        if not np.isfinite(arr).all():
            raise PointCloudError("points contain NaN or infinite values")
        arr = arr[np.lexsort((arr[:, 2], arr[:, 1], arr[:, 0]))]
        original = arr.shape[0]
        if original > max_points:
            arr = arr[np.linspace(0, original - 1, max_points).astype(np.int64)]
        arr.setflags(write=False)
        return cls(session_id, world_version_id, arr, units, original if original > max_points else None)


class PointSource(Protocol):
    """Loads a world version's reconstructed points (later slice: the content-addressed PLY artifact)."""

    def load(self, world_id: str, version_id: str) -> SessionCloud: ...
