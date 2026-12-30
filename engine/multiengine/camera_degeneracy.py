"""Camera configuration degeneracy detection.

Detects degenerate multi-view camera arrangements (all centres collinear, all
centres coplanar, too few cameras, or insufficient baseline coverage) so the
pipeline can refuse to build an unreliable reconstruction instead of producing a
plausible-looking but geometrically meaningless world.

Pure math: no GPU, no COLMAP, no neural inference, no network.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from engine.math import Vec3

_COLLINEAR_THRESHOLD = 0.995
_COPLANAR_THRESHOLD = 0.995
_BASELINE_COVERAGE_THRESHOLD = 0.05
_EPS = 1e-12


class CameraDegeneracyError(ValueError):
    """Raised when ``detect_degenerate_cameras`` receives malformed input."""


@dataclass(frozen=True)
class DegeneracyResult:
    degeneracy_score: float        # 0 = well-conditioned, 1 = fully degenerate
    degeneracy_type: str           # "none" | "collinear" | "coplanar" | "insufficient_overlap"
    degenerate_camera_ids: list[str] = field(default_factory=list)
    reason: str = ""

    @property
    def degenerate(self) -> bool:
        return self.degeneracy_type != "none"


def _as_vec3(value: Any, label: str) -> Vec3:
    if isinstance(value, Vec3):
        v = value
    elif isinstance(value, (tuple, list)) and len(value) == 3:
        v = Vec3(float(value[0]), float(value[1]), float(value[2]))
    else:
        raise CameraDegeneracyError(f"{label} position must be a Vec3 or 3-tuple, got {value!r}")
    if not v.is_finite():
        raise CameraDegeneracyError(f"{label} has a non-finite position: {v}")
    return v


def _camera_id(camera: Any, index: int) -> str:
    for attr in ("evidence_id", "id", "camera_id", "name"):
        value = getattr(camera, attr, None)
        if value is not None:
            return str(value)
    return f"camera-{index}"


def _pca_scores(points: Sequence[Vec3]) -> tuple[float, float]:
    """Return (collinearity, coplanarity) scores in [0, 1] from PCA of centred points.

    collinearity  -> 1 when all points lie on one line, 0 for a maximally spread 2-D set.
    coplanarity   -> 1 when all points lie on one plane, 0 for a maximally spread 3-D set.
    """
    n = len(points)
    if n < 2:
        return 0.0, 0.0
    c = np.array([(p.x, p.y, p.z) for p in points], dtype=float)
    centred = c - c.mean(axis=0)
    cov = (centred.T @ centred) / max(n - 1, 1)
    evals = np.linalg.eigvalsh(cov)          # ascending: small, mid, large
    small, mid, large = (max(0.0, float(e)) for e in evals)
    denom = max(large, _EPS)
    collinearity = 1.0 - math.sqrt(mid / denom)   # SVD ratio: line: mid=0 -> 1 ; equilateral triangle: mid=large -> 0
    coplanarity = 1.0 - math.sqrt(small / denom)  # SVD ratio: plane: small=0 -> 1 ; 3-D spread: small>0 -> <1
    return max(0.0, min(1.0, collinearity)), max(0.0, min(1.0, coplanarity))


def _baseline_coverage(centres: Sequence[Vec3]) -> float:
    """Robust baseline coverage in [0, 1] using 10th-percentile pairwise distance / max; 0 when all centres coincide."""
    dists = []
    for i in range(len(centres)):
        for j in range(i + 1, len(centres)):
            dists.append((centres[i] - centres[j]).length())
    if not dists:
        return 0.0
    max_d = max(dists)
    if max_d <= _EPS:
        return 0.0
    p10 = float(np.percentile(dists, 10))
    return p10 / max_d


def detect_degenerate_cameras(images: Any, camera_poses: Sequence[Any]) -> DegeneracyResult:
    """Detect whether a camera configuration is degenerate.

    ``images`` is the set of image identifiers (used only for the count cross-check);
    ``camera_poses`` holds objects exposing ``.position`` (Vec3 or 3-tuple) and an id
    attribute (``evidence_id`` / ``id`` / ...).

    Returns a :class:`DegeneracyResult`. Raises :class:`CameraDegeneracyError` only on
    malformed input (missing or non-finite camera position).
    """
    poses = list(camera_poses) if camera_poses is not None else []
    centres: list[Vec3] = []
    ids: list[str] = []
    for index, pose in enumerate(poses):
        position = getattr(pose, "position", None)
        if position is None:
            raise CameraDegeneracyError(f"camera pose at index {index} has no position")
        centres.append(_as_vec3(position, f"camera-{index}"))
        ids.append(_camera_id(pose, index))

    n_images = None
    if images is not None:
        try:
            n_images = len(images)
        except TypeError:
            n_images = None

    n = len(centres)
    if n < 3:
        return DegeneracyResult(
            degeneracy_score=1.0,
            degeneracy_type="insufficient_overlap",
            degenerate_camera_ids=list(ids),
            reason=(
                f"only {n} camera(s) registered (images: {n_images}) "
                f"-- at least 3 are required for triangulation"
            ),
        )

    max_d = max(
        (centres[i] - centres[j]).length()
        for i in range(n)
        for j in range(i + 1, n)
    )
    if max_d <= _EPS:
        return DegeneracyResult(
            degeneracy_score=1.0,
            degeneracy_type="pure_rotation",
            degenerate_camera_ids=list(ids),
            reason="all camera centres coincide (pure rotation); translation and scale are unobservable",
        )

    collinearity, coplanarity = _pca_scores(centres)
    coverage = _baseline_coverage(centres)

    if collinearity >= _COLLINEAR_THRESHOLD:
        return DegeneracyResult(
            degeneracy_score=1.0,
            degeneracy_type="collinear",
            degenerate_camera_ids=list(ids),
            reason="all camera centres are collinear; no triangulation baseline",
        )
    if n >= 4 and coplanarity >= _COPLANAR_THRESHOLD:
        return DegeneracyResult(
            degeneracy_score=1.0,
            degeneracy_type="coplanar",
            degenerate_camera_ids=list(ids),
            reason="all camera centres are coplanar; scene depth is unobservable",
        )
    if coverage < _BASELINE_COVERAGE_THRESHOLD:
        return DegeneracyResult(
            degeneracy_score=1.0 - coverage,
            degeneracy_type="insufficient_overlap",
            degenerate_camera_ids=list(ids),
            reason=(
                f"camera baseline coverage {coverage:.3f} below threshold "
                f"{_BASELINE_COVERAGE_THRESHOLD}"
            ),
        )
    return DegeneracyResult(
        degeneracy_score=max(collinearity, coplanarity if n >= 4 else 0.0, 1.0 - coverage),
        degeneracy_type="none",
        degenerate_camera_ids=[],
        reason="camera configuration is non-degenerate",
    )
