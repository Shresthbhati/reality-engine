"""What the reconstruction solver measured about a set of points (self-consistency, not accuracy).

Lives below the layers so ``evidence`` and ``reconstruction`` can both use it.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np


def triangulation_angle_deg(position: Any, camera_centres: Sequence[Any]) -> float | None:
    """Largest angle (deg) between any two viewing rays of a point; None with fewer than two known, distinct centres."""
    rays = np.asarray(position, dtype=np.float64) - np.asarray(camera_centres, dtype=np.float64).reshape(-1, 3)
    norms = np.linalg.norm(rays, axis=1)
    rays = rays[norms > 0] / norms[norms > 0, None]
    if len(rays) < 2:
        return None
    return float(np.degrees(np.arccos(np.clip((rays @ rays.T).min(), -1.0, 1.0))))


def measured_point_quality(points: Iterable[Any], camera_poses: Iterable[Any]) -> dict[str, Any] | None:
    """What the solver measured for these ``ReconstructedPoint``s, or None when it measured nothing.

    Only points with a real feature track count: dense and depth-derived points cite source photographs they were never
    triangulated from, so an angle for them would be invented. Each quantity carries the number of points it was measured
    on; one that was measured on none is None. All values are pixels, degrees or counts, so a change of frame or scale
    leaves them unchanged (the key suffixes say so to ``world_ir.similarity``)."""
    points = list(points)
    centres = {p.evidence_id: p.position for p in camera_poses}
    errors = np.asarray([p.reprojection_error_px for p in points if p.reprojection_error_px is not None], dtype=np.float64)
    tracked = [p for p in points if p.track_length is not None]
    if not errors.size and not tracked:
        return None
    angles = [a for p in tracked
              if (a := triangulation_angle_deg(p.position, [centres[e] for e in p.source_evidence_ids if e in centres])) is not None]
    finite = errors[np.isfinite(errors)]
    return {
        "points_count": len(points),
        "reprojection_error_measured_count": int(errors.size),
        "reprojection_error_median_px": float(np.median(finite)) if finite.size else None,
        "reprojection_error_p95_px": float(np.percentile(finite, 95)) if finite.size else None,
        "track_measured_count": len(tracked),
        "track_observations_median_count": float(np.median([p.track_length for p in tracked])) if tracked else None,
        "triangulation_angle_measured_count": len(angles),
        "triangulation_angle_median_deg": float(np.median(angles)) if angles else None,
        "triangulation_angle_p05_deg": float(np.percentile(angles, 5)) if angles else None,
    }
