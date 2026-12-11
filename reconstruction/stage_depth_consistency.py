"""Stage-level cross-view depth consistency: run the measured check on a
stage's OWN aligned depth maps, so the verdict is produced by the pipeline
and not only by a test fixture or a standalone script.

The stage (``engine.multiengine.spatial_stage``) aligns each image's
relative depth to the job's sparse SfM points. Those aligned maps share
one gauge, so the disagreement between two views is comparable. The
check normalizes that disagreement by the pair's scene scale, which makes
it scale-invariant; this module therefore tells ``check_depth_consistency``
that the gauge unit is accepted and records the unit in the result.

Honesty rules:
  * the result always names its unit; in SfM gauge it is agreement, never
    metric accuracy;
  * fewer than two usable views, or no co-visibility, is
    ``insufficient_evidence`` -- not "consistent";
  * a check that raises is recorded as ``unavailable`` with the reason;
    it is never dropped and never replaced by a default;
  * contradictions keep their recorded list plus a count, and the list is
    truncated only with an explicit ``contradictions_truncated`` count.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from perception.depth.interface import DepthMap
from reconstruction.calibration.camera import PinholeCamera
from reconstruction.consistency import (
    DEFAULT_CONTRADICTION_THRESHOLD,
    check_depth_consistency,
)

#: Units the stage's aligned depth carries (COLMAP SfM gauge, not metres).
STAGE_DEPTH_UNITS = "sfm_units"
#: Cap on contradiction records written into the report (all are counted).
MAX_RECORDED_CONTRADICTIONS = 50

NOTE = (
    "relative disagreement is scale-invariant, so this measures cross-view agreement in "
    "the job's SfM gauge; it is NOT a metric-accuracy claim"
)


def measure_cross_view_depth_consistency(
    aligned_depth: Mapping[str, Any],
    cameras: Mapping[str, PinholeCamera],
    scene_points: Sequence[Sequence[float]],
    *,
    units: str = STAGE_DEPTH_UNITS,
    contradiction_threshold: float = DEFAULT_CONTRADICTION_THRESHOLD,
    max_scene_points: int = 5000,
    max_recorded_contradictions: int = MAX_RECORDED_CONTRADICTIONS,
    observers: Sequence[Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Measure whether the stage's aligned depth maps agree across views.

    ``aligned_depth`` maps a source id to its aligned depth array (2-D,
    same unit for every view); ``cameras`` maps the same ids to the job
    camera that produced the alignment; ``scene_points`` are the job's
    sparse points. ``observers`` (optional, one entry per scene point)
    names the views whose sparse model observed that point, which removes
    occluded views from the pairs. Returns a JSON-ready record.
    """
    prepared: dict[str, DepthMap] = {}
    views_without_camera: list[str] = []
    for source in sorted(aligned_depth):
        values = np.asarray(aligned_depth[source], dtype=float)
        if values.ndim != 2 or values.size == 0:
            continue
        if source not in cameras:
            views_without_camera.append(source)
            continue
        prepared[source] = DepthMap(
            evidence_id=source,
            width=int(values.shape[1]),
            height=int(values.shape[0]),
            values=values,
            unit=units,
            quantity="depth",
        )
    if len(prepared) < 2:
        return {
            "status": "insufficient_evidence",
            "units": units,
            "pairs_checked": 0,
            "contradiction_count": 0,
            "views_examined": len(prepared),
            "views_skipped": views_without_camera,
            "reason": f"fewer than two views have both an aligned depth map and a camera ({len(prepared)})",
            "note": NOTE,
        }

    points = [tuple(float(v) for v in p) for p in scene_points]
    point_observers = [list(o) for o in observers] if observers is not None else None
    if len(points) > max_scene_points:
        stride = int(np.ceil(len(points) / max_scene_points))
        points = points[::stride]
        if point_observers is not None:
            point_observers = point_observers[::stride]

    try:
        report = check_depth_consistency(
            [prepared[s] for s in sorted(prepared)],
            {s: cameras[s] for s in prepared},
            points,
            contradiction_threshold=contradiction_threshold,
            accepted_units=(units,),
            observers=point_observers,
        )
    except (ValueError, RuntimeError) as exc:
        return {
            "status": "unavailable",
            "units": units,
            "pairs_checked": 0,
            "contradiction_count": 0,
            "views_examined": len(prepared),
            "views_skipped": views_without_camera,
            "reason": f"cross-view depth consistency could not be measured: {type(exc).__name__}: {exc}",
            "note": NOTE,
        }

    body = report.to_dict()
    contradictions = body.pop("contradictions")
    skipped = tuple(body.pop("views_skipped")) + tuple(views_without_camera)
    out = {
        **body,
        "units": units,
        "contradiction_count": len(contradictions),
        "views_examined": len(prepared),
        "views_skipped": list(skipped),
        "scene_points_checked": len(points),
        "contradictions": contradictions[:max_recorded_contradictions],
        "note": NOTE,
    }
    if len(contradictions) > max_recorded_contradictions:
        out["contradictions_truncated"] = len(contradictions) - max_recorded_contradictions
    return out
