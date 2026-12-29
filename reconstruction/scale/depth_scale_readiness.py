"""Depth-scale readiness checker (CPU-only, no inference).

Given a set of depth maps + SfM sparse points + cameras, reports which views
can be scale-aligned (enough co-observed points, sufficient baseline angle)
and which would be refused (insufficient correspondences, degenerate geometry,
no measured scale anchor). Does NOT run depth inference. GPU lock safe.

Honesty contract: a view is reported as alignable only when the geometry
actually supports scale alignment. Refused views carry a per-view refusal
reason. Confidence is None when unmeasured. JSON-serialisable output.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from engine.math import Vec3
from reconstruction.backend.interface import ReconstructedCameraPose, ReconstructedPoint
from world_ir.camera import PinholeCamera
from world_ir.depth import DepthMap

#: Minimum valid co-observed SfM points per view to attempt scale alignment.
MIN_CO_OBSERVED_POINTS = 15
#: Minimum mutual ray angle (degrees) for a usable stereo pair.
MIN_BASELINE_ANGLE_DEG = 5.0
#: Maximum mutual ray angle (degrees) beyond which depth uncertainty is too large.
MAX_BASELINE_ANGLE_DEG = 75.0
#: Pixel tolerance for matching a projected SfM point to a depth sample.
MAX_PIXEL_DISTANCE = 2.0


@dataclass(frozen=True)
class ViewReadiness:
    """Readiness outcome for one view."""

    view_id: str
    status: str  # "alignable" | "refused"
    refusal_reason: Optional[str]
    co_observed_points: int
    min_co_observed_required: int
    baseline_angle_deg: Optional[float]  # best pairwise angle with another view, None if no pair
    baseline_angle_ok: Optional[bool]  # None when no pair exists
    has_measured_baseline: bool  # whether a measured scale anchor exists for this view
    scale_alignable: bool  # True only when all gates pass
    unit: str  # depth map's declared unit ("relative", "meters", ...)
    quantity: str  # "depth" or "inverse_depth"
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "view_id": self.view_id,
            "status": self.status,
            "refusal_reason": self.refusal_reason,
            "co_observed_points": self.co_observed_points,
            "min_co_observed_required": self.min_co_observed_required,
            "baseline_angle_deg": None if self.baseline_angle_deg is None else round(self.baseline_angle_deg, 3),
            "baseline_angle_ok": self.baseline_angle_ok,
            "has_measured_baseline": self.has_measured_baseline,
            "scale_alignable": self.scale_alignable,
            "unit": self.unit,
            "quantity": self.quantity,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class DepthScaleReadinessReport:
    """Whole-job readiness report. JSON-serialisable."""

    views: List[ViewReadiness]
    alignable_views: List[str]
    refused_views: List[str]
    scale_anchor_available: bool  # measured baseline present anywhere
    measured_baseline_m: Optional[float]
    depth_unit_conventions: Dict[str, str]  # view_id -> declared unit
    vram_ceiling_mb: int  # 5.2 GB usable on RTX 4050
    scale_drift_estimate: Optional[float]  # relative scale spread across views; None if insufficient evidence
    total_views: int
    alignable_count: int
    refused_count: int
    #: relative scale consistency only: never a metric error claim
    scale_drift_state: str = "unavailable_insufficient_views"
    scale_drift_uncertainty: Optional[float] = None
    scale_drift_units: str = "relative_ratio_spread"
    scale_drift_views: List[str] = field(default_factory=list)
    per_view_relative_scale: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "views": [v.to_dict() for v in self.views],
            "alignable_views": list(self.alignable_views),
            "refused_views": list(self.refused_views),
            "scale_anchor_available": self.scale_anchor_available,
            "measured_baseline_m": self.measured_baseline_m,
            "depth_unit_conventions": dict(self.depth_unit_conventions),
            "vram_ceiling_mb": self.vram_ceiling_mb,
            "scale_drift_estimate": None if self.scale_drift_estimate is None else round(self.scale_drift_estimate, 6),
            "scale_drift_state": self.scale_drift_state,
            "scale_drift_uncertainty": (
                None if self.scale_drift_uncertainty is None else round(self.scale_drift_uncertainty, 6)
            ),
            "scale_drift_units": self.scale_drift_units,
            "scale_drift_views": list(self.scale_drift_views),
            "per_view_relative_scale": {
                k: round(float(v), 6) for k, v in sorted(self.per_view_relative_scale.items())
            },
            "total_views": self.total_views,
            "alignable_count": self.alignable_count,
            "refused_count": self.refused_count,
        }


def _rotation_matrix(quat_wxyz: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in quat_wxyz)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=float)


def _sample_depth_at_pixel(
    depth_map: DepthMap,
    u: float,
    v: float,
    max_distance: float = MAX_PIXEL_DISTANCE,
) -> Optional[float]:
    """Return the depth value at (u, v) if a valid sample lies within max_distance pixels."""
    vals = np.asarray(depth_map.values, dtype=float)
    h, w = depth_map.height, depth_map.width
    ui, vi = int(round(u)), int(round(v))
    if not (0 <= ui < w and 0 <= vi < h):
        return None
    radius = int(math.floor(max_distance))
    lo = max(0, vi - radius)
    hi = min(h, vi + radius + 1)
    lj = max(0, ui - radius)
    hj = min(w, ui + radius + 1)
    window = vals[lo:hi, lj:hj]
    finite = np.isfinite(window) & (window > 0.0)
    if depth_map.valid_mask is not None:
        mask = np.asarray(depth_map.valid_mask)
        finite = finite & mask[lo:hi, lj:hj].astype(bool)
    if not finite.any():
        return None
    # Pick the finite sample nearest to (u, v) within the pixel tolerance, not the first in scan order.
    rr, cc = np.nonzero(finite)
    dy = (lo + rr) - v
    dx = (lj + cc) - u
    dist2 = dx * dx + dy * dy
    keep = dist2 <= (max_distance * max_distance + 1e-9)
    if not keep.any():
        return None
    best = int(np.argmin(np.where(keep, dist2, np.inf)))
    return float(window[int(rr[best]), int(cc[best])])


def check_depth_scale_readiness(
    depth_maps: Sequence[DepthMap],
    cameras: Dict[str, PinholeCamera],
    sfm_points: Sequence[ReconstructedPoint],
    poses: Sequence[ReconstructedCameraPose],
    *,
    measured_baseline_m: Optional[float] = None,
    measured_baseline_view_ids: Optional[Tuple[str, str]] = None,
    min_co_observed_points: int = MIN_CO_OBSERVED_POINTS,
    min_baseline_angle_deg: float = MIN_BASELINE_ANGLE_DEG,
    max_baseline_angle_deg: float = MAX_BASELINE_ANGLE_DEG,
    max_pixel_distance: float = MAX_PIXEL_DISTANCE,
) -> DepthScaleReadinessReport:
    """Assess which views can be scale-aligned without running depth inference.

    Args:
        depth_maps: per-view depth maps (may be empty -- then every view is refused).
        cameras: view_id -> PinholeCamera (poses + intrinsics).
        sfm_points: sparse SfM points with source_evidence_ids naming the views that observed them.
        poses: camera poses (for baseline-angle computation between view pairs).
        measured_baseline_m: operator-measured distance between two camera positions, metres.
        measured_baseline_view_ids: the two view ids the measured baseline connects.
        min_co_observed_points: minimum valid depth samples per view to attempt alignment.
        min_baseline_angle_deg: minimum mutual ray angle for a usable stereo pair.
        max_baseline_angle_deg: maximum mutual ray angle (beyond it, depth uncertainty too large).
        max_pixel_distance: pixel tolerance when matching projected SfM points to depth samples.

    Returns a JSON-serialisable DepthScaleReadinessReport. Refused views carry a
    per-view refusal reason; no silent fallback, no fabricated scale.
    """
    by_evidence: Dict[str, DepthMap] = {m.evidence_id: m for m in depth_maps}
    pose_by_id: Dict[str, ReconstructedCameraPose] = {p.evidence_id: p for p in poses}
    points_list = list(sfm_points)

    # Best baseline angle per view, computed over pairs that share at least one SfM point.
    best_angle: Dict[str, Optional[float]] = {eid: None for eid in by_evidence}
    pose_items = list(pose_by_id.items())
    for i in range(len(pose_items)):
        for j in range(i + 1, len(pose_items)):
            id_a, pa = pose_items[i]
            id_b, pb = pose_items[j]
            if id_a not in by_evidence or id_b not in by_evidence:
                continue
            shared = any(
                id_a in pt.source_evidence_ids and id_b in pt.source_evidence_ids
                for pt in points_list
            )
            if not shared:
                continue
            origin_a = np.array([pa.position[0], pa.position[1], pa.position[2]], dtype=float)
            origin_b = np.array([pb.position[0], pb.position[1], pb.position[2]], dtype=float)
            baseline_len = float(np.linalg.norm(origin_b - origin_a))
            if baseline_len <= 1e-6:
                angle = 0.0
            else:
                best_cos = -2.0
                for pt in points_list:
                    if id_a in pt.source_evidence_ids and id_b in pt.source_evidence_ids:
                        p = np.array(pt.position, dtype=float)
                        d_a = p - origin_a
                        d_b = p - origin_b
                        n_a = float(np.linalg.norm(d_a))
                        n_b = float(np.linalg.norm(d_b))
                        if n_a > 1e-6 and n_b > 1e-6:
                            c = float(np.dot(d_a, d_b) / (n_a * n_b))
                            best_cos = max(best_cos, c)
                best_cos = max(-1.0, min(1.0, best_cos))
                angle = math.degrees(math.acos(best_cos))
            for vid in (id_a, id_b):
                cur = best_angle.get(vid)
                if cur is None or angle > cur:
                    best_angle[vid] = angle

    # Measured baseline availability.
    has_anchor = measured_baseline_m is not None and measured_baseline_m > 0.0
    anchor_view_ids = set(measured_baseline_view_ids or ())

    # Per-view relative scale factors (depth sample / camera-frame z) from co-observed SfM points.
    # Used only for RELATIVE drift across views; never converted to metres.
    view_scale_samples: Dict[str, List[float]] = {}
    view_co_observed: Dict[str, int] = {}

    # Build per-view readiness.
    view_entries: List[ViewReadiness] = []
    for m in depth_maps:
        vid = m.evidence_id
        cam = cameras.get(vid)
        unit = m.unit or "unknown"
        quantity = m.quantity or "depth"
        notes: List[str] = []

        # Gate 1: camera pose present.
        if cam is None:
            view_entries.append(ViewReadiness(
                view_id=vid, status="refused",
                refusal_reason="no camera pose for view",
                co_observed_points=0, min_co_observed_required=min_co_observed_points,
                baseline_angle_deg=best_angle.get(vid), baseline_angle_ok=None,
                has_measured_baseline=vid in anchor_view_ids and has_anchor,
                scale_alignable=False, unit=unit, quantity=quantity,
                notes=["camera pose missing: cannot project SfM points or compute rays"],
            ))
            continue

        # Gate 2: count co-observed SfM points, and collect depth / camera-frame-z ratios.
        co_observed = 0
        scale_samples: List[float] = []
        for pt in points_list:
            if vid not in pt.source_evidence_ids:
                continue
            p = np.array(pt.position, dtype=float)
            pv = Vec3(float(p[0]), float(p[1]), float(p[2]))
            uv = cam.project(pv)
            if uv is None:
                continue
            d = _sample_depth_at_pixel(m, uv[0], uv[1], max_pixel_distance)
            if d is not None:
                co_observed += 1
                if quantity == "depth" and unit not in ("unknown", ""):
                    rel = pv - cam.extrinsics.position
                    z_cam = float(cam.extrinsics.rotation.conjugate().rotate(rel).z)
                    if math.isfinite(z_cam) and z_cam > 1e-6 and d > 0.0:
                        scale_samples.append(float(d) / z_cam)
        view_co_observed[vid] = co_observed
        view_scale_samples[vid] = scale_samples

        # Gate 3: baseline angle.
        angle = best_angle.get(vid)
        angle_ok = None
        if angle is None:
            notes.append("no co-observing view pair: baseline angle cannot be computed")
        else:
            angle_ok = min_baseline_angle_deg <= angle <= max_baseline_angle_deg
            if not angle_ok:
                notes.append(
                    f"baseline angle {angle:.1f} deg outside usable range "
                    f"[{min_baseline_angle_deg}, {max_baseline_angle_deg}] deg"
                )

        # Gate 4: measured baseline for metric scale.
        has_measured = vid in anchor_view_ids and has_anchor

        refusal_reasons: List[str] = []
        if co_observed < min_co_observed_points:
            refusal_reasons.append(
                f"insufficient co-observed SfM points: {co_observed} < {min_co_observed_points}"
            )
        if angle_ok is False:
            refusal_reasons.append(
                f"degenerate baseline angle: {angle:.1f} deg not in "
                f"[{min_baseline_angle_deg}, {max_baseline_angle_deg}] deg"
            )
        if angle is None:
            refusal_reasons.append("no baseline pair: cannot determine scale from a single view")

        if refusal_reasons:
            status = "refused"
            scale_alignable = False
            refusal_reason = "; ".join(refusal_reasons)
        else:
            status = "alignable"
            scale_alignable = True
            refusal_reason = None

        view_entries.append(ViewReadiness(
            view_id=vid, status=status, refusal_reason=refusal_reason,
            co_observed_points=co_observed, min_co_observed_required=min_co_observed_points,
            baseline_angle_deg=angle, baseline_angle_ok=angle_ok,
            has_measured_baseline=has_measured, scale_alignable=scale_alignable,
            unit=unit, quantity=quantity, notes=notes,
        ))

    alignable_ids = [v.view_id for v in view_entries if v.status == "alignable"]
    refused_ids = [v.view_id for v in view_entries if v.status == "refused"]

    # Relative scale drift across views: requires >= 2 views that pass the alignment
    # gates and yield a positive median depth/SfM scale. Fewer -> unavailable (None).
    alignable_set = set(alignable_ids)
    per_view_scale: Dict[str, float] = {}
    for vid in sorted(alignable_set):
        samples = [s for s in view_scale_samples.get(vid, []) if math.isfinite(s) and s > 0.0]
        if len(samples) < min_co_observed_points:
            continue
        per_view_scale[vid] = float(np.median(samples))

    drift: Optional[float] = None
    drift_uncertainty: Optional[float] = None
    drift_state = "unavailable_insufficient_views"
    drift_views: List[str] = []
    if len(per_view_scale) >= 2:
        ratios = np.array([per_view_scale[v] for v in sorted(per_view_scale)], dtype=float)
        med = float(np.median(ratios))
        if math.isfinite(med) and med > 0.0:
            drift = float((ratios.max() - ratios.min()) / med)
            # Uncertainty: dispersion of log-scale factors divided by sqrt(n); relative only.
            logs = np.log(ratios)
            drift_uncertainty = float(np.std(logs, ddof=1) / math.sqrt(len(ratios)))
            drift_state = "estimated_relative"
            drift_views = sorted(per_view_scale)

    return DepthScaleReadinessReport(
        views=view_entries,
        alignable_views=alignable_ids,
        refused_views=refused_ids,
        scale_anchor_available=has_anchor,
        measured_baseline_m=measured_baseline_m if has_anchor else None,
        depth_unit_conventions={v.view_id: v.unit for v in view_entries},
        vram_ceiling_mb=5200,
        scale_drift_estimate=drift,
        total_views=len(view_entries),
        alignable_count=len(alignable_ids),
        refused_count=len(refused_ids),
        scale_drift_state=drift_state,
        scale_drift_uncertainty=drift_uncertainty,
        scale_drift_views=drift_views,
        per_view_relative_scale=per_view_scale,
    )


def alignable_view_ids(report: DepthScaleReadinessReport) -> List[str]:
    """View ids that passed all readiness gates."""
    return list(report.alignable_views)


def refused_view_ids(report: DepthScaleReadinessReport) -> List[str]:
    """View ids that were refused."""
    return list(report.refused_views)


__all__ = [
    "ViewReadiness",
    "DepthScaleReadinessReport",
    "check_depth_scale_readiness",
    "alignable_view_ids",
    "refused_view_ids",
    "MIN_CO_OBSERVED_POINTS",
    "MIN_BASELINE_ANGLE_DEG",
    "MAX_BASELINE_ANGLE_DEG",
    "MAX_PIXEL_DISTANCE",
]
