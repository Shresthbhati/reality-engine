"""Lift scale-safety gate.

Decides, per view, whether a relative depth map + registered camera + sparse SfM points can be
lifted to 3D entities. Pure CPU gate logic: no neural inference, no depth-model execution.

Honesty rules (mirroring the rest of the repo):

  * gauge scale is never called metres -- SfM gauge = COLMAP_SFM_UNITS, physically_metric=False
  * undeclared / unmetred scale is refused, never assumed metric
  * unalignable depth maps yield rejections not geometry
  * no silent fallback -- refused when underconstrained
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

from engine.multiengine.depth_scale_alignment import (
    ScaleAlignmentResult,
    align_relative_depth_to_metric,
    validate_depth_map,
)
from engine.multiengine.metric_lifting import classify_scale
from world_ir.camera import PinholeCamera


class ScaleStateClass(str, Enum):
    METRIC = "metric"       # physically anchored metres (independently surveyed)
    RELATIVE = "relative"   # SfM gauge / model-claimed metres / relative depth -- not physically verified
    UNKNOWN = "unknown"     # refused / cannot be judged


@dataclass
class LiftView:
    """One view candidate for lifting."""
    source_id: str
    depth_map: np.ndarray
    camera: PinholeCamera
    sparse_points_world: Sequence[Sequence[float]]
    scale_state: str = "UNDECLARED"
    scale_units: str = "UNSPECIFIED"
    scale_source: str = ""
    is_metric_depth: bool = False
    min_points: int = 5
    min_aligned_points: int = 15


@dataclass
class ViewVerdict:
    source_id: str
    liftable: bool
    rejection_reason: str | None
    scale_state_class: str        # "metric" | "relative" | "unknown"
    scale_state: str              # raw declared scale_state
    scale_units: str
    is_physically_metric: bool
    points_aligned: int
    held_out_rel_rmse: float | None
    depth_valid: bool
    depth_error: str | None
    scale_class: str              # classify_scale class ("" when refused)
    scale_reason: str | None      # classify_scale refusal reason
    alignment: dict | None        # JSON-serialisable alignment facts, or None


@dataclass
class LiftReport:
    views: tuple[ViewVerdict, ...]
    liftable_count: int
    rejected_count: int
    rejection_reasons: dict[str, int]
    scale_state_distribution: dict[str, int]

    def to_dict(self) -> dict:
        return {
            "views": [
                {
                    "source_id": v.source_id,
                    "liftable": v.liftable,
                    "rejection_reason": v.rejection_reason,
                    "scale_state_class": v.scale_state_class,
                    "scale_state": v.scale_state,
                    "scale_units": v.scale_units,
                    "is_physically_metric": v.is_physically_metric,
                    "points_aligned": v.points_aligned,
                    "held_out_rel_rmse": v.held_out_rel_rmse,
                    "depth_valid": v.depth_valid,
                    "depth_error": v.depth_error,
                    "scale_class": v.scale_class,
                    "scale_reason": v.scale_reason,
                    "alignment": v.alignment,
                }
                for v in self.views
            ],
            "liftable_count": self.liftable_count,
            "rejected_count": self.rejected_count,
            "rejection_reasons": self.rejection_reasons,
            "scale_state_distribution": self.scale_state_distribution,
        }


class ScaleSafetyChecker:
    """Decides per view whether lifting is permitted, with reasons and scale state."""

    def __init__(
        self,
        min_points: int = 5,
        min_aligned_points: int = 15,
        held_out_rel_rmse_max: float = 0.25,
    ) -> None:
        self.min_points = min_points
        self.min_aligned_points = min_aligned_points
        self.held_out_rel_rmse_max = held_out_rel_rmse_max

    def check_view(self, view: LiftView) -> ViewVerdict:
        depth_valid, depth_error = validate_depth_map(view.depth_map, allow_nan=True, min_std=1e-4)
        if not depth_valid:
            return ViewVerdict(
                source_id=view.source_id,
                liftable=False,
                rejection_reason=f"DEPTH_MAP_INVALID: {depth_error}",
                scale_state_class=ScaleStateClass.UNKNOWN.value,
                scale_state=view.scale_state,
                scale_units=view.scale_units,
                is_physically_metric=False,
                points_aligned=0,
                held_out_rel_rmse=None,
                depth_valid=False,
                depth_error=depth_error,
                scale_class="",
                scale_reason=None,
                alignment=None,
            )

        scale_class, scale_reason = classify_scale(
            view.scale_state, view.scale_units, view.is_metric_depth, view.scale_source
        )
        if scale_reason is not None:
            return ViewVerdict(
                source_id=view.source_id,
                liftable=False,
                rejection_reason=f"SCALE_REFUSED: {scale_reason}",
                scale_state_class=ScaleStateClass.UNKNOWN.value,
                scale_state=view.scale_state,
                scale_units=view.scale_units,
                is_physically_metric=False,
                points_aligned=0,
                held_out_rel_rmse=None,
                depth_valid=True,
                depth_error=None,
                scale_class="",
                scale_reason=scale_reason,
                alignment=None,
            )

        if scale_class == "physical_metric":
            scale_state_class = ScaleStateClass.METRIC.value
            is_physically_metric = True
        else:
            scale_state_class = ScaleStateClass.RELATIVE.value
            is_physically_metric = False

        pts = (
            np.asarray(view.sparse_points_world, dtype=float).reshape(-1, 3)
            if view.sparse_points_world
            else np.zeros((0, 3))
        )
        if len(pts) == 0:
            return ViewVerdict(
                source_id=view.source_id,
                liftable=False,
                rejection_reason="NO_SPARSE_POINTS: relative depth cannot be aligned to any scale",
                scale_state_class=scale_state_class,
                scale_state=view.scale_state,
                scale_units=view.scale_units,
                is_physically_metric=is_physically_metric,
                points_aligned=0,
                held_out_rel_rmse=None,
                depth_valid=True,
                depth_error=None,
                scale_class=scale_class,
                scale_reason=scale_reason,
                alignment=None,
            )

        al: ScaleAlignmentResult = align_relative_depth_to_metric(
            view.depth_map,
            view.camera,
            [tuple(p) for p in pts],
            scale_source=view.scale_source or "colmap_sparse_points",
            min_inliers=self.min_aligned_points,
            max_held_out_rel_rmse=self.held_out_rel_rmse_max,
        )
        alignment = al.to_dict()
        points_aligned = al.point_count
        held_out_rel_rmse = al.held_out_relative_rmse

        if not al.is_aligned:
            return ViewVerdict(
                source_id=view.source_id,
                liftable=False,
                rejection_reason=f"DEPTH_NOT_ALIGNABLE: {al.rejection_reason}",
                scale_state_class=scale_state_class,
                scale_state=view.scale_state,
                scale_units=view.scale_units,
                is_physically_metric=is_physically_metric,
                points_aligned=points_aligned,
                held_out_rel_rmse=held_out_rel_rmse,
                depth_valid=True,
                depth_error=None,
                scale_class=scale_class,
                scale_reason=scale_reason,
                alignment=alignment,
            )

        if points_aligned < self.min_points:
            return ViewVerdict(
                source_id=view.source_id,
                liftable=False,
                rejection_reason=f"INSUFFICIENT_ALIGNED_POINTS: {points_aligned} (minimum {self.min_points})",
                scale_state_class=scale_state_class,
                scale_state=view.scale_state,
                scale_units=view.scale_units,
                is_physically_metric=is_physically_metric,
                points_aligned=points_aligned,
                held_out_rel_rmse=held_out_rel_rmse,
                depth_valid=True,
                depth_error=None,
                scale_class=scale_class,
                scale_reason=scale_reason,
                alignment=alignment,
            )

        return ViewVerdict(
            source_id=view.source_id,
            liftable=True,
            rejection_reason=None,
            scale_state_class=scale_state_class,
            scale_state=view.scale_state,
            scale_units=view.scale_units,
            is_physically_metric=is_physically_metric,
            points_aligned=points_aligned,
            held_out_rel_rmse=held_out_rel_rmse,
            depth_valid=True,
            depth_error=None,
            scale_class=scale_class,
            scale_reason=None,
            alignment=alignment,
        )

    def check_all(self, views: Sequence[LiftView]) -> LiftReport:
        verdicts = [self.check_view(v) for v in views]
        rejected = [v for v in verdicts if not v.liftable]
        reasons: dict[str, int] = {}
        for v in rejected:
            key = (v.rejection_reason or "unknown").split(":")[0]
            reasons[key] = reasons.get(key, 0) + 1
        dist: dict[str, int] = {}
        for v in verdicts:
            dist[v.scale_state_class] = dist.get(v.scale_state_class, 0) + 1
        return LiftReport(
            views=tuple(verdicts),
            liftable_count=len(verdicts) - len(rejected),
            rejected_count=len(rejected),
            rejection_reasons=reasons,
            scale_state_distribution=dist,
        )
