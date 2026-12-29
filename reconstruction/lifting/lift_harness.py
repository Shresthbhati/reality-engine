"""CPU-only lifting harness for synthetic fixtures.

Takes synthetic 2D masks + synthetic camera poses + synthetic SfM points and produces
3D entity hypotheses with Provenance=ESTIMATED, confidence=None. Records which depth
maps were refused. Tests the harness on synthetic fixtures, not neural models.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from engine.math import Quat, Vec3
from engine.multiengine.metric_lifting import Metric3DLifter
from world_ir.camera import CameraExtrinsics, CameraIntrinsics, PinholeCamera

from .scale_safety import LiftView, ScaleSafetyChecker, ViewVerdict


@dataclass
class Detection2D:
    entity_id: str
    class_name: str
    box_2d: tuple[float, float, float, float]
    mask_2d: np.ndarray | None = None
    confidence: float | None = None


@dataclass
class EntityHypothesis:
    entity_id: str
    class_name: str
    position: tuple[float, float, float]
    dimensions: tuple[float, float, float]
    orientation: tuple[float, float, float, float] | None
    provenance: str = "ESTIMATED"
    confidence: float | None = None
    scale_units: str = "COLMAP_SFM_UNITS"
    is_physically_metric: bool = False
    source_id: str = ""
    point_count: int = 0
    is_refused: bool = False
    rejection_reason: str | None = None


@dataclass
class LiftHarnessReport:
    hypotheses: tuple[EntityHypothesis, ...]
    refused: tuple[dict, ...]
    views_refused: tuple[dict, ...]
    hypothesis_count: int
    refused_count: int
    views_liftable: int
    views_rejected: int
    provenance_distribution: dict[str, int]

    def to_dict(self) -> dict:
        return {
            "hypotheses": [
                {
                    "entity_id": h.entity_id,
                    "class_name": h.class_name,
                    "position": {"x": h.position[0], "y": h.position[1], "z": h.position[2]},
                    "dimensions": {"width": h.dimensions[0], "depth": h.dimensions[1], "height": h.dimensions[2]},
                    "orientation": h.orientation,
                    "provenance": h.provenance,
                    "confidence": h.confidence,
                    "scale_units": h.scale_units,
                    "is_physically_metric": h.is_physically_metric,
                    "source_id": h.source_id,
                    "point_count": h.point_count,
                    "is_refused": h.is_refused,
                    "rejection_reason": h.rejection_reason,
                }
                for h in self.hypotheses
            ],
            "refused": list(self.refused),
            "views_refused": list(self.views_refused),
            "hypothesis_count": self.hypothesis_count,
            "refused_count": self.refused_count,
            "views_liftable": self.views_liftable,
            "views_rejected": self.views_rejected,
            "provenance_distribution": self.provenance_distribution,
        }


def make_camera(
    fx: float, fy: float, cx: float, cy: float, width: int, height: int,
    position: Sequence[float] = (0.0, 0.0, 0.0),
    rotation: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
) -> PinholeCamera:
    """Build a synthetic PinholeCamera for test fixtures."""
    return PinholeCamera(
        CameraIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height),
        CameraExtrinsics(
            position=Vec3(*position),
            rotation=Quat(*rotation),
        ),
    )


class LiftHarness:
    """Lifts synthetic 2D detections into 3D entity hypotheses using geometric (CPU) lifting.

    Every hypothesis carries Provenance=ESTIMATED and confidence=None. Depth maps that
    refuse alignment are recorded as refused, never silently dropped.
    """

    def __init__(self, min_points: int = 5) -> None:
        self.min_points = min_points
        self._lifter = Metric3DLifter()
        self.checker = ScaleSafetyChecker(min_points=min_points)

    def lift_view(
        self,
        view: LiftView,
        detections: Sequence[Detection2D] = (),
    ) -> tuple[tuple[EntityHypothesis, ...], tuple[dict, ...], ViewVerdict]:
        """Lift one view: returns (hypotheses, refusals, verdict).

        The verdict is the ScaleSafetyChecker result, so callers can distinguish a view
        that was liftable at the gate level from one whose detections all failed.
        """
        verdict = self.checker.check_view(view)
        if not verdict.liftable:
            return (), (
                {
                    "source_id": view.source_id,
                    "reason": verdict.rejection_reason,
                    "scale_state_class": verdict.scale_state_class,
                },
            ), verdict

        hypotheses: list[EntityHypothesis] = []
        refusals: list[dict] = []
        for det in detections:
            lifted = self._lifter.lift_detection(
                entity_id=det.entity_id,
                class_name=det.class_name,
                box_2d=det.box_2d,
                depth_map=view.depth_map,
                camera=view.camera,
                target_frame="world",
                mask_2d=det.mask_2d,
                min_points=self.min_points,
                is_metric_depth=view.is_metric_depth,
                scale_state=view.scale_state,
                scale_units=view.scale_units,
                scale_source=view.scale_source,
                depth_source=f"synthetic_fixture:{view.source_id}",
                calibration_source="synthetic_pinhole",
                confidence=det.confidence,
                source_id=view.source_id,
                axis_aligned=True,
            )
            if lifted is None:
                refusals.append(
                    {
                        "source_id": view.source_id,
                        "entity_id": det.entity_id,
                        "class_name": det.class_name,
                        "reason": self._lifter.last_rejection_reason,
                    }
                )
            else:
                hypotheses.append(
                    EntityHypothesis(
                        entity_id=lifted.entity_id,
                        class_name=lifted.class_name,
                        position=lifted.position,
                        dimensions=lifted.dimensions,
                        orientation=lifted.orientation,
                        provenance="ESTIMATED",
                        confidence=None,
                        scale_units=lifted.scale_units,
                        is_physically_metric=lifted.is_physically_metric,
                        source_id=view.source_id,
                        point_count=lifted.point_count,
                        is_refused=False,
                        rejection_reason=None,
                    )
                )
        return tuple(hypotheses), tuple(refusals), verdict

    def lift_all(
        self,
        views: Sequence[LiftView],
        detections_by_source: dict[str, Sequence[Detection2D]] | None = None,
    ) -> LiftHarnessReport:
        detections_by_source = detections_by_source or {}
        all_hypotheses: list[EntityHypothesis] = []
        all_refusals: list[dict] = []
        all_view_refusals: list[dict] = []
        views_liftable = 0
        views_rejected = 0

        for view in views:
            hypotheses, refusals, verdict = self.lift_view(
                view, detections_by_source.get(view.source_id, ())
            )
            all_hypotheses.extend(hypotheses)
            all_refusals.extend(refusals)
            if verdict.liftable:
                views_liftable += 1
            else:
                views_rejected += 1
                if refusals or verdict.rejection_reason:
                    all_view_refusals.append(
                        {
                            "source_id": view.source_id,
                            "reason": verdict.rejection_reason,
                            "scale_state_class": verdict.scale_state_class,
                            "detection_refusals": refusals,
                        }
                    )

        provenance_distribution: dict[str, int] = {}
        for h in all_hypotheses:
            provenance_distribution[h.provenance] = provenance_distribution.get(h.provenance, 0) + 1

        return LiftHarnessReport(
            hypotheses=tuple(all_hypotheses),
            refused=tuple(all_refusals),
            views_refused=tuple(all_view_refusals),
            hypothesis_count=len(all_hypotheses),
            refused_count=len(all_refusals),
            views_liftable=views_liftable,
            views_rejected=views_rejected,
            provenance_distribution=provenance_distribution,
        )
