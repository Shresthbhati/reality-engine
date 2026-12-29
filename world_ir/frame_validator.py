"""Coordinate frame validation for WorldIR.

Validates transformations between coordinate frames:
- Rejects invalid Sim(3) transforms (non-finite, non-affine, singular)
- Ensures no SfM-gauge data is ever labelled as metres
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from world_ir.coordinates import Transform


class FrameValidationError(Exception):
    """Raised when a frame/unit invariant is violated."""


@dataclass(frozen=True)
class FrameCheckResult:
    valid: bool
    reason: str | None


_METRIC_UNITS = {"m", "m2", "m3", "mm", "cm", "km", "meter", "meters", "metre", "metres"}


def validate_transform(transform: Transform) -> FrameCheckResult:
    """Validate a single Sim(3) transform.

    Rejects:
    - non-finite matrix values
    - non-affine bottom row (must be [0, 0, 0, 1])
    - near-singular upper-left 3x3 (determinant ~ 0)
    """
    matrix = transform.matrix
    flat = [v for row in matrix for v in row]
    if any(not _is_finite(v) for v in flat):
        return FrameCheckResult(
            False,
            f"transform {transform.source_frame.value}->{transform.target_frame.value} has non-finite values",
        )
    bottom = matrix[3]
    if any(abs(v) > 1e-9 for v in bottom[:3]) or abs(bottom[3] - 1.0) > 1e-9:
        return FrameCheckResult(
            False,
            f"transform {transform.source_frame.value}->{transform.target_frame.value} has non-affine bottom row",
        )
    a = matrix[0][:3]
    b = matrix[1][:3]
    c = matrix[2][:3]
    det = (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )
    if abs(det) < 1e-9:
        return FrameCheckResult(
            False,
            f"transform {transform.source_frame.value}->{transform.target_frame.value} is near-singular (det={det:.3e})",
        )
    return FrameCheckResult(True, None)


def assert_no_sfm_as_metres(units: str, metric_status: str, label: str = "") -> None:
    """Reject geometry labelled with metric units while in relative/SfM scale.

    Raises FrameValidationError on violation.
    """
    if units.strip().lower() in _METRIC_UNITS and metric_status != "metric":
        raise FrameValidationError(
            f"{label}: SfM-gauge data labelled with metric unit {units!r} "
            f"but metric_status is {metric_status!r}"
        )


def validate_geometry_frame(geometry) -> FrameCheckResult:
    """Validate a Geometry's frame/units/metric_status contract.

    - relative scale must not carry metric units
    - metric status requires metric units
    - metric_status must be a recognised value
    """
    unit_is_metric = geometry.units.strip().lower() in _METRIC_UNITS
    if geometry.metric_status == "relative" and unit_is_metric:
        return FrameCheckResult(
            False,
            f"geometry {geometry.id} is relative-scale but labelled in metric unit {geometry.units!r}",
        )
    if geometry.metric_status == "metric" and geometry.units and not unit_is_metric:
        return FrameCheckResult(
            False,
            f"geometry {geometry.id} claims metric status with non-metric unit {geometry.units!r}",
        )
    if geometry.metric_status not in ("", "metric", "relative", "unknown"):
        return FrameCheckResult(
            False,
            f"geometry {geometry.id} has unknown metric_status {geometry.metric_status!r}",
        )
    return FrameCheckResult(True, None)


def _is_finite(v) -> bool:
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False
