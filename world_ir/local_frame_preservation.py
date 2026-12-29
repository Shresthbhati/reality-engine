"""Local frame preservation for multi-scale world reconstruction.

Ensures that when a local reconstruction is combined into a higher-level
structure, its original SfM gauge frame is preserved -- never converted
to metres without measured control points.

Invariants:
- SfM-gauge data is never labelled as metres
- Metric conversion requires measured control points (scale_anchored)
- Original frames are retained on combination -- none are silently
  upgraded to metric scale
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from world_ir.frame_validator import FrameValidationError


#: Units that denote physical metres.
_METRIC_UNITS = frozenset({"m", "m2", "m3", "mm", "cm", "km", "meter", "meters", "metre", "metres"})


@dataclass(frozen=True)
class GaugeFrame:
    """The original SfM gauge frame of a local reconstruction.

    `units` is never a metric unit unless `metric_status == "metric"` and
    `scale_anchored` is True with measured control points.
    """

    frame_id: str
    units: str  # e.g. "sfm_units", "model_units" -- never "meter" unless anchored
    metric_status: str  # "relative" | "unknown" | "metric"
    scale_anchored: bool = False
    control_points: int = 0  # number of measured ground control points

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "units": self.units,
            "metric_status": self.metric_status,
            "scale_anchored": self.scale_anchored,
            "control_points": self.control_points,
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "GaugeFrame":
        return GaugeFrame(
            frame_id=data["frame_id"],
            units=data["units"],
            metric_status=data["metric_status"],
            scale_anchored=bool(data.get("scale_anchored", False)),
            control_points=int(data.get("control_points", 0)),
        )

    @property
    def is_sfm_gauge(self) -> bool:
        """True when this frame is relative-scale SfM data (not metric)."""
        return self.metric_status != "metric" or not self.scale_anchored


class LocalFramePreservation:
    """Tracks and enforces local frame preservation across combinations."""

    def __init__(self) -> None:
        self._frames: dict[str, GaugeFrame] = {}

    def register_local_frame(
        self,
        frame_id: str,
        *,
        units: str,
        metric_status: str,
        scale_anchored: bool = False,
        control_points: int = 0,
    ) -> GaugeFrame:
        """Register a local reconstruction's gauge frame.

        Rejects metric units on non-metric status: SfM-gauge data labelled
        as metres is never allowed.
        """
        if metric_status not in ("relative", "unknown", "metric"):
            raise ValueError(
                f"frame {frame_id!r}: unknown metric_status {metric_status!r}"
            )
        if scale_anchored and control_points == 0:
            raise ValueError(
                f"frame {frame_id!r}: scale_anchored=True requires measured control points"
            )
        if units.strip().lower() in _METRIC_UNITS and metric_status != "metric":
            raise FrameValidationError(
                f"frame {frame_id!r}: SfM-gauge data labelled with metric unit "
                f"{units!r} but metric_status is {metric_status!r}"
            )
        gauge = GaugeFrame(
            frame_id=frame_id,
            units=units,
            metric_status=metric_status,
            scale_anchored=scale_anchored,
            control_points=control_points,
        )
        self._frames[frame_id] = gauge
        return gauge

    def get_frame(self, frame_id: str) -> GaugeFrame | None:
        """Return the registered gauge frame, or None."""
        return self._frames.get(frame_id)

    def combine(
        self,
        frame_ids: list[str],
        *,
        allow_metric_conversion: bool = False,
        control_points: int = 0,
    ) -> GaugeFrame:
        """Combine multiple local frames into a higher-level structure.

        Original frames are retained in the registry -- none are converted
        to metres unless `allow_metric_conversion=True` with measured
        control points. The combined frame inherits the most restrictive
        status (relative > unknown > metric).

        Raises ValueError if metric conversion is requested without control
        points, or if not all source frames are metric+anchored.
        """
        if not frame_ids:
            raise ValueError("at least one frame id required")

        missing = [fid for fid in frame_ids if fid not in self._frames]
        if missing:
            raise ValueError(
                f"unknown frame(s): {missing}"
            )
        frames = [self._frames[fid] for fid in frame_ids]

        all_metric = all(f.metric_status == "metric" for f in frames)
        all_anchored = all(f.scale_anchored for f in frames)

        if allow_metric_conversion:
            if control_points == 0:
                raise ValueError(
                    "metric conversion requires measured control points; "
                    "SfM-gauge data is not physical scale"
                )
            if not all_metric or not all_anchored:
                raise ValueError(
                    "cannot convert to metric: not all source frames are "
                    "metric and scale-anchored"
                )
            combined_status = "metric"
            combined_units = "meter"
        else:
            combined_status = (
                "relative"
                if any(f.metric_status == "relative" for f in frames)
                else "unknown"
            )
            combined_units = "sfm_units"

        combined = GaugeFrame(
            frame_id=f"combined-{'-'.join(frame_ids)}",
            units=combined_units,
            metric_status=combined_status,
            scale_anchored=all_anchored and allow_metric_conversion,
            control_points=control_points if allow_metric_conversion else 0,
        )
        # The combined frame is registered but originals are untouched.
        self._frames[combined.frame_id] = combined
        return combined

    def to_metric(
        self,
        frame_id: str,
        *,
        control_points: int,
    ) -> GaugeFrame:
        """Convert a local frame to metric. Requires measured control points.

        Raises ValueError when no control points are provided -- SfM-gauge
        data cannot be honestly converted to metres without surveyed ground
        control.
        """
        if control_points == 0:
            raise ValueError(
                f"frame {frame_id!r}: metric conversion requires measured "
                f"control points; SfM-gauge data is not physical scale"
            )
        original = self._frames.get(frame_id)
        if original is None:
            raise ValueError(f"unknown frame {frame_id!r}")
        if original.metric_status == "metric" and original.scale_anchored:
            return original
        return GaugeFrame(
            frame_id=f"{frame_id}-metric",
            units="meter",
            metric_status="metric",
            scale_anchored=True,
            control_points=control_points,
        )

    def assert_no_sfm_as_metres(self, frame_id: str) -> None:
        """Raise FrameValidationError if a frame is SfM-gauge but labelled
        with metric units."""
        frame = self._frames.get(frame_id)
        if frame is None:
            return
        if (
            frame.units.strip().lower() in _METRIC_UNITS
            and frame.metric_status != "metric"
        ):
            raise FrameValidationError(
                f"frame {frame_id!r}: SfM-gauge data labelled with metric "
                f"unit {frame.units!r} but metric_status is "
                f"{frame.metric_status!r}"
            )

    def all_frames(self) -> dict[str, GaugeFrame]:
        """Return a copy of all registered frames (originals preserved)."""
        return dict(self._frames)
