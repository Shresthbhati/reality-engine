"""Shared reconstruction result types used by both evidence and reconstruction layers.

These types live in ``evidence`` (the lower-level package) so that
``reconstruction`` can import from ``evidence`` without creating the
forbidden ``evidence`` → ``reconstruction`` dependency direction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from provenance import Uncertainty


@dataclass(frozen=True)
class ReconstructedPoint:
    """One 3D point recovered from imagery, track_id ties it back to source photos."""

    position: tuple  # (x, y, z)
    track_id: str
    source_evidence_ids: List[str]
    uncertainty: Uncertainty = field(default_factory=Uncertainty)
    #: Observed RGB (0-255) the backend measured for this point (COLMAP points3D.txt); None = none recorded.
    color: Optional[tuple] = None


@dataclass(frozen=True)
class ReconstructedCameraPose:
    evidence_id: str  # the photo this pose belongs to
    position: tuple
    rotation: tuple  # quaternion (w, x, y, z)
    uncertainty: Uncertainty = field(default_factory=Uncertainty)


@dataclass(frozen=True)
class ReconstructionResult:
    """Everything a backend recovers from one batch of photo/video evidence.

    Deliberately does not include a WorldIR Entity -- promoting this into
    WorldIR is a separate step, so a reconstruction failure never leaves a
    half-built entity behind.
    """

    points: List[ReconstructedPoint]
    camera_poses: List[ReconstructedCameraPose]
    registration_status: str  # "success" | "partial" | "failed" -- never fabricated
    merge_report: Optional[dict] = None
    dense_points: Optional[List[ReconstructedPoint]] = None
    dense_report: Optional[dict] = None
    registration_stats: Optional[dict] = None
