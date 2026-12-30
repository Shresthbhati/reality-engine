"""Reconstruction validation (Goal F): compare two independent reconstructions
of overlapping evidence and surface disagreement instead of assuming agreement.

Types and shared validation logic live in ``evidence/validation.py`` (correct
dependency direction: reconstruction depends on evidence, never the reverse).
This module re-exports them for backward compatibility and adds the stricter
``validate_reconstruction_output`` (NaN/Inf pose/point rejection) here.
"""

from __future__ import annotations

import math
from typing import List

import numpy as np

from evidence.types import ReconstructionResult  # noqa: F401 -- re-exported
from evidence.validation import (  # noqa: F401 -- re-exported from evidence (correct dep direction)
    PointDisagreement,
    UnvalidatableReconstructionError,
    ValidationReport,
    validate_reconstructions,
)


def validate_reconstruction_output(result: ReconstructionResult) -> None:
    """Refuse a backend output that cannot be a real reconstruction: finishing the process is not success.

    Raises UnvalidatableReconstructionError for: fewer than 2 registered cameras (one pose fixes no
    geometry), no points, or any NaN/Inf in a camera position/rotation or a point position (sparse and
    dense). Statuses are not trusted: a "success" result with a NaN pose is still refused.
    """
    poses = list(result.camera_poses)
    if len(poses) < 2:
        raise UnvalidatableReconstructionError(f"{len(poses)} registered camera(s); at least 2 are required")
    if not result.points:
        raise UnvalidatableReconstructionError("no reconstructed points")
    for pose in poses:
        if not all(math.isfinite(float(v)) for v in (*pose.position, *pose.rotation)):
            raise UnvalidatableReconstructionError(f"non-finite camera pose for evidence {pose.evidence_id!r}")
    for point in (*result.points, *(result.dense_points or ())):
        if not all(math.isfinite(float(v)) for v in point.position):
            raise UnvalidatableReconstructionError(f"non-finite point position (track {point.track_id!r})")
