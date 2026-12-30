"""Evidence and reconstruction validation functions.

These live in ``evidence`` (the lower-level package) so that
``reconstruction`` can import from ``evidence`` without creating the
forbidden ``evidence`` → ``reconstruction`` dependency direction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
from scipy.spatial import cKDTree

from evidence.session import EvidenceKind


class EvidenceValidationError(ValueError):
    """Raised when the evidence batch cannot support reconstruction at all.

    Distinct from backend refusal: this is the orchestrator's own input
    gate, checked BEFORE any backend runs.
    """

    def __init__(self, message: str, issues: List[str]):
        super().__init__(message)
        self.issues = issues


MIN_IMAGE_EVIDENCE = 2
IMAGE_EVIDENCE_KINDS = (EvidenceKind.PHOTO, EvidenceKind.VIDEO)


def validate_evidence(evidence: List) -> Dict[str, object]:
    """Evidence input gate: counts, kinds, unique ids.

    Returns the validation summary used in diagnostics; raises
    EvidenceValidationError (issues attached) when reconstruction is
    impossible regardless of backend. Zero-value rules, no guessing:
    fewer than MIN_IMAGE_EVIDENCE image items, zero image items, or
    duplicate evidence ids all refuse before any backend is touched.
    """
    issues: List[str] = []
    image_items = [e for e in evidence if getattr(e, "kind", None) in IMAGE_EVIDENCE_KINDS]

    if not evidence:
        issues.append("no evidence items provided")
    if len(image_items) < MIN_IMAGE_EVIDENCE:
        issues.append(
            f"insufficient image evidence: {len(image_items)} "
            f"PHOTO/VIDEO item(s), need >= {MIN_IMAGE_EVIDENCE}"
        )
    # Single-pass duplicate scan: the input gate runs on EVERY batch,
    # including 10k+ image captures, so this must not be O(N^2).
    seen: set = set()
    duplicated: set = set()
    for e in evidence:
        if e.id in seen:
            duplicated.add(e.id)
        else:
            seen.add(e.id)
    duplicate_ids = sorted(duplicated)
    if duplicate_ids:
        issues.append(f"duplicate evidence ids: {duplicate_ids[:10]}")

    if issues:
        raise EvidenceValidationError("evidence batch fails validation", issues)

    return {
        "n_evidence": len(evidence),
        "n_images": len(image_items),
        "duplicate_ids": duplicate_ids,
        "ready": True,
    }


@dataclass
class PointDisagreement:
    point_a_id: str
    point_b_id: str
    distance: float


@dataclass
class ValidationReport:
    agreements: int
    disagreements: List[PointDisagreement] = field(default_factory=list)
    unmatched_a: int = 0
    unmatched_b: int = 0

    def has_disagreements(self) -> bool:
        return len(self.disagreements) > 0


class UnvalidatableReconstructionError(ValueError):
    """Raised when a reconstruction result cannot be validated."""


def validate_reconstructions(
    result_a, result_b, distance_threshold: float
) -> ValidationReport:
    """Nearest-point match every point in result_a against result_b.

    A pair matched as each other's nearest neighbor within
    distance_threshold counts as agreement; otherwise it's either a
    disagreement (nearest neighbor exists but too far) or unmatched
    (no candidate at all, e.g. empty result).

    Raises UnvalidatableReconstructionError if either input is a failed
    reconstruction -- there is nothing honest to compare against a
    reconstruction that produced no points.
    """
    if result_a.registration_status == "failed" or result_b.registration_status == "failed":
        raise UnvalidatableReconstructionError(
            "cannot validate a failed reconstruction against anything -- "
            f"status_a={result_a.registration_status!r}, status_b={result_b.registration_status!r}"
        )

    if not result_b.points:
        # Nothing to match against: every a-point is unmatched, no b-side
        # candidates exist to consume.
        return ValidationReport(
            agreements=0,
            disagreements=[],
            unmatched_a=len(result_a.points),
            unmatched_b=0,
        )

    b_positions = np.array([p.position for p in result_b.points], dtype=np.float64)
    tree = cKDTree(b_positions)

    matched_b_ids = set()
    agreements = 0
    disagreements: List[PointDisagreement] = []

    if result_a.points:
        a_positions = np.array([p.position for p in result_a.points], dtype=np.float64)
        distances, nearest_idx = tree.query(a_positions, k=1)
        # Single a-point degenerate: query returns scalars, not arrays.
        distances = np.atleast_1d(distances)
        nearest_idx = np.atleast_1d(nearest_idx)

        for i, point_a in enumerate(result_a.points):
            nearest = result_b.points[int(nearest_idx[i])]
            distance = float(distances[i])
            if distance <= distance_threshold:
                agreements += 1
            else:
                disagreements.append(PointDisagreement(
                    point_a_id=point_a.track_id, point_b_id=nearest.track_id, distance=distance,
                ))
            matched_b_ids.add(nearest.track_id)

    unmatched_b = len({p.track_id for p in result_b.points} - matched_b_ids)

    return ValidationReport(
        agreements=agreements,
        disagreements=disagreements,
        unmatched_a=0,
        unmatched_b=unmatched_b,
    )


def validate_reconstruction_output(result) -> None:
    """Refuse a backend output that cannot be a real reconstruction:
    finishing the process is not success.

    Raises ValueError if registration_status is not "success" or "partial",
    or if there are no points.
    """
    if result.registration_status not in ("success", "partial"):
        raise ValueError(
            f"reconstruction output has status {result.registration_status!r} "
            f"with {len(result.points)} points -- refusing to accept"
        )
    if not result.points:
        raise ValueError(
            "reconstruction output has status "
            f"{result.registration_status!r} but zero points -- refusing to accept"
        )
