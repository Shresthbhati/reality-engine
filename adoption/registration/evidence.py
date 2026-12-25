"""Measured cross-session registration evidence.

``measure_pair`` runs an INJECTED alignment solver (the spatial lane's ``registration.cross_session.align_session``
satisfies ``AlignmentSolver``; it is never imported here) and then measures, from the two clouds and the solver's
transform, the figures the adoption confidence needs.

What maps into the three-slot contract (worldgraph.contracts.RegistrationEvidence) and what does not:

* ``overlap_ratio``  <- min(source-in-target, target-in-source) geometric overlap, MEASURED, ``geometric_overlap_v1``.
* ``scale_factor``   <- Umeyama Sim(3) scale, MEASURED, ``umeyama_sim3_v1`` (None when unmeasurable; never 1.0).
* ``feature_inlier_ratio`` is deliberately LEFT UNMEASURED. The only inlier quantity available here is a
  GEOMETRIC mutual-nearest-neighbour fraction, which is not a feature-match inlier ratio; relabelling it would
  fabricate evidence. It is carried as ``geometric_inlier_fraction`` on ``MeasuredRegistration`` instead.

Consequently ``RegistrationEvidence.confidence()`` is None and ``tier()`` is "UNKNOWN" for every evidence built
here until a real feature-matching measurement exists. That is the correct fail-closed behaviour.
A refused solver result yields no figures at all.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, NamedTuple, Protocol

import numpy as np

from adoption.registration import measures
from adoption.registration.pair_input import SessionCloud
from worldgraph.contracts import (
    EvidenceSource,
    EvidenceStatus,
    RegistrationEvidence,
    RegistrationFigure,
)

PRODUCED_BY = "adoption.registration.evidence/v1"
METHOD = "geometric_registration_measurement_v1"
OVERLAP_METHOD = "geometric_overlap_v1"
SCALE_METHOD = "umeyama_sim3_v1"
SCHEMA = "measured-registration-v1"

STATUS_MEASURED, STATUS_REFUSED, STATUS_UNMEASURABLE = "measured", "solver_refused", "unmeasurable"


class _Pt(NamedTuple):
    x: float
    y: float
    z: float


class SolverResult(Protocol):
    """The fields of ``registration.cross_session.SessionAlignment`` that are consumed. ``transform`` (None iff
    refused) exposes ``rotation`` (unit quaternion .w .x .y .z) and ``translation`` (.x .y .z): p_to = R p_from + t."""

    status: str
    method: str
    transform: Any
    rmse: float
    inlier_fraction: float
    reason: str


class AlignmentSolver(Protocol):
    def __call__(self, source: Any, target: Any, from_session: str, to_session: str) -> SolverResult: ...


def canonicalize(obj: Any) -> Any:
    """JSON-safe, platform-stable form: tuples -> lists, floats rounded to 9 dp, non-finite floats -> None."""
    if isinstance(obj, dict):
        return {str(k): canonicalize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [canonicalize(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), 9) if math.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


@dataclass(frozen=True)
class CloudProvenance:
    session_id: str
    world_version_id: str
    point_count: int
    downsampled_from: int | None
    units: str

    @classmethod
    def of(cls, c: SessionCloud) -> CloudProvenance:
        return cls(c.session_id, c.world_version_id, c.point_count, c.downsampled_from, c.units)


@dataclass(frozen=True)
class SolverSummary:
    status: str
    method: str
    rmse: float | None
    solver_inlier_fraction: float | None  # the solver's own ICP inlier fraction: geometric, NOT feature-based
    reason: str


@dataclass(frozen=True)
class MeasuredRegistration:
    status: str  # STATUS_MEASURED | STATUS_REFUSED | STATUS_UNMEASURABLE
    status_reason: str
    source: CloudProvenance
    target: CloudProvenance
    solver: SolverSummary
    transform: tuple[tuple[float, ...], ...] | None  # solver rigid 4x4 (p_to = M p_from)
    overlap: measures.Overlap | None
    overlap_pose: str | None  # "solver_rigid" | "sim3_refined": the pose the overlap was measured under
    geometric_inlier_fraction: float | None
    scale: measures.ScaleEstimate | None
    sim3_transform: tuple[tuple[float, ...], ...] | None  # refined Sim(3) 4x4 (scale baked into the linear part)
    produced_by: str = PRODUCED_BY
    method: str = METHOD

    def to_dict(self) -> dict[str, Any]:
        return {"schema": SCHEMA, **canonicalize(asdict(self))}

    def to_registration_evidence(self, transform_ref: str | None = None) -> RegistrationEvidence:
        """Only slots whose definition matches are filled; see the module docstring."""
        if self.status == STATUS_REFUSED:
            return RegistrationEvidence(status=EvidenceStatus.REFUSED)
        if self.status != STATUS_MEASURED or self.overlap is None:
            return RegistrationEvidence(status=EvidenceStatus.UNKNOWN)
        ids = (self.source.session_id, self.target.session_id)

        def fig(value: float, method: str) -> RegistrationFigure:
            return RegistrationFigure(value, EvidenceSource.MEASURED, method, self.produced_by, ids)

        scale = fig(self.scale.value, SCALE_METHOD) if self.scale and self.scale.value is not None else RegistrationFigure()
        return RegistrationEvidence(
            overlap_ratio=fig(self.overlap.ratio, OVERLAP_METHOD),
            scale_factor=scale,
            transform_ref=transform_ref,
            status=EvidenceStatus.ACCEPTED,  # "the solver accepted": not sufficient for confidence()
        )


def _matrix(tr: Any) -> np.ndarray:
    q, t = tr.rotation, tr.translation
    w, x, y, z = (float(q.w), float(q.x), float(q.y), float(q.z))
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if not math.isfinite(n) or n == 0:
        raise ValueError("solver returned a non-finite or zero quaternion")
    w, x, y, z = w / n, x / n, y / n, z / n
    m = np.eye(4)
    m[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    m[:3, 3] = (float(t.x), float(t.y), float(t.z))
    if not np.isfinite(m).all():
        raise ValueError("solver returned a non-finite transform")
    return m


def _rows(m: np.ndarray) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(v) for v in row) for row in m)


def _finite(v: float) -> float | None:
    return float(v) if v is not None and math.isfinite(v) else None


#: A moment-ratio scale hypothesis is only tried when it differs from 1 by more than this (else the rigid start is already adequate).
SEED_MIN_DEVIATION = 0.05


def _rms_spread(points: np.ndarray) -> float:
    return float(np.sqrt(((points - points.mean(axis=0)) ** 2).sum(axis=1).mean()))


def _scale_seeded_start(source: SessionCloud, target: SessionCloud, solver: AlignmentSolver) -> np.ndarray | None:
    """A rigid (scale-blind) solver cannot align two clouds in different gauges: ICP's inlier/RMSE gates fail on a 1.3-1.5x size mismatch
    (issue #507: real sessions measured 1.31 and 1.53). Hypothesis: the RMS-spread ratio ``k`` is roughly the gauge ratio (approximate under
    partial overlap -- it is only a START). Run the same solver on ``k * source`` and fold ``k`` back into the pose, so ``refine_sim3`` can
    converge on the true scale. None when no hypothesis is worth trying or the solver still refuses; nothing is defaulted."""
    ss, st = _rms_spread(source.points), _rms_spread(target.points)
    if not (math.isfinite(ss) and math.isfinite(st)) or ss <= 0 or st <= 0:
        return None
    k = st / ss
    if abs(k - 1.0) < SEED_MIN_DEVIATION:
        return None
    res = solver(list(map(_Pt._make, (source.points * k).tolist())), list(map(_Pt._make, target.points.tolist())),
                 source.session_id, target.session_id)
    if res.status != "accepted" or res.transform is None:
        return None
    a = _matrix(res.transform)
    a[:3, :3] *= k  # a maps k*p -> R k p + t, so source -> target is (k R, t)
    return a


def _rigid_part(a: np.ndarray) -> np.ndarray:
    out = a.copy()
    out[:3, :3] = a[:3, :3] / float(np.cbrt(np.linalg.det(a[:3, :3])))
    return out


def measure_pair(source: SessionCloud, target: SessionCloud, solver: AlignmentSolver) -> MeasuredRegistration:
    res = solver(list(map(_Pt._make, source.points.tolist())), list(map(_Pt._make, target.points.tolist())), source.session_id, target.session_id)
    summary = SolverSummary(res.status, res.method, _finite(res.rmse), _finite(res.inlier_fraction), res.reason)
    base = {"source": CloudProvenance.of(source), "target": CloudProvenance.of(target), "solver": summary}
    accepted = res.status == "accepted" and res.transform is not None
    tol = measures.derive_tolerance(source.points, target.points)
    a0 = _matrix(res.transform) if accepted else None
    # Candidate Sim(3) poses, each with the rigid pose it came from. The rigid solver is scale-blind, so a wrong pose can be "accepted" and
    # refined to a wrong scale (observed: true 1.5 measured as 0.76). Whenever the clouds' size ratio suggests a gauge difference a scale-aware
    # start is evaluated too, and the pose with the greatest MEASURED overlap wins -- never a default, never the first that converges.
    cands: list[tuple[np.ndarray, measures.Overlap, np.ndarray, bool]] = []
    if tol is not None and a0 is not None:
        r0 = measures.refine_sim3(source.points, target.points, a0, tol[0])
        if r0 is not None:
            cands.append((r0[0], r0[1], a0, False))
    if tol is not None:
        seed = _scale_seeded_start(source, target, solver)
        if seed is not None:
            r1 = measures.refine_sim3(source.points, target.points, seed, tol[0])
            if r1 is not None:
                cands.append((r1[0], r1[1], _rigid_part(seed), True))
    refined, seeded = None, False
    if cands:
        best = max(cands, key=lambda c: c[1].ratio)
        refined, seeded = (best[0], best[1]), best[3]
        a0 = best[2]
    if a0 is None:
        return MeasuredRegistration(STATUS_REFUSED, f"solver refused: {res.reason}", transform=None, overlap=None, overlap_pose=None,
                                    geometric_inlier_fraction=None, scale=None, sim3_transform=None, **base)
    if tol is None:
        return MeasuredRegistration(STATUS_UNMEASURABLE, "a cloud has no spread (all points coincide): tolerance undefined", transform=_rows(a0),
                                    overlap=None, overlap_pose=None, geometric_inlier_fraction=None, scale=None, sim3_transform=None, **base)
    tolerance, basis = tol
    pose, pose_name, sim3, scale = a0, "solver_rigid", None, None
    if refined is None:
        scale = measures.ScaleEstimate(None, None, None, 0, None, "Sim(3) refinement did not converge from the solver pose")
    else:
        a_ref = refined[0]
        scale = measures.estimate_scale(source.points, target.points, *measures.mutual_correspondences(source.points, target.points, a_ref, tolerance))
        if scale.value is not None:
            pose, pose_name, sim3 = a_ref, "sim3_refined", _rows(a_ref)
    return MeasuredRegistration(
        STATUS_MEASURED, "measured (scale-seeded start: the rigid solver alone refused or did not converge)" if seeded else "measured",
        transform=_rows(a0),
        overlap=measures.geometric_overlap_ratio(source.points, target.points, pose, tolerance, basis),
        overlap_pose=pose_name,
        geometric_inlier_fraction=measures.geometric_inlier_fraction(source.points, target.points, pose, tolerance),
        scale=scale,
        sim3_transform=sim3,
        **base,
    )
