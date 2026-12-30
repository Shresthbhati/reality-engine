"""Uncertainty and quality as a first-class, consumer-ready view of a WorldIR.

One number cannot carry "how do we know this". Each entity is classified by HOW it is known (`EvidenceKind`), and its
confidence is reported together with what kind of number it is (`semantics`): `calibrated` (an explicit calibrated
flag was recorded), `heuristic` (a producer-assigned score), `unmeasured` (none recorded -- reported as such, never
as 0 or 1). A covariance is reported only if the world actually stored one (`custom_properties["covariance"]`, 3x3,
or `["pose_covariance"]`, 6x6); nothing is derived from a confidence score.

`quality_summary(world)` returns plain JSON types under a versioned schema so a UI never invents its own semantics.

Propagation helpers are limited to cases that are mathematically exact: a Gaussian pushed through a rigid or
similarity transform (S' = s^2 R S R^T) and the sum of independent Gaussians. They refuse (UncertaintyError) a
non-rotation, a non-PSD matrix, a non-positive scale, or a scale that is not a calibrated value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence

from provenance import Provenance
from world_ir.provenance_graph import build_provenance_graph
from world_ir.spatial_geometry import RelationEvidence
from world_ir.relationship_semantics import evidence_class
from world_ir.uncertainty_model import propagate_entity_uncertainty
from world_ir.unknown_region import is_unknown_region

SCHEMA = "worldir.quality/1"


class EvidenceKind(str, Enum):
    DIRECTLY_MEASURED = "directly_measured"                 # OBSERVED, with recorded observations
    RECONSTRUCTED_MULTI_VIEW = "reconstructed_multi_view"   # RECONSTRUCTED from >= 2 recorded evidence items
    RECONSTRUCTED_SINGLE_SOURCE = "reconstructed_single_source"  # RECONSTRUCTED, exactly one recorded evidence item
    MODEL_ESTIMATED = "model_estimated"                     # ESTIMATED by a model/prior
    RELATION_INFERRED = "relation_inferred"                 # INFERRED from other entities/relationships
    MANUALLY_CORRECTED = "manually_corrected"               # a recorded user correction/decision names it
    UNVERIFIED = "unverified"                               # claims a source but the recorded evidence does not back it
    UNKNOWN = "unknown"                                     # not observed / provenance unknown


def evidence_kind(world, entity, graph=None) -> EvidenceKind:
    graph = graph or build_provenance_graph(world)
    if is_unknown_region(entity) or entity.provenance in (Provenance.UNKNOWN,):
        return EvidenceKind.UNKNOWN
    if graph.corrections_for(entity.id):
        return EvidenceKind.MANUALLY_CORRECTED
    n = len(graph.evidence_for(entity.id))
    prov = entity.provenance
    if prov is Provenance.OBSERVED:
        return EvidenceKind.DIRECTLY_MEASURED if (n or entity.observations) else EvidenceKind.UNVERIFIED
    if prov is Provenance.RECONSTRUCTED:
        if n >= 2:
            return EvidenceKind.RECONSTRUCTED_MULTI_VIEW
        return EvidenceKind.RECONSTRUCTED_SINGLE_SOURCE if n == 1 else EvidenceKind.UNVERIFIED
    if prov is Provenance.ESTIMATED:
        return EvidenceKind.MODEL_ESTIMATED
    if prov is Provenance.INFERRED:
        return EvidenceKind.RELATION_INFERRED
    return EvidenceKind.UNVERIFIED


def _confidence(entity) -> Dict[str, object]:
    if entity.confidence is None:
        return {"value": None, "semantics": "unmeasured", "note": "no confidence was recorded"}
    calibrated = bool(getattr(entity.uncertainty, "calibrated", False))
    return {"value": float(entity.confidence), "semantics": "calibrated" if calibrated else "heuristic",
            "note": getattr(entity.uncertainty, "note", None) or (entity.confidence_basis or "")}


def _covariance(entity) -> Optional[Dict[str, object]]:
    props = entity.custom_properties if isinstance(entity.custom_properties, dict) else {}
    out = {}
    for key, n in (("covariance", 3), ("pose_covariance", 6)):
        m = props.get(key)
        if isinstance(m, list) and len(m) == n and all(isinstance(r, list) and len(r) == n for r in m):
            out[key] = m
    return out or None


def quality_summary(world, store=None) -> dict:
    from world_ir.validation import validate_world_ir

    graph = build_provenance_graph(world)
    report = validate_world_ir(world, artifact_store=store)
    issues_by_entity: Dict[str, List[str]] = {}
    for i in report.issues:
        for eid in world.entities:
            if f" {eid} " in f" {i.message} " or i.message.startswith(f"entity {eid}"):
                issues_by_entity.setdefault(eid, []).append(f"{i.severity.value}:{i.code}")
    incomplete = dict(graph.incomplete)
    entities = {}
    kinds: Dict[str, int] = {}
    for eid in sorted(world.entities):
        e = world.entities[eid]
        kind = evidence_kind(world, e, graph)
        kinds[kind.value] = kinds.get(kind.value, 0) + 1
        profile = propagate_entity_uncertainty(world, eid)
        facets = {name: {"state": getattr(profile, name).state.value, "confidence": getattr(profile, name).confidence,
                         "basis": getattr(profile, name).basis}
                  for name in ("existence", "position", "dimensions", "geometry", "topology", "semantic")}
        geoms = [world.geometries[g] for g in e.geometry_ids if g in world.geometries]
        entities[eid] = {
            "evidence_kind": kind.value,
            "confidence": _confidence(e),
            "covariance": _covariance(e),
            "facets": facets,
            "evidence_count": len(graph.evidence_for(eid)),
            "provenance_complete": f"entity:{eid}" not in incomplete and f"camera:{eid}" not in incomplete,
            "geometry": [{"id": g.id, "type": g.type.value, "frame": g.frame or None, "units": g.units or None,
                          "metric_status": g.metric_status or None,
                          "reconstruction_quality": (g.quality_metrics or {}).get("reconstruction_quality")} for g in geoms],
            "validation": sorted(issues_by_entity.get(eid, [])),
        }
    rel_counts = {c.value: 0 for c in RelationEvidence}
    rel_counts["unclassified"] = 0
    for e in world.entities.values():
        for r in e.relationships:
            cls = evidence_class(r)
            rel_counts[cls.value if cls else "unclassified"] += 1
    return {
        "schema": SCHEMA,
        "world_id": world.id,
        "scale": (world.metadata.get("scale") or {}).get("state", "unknown") if isinstance(world.metadata, dict) else "unknown",
        # measured by the reconstruction solver (px, deg, counts); None = nothing was measured
        "reconstruction_quality": world.metadata.get("reconstruction_quality") if isinstance(world.metadata, dict) else None,
        "entities": entities,
        "relationships_by_evidence_class": rel_counts,
        "evidence_kind_counts": dict(sorted(kinds.items())),
        "unmeasured_confidence": sum(1 for v in entities.values() if v["confidence"]["semantics"] == "unmeasured"),
        "with_stored_covariance": sum(1 for v in entities.values() if v["covariance"]),
        "provenance_gaps": sorted(incomplete),
        "validation": {"errors": len(report.errors), "warnings": len(report.warnings)},
    }


# ---------------------------------------------------------------------------------------------- propagation

class UncertaintyError(ValueError):
    """A propagation whose assumptions do not hold was refused."""


@dataclass(frozen=True)
class Covariance3:
    matrix: tuple
    units: str            # e.g. "meter", "model_unit"
    metric_status: str    # "metric" | "relative"


def _check_psd(m, tol: float = 1e-9) -> None:
    import numpy as np

    a = np.array(m, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not np.allclose(a, a.T, atol=1e-9 * max(1.0, abs(a).max())):
        raise UncertaintyError("covariance must be a symmetric square matrix")
    if np.linalg.eigvalsh(a).min() < -tol * max(1.0, abs(a).max()):
        raise UncertaintyError("covariance is not positive semi-definite")


def transform_covariance(cov: Covariance3, R: Sequence[Sequence[float]], scale: Optional[float] = None,
                         scale_is_calibrated: bool = False) -> Covariance3:
    """S' = s^2 R S R^T for a rigid (s=1) or similarity transform. A scale other than 1 is accepted only when it is
    a calibrated value; changing a relative-scale covariance into metric requires exactly that."""
    import numpy as np

    _check_psd(cov.matrix)
    Rm = np.array(R, dtype=float)
    if Rm.shape != (3, 3) or not np.allclose(Rm @ Rm.T, np.eye(3), atol=1e-8) or np.linalg.det(Rm) < 0:
        raise UncertaintyError("R must be a proper rotation (orthonormal, det +1)")
    s = 1.0 if scale is None else float(scale)
    if not math.isfinite(s) or s <= 0:
        raise UncertaintyError("scale must be a finite positive number")
    if s != 1.0 and not scale_is_calibrated:
        raise UncertaintyError("a non-unit scale may only be applied when it is a calibrated value")
    out = s * s * (Rm @ np.array(cov.matrix, dtype=float) @ Rm.T)
    metric = "metric" if (cov.metric_status == "relative" and s != 1.0 and scale_is_calibrated) else cov.metric_status
    return Covariance3(tuple(tuple(float(x) for x in row) for row in out), cov.units if metric == cov.metric_status else "meter", metric)


def sum_independent(a: Covariance3, b: Covariance3) -> Covariance3:
    """Covariance of the sum of two INDEPENDENT Gaussian errors; refuses mixed units or scale states."""
    if (a.units, a.metric_status) != (b.units, b.metric_status):
        raise UncertaintyError("covariances in different units or scale states cannot be added")
    _check_psd(a.matrix)
    _check_psd(b.matrix)
    return Covariance3(tuple(tuple(x + y for x, y in zip(ra, rb)) for ra, rb in zip(a.matrix, b.matrix)), a.units, a.metric_status)
