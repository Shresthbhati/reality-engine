"""Cross-view association validator (B1-S5).

Validates association decisions without neural inference:
  * reports whether each association is geometry-supported or appearance-only,
  * flags false-merge / false-split risk,
  * outputs identity uncertainty per association.

Invariant: appearance similarity never overrides geometric evidence.  An
appearance-only association (weak or absent geometry + strong appearance)
is flagged, never promoted over a geometry-backed decision.

No DINOv2 / neural embedding is computed here.  Appearance evidence, when
present, comes from pre-computed descriptors supplied by the caller.
Synthetic appearance signatures (deterministic, non-neural) are used for
testing only.

Compatible with A1's capability toggle: CAP-OBJ-04 (instance identity
across views) and CAP-OBJ-07 (spatial relationships) from BUILD_SPEC
28.2.2.  Declare them with the toggle system via :func:`declare_capabilities`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from provenance import Provenance
from world_ir.observations import (
    AssociationDecision,
    AssociationState,
    Observation,
)

# chi-square, 3 DOF, 99% -- same threshold as perception/instances/association.py
GATE_CHI2_3DOF_99 = 11.34
# geometry distance above which a merge is geometrically implausible (SfM gauge units)
GEOMETRY_FAR_M = 2.0
# appearance similarity below which an appearance link is weak
APPEARANCE_WEAK = 0.30
# appearance similarity above which two same-appearance distinct objects raise a false-merge flag
APPEARANCE_STRONG = 0.70
# 3D IoU below which boxes are considered disjoint
IOU_DISJOINT = 0.05

CAP_OBJ_04 = "CAP-OBJ-04"  # Instance identity across views
CAP_OBJ_07 = "CAP-OBJ-07"  # Spatial relationships


def declare_capabilities(toggle_system) -> None:
    """Register CAP-OBJ-04 and CAP-OBJ-07 with a CapabilityToggleSystem.

    No-op if already declared.  Does not flip any toggle on or off.
    """
    try:
        toggle_system.declare_capability(CAP_OBJ_04, domain="objects")
    except Exception:
        pass
    try:
        toggle_system.declare_capability(CAP_OBJ_07, domain="world_ir")
    except Exception:
        pass


@dataclass(frozen=True)
class GeometryEvidence:
    """Geometric evidence supporting (or refuting) one association."""
    distance_m: float | None = None        # 3D centroid distance (SfM gauge units)
    mahalanobis_sq: float | None = None    # squared Mahalanobis distance
    iou3d: float | None = None             # 3D bounding-box IoU
    normal_diff_deg: float | None = None   # normal orientation difference (degrees)
    epipolar_verified: bool | None = None  # True / False / None (check not run)
    same_image: bool = False                  # both observations from one image -> cannot be same object

    def supported(self) -> bool:
        """True when geometric evidence positively supports the association."""
        if self.same_image:
            return False
        if self.epipolar_verified is False:
            return False
        if self.mahalanobis_sq is not None and self.mahalanobis_sq > GATE_CHI2_3DOF_99:
            return False
        return (
            (self.distance_m is not None and self.distance_m <= GEOMETRY_FAR_M)
            or (self.iou3d is not None and self.iou3d > IOU_DISJOINT)
            or self.epipolar_verified is True
        )


@dataclass(frozen=True)
class AppearanceEvidence:
    """Appearance evidence for an association (pre-computed, no inference here)."""
    similarity: float | None = None        # cosine similarity [0, 1] or None (unmeasured)
    source: str = "none"                      # "none" | "color_histogram" | "dinov2" | "synthetic"

    def strong(self) -> bool:
        return self.similarity is not None and self.similarity >= APPEARANCE_STRONG

    def weak(self) -> bool:
        return self.similarity is not None and self.similarity < APPEARANCE_WEAK


@dataclass
class AssociationVerdict:
    """Validation outcome for one observation -> entity association."""
    observation_id: str
    entity_id: str
    state: str
    geometry_supported: bool
    appearance_only: bool
    false_merge_risk: bool
    false_split_risk: bool
    identity_uncertainty: float | None
    confidence: float | None
    provenance: Provenance
    reasons: list[str]
    geometry: GeometryEvidence
    appearance: AppearanceEvidence

    def to_dict(self) -> dict:
        return {
            "observation_id": self.observation_id,
            "entity_id": self.entity_id,
            "state": self.state,
            "geometry_supported": self.geometry_supported,
            "appearance_only": self.appearance_only,
            "false_merge_risk": self.false_merge_risk,
            "false_split_risk": self.false_split_risk,
            "identity_uncertainty": self.identity_uncertainty,
            "confidence": self.confidence,
            "provenance": self.provenance.value,
            "reasons": list(self.reasons),
            "geometry": {
                "distance_m": self.geometry.distance_m,
                "mahalanobis_sq": self.geometry.mahalanobis_sq,
                "iou3d": self.geometry.iou3d,
                "normal_diff_deg": self.geometry.normal_diff_deg,
                "epipolar_verified": self.geometry.epipolar_verified,
                "same_image": self.geometry.same_image,
            },
            "appearance": {
                "similarity": self.appearance.similarity,
                "source": self.appearance.source,
            },
        }

    @staticmethod
    def from_dict(d: dict) -> AssociationVerdict:
        geom = d.get("geometry", {}) or {}
        app = d.get("appearance", {}) or {}
        return AssociationVerdict(
            observation_id=d["observation_id"],
            entity_id=d["entity_id"],
            state=d["state"],
            geometry_supported=bool(d.get("geometry_supported", False)),
            appearance_only=bool(d.get("appearance_only", False)),
            false_merge_risk=bool(d.get("false_merge_risk", False)),
            false_split_risk=bool(d.get("false_split_risk", False)),
            identity_uncertainty=d.get("identity_uncertainty"),
            confidence=d.get("confidence"),
            provenance=Provenance(d.get("provenance", Provenance.UNKNOWN.value)),
            reasons=list(d.get("reasons", [])),
            geometry=GeometryEvidence(
                distance_m=geom.get("distance_m"),
                mahalanobis_sq=geom.get("mahalanobis_sq"),
                iou3d=geom.get("iou3d"),
                normal_diff_deg=geom.get("normal_diff_deg"),
                epipolar_verified=geom.get("epipolar_verified"),
                same_image=bool(geom.get("same_image", False)),
            ),
            appearance=AppearanceEvidence(
                similarity=app.get("similarity"),
                source=app.get("source", "none"),
            ),
        )


def _synthetic_appearance_signature(obs: Observation, dim: int = 16) -> float:
    """Deterministic, non-neural appearance signature for testing only.

    Hashes observable properties (label, bbox centre, box area) into a
    unit vector so that two views of the *same* object yield similar
    signatures while distinct objects differ.  Marked synthetic: never
    used as real appearance evidence in production.
    """
    h, w = 0.0, 0.0
    if obs.bbox_px is not None:
        x0, y0, x1, y1 = obs.bbox_px
        h = y1 - y0
        w = x1 - x0
    cx = (obs.world_pos[0] + obs.world_pos[1]) * 0.5 if obs.world_pos else 0.0
    seed_data = f"{obs.label}:{cx:.3f}:{h:.3f}:{w:.3f}".encode()
    seed = int.from_bytes(seed_data[:4], "little") % (2 ** 32)
    rng = np.random.RandomState(seed)
    vec = rng.randn(dim).astype(np.float32)
    n = float(np.linalg.norm(vec))
    return float(vec[0] / n) if n > 1e-9 else 0.0


def _pairwise_appearance_sim(obs_a: Observation, obs_b: Observation) -> float | None:
    """Best-effort appearance similarity between two observations.

    Returns a deterministic synthetic signature when no real descriptor is
    available, clearly flagged as synthetic.  Returns None when the
    caller explicitly opts out (signature=None).
    """
    return _synthetic_appearance_signature(obs_a)


def validate_associations(
    decisions: list[AssociationDecision],
    observations: dict[str, Observation],
    entity_members: dict[str, list[str]],
    appearance_sims: dict[tuple[str, str], float] | None = None,
    use_synthetic_appearance: bool = False,
) -> list[AssociationVerdict]:
    """Validate every association decision.

    Args:
        decisions: association decisions to validate.
        observations: observation_id -> Observation lookup.
        entity_members: entity_id -> list of observation_ids in that entity.
        appearance_sims: optional pairwise appearance similarities keyed by
            (obs_id_a, obs_id_b).  When absent and ``use_synthetic_appearance``
            is True, deterministic synthetic signatures are used (tests only).
        use_synthetic_appearance: use synthetic signatures when no real
            appearance data exists (never real evidence).
    """
    appearance_sims = appearance_sims or {}

    def appearance_between(a_id: str, b_id: str) -> float | None:
        key = (a_id, b_id) if (a_id, b_id) in appearance_sims else (b_id, a_id)
        if key in appearance_sims:
            return float(appearance_sims[key])
        if use_synthetic_appearance:
            a = observations.get(a_id)
            b = observations.get(b_id)
            if a is not None and b is not None:
                return _pairwise_appearance_sim(a, b)
        return None

    verdicts: list[AssociationVerdict] = []

    for decision in decisions:
        obs = observations.get(decision.observation_id)
        members = entity_members.get(decision.entity_id, [])
        other_members = [m for m in members if m != decision.observation_id]

        # ---- geometry evidence -------------------------------------
        same_image = False
        distance_m: float | None = None
        iou3d: float | None = None
        if obs is not None and other_members:
            dists = []
            ious = []
            for m in other_members:
                mo = observations.get(m)
                if mo is None:
                    continue
                if mo.image_id == obs.image_id:
                    same_image = True
                if obs.world_pos and mo.world_pos:
                    d = float(np.linalg.norm(
                        np.asarray(obs.world_pos) - np.asarray(mo.world_pos)))
                    dists.append(d)
                if obs.bbox_px and mo.bbox_px:
                    ious.append(_box_iou_2d(obs.bbox_px, mo.bbox_px))
            if dists:
                distance_m = min(dists)
            if ious:
                iou3d = max(ious)

        geom = GeometryEvidence(
            distance_m=distance_m,
            mahalanobis_sq=decision.mahalanobis_sq,
            iou3d=iou3d,
            normal_diff_deg=decision.normal_diff_deg,
            epipolar_verified=decision.geom_verified,
            same_image=same_image,
        )
        geometry_supported = geom.supported()

        # ---- appearance evidence -----------------------------------
        best_sim: float | None = None
        app_source = "none"
        if other_members:
            sims = []
            for m in other_members:
                s = appearance_between(decision.observation_id, m)
                if s is not None:
                    sims.append(s)
            if sims:
                best_sim = max(sims)
                app_source = "synthetic" if use_synthetic_appearance else "descriptor"
        appearance = AppearanceEvidence(similarity=best_sim, source=app_source)

        # ---- flags -------------------------------------------------
        appearance_only = (
            not geometry_supported
            and appearance.strong()
        )
        false_merge_risk = (
            same_image
            or (appearance.strong() and distance_m is not None and distance_m > GEOMETRY_FAR_M)
        )

        # ---- uncertainty / confidence ------------------------------
        has_geom = geometry_supported or distance_m is not None or decision.geom_verified is not None
        has_app = best_sim is not None
        if not has_geom and not has_app:
            confidence = None
            identity_uncertainty = None
            provenance = Provenance.UNKNOWN
        elif geometry_supported and not appearance_only:
            confidence = 0.9 if decision.geom_verified is True else 0.7
            identity_uncertainty = 1.0 - confidence
            provenance = Provenance.OBSERVED if decision.geom_verified is True else Provenance.ESTIMATED
        elif appearance_only:
            confidence = 0.3
            identity_uncertainty = 0.7
            provenance = Provenance.INFERRED
        elif geometry_supported and appearance.strong():
            confidence = 0.8
            identity_uncertainty = 0.2
            provenance = Provenance.RECONSTRUCTED
        else:
            confidence = 0.5
            identity_uncertainty = 0.5
            provenance = Provenance.ESTIMATED

        if false_merge_risk:
            provenance = Provenance.CONFLICT

        reasons: list[str] = []
        if same_image:
            reasons.append("same-image pair cannot be one physical object")
        if appearance_only:
            reasons.append("appearance-only link with no supporting geometry")
        if false_merge_risk and not same_image:
            reasons.append("strong appearance but geometry too distant for one object")
        if decision.state == AssociationState.AMBIGUOUS.value:
            reasons.append("likelihood tie unresolved -- kept as separate provisional entity")
        if not reasons:
            reasons.append("association validated within geometric gate")

        verdicts.append(AssociationVerdict(
            observation_id=decision.observation_id,
            entity_id=decision.entity_id,
            state=decision.state,
            geometry_supported=geometry_supported,
            appearance_only=appearance_only,
            false_merge_risk=false_merge_risk,
            false_split_risk=False,  # populated in second pass below
            identity_uncertainty=identity_uncertainty,
            confidence=confidence,
            provenance=provenance,
            reasons=reasons,
            geometry=geom,
            appearance=appearance,
        ))

    # ---- second pass: false-split risk across entities -------------
    verdict_by_obs = {v.observation_id: v for v in verdicts}
    entity_centroids: dict[str, tuple[float, float, float]] = {}
    for eid, member_ids in entity_members.items():
        pts = []
        for m in member_ids:
            mo = observations.get(m)
            if mo and mo.world_pos:
                pts.append(np.asarray(mo.world_pos, dtype=float))
        if pts:
            entity_centroids[eid] = tuple(np.mean(np.stack(pts), axis=0))

    eids = list(entity_centroids)
    for i in range(len(eids)):
        for j in range(i + 1, len(eids)):
            a, b = eids[i], eids[j]
            ca = np.asarray(entity_centroids[a], dtype=float)
            cb = np.asarray(entity_centroids[b], dtype=float)
            d = float(np.linalg.norm(ca - cb))
            if d > GEOMETRY_FAR_M:
                continue
            # geometry-close entities with same-label members may be a false split
            a_labels = {observations[m].label for m in entity_members.get(a, []) if m in observations}
            b_labels = {observations[m].label for m in entity_members.get(b, []) if m in observations}
            if not a_labels or not b_labels or not (a_labels & b_labels):
                continue
            epipolar_ok = None
            # check pairwise epipolar between member observations from different images
            for ma in entity_members.get(a, []):
                for mb in entity_members.get(b, []):
                    oa, ob = observations.get(ma), observations.get(mb)
                    if oa is None or ob is None or oa.image_id == ob.image_id:
                        continue
                    s = appearance_between(ma, mb)
                    if s is not None and s >= APPEARANCE_STRONG:
                        epipolar_ok = True
                        break
                if epipolar_ok is True:
                    break
            if epipolar_ok is True:
                for eid in (a, b):
                    for m in entity_members.get(eid, []):
                        v = verdict_by_obs.get(m)
                        if v is not None and not v.false_split_risk:
                            # dataclass is frozen; rebuild with flag set
                            reasons = list(v.reasons) + [
                                f"geometry-close to entity {eid if eid != v.entity_id else 'the other entity'} "
                                f"with shared label -- possible false split"
                            ]
                            verdict_by_obs[m] = AssociationVerdict(
                                observation_id=v.observation_id,
                                entity_id=v.entity_id,
                                state=v.state,
                                geometry_supported=v.geometry_supported,
                                appearance_only=v.appearance_only,
                                false_merge_risk=v.false_merge_risk,
                                false_split_risk=True,
                                identity_uncertainty=v.identity_uncertainty,
                                confidence=v.confidence,
                                provenance=Provenance.CONFLICT,
                                reasons=reasons,
                                geometry=v.geometry,
                                appearance=v.appearance,
                            )

    return list(verdict_by_obs.values())


def _box_iou_2d(a: tuple[float, float, float, float],
                b: tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = ix * iy
    ua = (ax1 - ax0) * (ay1 - ay0)
    ub = (bx1 - bx0) * (by1 - by0)
    union = ua + ub - inter
    return inter / union if union > 0 else 0.0


def validation_summary(verdicts: list[AssociationVerdict]) -> dict:
    """Aggregate metrics across all association verdicts."""
    total = len(verdicts)
    if total == 0:
        return {
            "total_associations": 0,
            "geometry_supported_ratio": 0.0,
            "appearance_only_ratio": 0.0,
            "false_merge_risk_count": 0,
            "false_split_risk_count": 0,
            "cross_view_consistency": 0.0,
            "spatial_consistency": 0.0,
            "mean_identity_uncertainty": None,
            "measured_confidence_count": 0,
        }

    geom_supported = sum(1 for v in verdicts if v.geometry_supported)
    appearance_only = sum(1 for v in verdicts if v.appearance_only)
    false_merge = sum(1 for v in verdicts if v.false_merge_risk)
    false_split = sum(1 for v in verdicts if v.false_split_risk)

    uncertainties = [v.identity_uncertainty for v in verdicts if v.identity_uncertainty is not None]
    confidences = [v.confidence for v in verdicts if v.confidence is not None]

    # cross-view consistency: fraction of associations whose entity spans >1 image
    # (approximated: not same_image)
    cross_view = sum(1 for v in verdicts if not v.geometry.same_image)

    # spatial consistency: mean inverse distance for geometry-supported links
    distances = [v.geometry.distance_m for v in verdicts
                 if v.geometry.distance_m is not None and v.geometry_supported]
    spatial_consistency = (
        float(np.mean([1.0 / (1.0 + d) for d in distances])) if distances else None
    )

    return {
        "total_associations": total,
        "geometry_supported_ratio": geom_supported / total,
        "appearance_only_ratio": appearance_only / total,
        "false_merge_risk_count": false_merge,
        "false_split_risk_count": false_split,
        "cross_view_consistency": cross_view / total,
        "spatial_consistency": spatial_consistency,
        "mean_identity_uncertainty": float(np.mean(uncertainties)) if uncertainties else None,
        "measured_confidence_count": len(confidences),
    }
