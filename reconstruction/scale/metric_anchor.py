"""Metric Scale Fusion Engine (Universal Intelligence Expansion Epic E02-1).

RANSAC-based multi-way fusion engine combining:
1. Operator / physical measurement baselines (tape measure between capture stations or picked model points).
2. GNSS RTK / standard GPS great-circle baselines between camera positions.
3. Known physical entity priors (standard interior doors, modular switchboards, stair risers, countertops).
4. Sensor metric depth maps (LiDAR / structured light).

Target:
- Scale error <= 1.5% on real room test benchmarks without ground markers.
- Zero scale hallucination: honest degradation to ScaleState.RELATIVE when consensus cannot be proved.
- Full provenance recording why the engine believes the reconstruction is metric.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from statistics import median
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from evidence.session import EvidenceItem
from evidence.session_grouping import haversine_distance_m
from reconstruction.backend.interface import (
    ReconstructedCameraPose,
    ReconstructedPoint,
    ReconstructionResult,
)
from world_ir.world_v1 import WorldIR


class ScaleConstraintType(str, Enum):
    OPERATOR_BASELINE = "operator_baseline"
    OPERATOR_PICKED_LENGTH = "operator_picked_length"
    GNSS_BASELINE = "gnss_baseline"
    ENTITY_PRIOR = "entity_prior"
    SENSOR_DEPTH = "sensor_depth"


# Standard architectural entity dimension priors (metric metres, typical range, standard deviation)
ENTITY_DIMENSION_PRIORS: Dict[str, Dict[str, Any]] = {
    "door": {
        "property": "height_m",
        "nominal_m": 2.036,
        "range_m": (1.98, 2.10),
        "sigma_m": 0.03,
        "basis": "standard architectural door opening (2040mm EU/IN, 2032mm US)",
    },
    "switchboard": {
        "property": "width_m",
        "nominal_m": 0.086,
        "range_m": (0.075, 0.224),
        "sigma_m": 0.005,
        "basis": "standard modular electrical switchboard plate (86mm single, up to 224mm 8-module)",
    },
    "stair_riser": {
        "property": "step_rise_m",
        "nominal_m": 0.175,
        "range_m": (0.15, 0.20),
        "sigma_m": 0.01,
        "basis": "building code stair riser height (175mm nominal)",
    },
    "countertop": {
        "property": "elevation_above_floor_m",
        "nominal_m": 0.90,
        "range_m": (0.85, 0.95),
        "sigma_m": 0.02,
        "basis": "standard kitchen countertop working height (900mm)",
    },
}


@dataclass(frozen=True)
class ScaleConstraint:
    """One candidate observation of metric scale."""

    constraint_type: ScaleConstraintType
    source_id: str
    target_id: Optional[str]
    real_distance_m: float
    model_distance: float
    weight: float
    confidence: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    #: sigma(real distance) / real distance, or None when no uncertainty was declared
    relative_uncertainty: Optional[float] = None
    #: units of model_distance (never assume metres)
    model_distance_units: str = "RECONSTRUCTION_GAUGE_UNITS"

    @property
    def ratio(self) -> float:
        """Metres per model unit implied by this constraint."""
        if self.model_distance <= 1e-9:
            return 0.0
        return self.real_distance_m / self.model_distance

    def is_valid(self) -> bool:
        if self.relative_uncertainty is not None and not (
            math.isfinite(self.relative_uncertainty) and 0.0 <= self.relative_uncertainty < 1.0
        ):
            return False
        return (
            math.isfinite(self.real_distance_m)
            and self.real_distance_m > 0.0
            and math.isfinite(self.model_distance)
            and self.model_distance > 1e-6
            and math.isfinite(self.ratio)
            and self.ratio > 0.0
        )


@dataclass(frozen=True)
class MetricFusionDiagnostics:
    """Diagnostics and statistical proof of the scale fusion process."""

    consensus_reached: bool
    scale_state: str
    fused_meters_per_unit: Optional[float]
    #: RAW observed error. Never clamped to the acceptance target. None = unmeasured.
    estimated_error_pct: Optional[float]
    total_candidates: int
    inlier_count: int
    inlier_sources: List[str]
    ratio_spread: float
    primary_basis: str
    notes: List[str]
    #: acceptance threshold, recorded separately from the observed error
    measured_error_pct: Optional[float] = None
    target_error_max_pct: float = 1.5
    within_target: Optional[bool] = None
    error_units: str = "relative_ratio_pct"
    error_direction: str = "unknown"  # unknown | symmetric | underestimate | overestimate
    error_low_pct: Optional[float] = None
    error_high_pct: Optional[float] = None
    reference_source: str = "none"
    model_distance_units: str = "RECONSTRUCTION_GAUGE_UNITS"
    dropped_invalid_count: int = 0
    rejection_reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "consensus_reached": self.consensus_reached,
            "scale_state": self.scale_state,
            "fused_meters_per_unit": self.fused_meters_per_unit,
            "estimated_error_pct": None if self.estimated_error_pct is None else round(self.estimated_error_pct, 3),
            "measured_error_pct": None if self.measured_error_pct is None else round(self.measured_error_pct, 3),
            "target_error_max_pct": self.target_error_max_pct,
            "within_target": self.within_target,
            "error_units": self.error_units,
            "error_direction": self.error_direction,
            "error_low_pct": None if self.error_low_pct is None else round(self.error_low_pct, 3),
            "error_high_pct": None if self.error_high_pct is None else round(self.error_high_pct, 3),
            "reference_source": self.reference_source,
            "model_distance_units": self.model_distance_units,
            "dropped_invalid_count": self.dropped_invalid_count,
            "rejection_reasons": list(self.rejection_reasons),
            "total_candidates": self.total_candidates,
            "inlier_count": self.inlier_count,
            "inlier_sources": self.inlier_sources,
            "ratio_spread": round(self.ratio_spread, 4),
            "primary_basis": self.primary_basis,
            "notes": self.notes,
        }


class MetricScaleFusionEngine:
    """Robust 3-way RANSAC consensus fusion engine for metric scale."""

    def __init__(
        self,
        inlier_tolerance: float = 0.03,  # 3% maximum ratio deviation for consensus inliers
        min_inlier_weight: float = 0.8,   # Minimum cumulative weight to claim METRIC
        ransac_iterations: int = 100,
        target_error_max_pct: float = 1.5,
        seed: int = 0,  # RANSAC sampling seed: fixed default so the same constraints always fuse to the same scale
    ):
        self.seed = seed
        self.inlier_tolerance = inlier_tolerance
        self.min_inlier_weight = min_inlier_weight
        self.ransac_iterations = ransac_iterations
        self.target_error_max_pct = target_error_max_pct

    def extract_operator_constraints(
        self,
        recon: ReconstructionResult,
        references: Sequence[Any],
    ) -> List[ScaleConstraint]:
        """Extract constraints from operator-measured camera baselines or picked lengths."""
        poses_by_id = {p.evidence_id: p.position for p in recon.camera_poses}
        constraints: List[ScaleConstraint] = []

        for ref in references:
            # Check if reference is between two camera poses
            if hasattr(ref, "evidence_id_a") and hasattr(ref, "evidence_id_b"):
                ea, eb = ref.evidence_id_a, ref.evidence_id_b
                if ea in poses_by_id and eb in poses_by_id:
                    pa = poses_by_id[ea]
                    pb = poses_by_id[eb]
                    model_dist = math.sqrt(sum((pa[k] - pb[k]) ** 2 for k in range(3)))
                    if model_dist > 1e-4:
                        constraints.append(ScaleConstraint(
                            constraint_type=ScaleConstraintType.OPERATOR_BASELINE,
                            source_id=ea,
                            target_id=eb,
                            real_distance_m=float(ref.distance_m),
                            model_distance=model_dist,
                            weight=1.0,  # Highest trust
                            confidence=0.99,
                            metadata={"method": getattr(ref, "method", "manual_measurement")},
                        ))
            elif hasattr(ref, "model_distance") and ref.model_distance:
                # Picked model length
                constraints.append(ScaleConstraint(
                    constraint_type=ScaleConstraintType.OPERATOR_PICKED_LENGTH,
                    source_id=getattr(ref, "source_id", "picked_edge"),
                    target_id=None,
                    real_distance_m=float(ref.distance_m),
                    model_distance=float(ref.model_distance),
                    weight=0.95,
                    confidence=0.95,
                    metadata={"method": getattr(ref, "method", "known_length")},
                ))

        return constraints

    def extract_gnss_constraints(
        self,
        recon: ReconstructionResult,
        evidence_items: Sequence[EvidenceItem],
        min_gnss_baseline_m: float = 3.0,
    ) -> List[ScaleConstraint]:
        """Extract scale constraints from EXIF GPS / GNSS coordinates."""
        poses_by_id = {p.evidence_id: p.position for p in recon.camera_poses}
        gps_by_id: Dict[str, Tuple[float, float]] = {}

        for item in evidence_items:
            meta = item.metadata or {}
            sensor = meta.get("sensor") or meta
            gps = sensor.get("gps") or meta.get("gps")
            if isinstance(gps, (tuple, list)) and len(gps) >= 2:
                lat, lon = gps[0], gps[1]
                if lat is not None and lon is not None and (-90.0 <= lat <= 90.0) and (-180.0 <= lon <= 180.0):
                    gps_by_id[item.id] = (float(lat), float(lon))

        common_ids = sorted(set(poses_by_id.keys()) & set(gps_by_id.keys()))
        constraints: List[ScaleConstraint] = []

        for i in range(len(common_ids)):
            for j in range(i + 1, len(common_ids)):
                id_a = common_ids[i]
                id_b = common_ids[j]
                lat1, lon1 = gps_by_id[id_a]
                lat2, lon2 = gps_by_id[id_b]
                gnss_dist_m = haversine_distance_m(lat1, lon1, lat2, lon2)

                if gnss_dist_m < min_gnss_baseline_m:
                    continue  # Noise floor for standard GNSS

                pa = poses_by_id[id_a]
                pb = poses_by_id[id_b]
                model_dist = math.sqrt(sum((pa[k] - pb[k]) ** 2 for k in range(3)))

                if model_dist > 1e-4:
                    # Weight scales with baseline distance (longer GNSS baseline -> higher relative accuracy)
                    weight = min(0.85, 0.4 + 0.05 * math.log(gnss_dist_m))
                    constraints.append(ScaleConstraint(
                        constraint_type=ScaleConstraintType.GNSS_BASELINE,
                        source_id=id_a,
                        target_id=id_b,
                        real_distance_m=gnss_dist_m,
                        model_distance=model_dist,
                        weight=weight,
                        confidence=0.80,
                        metadata={"baseline_m": gnss_dist_m},
                    ))

        return constraints

    def extract_entity_priors(
        self,
        world: WorldIR,
    ) -> List[ScaleConstraint]:
        """Extract scale constraints from detected architectural entities with standard physical dimensions."""
        constraints: List[ScaleConstraint] = []

        for eid, ent in sorted(world.entities.items()):
            kind_str = ent.type.value if hasattr(ent.type, "value") else str(ent.type)
            props = ent.custom_properties or {}
            name_str = (ent.name or "").lower()
            sub_kind = str(props.get("kind") or props.get("category") or "").lower()

            # 1. Door opening heights
            if kind_str in ("door", "doorway", "opening") or "door" in name_str:
                h = props.get("height_m") or props.get("dimension_height")
                if h is not None:
                    try:
                        h_val = float(h)
                        if 1.0 < h_val < 3.5:  # Reasonable candidate
                            prior = ENTITY_DIMENSION_PRIORS["door"]
                            constraints.append(ScaleConstraint(
                                constraint_type=ScaleConstraintType.ENTITY_PRIOR,
                                source_id=eid,
                                target_id=None,
                                real_distance_m=prior["nominal_m"],
                                model_distance=h_val,
                                weight=0.75,
                                confidence=0.85,
                                metadata={"entity_kind": kind_str, "prior": prior["basis"]},
                            ))
                    except (ValueError, TypeError):
                        pass

            # 2. Electrical switchboards & sockets
            elif (
                kind_str in ("switchboard", "socket", "electrical_panel", "plug")
                or "switch" in name_str or "socket" in name_str or sub_kind in ("switchboard", "socket")
            ):
                w = props.get("width_m") or props.get("dimension_width")
                if w is not None:
                    try:
                        w_val = float(w)
                        if 0.04 < w_val < 0.35:
                            prior = ENTITY_DIMENSION_PRIORS["switchboard"]
                            constraints.append(ScaleConstraint(
                                constraint_type=ScaleConstraintType.ENTITY_PRIOR,
                                source_id=eid,
                                target_id=None,
                                real_distance_m=prior["nominal_m"],
                                model_distance=w_val,
                                weight=0.65,
                                confidence=0.80,
                                metadata={"entity_kind": kind_str, "prior": prior["basis"]},
                            ))
                    except (ValueError, TypeError):
                        pass

            # 3. Stair risers
            elif kind_str in ("stair", "stairs", "step") or "stair" in name_str:
                riser = props.get("riser_m") or props.get("step_height_m")
                if riser is not None:
                    try:
                        r_val = float(riser)
                        if 0.08 < r_val < 0.28:
                            prior = ENTITY_DIMENSION_PRIORS["stair_riser"]
                            constraints.append(ScaleConstraint(
                                constraint_type=ScaleConstraintType.ENTITY_PRIOR,
                                source_id=eid,
                                target_id=None,
                                real_distance_m=prior["nominal_m"],
                                model_distance=r_val,
                                weight=0.70,
                                confidence=0.80,
                                metadata={"entity_kind": kind_str, "prior": prior["basis"]},
                            ))
                    except (ValueError, TypeError):
                        pass

        return constraints

    def _single_constraint_error(self, c: ScaleConstraint) -> tuple[Optional[float], Optional[bool], str, str]:
        """Observed error for one accepted constraint, from declared uncertainty only."""
        if c.relative_uncertainty is None:
            return None, None, "unknown", f"Single reference {c.source_id} accepted; error UNMEASURED (no corroboration, no declared uncertainty)"
        measured = float(c.relative_uncertainty) * 100.0
        return measured, measured <= self.target_error_max_pct, "symmetric", (
            f"Single reference {c.source_id}: error {measured:.3f}% from declared relative uncertainty"
        )

    def fuse_constraints(
        self,
        constraints: Sequence[ScaleConstraint],
    ) -> MetricFusionDiagnostics:
        """Run 1D RANSAC weighted consensus to find the authoritative scale factor."""
        all_cands = list(constraints)
        valid_cands = [c for c in all_cands if c.is_valid()]
        rejected = [c for c in all_cands if not c.is_valid()]
        rejection_reasons = [
            f"INVALID_CONSTRAINT: {c.constraint_type.value}:{c.source_id} "
            f"real_m={c.real_distance_m!r} model={c.model_distance!r} "
            f"units={c.model_distance_units}"
            for c in rejected
        ]
        if not valid_cands:
            return MetricFusionDiagnostics(
                consensus_reached=False,
                scale_state="relative",
                fused_meters_per_unit=None,
                estimated_error_pct=None,
                measured_error_pct=None,
                target_error_max_pct=self.target_error_max_pct,
                within_target=None,
                error_direction="unknown",
                reference_source="none",
                dropped_invalid_count=len(rejected),
                rejection_reasons=rejection_reasons or ["NO_CONSTRAINTS_SUPPLIED"],
                total_candidates=len(all_cands),
                inlier_count=0,
                inlier_sources=[],
                ratio_spread=0.0,
                primary_basis="none",
                notes=["No valid scale constraints supplied"],
            )

        # If only 1 constraint exists and it satisfies min_inlier_weight
        if len(valid_cands) == 1:
            c = valid_cands[0]
            if c.weight >= self.min_inlier_weight:
                measured, within, direction, note = self._single_constraint_error(c)
                return MetricFusionDiagnostics(
                    consensus_reached=True,
                    scale_state="metric",
                    fused_meters_per_unit=c.ratio,
                    estimated_error_pct=measured,
                    measured_error_pct=measured,
                    target_error_max_pct=self.target_error_max_pct,
                    within_target=within,
                    error_units="relative_ratio_pct",
                    error_direction=direction,
                    reference_source=f"{c.constraint_type.value}:{c.source_id}",
                    model_distance_units=c.model_distance_units,
                    dropped_invalid_count=len(rejected),
                    rejection_reasons=rejection_reasons,
                    total_candidates=len(all_cands),
                    inlier_count=1,
                    inlier_sources=[f"{c.constraint_type.value}:{c.source_id}"],
                    ratio_spread=0.0,
                    primary_basis=c.constraint_type.value,
                    notes=[note],
                )
            else:
                return MetricFusionDiagnostics(
                    consensus_reached=False,
                    scale_state="relative",
                    fused_meters_per_unit=None,
                    estimated_error_pct=None,
                    measured_error_pct=None,
                    target_error_max_pct=self.target_error_max_pct,
                    within_target=None,
                    error_direction="unknown",
                    reference_source=f"{c.constraint_type.value}:{c.source_id}",
                    model_distance_units=c.model_distance_units,
                    dropped_invalid_count=len(rejected),
                    rejection_reasons=rejection_reasons,
                    total_candidates=len(all_cands),
                    inlier_count=1,
                    inlier_sources=[f"{c.constraint_type.value}:{c.source_id}"],
                    ratio_spread=0.0,
                    primary_basis=c.constraint_type.value,
                    notes=["Single unverified prior insufficient without corroboration"],
                )

        # RANSAC Consensus Search
        ratios = np.array([c.ratio for c in valid_cands], dtype=float)
        weights = np.array([c.weight for c in valid_cands], dtype=float)

        best_inlier_mask = None
        best_score = -1.0

        rng = np.random.default_rng(self.seed)
        p = weights / weights.sum()
        for _ in range(min(self.ransac_iterations, len(valid_cands) * 8)):
            # Sample candidate by weighted probability
            sample_idx = rng.choice(len(valid_cands), p=p)
            cand_ratio = ratios[sample_idx]

            # Inlier gate: relative spread |r - r_cand| / r_cand <= inlier_tolerance
            dev = np.abs(ratios - cand_ratio) / cand_ratio
            inlier_mask = dev <= self.inlier_tolerance
            score = weights[inlier_mask].sum()

            if score > best_score:
                best_score = score
                best_inlier_mask = inlier_mask

        if best_inlier_mask is None or best_score < self.min_inlier_weight:
            # Fallback check: do we have any operator measurement?
            op_cands = [c for c in valid_cands if c.constraint_type == ScaleConstraintType.OPERATOR_BASELINE]
            if op_cands:
                c = op_cands[0]
                measured, within, direction, note = self._single_constraint_error(c)
                return MetricFusionDiagnostics(
                    consensus_reached=True,
                    scale_state="metric",
                    fused_meters_per_unit=c.ratio,
                    estimated_error_pct=measured,
                    measured_error_pct=measured,
                    target_error_max_pct=self.target_error_max_pct,
                    within_target=within,
                    error_direction=direction,
                    reference_source=f"{c.constraint_type.value}:{c.source_id}",
                    model_distance_units=c.model_distance_units,
                    dropped_invalid_count=len(rejected),
                    rejection_reasons=rejection_reasons,
                    total_candidates=len(all_cands),
                    inlier_count=1,
                    inlier_sources=[f"operator:{c.source_id}"],
                    ratio_spread=0.0,
                    primary_basis="operator_baseline_fallback",
                    notes=["Consensus failed across noisy priors; trusted operator baseline retained", note],
                )

            raw_spread = float((ratios.max() - ratios.min()) / (np.median(ratios) + 1e-9))
            return MetricFusionDiagnostics(
                consensus_reached=False,
                scale_state="relative",
                fused_meters_per_unit=None,
                estimated_error_pct=raw_spread * 100.0,
                measured_error_pct=raw_spread * 100.0,
                target_error_max_pct=self.target_error_max_pct,
                within_target=False,
                error_direction="unknown",
                reference_source="none",
                dropped_invalid_count=len(rejected),
                rejection_reasons=rejection_reasons,
                total_candidates=len(all_cands),
                inlier_count=0,
                inlier_sources=[],
                ratio_spread=raw_spread,
                primary_basis="none",
                notes=[f"Contradictory scale ratios: spread {raw_spread:.2%} exceeds {self.inlier_tolerance:.1%}"],
            )

        # Weighted median / mean of inliers
        inlier_ratios = ratios[best_inlier_mask]
        inlier_weights = weights[best_inlier_mask]
        fused_ratio = float(np.average(inlier_ratios, weights=inlier_weights))

        # Spread & residual error calculation
        p10 = float(np.percentile(inlier_ratios, 10))
        p90 = float(np.percentile(inlier_ratios, 90))
        spread = (p90 - p10) / (fused_ratio + 1e-9)
        est_err_pct = float(spread * 100.0)

        inlier_cands = [valid_cands[idx] for idx in np.flatnonzero(best_inlier_mask)]
        sources = [f"{c.constraint_type.value}:{c.source_id}" for c in inlier_cands]
        primary_cand = inlier_cands[int(np.argmax(inlier_weights))]
        primary = primary_cand.constraint_type.value

        # Signed residuals relative to the fused scale; direction is relative to the governing reference.
        residuals_pct = (inlier_ratios - fused_ratio) / (fused_ratio + 1e-12) * 100.0
        rel_primary = (fused_ratio - primary_cand.ratio) / (primary_cand.ratio + 1e-12)
        if abs(rel_primary) <= 1e-9:
            direction = "symmetric"
        elif rel_primary < 0.0:
            direction = "underestimate"
        else:
            direction = "overestimate"

        return MetricFusionDiagnostics(
            consensus_reached=True,
            scale_state="metric",
            fused_meters_per_unit=fused_ratio,
            estimated_error_pct=est_err_pct,  # RAW observed error; never clamped to the target
            measured_error_pct=est_err_pct,
            target_error_max_pct=self.target_error_max_pct,
            within_target=est_err_pct <= self.target_error_max_pct,
            error_units="relative_ratio_pct",
            error_direction=direction,
            error_low_pct=float(residuals_pct.min()),
            error_high_pct=float(residuals_pct.max()),
            reference_source=f"{primary_cand.constraint_type.value}:{primary_cand.source_id}",
            model_distance_units=primary_cand.model_distance_units,
            dropped_invalid_count=len(rejected),
            rejection_reasons=rejection_reasons,
            total_candidates=len(all_cands),
            inlier_count=int(best_inlier_mask.sum()),
            inlier_sources=sources,
            ratio_spread=spread,
            primary_basis=primary,
            notes=[
                f"Consensus reached across {int(best_inlier_mask.sum())} inliers with {spread:.2%} spread; "
                f"fused scale: {fused_ratio:.6f} m/unit; target {self.target_error_max_pct:.3f}% "
                f"({'met' if est_err_pct <= self.target_error_max_pct else 'NOT met'})"
            ],
        )

    def fuse(
        self,
        recon: ReconstructionResult,
        world: Optional[WorldIR] = None,
        evidence_items: Optional[Sequence[EvidenceItem]] = None,
        references: Optional[Sequence[Any]] = None,
    ) -> Tuple[ReconstructionResult, MetricFusionDiagnostics]:
        """Execute full multi-constraint scale fusion on a ReconstructionResult."""
        constraints: List[ScaleConstraint] = []

        if references:
            constraints.extend(self.extract_operator_constraints(recon, references))

        if evidence_items:
            constraints.extend(self.extract_gnss_constraints(recon, evidence_items))

        if world:
            constraints.extend(self.extract_entity_priors(world))

        diag = self.fuse_constraints(constraints)

        if not diag.consensus_reached or diag.fused_meters_per_unit is None:
            return recon, diag

        # Apply metric scale transformation to camera poses and points
        scale = diag.fused_meters_per_unit

        scaled_poses = [
            ReconstructedCameraPose(
                evidence_id=p.evidence_id,
                position=tuple(coord * scale for coord in p.position),
                rotation=p.rotation,
                uncertainty=p.uncertainty,
            )
            for p in sorted(recon.camera_poses, key=lambda p: p.evidence_id)
        ]

        scaled_points = [
            ReconstructedPoint(
                position=tuple(coord * scale for coord in p.position),
                track_id=p.track_id,
                source_evidence_ids=p.source_evidence_ids,
                uncertainty=p.uncertainty,
                color=p.color,
            )
            for p in sorted(recon.points, key=lambda p: p.track_id)
        ]

        scaled_result = ReconstructionResult(
            points=scaled_points,
            camera_poses=scaled_poses,
            registration_status=recon.registration_status,
            registration_stats=recon.registration_stats,
        )

        return scaled_result, diag
