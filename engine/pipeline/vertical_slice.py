"""Vertical slice: REAL IMAGES -> WorldIR in one deterministic call.

The capture-to-world path the campaigns define as the product's core:

    photos on disk
      -> evidence items (IDs = filenames, trusted intrinsics attached)
      -> ReconstructionOrchestrator (real COLMAP SfM backend selection)
      -> metric scale anchoring (measured camera baseline; METRIC or
         honest RELATIVE -- never invented)
      -> frame canonicalization (dominant plane -> +Y; provenance kept)
      -> [optional] depth stage: MiDaS relative depth per registered
         view, metricized against the sparse cloud (documented
         approximation), unprojected to a dense cloud, plausibility-
         filtered to the camera envelope
      -> compile_reconstruction_to_world (planes -> classification ->
         promotion -> rooms -> validation gate)
      -> WorldIR with the scale state recorded in world.metadata

Every stage is a real module seam that already had its own tests; this
module wires them and carries the honest artifacts forward:

  - registration_status "partial" is preserved (never upgraded)
  - camera poses are camera CENTERS with camera-to-world rotations
    (the backend's parse contract, regression-tested)
  - scale anchoring uses an operator-measured baseline; when the
    reference pair failed registration the anchoring raises
    ScaleAnchoringError and the pipeline surfaces it -- the caller then
    gets an honest RELATIVE world instead of a fake-metric one
  - the depth stage is skipped with a recorded note when its optional
    dependencies are unavailable -- never silently degraded
  - the world's validation gate runs inside the compiler

Semantic perception (optional stage 3.5): a real detector/segmenter
(Mask R-CNN) produces per-view instance masks; masks + metricized depth
+ cameras lift into 3D object hypotheses; hypotheses merge across views
and promote into the compiled world as traceable entities (P0.6-P0.8,
P0.14 convergence). Skipped honestly when the model or depth maps are
unavailable -- never fabricated.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from engine.core.cancel import checkpoint as _cancel_checkpoint
from engine.hardware.model_pool import ResourceUnavailable, default_pool, holds_models
from engine.compiler.world_compiler import (
    CompileDiagnostics,
    CompileOptions,
    compile_reconstruction_to_world,
)
from world_ir.artifact_store import ArtifactStore
from world_ir.camera import PinholeCamera
from evidence.session import EvidenceItem, EvidenceKind
from reconstruction.scale import (
    ScaleAnchoringError,
    ScaleReference,
    ScaleState,
    anchor_metric_scale,
    unscaled,
)
from engine.multiengine.regression_detector import detect_regression, _to_dict
from engine.multiengine.benchmark_harness import run_benchmark, BenchmarkResult as BenchmarkResultData, PipelineConfig as BenchmarkPipelineConfig

if TYPE_CHECKING:
    import numpy as np

    from reconstruction.backend.interface import ReconstructionResult
    from reconstruction.frame import FrameCanonicalization
    from reconstruction.orchestrator import ReconstructionRun
    from world_ir.world_v1 import WorldIR

log = logging.getLogger(__name__)

__all__ = [
    "VerticalSliceError",
    "VerticalSliceOptions",
    "VerticalSliceResult",
    "vertical_slice",
]


class VerticalSliceError(ValueError):
    """The capture-to-world path cannot honestly proceed."""


@dataclass(frozen=True)
class VerticalSliceOptions:
    """Pipeline parameters; all deterministic (no clocks, ambient RNG)."""

    seed: int = 42
    up: Tuple[float, float, float] = (0.0, 1.0, 0.0)
    #: Indoor/outdoor scene gate (perception.scene_type): room layout and indoor-furniture perception run only for a
    #: confidently indoor scene. False = run the interior stages unguarded (explicit opt-out, recorded as such).
    scene_gate: bool = True
    #: Operator-measured baselines, tried in order; the first whose pair
    #: both registered becomes the metric anchor. Empty -> RELATIVE.
    measured_baselines: Sequence[ScaleReference] = ()
    #: COLMAP binary lookup name / path.
    colmap_binary: str = "colmap"
    #: Trusted camera intrinsics (fx, fy, cx, cy). When set, every
    #: evidence item carries them and COLMAP refinement is pinned.
    intrinsics: Optional[Tuple[float, float, float, float]] = None
    #: "trusted" = calibrated by the operator: COLMAP is pinned to it. "estimated" = derived from EXIF or from a
    #: previous COLMAP solve: downstream stages may use it, but COLMAP is NOT pinned and the report says so.
    intrinsics_trust: str = "trusted"
    image_size: Tuple[int, int] = (1280, 960)
    #: Depth stage: model type passed to MiDaSDepthBackend. None disables
    #: the stage entirely.
    depth_model: Optional[str] = "DPT_Hybrid"
    depth_stride: int = 16
    #: When true, run multiple depth backends (Depth Anything V2 + MiDaS DPT),
    #  align each against the SfM sparse cloud, and fuse with weighted median
    #  (ensemble.fuse). Correlated models within a family collapse to one vote.
    #  Falls back to single-model depth if ensemble members are unavailable.
    ensemble_depth: bool = False
    #: Perception stage: detector name (currently only "maskrcnn"). None
    #: disables object perception entirely.
    perception_model: Optional[str] = "maskrcnn"
    #: Minimum detector score for a mask to attempt lifting.
    detection_score_threshold: float = 0.5
    #: Cross-view merge distance for object hypotheses (meters).
    object_merge_distance_m: float = 0.5
    #: how per-view object hypotheses become entities: "association" (gated Hungarian, no transitive merges, AMBIGUOUS
    #: kept apart; perception/instances/association.py) or "union_find" (the older label+distance resolver)
    object_resolver: str = "association"
    #: where each detected object's mask comes from: "sam2" (SAM 2 box-prompted instance masks; falls back to the depth band,
    #: on the record, when the checkpoint is missing) or "depth_band" (a depth cut of the box; leaks floor/wall into objects)
    perception_mask_source: str = "sam2"
    #: learned appearance for cross-view object identity: "dinov2" (DINOv2-small embedding of each masked crop, fed to the
    #: association resolver's appearance gate; skipped on the record when the checkpoint is missing) or None (geometry only).
    #: On by default: it separates same- from different-label crops cleanly (cosine 0.63 vs 0.16 on the 10-photo room) and fails
    #: safe (geometry only, reason recorded) when the checkpoint is missing. It changed no association decision on that room, so
    #: no accuracy gain is claimed; it is the gate that keeps two same-label objects apart when geometry alone is ambiguous.
    perception_appearance: Optional[str] = "dinov2"
    #: tiled Grounding DINO pass for small fittings (sockets, switches, handles, vents). Off by default: it costs minutes of GPU
    #: per job and its detections are UNVERIFIED (~55 boxes per photograph on the 10-photo room, implausibly many), so when on
    #: they are recorded as 2D facts under perception.small_fittings and never promoted to entities.
    perception_small_fittings: bool = False
    #: attribute pass (B05) over the observation table: which kind of lock/socket/handle, one Grounding DINO call per allowed value
    #: per observation (budgeted), OCR on the crop when available. Off by default (GPU minutes, unmeasured on real rooms); the result
    #: lands in the observation table's attrs_json and a count under perception facts["attributes"]; a failure is recorded, not hidden.
    perception_attributes: bool = False
    #: whole -> part detection (B04, Grounding DINO over each photograph, then inside each furniture box) written as the job's
    #: observations artifact. Off by default (GPU minutes, unmeasured on real rooms); 2D observations, not entities.
    perception_hierarchy: bool = False
    #: a second detector family (Florence-2) run on every photograph; where it and the pipeline's detector disagree is recorded under
    #: perception.second_opinion for a human. Off by default (another model load); agreement between two detectors is not accuracy.
    perception_second_opinion: bool = False
    #: Content-addressed store for real geometry artifacts: the surface
    #: mesh (stage 3.6) and, when given, the promoted planes' inlier
    #: point payloads. None keeps legacy behavior (no real payloads).
    artifact_store: Optional[ArtifactStore] = None
    #: Surface reconstruction stage: fused metric points -> triangle
    #: mesh artifact -> WorldIR geometry (P0.11-P0.13). Disabled with
    #: False; skipped honestly when its dependencies are unavailable.
    mesh_enabled: bool = True
    mesh_voxel_size_m: float = 0.02
    mesh_poisson_depth: int = 10
    #: Gauge-aware meshing. With a RELATIVE (unanchored SfM) world the default is to skip:
    #: extents in metres are unknown, and a mesh labelled in metres would be a lie. Set True to
    #: reconstruct the surface anyway IN THE SFM GAUGE: the geometry then records
    #: ``length_units="sfm_gauge"`` and ``is_physically_metric=False``, and no consumer may
    #: present its extents as metres. This is what lets a capture with no survey produce a
    #: surface at all; it does not make the capture metric.
    mesh_allow_relative_scale: bool = False
    #: Voxel size for GAUGE meshing, as a fraction of the fused cloud's bounding-box diagonal.
    #: A metre constant is meaningless in gauge units (0.02 in a 50-unit scene is 2500x too
    #: fine), so gauge mode scales with the scene; metric mode uses ``mesh_voxel_size_m``.
    mesh_voxel_relative_fraction: float = 0.005

    #: Dense-MVS stage (P6-01): run COLMAP patch_match_stereo +
    #: stereo_fusion over the sparse model and ingest fused.ply as a
    #: canonical WorldIR POINTCLOUD. OFF by default -- a heavyweight
    #: GPU stage; enabling it is an explicit operator decision. The
    #: three paths below must name the real capture layout (the sparse
    #: model directory COLMAP's mapper wrote).
    dense_mvs_enabled: bool = False
    dense_mvs_image_dir: Optional[Path] = None
    dense_mvs_sparse_model_dir: Optional[Path] = None
    dense_mvs_workspace: Optional[Path] = None
    dense_mvs_use_gpu: Optional[bool] = None
    #: Dense cost limits (None = COLMAP's own defaults: full resolution, up to 20 source views per image). The job
    #: runner sets a fast tier (apps.api.jobs._dense_quality_options); REALITY_DENSE_QUALITY=full restores the defaults.
    dense_max_image_size: Optional[int] = None
    dense_num_src_images: Optional[int] = None
    dense_geom_consistency: bool = True

    #: Detail stage (P7-06): measured quality -> detail discovery ->
    #: ROI work orders -> local refinement, recorded in world metadata
    #: under "detail". Disabled with False; skipped honestly when its
    #: inputs cannot be measured (no cameras) or dependencies are
    #: unavailable.
    detail_enabled: bool = True
    #: None (default) derives the voxel from the world's scale: a metre when the scale is metric, a fraction of the
    #: robust scene extent when it is relative (perception.detail.voxel). A number is used as given.
    detail_voxel_size_m: Optional[float] = None
    #: Reconstruction backend override (tests inject a deterministic
    #: backend; production leaves None for the real COLMAP backend).
    reconstruction_backend: Optional[object] = None
    #: Backend type when reconstruction_backend is not explicitly passed ("colmap" | "python").
    reconstruction_backend_type: str = "colmap"
    #: Persistent per-world COLMAP workspace (reconstruction.colmap_session.ColmapSession).
    #: When set, the real COLMAP backend registers new photographs into the previous sparse
    #: model with image_registrator instead of re-solving the whole scene. The CALLER owns
    #: commit()/discard(): the state only advances when the resulting version is adopted.
    colmap_session: Optional[object] = None
    #: The world's current HEAD as a world_delta snapshot (and its conflicts). With a colmap_session and
    #: a HEAD, the backend judges its incremental and full candidates as WORLDS against it
    #: (engine.pipeline.candidate_selection) instead of by registered-camera count.
    head_snapshot: Optional[dict] = None
    head_conflicts: Optional[list] = None
    #: HEAD's recorded canonical-frame record (``world.metadata["frame"]``: rotation raw -> canonical). A candidate that
    #: demonstrably shares HEAD's raw frame reuses it instead of re-estimating 'up' (reconstruction.frame.canonicalize_like_head),
    #: so the world's visible frame does not wander between versions.
    head_frame: Optional[dict] = None
    #: The working unit HEAD's RELATIVE world already uses (``scale.provisional_unit_k``); reused while this solve agrees
    #: with it so successive versions of one world keep one unit (reconstruction.scene_scale).
    head_unit_k: Optional[float] = None
    #: Escalate to dense MVS (Level 3) when the sparse model's MEASURED properties justify it
    #: (engine.pipeline.dense_gate), using the persistent COLMAP session's own images and sparse model; the dense
    #: cloud is then JUDGED against the sparse world and kept only if better (engine.pipeline.dense_judge). The
    #: library default stays off (a GPU-heavy stage a bare caller must ask for); the job runner turns it on through
    #: dense_gate.dense_auto_enabled(), so the product path escalates on evidence. Thresholds are EXPERIMENTAL.
    dense_auto: bool = False

    #: Plan F3: CPU plane-sweep dense geometry (reconstruction.backend.plane_sweep). Off by default because it is a
    #: per-pixel multi-view sweep; when on, it runs only in a METRIC world with registered cameras + trusted
    #: intrinsics, and only accepts pixels with a clear photometric winner (a blank wall yields no points, never a
    #: filled one). Points are added with track_id "plane_sweep:" so fusion treats them as measured dense geometry.
    plane_sweep_enabled: bool = False
    plane_sweep_max_views: int = 4
    plane_sweep_stride: int = 2
    plane_sweep_planes: int = 48

    #: Autonomous quality audit & correction loop (engine.quality.AutonomousCorrectionLoop).
    #: When True, audits compiled WorldIR, formulates hypotheses for scale drift, fragmented
    #: duplicate entities, and floating objects, tests in isolated candidate branches, and
    #: selectively applies improvements with complete audit logging.
    autonomous_correction_enabled: bool = False
    autonomous_correction_max_iterations: int = 3
    autonomous_correction_min_quality_gain: float = 0.01

    #: Optional benchmark dataset for end-to-end performance benchmarking. When provided,
    #: the pipeline runs engine.multiengine.benchmark_harness.run_benchmark against the
    #: vertical_slice pipeline and records results under ``world.metadata["benchmark"]``.
    #: Disabled by default -- enable explicitly when benchmarking is desired.
    benchmark_dataset: Optional[Any] = None

    #: Optional baseline metrics for end-of-pipeline regression detection. When set (and
    #: ``regression_enabled``), the pipeline compares the current run's reconstruction
    #: metrics against it and records a RegressionReport under ``world.metadata["regression"]``.
    #: Missing baseline is reported honestly (regression=None, reason="no_baseline"); detection
    #: never fails the run.
    regression_baseline: Optional[Dict[str, float]] = None
    #: When False, end-of-pipeline regression detection is skipped. Honors the CAP-REG-01
    #: capability toggle when a host supplies one via ``ctx.state["capability_toggle"]``.
    regression_enabled: bool = True


def _refine_unit(result, unit_k: float, unit_facts):
    """RELATIVE worlds only (unit_facts set): once the frame is canonical, refine the working unit so the cameras sit at a
    typical handheld eye height above the detected floor -- a far better prior than viewing distance (measured: the
    viewing-distance unit was ~2.8x too large on real photos, so walls fell under the 'room scale' thresholds). Still a
    prior, never a measurement: the world stays relative. ``base_k`` (pre-refinement) is what the next version reuses."""
    if not unit_facts:
        return result, unit_k, unit_facts
    from perception.geometry.room_box import NOMINAL_EYE_HEIGHT, eye_height_factor
    from reconstruction.scene_scale import rescale

    f = eye_height_factor(result)
    if f is None or not (0.2 < f < 5.0):          # an implausible factor means the 'floor' was not one: keep the unit
        return result, unit_k, dict(unit_facts, base_k=unit_k, eye_height_refined=False)
    return rescale(result, f), unit_k * f, dict(
        unit_facts, base_k=unit_k, unit_k=unit_k * f, eye_height_refined=True, eye_height_factor=f,
        basis=unit_facts["basis"] + f"; refined so camera height above the floor is {NOMINAL_EYE_HEIGHT:g} units "
                                    "(a typical handheld eye height) -- still NOT metres")


def _canonicalize(result, options):
    """Stage 2.5 for both the arbiter's candidate snapshots and the final run: one rule, so they cannot disagree."""
    from reconstruction.frame import canonicalize_like_head

    return canonicalize_like_head(
        result, options.seed, (options.head_frame or {}).get("rotation"), (options.head_snapshot or {}).get("cameras"))


def _candidate_snapshot(result, evidence_items, options) -> dict:
    """A reconstruction candidate as the world snapshot the adoption gate compares: the same scale ->
    frame -> WorldIR compile stages as the real path, without the optional depth/perception/mesh/dense
    stages (identical for both candidates, so the comparison stays symmetric)."""
    from engine.pipeline import world_delta

    scaled = None
    for ref in options.measured_baselines:
        try:
            scaled = anchor_metric_scale(result, ref)
            break
        except ScaleAnchoringError:
            continue
    if scaled is not None:
        result = scaled.result
    else:                          # the same working unit the real run uses, or the two candidates would be judged apart
        from reconstruction.scene_scale import working_unit

        result, _uf = working_unit(unscaled(result).result, options.head_unit_k)
        result, _ = _canonicalize(result, options)
        result, _, _ = _refine_unit(result, _uf["unit_k"] if _uf else 1.0, _uf)
        scaled = True  # type: ignore[assignment]
    if scaled is not True:
        result, _ = _canonicalize(result, options)
    world, _ = compile_reconstruction_to_world(
        result, CompileOptions(seed=options.seed, up=options.up, artifact_store=options.artifact_store))
    registered = [p.evidence_id for p in result.camera_poses]
    prior = (options.head_snapshot or {}).get("input_ids") or []
    level = 2 if len(registered) >= 3 else 1
    if level >= 2 and any(e.type.value in {"room", "storey", "corridor", "level"} for e in world.entities.values()):
        level = 4
    if prior and level >= 2:
        level = 5
    poses = [(p.evidence_id, tuple(float(v) for v in p.position), tuple(float(v) for v in p.rotation))
             for p in result.camera_poses]
    return world_delta.snapshot(
        registered_ids=registered, input_ids=[e.id for e in evidence_items], level=level,
        model_state="PARTIAL", points=len(result.points), camera_poses=poses, world=world,
        artifact_store=options.artifact_store)


@dataclass(frozen=True)
class VerticalSliceResult:
    """Observed outputs of one capture-to-world run."""

    world: WorldIR  # imported under TYPE_CHECKING to avoid an import cycle
    world_id: str
    compile: CompileDiagnostics
    cameras_registered: int
    cameras_input: int
    points_total: int
    registration_status: str
    scale_state: str
    meters_per_unit: Optional[float]
    scale_note: str
    #: Real reconstructed geometry in meters (sparse + dense points), for
    #: artifact persistence (PLY export) and viewers. Tuple of (x, y, z).
    points: Tuple[Tuple[float, float, float], ...] = ()
    #: Registered camera poses in meters as (evidence_id, position, rotation)
    #: with camera-to-world (w, x, y, z) quaternion, for artifact persistence
    #: and camera-frustum visualization.
    camera_poses: Tuple[Tuple[str, Tuple[float, float, float], Tuple[float, float, float, float]], ...] = ()
    #: Per-stage facts for reports and tests.
    stage_facts: Dict[str, object] = field(default_factory=dict)
    #: per-photo metric z-depth (0 = unknown), for occlusion tests. In memory only: never in the WorldIR or a report.
    metric_depth_by_id: Dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    def summary_text(self) -> str:
        lines = [
            f"vertical slice: {self.cameras_registered}/{self.cameras_input} "
            f"cameras registered ({self.registration_status}), "
            f"{self.points_total} points, scale={self.scale_state}",
            f"  world {self.world_id}: {len(self.world.entities)} entities, "
            f"{self.compile.measurements_count} measurements, "
            f"{self.compile.relationships_count} relationships",
            f"  scale: {self.scale_note}",
        ]
        return "\n".join(lines)


@dataclass(frozen=True)
class PoseOutcome:
    """Result of the pose stage: the validated sparse reconstruction plus the backend/run that produced it."""

    evidence_items: Sequence[EvidenceItem]   # after trusted-intrinsics injection; downstream stages must use these
    backend: object
    run: ReconstructionRun                   # diagnostics.backend_name / duration_s
    result: ReconstructionResult


def run_pose(evidence_items, options, lap=lambda name: None, lap_validation=lambda name: None) -> PoseOutcome:
    """Backend run + WorldArbiter wiring + output validation, extracted verbatim from ``vertical_slice``.

    ``lap`` / ``lap_validation`` are the caller's timing hooks (the CLI path keeps its per-stage timings).
    Raises VerticalSliceError exactly as the inline code did."""
    if len(evidence_items) < 2:
        raise VerticalSliceError(
            f"vertical slice needs >= 2 image evidence items, got {len(evidence_items)}"
        )

    if options.intrinsics is not None and options.intrinsics_trust == "trusted":
        evidence_items = [
            dataclasses.replace(
                item,
                metadata={
                    **(item.metadata or {}),
                    "intrinsics": {
                        "fx": options.intrinsics[0],
                        "fy": options.intrinsics[1],
                        "cx": options.intrinsics[2],
                        "cy": options.intrinsics[3],
                    },
                },
            )
            for item in evidence_items
        ]

    # ---- stage 1: reconstruction (real COLMAP through the orchestrator) ----
    from reconstruction.orchestrator import ReconstructionOrchestrator
    from reconstruction.validation import UnvalidatableReconstructionError, validate_reconstruction_output

    if options.reconstruction_backend is not None:
        backend = options.reconstruction_backend
    elif getattr(options, "reconstruction_backend_type", "colmap") == "python":
        from reconstruction.backend.python_backend import PythonSfMReconstructionBackend

        backend = PythonSfMReconstructionBackend()
    else:
        from reconstruction.backend.colmap_backend import ColmapReconstructionBackend

        colmap_b = ColmapReconstructionBackend(colmap_binary=options.colmap_binary,
                                               session=options.colmap_session)
        if options.colmap_session is not None and options.head_snapshot is not None:
            from engine.pipeline.candidate_selection import WorldArbiter

            colmap_b.candidate_arbiter = WorldArbiter(
                options.head_snapshot, options.head_conflicts,
                lambda res: _candidate_snapshot(res, evidence_items, options))
        backend = colmap_b
    orchestrator = ReconstructionOrchestrator(backends=[backend])
    try:
        run = orchestrator.run(list(evidence_items))
    except Exception as exc:  # noqa: BLE001 -- surfaced verbatim below
        raise VerticalSliceError(f"reconstruction stage failed: {exc}") from exc

    lap("sparse_reconstruction")
    result = run.result
    if getattr(options, "reconstruction_auto_correct", False):
        try:
            from dataclasses import replace as _dc_replace

            from reconstruction.correction import correct as _correct

            corr_res, corr_rec = _correct(result, [item.id for item in evidence_items])
            if (
                corr_rec.get("selected") != "baseline"
                and len(corr_res.points) > 0
                and len(corr_res.camera_poses) >= 2
            ):
                result = corr_res
                run = _dc_replace(run, result=result)
        except Exception:
            logging.getLogger(__name__).warning("reconstruction correction pass failed; the uncorrected result is used", exc_info=True)
    if result.registration_status == "failed" or not result.points:
        raise VerticalSliceError(
            f"reconstruction produced nothing usable "
            f"(status={result.registration_status!r}, "
            f"{len(result.points)} points) -- not compiling"
        )
    try:
        validate_reconstruction_output(result)
    except UnvalidatableReconstructionError as exc:
        raise VerticalSliceError(f"reconstruction output is invalid ({exc}) -- not compiling") from exc
    lap_validation("reconstruction")
    return PoseOutcome(evidence_items=evidence_items, backend=backend, run=run, result=result)


@dataclass(frozen=True)
class ScaleOutcome:
    """Result of the scale stage: the (possibly metric) reconstruction and how its scale was established."""

    result: object
    meters_per_unit: Optional[float]
    scale_state: str
    scale_note: str
    unit_k: float
    unit_facts: Optional[dict]
    scale_error: Optional[str]
    device_depth_facts: Optional[dict]
    #: The shared calibration record (engine.multiengine.scale_anchors.ScaleCalibration.to_dict()) when a measured baseline / model length /
    #: accepted prior set the scale; None for device depth and for RELATIVE worlds. The same record the evidence-world calibration stores.
    calibration: Optional[dict] = None


def run_scale(result, evidence_items, options) -> ScaleOutcome:
    """Metric scale anchoring (measured baselines, then device depth, else the honest RELATIVE working unit),
    extracted verbatim from ``vertical_slice``."""
    # ---- stage 2: metric scale anchoring (honest RELATIVE fallback) ----
    scaled = None
    unit_k, unit_facts = 1.0, None     # the RELATIVE working unit (reconstruction.scene_scale); 1.0 = solver units
    scale_error: Optional[str] = None
    device_depth_facts = None
    for ref in options.measured_baselines:
        try:
            scaled = anchor_metric_scale(result, ref)
            break
        except ScaleAnchoringError:
            continue
    if scaled is None:
        # Plan F2: an explicit tape measurement always wins, but a phone LiDAR / structured-light capture already
        # carries metres, so when no baseline registration succeeded the device depth anchors the world. A refused
        # estimate (spread too wide, too few samples, undeclared depth scale) leaves it RELATIVE and is reported.
        estimate, device_depth_facts = _device_depth_scale(result, evidence_items, options)
        if estimate is not None and estimate.accepted:
            from reconstruction.depth_scale import scale_from_depth

            scaled = scale_from_depth(result, estimate)
    if scaled is not None:
        # Adopt the scaled reconstruction itself -- poses, points, and
        # every downstream stage (depth unprojection, perception
        # lifting, meshing, exports) must consume METERS, not the
        # model-unit geometry this branch started with. (Bug fixed
        # 2026-09-14: `result` was never reassigned here, so the world
        # claimed meters while downstream geometry stayed in model
        # units -- masked while tests' model units happened to equal
        # meters.)
        result = scaled.result
        meters_per_unit = scaled.meters_per_unit
        scale_state = scaled.state
        scale_note = scaled.diagnostics.note
        cal = getattr(scaled, "calibration", None)
        calibration = cal.to_dict() if cal is not None else None
    else:
        calibration = None
        rel = unscaled(result)
        # COLMAP's scale is arbitrary but every structure threshold downstream is in metres: give a RELATIVE result a
        # working unit so walls and floors are findable (still "relative" -- no metric claim, see scene_scale).
        from reconstruction.scene_scale import working_unit

        result, unit_facts = working_unit(rel.result, options.head_unit_k)
        unit_k = unit_facts["unit_k"] if unit_facts else 1.0
        meters_per_unit = None
        scale_state = rel.state
        scale_note = rel.diagnostics.note + (f" | working unit: {unit_facts['basis']}" if unit_facts else "")
        if options.measured_baselines:
            scale_error = (
                "no measured baseline had both endpoints registered; world "
                "stays RELATIVE (unit-less model distances, not meters)"
            )
            scale_note = scale_note + " | " + scale_error
    return ScaleOutcome(result=result, meters_per_unit=meters_per_unit, scale_state=scale_state,
                        scale_note=scale_note, unit_k=unit_k, unit_facts=unit_facts, scale_error=scale_error,
                        device_depth_facts=device_depth_facts, calibration=calibration)


@dataclass(frozen=True)
class FrameOutcome:
    """Result of frame canonicalization (stage 2.5) plus the eye-height refinement of a RELATIVE working unit."""

    result: object
    frame_record: FrameCanonicalization
    unit_k: float
    unit_facts: Optional[dict]
    scale_note: str


def run_frame(result, options, unit_k, unit_facts, scale_note) -> FrameOutcome:
    """Dominant plane -> +Y, then refine the relative working unit; extracted verbatim from ``vertical_slice``. Plan 3.4 has
    no stage of its own for this, so the Scale stage carries it (a required stage: a failure aborts the run)."""
    from reconstruction.frame import FrameCanonicalizationError

    try:
        result, frame_record = _canonicalize(result, options)
    except FrameCanonicalizationError as exc:
        raise VerticalSliceError(f"frame canonicalization stage failed: {exc}") from exc
    result, unit_k, unit_facts = _refine_unit(result, unit_k, unit_facts)
    if unit_facts:
        scale_note = scale_note + f" | {unit_facts['basis']}"
    return FrameOutcome(result=result, frame_record=frame_record, unit_k=unit_k, unit_facts=unit_facts,
                        scale_note=scale_note)


@dataclass(frozen=True)
class DepthOutcome:
    """Result of the depth stage: its facts (None = nothing to report) and the metricized depth maps that the
    perception stage lifts object masks against (empty when the stage skipped)."""

    facts: Optional[dict]
    metric_maps: list


def run_depth(result, evidence_items, options, scale_state: str) -> DepthOutcome:
    """Optional sidecar / monocular depth -> dense metric points appended to ``result.points`` IN PLACE (see
    ``_depth_stage``). Never raises: a skip is visible in ``facts``."""
    facts, metric_maps = _depth_stage(result, evidence_items, options, scale_state)
    return DepthOutcome(facts=facts, metric_maps=metric_maps)


@dataclass(frozen=True)
class DenseOutcome:
    """Result of the dense stage: the (possibly recompiled) world and the facts of each sub-step."""

    world: WorldIR
    diagnostics: CompileDiagnostics
    dense_mvs_facts: Optional[dict]
    dense_gate_facts: Optional[dict]
    structure_facts: Optional[dict]
    plane_sweep_facts: dict
    fusion_facts: dict


def run_dense(result, world, diagnostics, compile_options, evidence_items, options, *, scale_state, meters_per_unit,
              frame_rotation, unit_k, perception_facts, mesh_facts, lap=lambda name: None) -> DenseOutcome:
    """Dense MVS (explicit or evidence-gated) -> dense-structure pass -> CPU plane sweep -> plural-source fusion,
    extracted verbatim from ``vertical_slice``. ``perception_facts`` / ``mesh_facts`` gate the structure pass (it only
    runs when neither of them contributed). Appends dense points to ``result.points`` and geometry to ``world`` in
    place; the structure pass may return a recompiled world. ``lap`` is the caller's timing hook."""
    _lap = lap
    # ---- stage 3.65: dense MVS -> fused.ply -> WorldIR pointcloud (P6-01) ----
    # Runs BEFORE fusion so dense points can participate in cross-source fusion
    dense_options, dense_gate_facts, dense_tmp = options, None, None
    if options.dense_auto and not options.dense_mvs_enabled:
        dense_options, dense_gate_facts, dense_tmp = _auto_dense_options(result, len(evidence_items), options)
    try:
        dense_mvs_facts = _dense_mvs_stage(
            result, world, dense_options, scale_state, meters_per_unit,
            frame_rotation=frame_rotation,
            judge=dense_gate_facts is not None,          # an AUTOMATIC dense candidate must earn its place
            unit_k=unit_k,
        )
    finally:
        if dense_tmp is not None:
            import shutil

            shutil.rmtree(dense_tmp, ignore_errors=True)       # the fused cloud was ingested into the artifact store

    _cancel_checkpoint("dense: after dense MVS")
    lap("dense_mvs")
    _lap("dense")
    # ---- stage 3.655: structure from the DENSE cloud (adopted only when it finds strictly more) ----
    structure_facts = None
    if (dense_mvs_facts or {}).get("status") == "ran" and (perception_facts or {}).get("status") in (None, "skipped", "disabled") \
            and (mesh_facts or {}).get("status") in (None, "skipped", "disabled"):
        world, diagnostics, structure_facts = _dense_structure_pass(
            result, world, diagnostics, compile_options, dense_mvs_facts)
    lap("dense_structure")
    _cancel_checkpoint("dense: before plane sweep")
    # ---- stage 3.66: CPU plane-sweep dense geometry (plan F3) ----
    plane_sweep_facts = _plane_sweep_stage(result, evidence_items, options, scale_state)

    _cancel_checkpoint("dense: before fusion")
    # ---- stage 3.7: plural-source fusion -> WorldIR pointcloud (P6-02) ----
    fusion_facts = _fusion_stage(result, world, options, scale_state)
    _persist_sparse_cloud(result, world, options, scale_state)   # without it a sparse-only world has no points to show
    _own_point_clouds(world)   # dense/fused clouds are added as bare geometry; an unowned one grades the job partial

    lap("plane_sweep_and_fusion")
    return DenseOutcome(world=world, diagnostics=diagnostics, dense_mvs_facts=dense_mvs_facts,
                        dense_gate_facts=dense_gate_facts, structure_facts=structure_facts,
                        plane_sweep_facts=plane_sweep_facts, fusion_facts=fusion_facts)


@dataclass(frozen=True)
class MeshOutcome:
    """Result of the mesh stage: its facts (``status`` ran / skipped / failed, with the reason)."""

    facts: dict


def run_mesh(result, world, options, scale_state: str) -> MeshOutcome:
    """Fused metric points -> Poisson surface mesh artifact -> WorldIR geometry + entity on ``world`` (in place);
    see ``_mesh_stage`` for the honest-skip gates. Never fabricates a fallback mesh."""
    return MeshOutcome(facts=_mesh_stage(result, world, options, scale_state))


@dataclass(frozen=True)
class PerceptionOutcome:
    """Result of the perception stage: its facts (``status`` ran / skipped, with the reason)."""

    facts: dict


def run_perception(result, world, evidence_items, metric_depth_maps, options) -> PerceptionOutcome:
    """Detector masks lifted through the metricized depth maps into object entities promoted into ``world`` (in
    place); see ``_perception_stage``. Skips honestly (never fabricates objects); raises VerticalSliceError only when
    the promoted world no longer validates."""
    return PerceptionOutcome(facts=_perception_stage(result, world, evidence_items, metric_depth_maps, options))


@dataclass(frozen=True)
class LayoutOutcome:
    """Result of the layout stage: the compiled world, how it compiled, and the layout-evidence facts."""

    layout_edges_ab: object
    layout_facts: dict
    world: WorldIR
    diagnostics: CompileDiagnostics
    compile_options: CompileOptions


def _scene_gate_decision(evidence_items, options):
    """The indoor/outdoor gate for this capture (``perception.scene_type``); never raises."""
    from urllib.parse import urlparse
    from urllib.request import url2pathname

    from perception.scene_type import SceneTypeResult, classify_scene_type, decide_scene_gate

    import os

    if not getattr(options, "scene_gate", True) or os.environ.get("RE_SCENE_GATE", "").strip() == "0":
        res = SceneTypeResult("unmeasured", 0.0, None, 0, 0, {"note": "scene gate disabled (options.scene_gate=False or RE_SCENE_GATE=0)"})
        d = decide_scene_gate(res)
        d.reason = "scene gate disabled (options.scene_gate=False or RE_SCENE_GATE=0); interior stages ran unguarded"
        return d
    paths = []
    for item in evidence_items:
        uri = getattr(item, "source_uri", "") or ""
        if uri.startswith("file:"):
            paths.append(Path(url2pathname(urlparse(uri).path)))
        elif uri:
            paths.append(Path(uri))
    return decide_scene_gate(classify_scene_type([p for p in paths if p.exists()]))


def run_layout(result, evidence_items, options, backend, lap=lambda name: None) -> LayoutOutcome:
    """Single-image layout evidence, then the structure compile (planes -> classification -> promotion -> rooms ->
    validation gate) and the backend's post-compile hook, extracted verbatim from ``vertical_slice``. Raises
    VerticalSliceError when the world cannot be compiled. ``lap`` is the caller's timing hook."""
    _lap = lap
    # ---- stage 2.8: indoor/outdoor scene gate (blocks room layout + indoor-furniture perception for non-interiors) ----
    gate = _scene_gate_decision(evidence_items, options)
    # ---- stage 2.9: single-image layout evidence (plan F4; projected, lower-confidence wall support) ----
    if gate.allow_indoor:
        layout_edges_ab, layout_facts = _layout_evidence_stage(result, evidence_items, options)
    else:
        layout_edges_ab, layout_facts = None, {"status": "skipped", "hypotheses": 0, "note": gate.reason}
    layout_facts = {**(layout_facts or {}), "scene_gate": gate.to_dict()}

    lap("depth_and_layout")
    _lap("depth")
    # ---- stage 3: compile to validated WorldIR ----
    compile_options = CompileOptions(
        seed=options.seed, up=options.up, artifact_store=options.artifact_store,
        layout_edges_ab=layout_edges_ab, structure_enabled=gate.allow_indoor,
    )
    try:
        world, diagnostics = compile_reconstruction_to_world(result, compile_options)
    except Exception as exc:  # noqa: BLE001
        raise VerticalSliceError(f"world compile stage failed: {exc}") from exc
    world.metadata["scene_gate"] = gate.to_dict()   # read by the perception stage (indoor vocabulary) and the report

    if hasattr(backend, "post_compile_hook"):
        try:
            backend.post_compile_hook(world, result, evidence_items)
        except Exception as exc:  # noqa: BLE001
            log.warning("backend.post_compile_hook failed: %s", exc)

    lap("compile")
    _lap("compile")
    return LayoutOutcome(layout_edges_ab=layout_edges_ab, layout_facts=layout_facts, world=world,
                         diagnostics=diagnostics, compile_options=compile_options)


def vertical_slice(
    evidence_items: Sequence[EvidenceItem],
    options: Optional[VerticalSliceOptions] = None,
    *,
    stage_sink: Optional[dict] = None,
    stage_admission=None,
    stage_cancel=None,
) -> VerticalSliceResult:
    """Run photos -> SfM -> scale -> WorldIR. Raises VerticalSliceError
    (wrapping the underlying stage error) when a stage refuses honestly;
    never returns a fabricated world.

    P108: this is the stage chain pose -> scale -> depth -> layout -> perception -> mesh -> dense -> detail -> finalize
    (``engine.pipeline.stages.ladder.run_fine_stages``, the one orchestration of the ``run_*`` functions below).
    ``stage_sink``, when given, receives each stage's ``StageResult`` keyed by stage name as it finishes.
    ``stage_admission``, when given, is the rung's ``StageAdmission`` (measured fine-stage needs); when it is
    None the process policy (``RE_MEMORY_ADMISSION``) is used over those needs, so direct CLI and development
    callers are governed too. ``stage_cancel``, when given, is polled while an admission waits for memory."""
    from engine.hardware.admission import StageAdmission, fine_stage_needs
    from engine.pipeline.stages.ladder import run_fine_stages

    admission = stage_admission
    if admission is None:
        policy = StageAdmission.from_env()
        admission = policy.for_needs(fine_stage_needs()) if policy is not None else None
    return run_fine_stages(evidence_items, options or VerticalSliceOptions(), stage_sink,
                           admission=admission, should_cancel=stage_cancel)


@dataclass(frozen=True)
class DetailOutcome:
    """Result of the detail stage: its facts (``status`` ran / skipped, with the reason)."""

    facts: Optional[dict]


def run_detail(result, world, options, scale_state: str) -> DetailOutcome:
    """Optional detail discovery + ROI refinement on the fused world (see ``_detail_stage``); records its facts in
    ``world.metadata["detail"]`` and never raises: a skip is visible in ``facts``."""
    return DetailOutcome(facts=_detail_stage(result, world, options, scale_state))


def run_finalize(evidence_items, backend, run, result, sc: ScaleOutcome, fr: FrameOutcome, layout_facts, dp: DepthOutcome,
                 perception_facts, mesh_facts, dn: DenseOutcome, detail_facts, *, clock, lap,
                 options: VerticalSliceOptions | None = None) -> VerticalSliceResult:
    """Record the scale state and the stage facts in the world's canonical metadata, run the (never-failing) reconstruction
    diagnostics and correction plan, and assemble the ``VerticalSliceResult``; extracted verbatim from ``vertical_slice``.
    ``result`` is the scaled, frame-canonical reconstruction; ``dn.world`` is the fused world. ``clock`` is the per-stage
    seconds dict written to the report; ``lap`` the caller's timing hook."""
    if options is None:
        options = VerticalSliceOptions()
    _lap = lap
    stage_timings = clock
    world, diagnostics = dn.world, dn.diagnostics
    import numpy as np

    meters_per_unit, scale_state, scale_error, device_depth_facts = sc.meters_per_unit, sc.scale_state, sc.scale_error, sc.device_depth_facts
    frame_record, unit_k, unit_facts, scale_note = fr.frame_record, fr.unit_k, fr.unit_facts, fr.scale_note
    depth_facts = dp.facts
    dense_mvs_facts, dense_gate_facts, structure_facts = dn.dense_mvs_facts, dn.dense_gate_facts, dn.structure_facts
    plane_sweep_facts, fusion_facts = dn.plane_sweep_facts, dn.fusion_facts

    # ---- stage 4: record the scale state in canonical metadata ----
    world.metadata["scale"] = {
        "state": scale_state,
        "meters_per_unit": meters_per_unit,
        "note": scale_note,
        # RELATIVE worlds only: the working unit (displayed units per solver unit) the structure was found in. Never a
        # metric claim; read back by the next version (head_unit_k) and by the scale-reference endpoint.
        "provisional_unit_k": unit_k if unit_facts else None,
        "provisional_unit_base_k": (unit_facts or {}).get("base_k") or (unit_facts or {}).get("unit_k"),
        "provisional_unit": unit_facts,
        # the shared calibration record (same shape the evidence-world calibration stores); None when no reference set the scale
        "calibration": getattr(sc, "calibration", None),
    }
    # Plan D1: the compile stamped dimensions before the scale existed (RELATIVE caps at RECONSTRUCTED/model_units).
    # Re-stamp now that the unit is known; idempotent, and a tape-verified value is preserved.
    try:
        from world_ir.measure import stamp_world_dimensions
        world.metadata["dimension_stamp"] = stamp_world_dimensions(world)
    except Exception as exc:  # noqa: BLE001 -- never lose the world over a labelling pass
        world.metadata["dimension_stamp"] = {"error": f"{type(exc).__name__}: {exc}"}

    # Tasks 6.6 & 7.2: Infer evidence-grounded spatial relationships (ATTACHED_TO, RESTS_ON, CONTAINS)
    try:
        from perception.spatial_reasoning import infer_spatial_relationships

        spatial_res = infer_spatial_relationships(world)
        world.metadata["spatial_reasoning"] = spatial_res.to_dict()
    except Exception as exc:  # noqa: BLE001 -- resilient analysis pass
        world.metadata["spatial_reasoning"] = {"error": f"{type(exc).__name__}: {exc}"}
    world.metadata["reconstruction"] = {
        "backend": run.diagnostics.backend_name,
        "registration_status": result.registration_status,
        "cameras_registered": len(result.camera_poses),
        "cameras_input": len(evidence_items),
        "points": len(result.points),
    }
    _ba_stats = (result.registration_stats or {}).get("bundle_adjustment")
    if _ba_stats is not None:
        # Persisted beside the geometry: whether bundle adjustment optimised,
        # refused, or never ran, and its measured diagnostics. Without this
        # the BA verdict evaporated between backend and WorldStore.
        world.metadata["reconstruction"]["bundle_adjustment"] = _ba_stats
    world.metadata["frame"] = frame_record.to_dict()
    world.metadata["layout_evidence"] = layout_facts
    if depth_facts is not None:
        world.metadata["depth"] = depth_facts
    world.metadata["perception"] = perception_facts
    world.metadata["mesh"] = mesh_facts
    world.metadata["fusion"] = {
        k: v for k, v in fusion_facts.items() if k != "fused"
    }

    # Structured findings about the multi-view result (per-camera support, unregistered photographs, invalid numbers)
    # for a later correction engine. Analysis only; it can never fail or change the build.
    try:
        from reconstruction.diagnostics import analyze as _analyze_reconstruction

        reconstruction_diagnostics = _analyze_reconstruction(
            result.points, result.camera_poses, [item.id for item in evidence_items])
    except Exception as exc:  # noqa: BLE001 -- recorded, never raised
        reconstruction_diagnostics = {"error": f"{type(exc).__name__}: {exc}"}

    # Active capture guidance: quantitative completeness & scale reliability
    try:
        from reconstruction.completeness import measure_reconstruction_completeness

        comp_report = measure_reconstruction_completeness(result, len(evidence_items))
        if hasattr(world, "metadata") and isinstance(world.metadata, dict):
            world.metadata["completeness"] = comp_report.to_dict()
    except Exception as exc:  # noqa: BLE001 -- analysis pass
        if hasattr(world, "metadata") and isinstance(world.metadata, dict):
            world.metadata["completeness"] = {"error": f"{type(exc).__name__}: {exc}"}

    # World quality report: aggregate confidence and completeness metrics
    try:
        from engine.quality.report import compute_quality_report

        if hasattr(world, "metadata") and isinstance(world.metadata, dict):
            w_quality = compute_quality_report(world)
            world.metadata["world_quality_report"] = w_quality.to_dict()
    except Exception as exc:  # noqa: BLE001 -- analysis pass
        if hasattr(world, "metadata") and isinstance(world.metadata, dict):
            world.metadata["world_quality_report"] = {"error": f"{type(exc).__name__}: {exc}"}

    # Autonomous Quality Audit & Correction Loop (engine.quality.AutonomousCorrectionLoop)
    if getattr(options, "autonomous_correction_enabled", False):
        try:
            from engine.quality.autonomous_correction_loop import AutonomousCorrectionLoop

            max_iter = getattr(options, "autonomous_correction_max_iterations", 3)
            min_gain = getattr(options, "autonomous_correction_min_quality_gain", 0.01)
            corr_report = AutonomousCorrectionLoop.run_autonomous_loop(
                world, max_iterations=max_iter, min_quality_gain=min_gain
            )
            world.metadata["autonomous_quality_report"] = corr_report.to_dict()
        except Exception as exc:  # noqa: BLE001 -- resilient analysis pass
            world.metadata["autonomous_quality_report"] = {"error": f"{type(exc).__name__}: {exc}"}

    # What the bounded correction loop WOULD do with this model (or DID do if reconstruction_auto_correct was set).
    try:
        from reconstruction.correction import correct as _correct

        _, _record = _correct(result, [item.id for item in evidence_items])
        applied = bool(getattr(options, "reconstruction_auto_correct", False) and _record.get("selected") != "baseline")
        correction_plan = {
            "applied": applied,
            "selected": _record["selected"],
            "attempts": [
                {k: a.get(k) for k in ("diagnostic", "action", "status", "reasons", "removed")}
                for a in _record["attempts"]
            ],
            "evidence_requests": _record["evidence_requests"],
        }
    except Exception as exc:  # noqa: BLE001 -- recorded, never raised
        correction_plan = {"applied": False, "error": f"{type(exc).__name__}: {exc}"}

    _lap("diagnostics_and_correction_plan")

    # ---- end-of-pipeline regression detection (gated, never fails the run) ----
    regression_meta: dict | None = None
    if options.regression_enabled and options.regression_baseline:
        current_metrics: dict[str, float] = {
            "registration_ratio": (
                len(result.camera_poses) / len(evidence_items) if evidence_items else 0.0
            ),
            "points_total": float(len(result.points)),
            "entities": float(len(world.entities)),
            "measurements": float(diagnostics.measurements_count),
            "relationships": float(diagnostics.relationships_count),
        }
        if meters_per_unit is not None:
            current_metrics["meters_per_unit"] = meters_per_unit
        try:
            report = detect_regression(options.regression_baseline, current_metrics)
        except Exception as exc:  # noqa: BLE001 -- regression detection never fails the pipeline
            regression_meta = {"error": f"{type(exc).__name__}: {exc}"}
        else:
            regression_meta = _to_dict(report) if hasattr(report, "regression") else dict(report)
        world.metadata["regression"] = regression_meta

        # ---- benchmarking (A10): optional end-to-end benchmark against a dataset ----
        benchmark_meta: dict | None = None
        if options.benchmark_dataset is not None:
            try:
                from engine.multiengine.evaluation_dataset import EvaluationDataset

                def _runner(image_path: str) -> dict[str, float]:
                    """Run the vertical slice pipeline on a single image and return metrics."""
                    from engine.pipeline.stages.base import StageContext

                    bench_ctx = StageContext(
                        job_id=f"benchmark:{image_path}",
                        workdir=Path("/tmp"),
                        artifacts={},
                        params={},
                        state={
                            "vertical_slice_options": options,
                            "capability_toggle": None,
                        },
                    )
                    try:
                        bench_result = run_stages(evidence_items=[], options=options, ctx=bench_ctx)
                    except Exception:
                        bench_result = None
                    if bench_result is None:
                        return {"registration_ratio": 0.0, "points_total": 0.0,
                              "cameras_registered": 0.0}
                    return {
                        "registration_ratio": (
                            len(bench_result.world.entities) / len(evidence_items)
                            if evidence_items else 0.0
                        ),
                        "points_total": float(len(bench_result.world.entities)),
                        "cameras_registered": float(
                            len(bench_result.world.camera_poses)
                            if hasattr(bench_result.world, "camera_poses") else 0
                        ),
                    }

                bench_result = run_benchmark(options.benchmark_dataset, _runner)
                benchmark_meta = {
                    "dataset_id": bench_result.dataset_id,
                    "metrics": bench_result.metrics,
                    "runtime_seconds": bench_result.runtime_seconds,
                    "memory_mb": bench_result.memory_mb,
                    "success": bench_result.success,
                    "errors": bench_result.errors,
                }
            except Exception as exc:  # noqa: BLE001 -- benchmark never fails the pipeline
                benchmark_meta = {"error": f"{type(exc).__name__}: {exc}"}
            world.metadata["benchmark"] = benchmark_meta

        return VerticalSliceResult(
        world=world,
        world_id=world.id,
        compile=diagnostics,
        metric_depth_by_id={
            dm.evidence_id: np.asarray(dm.values, np.float32) if dm.valid_mask is None
            else np.where(np.asarray(dm.valid_mask, bool), np.asarray(dm.values, np.float32), 0.0)
            for dm in dp.metric_maps if dm.unit == "meters" and dm.quantity == "depth"
        },
        cameras_registered=len(result.camera_poses),
        cameras_input=len(evidence_items),
        points_total=len(result.points),
        registration_status=result.registration_status,
        scale_state=scale_state,
        meters_per_unit=meters_per_unit,
        scale_note=scale_note,
        points=tuple(
            (float(p.position[0]), float(p.position[1]), float(p.position[2]))
            for p in result.points
        ),
        camera_poses=tuple(
            (
                p.evidence_id,
                (float(p.position[0]), float(p.position[1]), float(p.position[2])),
                (float(p.rotation[0]), float(p.rotation[1]), float(p.rotation[2]), float(p.rotation[3])),
            )
            for p in result.camera_poses
        ),
        stage_facts={
            "backend": run.diagnostics.backend_name,
            "duration_s": run.diagnostics.duration_s,
            "timings_s": clock,
            "scale_error_note": scale_error,
            # Plan F2: how a device-depth scale was estimated (or why it was refused); None when no device depth exists
            "device_depth_scale": device_depth_facts,
            "layout_evidence": layout_facts,
            "depth": depth_facts,
            "perception": perception_facts,
            "mesh": mesh_facts,
            "detail": detail_facts,
            "dense_mvs": dense_mvs_facts,
            "dense_structure": structure_facts,
            "plane_sweep": plane_sweep_facts,
            "dense_gate": dense_gate_facts,
            "reconstruction_diagnostics": reconstruction_diagnostics,
            "bundle_adjustment": (result.registration_stats or {}).get("bundle_adjustment"),
            "correction_plan": correction_plan,
            "stage_timings_s": stage_timings,
            "regression": regression_meta,
            # how the sparse model was actually produced (full / incremental / reused, counts, timings);
            # empty for backends without a persistent session
            "colmap_session": dict(getattr(backend, "last_run_info", None) or {}) or None,
        },
    )


def _structure_rank(world, diagnostics) -> Tuple[int, int]:
    """(closed rooms, promoted wall/floor/ceiling entities): what a compile actually understood, rooms first."""
    # CAPPED per kind: a room has one floor, one ceiling and about four walls, so 70 'floor' fragments from furniture
    # tops must not outrank a clean floor plus walls (that rewarded noise, the opposite of understanding the room).
    n = {k: sum(1 for e in world.entities.values() if e.type.value == k) for k in ("wall", "floor", "ceiling")}
    return (int(diagnostics.rooms_detected), min(n["wall"], 4) + min(n["floor"], 1) + min(n["ceiling"], 1))


def _dense_structure_pass(result, world, diagnostics, compile_options, dense_facts, voxel: float = 0.05,
                          cap: int = 12000):
    """Plain walls carry few sparse features, so the sparse compile often finds floors but no closed room. The dense
    cloud covers them: recompile on sparse + a voxel-thinned dense cloud and adopt that world ONLY when it understood
    strictly more (more closed rooms, then more promoted structure). Otherwise the sparse world stands. The dense
    POINTCLOUD geometry the dense stage attached is carried over. Never raises: a failure keeps the sparse world."""
    import numpy as np

    from reconstruction.backend.interface import ReconstructionResult

    try:
        dense = [p for p in result.points if (p.track_id or "").startswith("dense_mvs:")]
        sparse = [p for p in result.points if not (p.track_id or "").startswith("dense_mvs:")]
        if not dense:
            return world, diagnostics, {"status": "skipped", "note": "no dense points"}
        keys = np.floor(np.asarray([p.position for p in dense], dtype=float) / voxel).astype(np.int64)
        idx = np.sort(np.unique(keys, axis=0, return_index=True)[1])
        from perception.geometry.room_box import core_mask

        idx = idx[core_mask(np.asarray([dense[i].position for i in idx], dtype=float))]   # floaters out
        if len(idx) > cap:
            idx = idx[np.linspace(0, len(idx) - 1, cap).astype(int)]
        cand = ReconstructionResult(points=sparse + [dense[i] for i in idx], camera_poses=result.camera_poses,
                                    registration_status=result.registration_status)
        w2, d2 = compile_reconstruction_to_world(cand, compile_options)
        tried = {"ransac": _structure_rank(w2, d2)}
        # the room prior (floor/ceiling/walls from histograms) is a second candidate; the best-understood world wins
        w3, d3 = compile_reconstruction_to_world(cand, dataclasses.replace(compile_options, room_prior=True))
        tried["room_prior"] = _structure_rank(w3, d3)
        # the room prior is the principled candidate (clean floor + outer walls); RANSAC only wins by closing a room
        if tried["room_prior"][1] > 0 and tried["room_prior"][0] >= tried["ransac"][0]:
            w2, d2 = w3, d3
    except Exception as exc:  # noqa: BLE001 -- an enrichment pass must never lose the sparse world
        return world, diagnostics, {"status": "failed", "note": f"{type(exc).__name__}: {exc}"[:300]}
    before, after = _structure_rank(world, diagnostics), _structure_rank(w2, d2)
    facts = {"sparse_rank": before, "dense_rank": after, "candidates": tried, "points_used": len(sparse) + len(idx)}
    if after > before:
        gid = dense_facts.get("geometry_id")
        if gid in world.geometries:
            w2.geometries[gid] = world.geometries[gid]
        return w2, d2, {"status": "adopted", **facts,
                        "note": "the dense cloud understood more structure (rank = closed rooms, promoted structure)"}
    return world, diagnostics, {"status": "kept_sparse", **facts}


def _auto_dense_options(result, n_input: int, options):
    """Decide from MEASURED sparse-model properties whether dense MVS is justified; if so, return options that
    point the existing dense stage at the session workspace's own images and sparse model (a scratch directory
    holds the dense output so the persistent COLMAP state never carries depth maps). Returns
    (options, gate_facts, scratch_dir_or_None). Never guesses: without a usable session workspace the gate says so."""
    import dataclasses
    import tempfile
    from pathlib import Path

    from engine.pipeline.dense_gate import dense_readiness
    from engine.pipeline.guidance import coverage_degrees

    poses = [(p.evidence_id, tuple(float(v) for v in p.position), tuple(float(v) for v in p.rotation))
             for p in result.camera_poses]
    xs = sorted(float(p.position[0]) for p in result.points)
    zs = sorted(float(p.position[2]) for p in result.points)
    center = (xs[len(xs) // 2], zs[len(zs) // 2]) if xs else None
    cov = coverage_degrees(poses, center) if (poses and center) else None
    coverage = cov["degrees"] if cov else None
    facts = dense_readiness(result, n_input, coverage)
    session = options.colmap_session
    ws = Path(session.staging) if session is not None and getattr(session, "staging", None) else None
    model = ws / "sparse" / "0" if ws is not None else None
    if not facts["escalate"]:
        return options, dict(facts, decision="sparse only: dense not justified by the measured evidence"), None
    if ws is None or model is None or not (ws / "images").is_dir() or not model.is_dir():
        facts.update(escalate=False, reasons=["no persistent COLMAP workspace with images and a sparse model"])
        return options, dict(facts, decision="sparse only: dense inputs unavailable"), None
    from reconstruction.dense_pipeline import dense_mvs_available

    if not dense_mvs_available(options.colmap_binary):
        facts.update(escalate=False, reasons=["dense compute unavailable: COLMAP lacks patch_match_stereo"])
        return options, dict(facts, decision="sparse only: dense compute unavailable"), None
    scratch = Path(tempfile.mkdtemp(prefix="re_dense_"))
    return (dataclasses.replace(options, dense_mvs_enabled=True, dense_mvs_image_dir=ws / "images",
                                dense_mvs_sparse_model_dir=model, dense_mvs_workspace=scratch),
            dict(facts, decision="escalated to dense MVS: every measured criterion passed"), scratch)


#: Detail voxel size for a world with NO metric anchor, as a fraction of the scene's bounding-box diagonal.
#: Measured on the real South Building scene (docs/engineering/DETAIL_CALIBRATION.md): ROI count has a cliff
#: between 2% and 4% of the extent, so 1.5% stays on the detail side of it. EXPERIMENTAL (one dataset).
RELATIVE_DETAIL_VOXEL_FRACTION = 0.015


def _detail_voxel(result, options, scale_state):
    """(voxel_size, basis). An absolute size only means something in meters; in a relative-scale world it is
    derived from the scene's own extent instead of silently assuming 1 unit = 1 m."""
    if scale_state != "relative" or len(result.points) < 2:
        return options.detail_voxel_size_m, "options.detail_voxel_size_m (metric / unspecified scale)"
    lo, hi = _cloud_bounds(result.points)
    diag = sum((h - l) ** 2 for l, h in zip(lo, hi)) ** 0.5
    if not diag > 0:
        return options.detail_voxel_size_m, "options.detail_voxel_size_m (degenerate extent)"
    return (RELATIVE_DETAIL_VOXEL_FRACTION * diag,
            f"{RELATIVE_DETAIL_VOXEL_FRACTION:.1%} of the scene extent (relative-scale world: model units, not meters)")


def _detail_stage(result, world, options, scale_state: str = "unknown"):
    """Optional P7-06 detail chain: measured evidence quality -> detail
    discovery -> ROI work orders -> local refinement (tier-driven,
    honest refusals). Records its facts in world metadata under
    "detail" and returns the facts dict (None = fully skipped).

    Follows the slice's stage pattern: a skip is visible (status
    "skipped" + reason), never silent; the stage never raises -- the
    detail layer is an enhancement and must not lose the sparse world.
    The canonical PinholeCameras built for scale/perception stages are
    reused for the quality measurement (GSD needs real focal lengths;
    the assessor refuses to guess intrinsics). Success records the
    facts into world.metadata["detail"] here (the stage owns its
    metadata key, like the perception stage owns its entities).
    """
    if not options.detail_enabled:
        return {
            "status": "skipped",
            "note": "disabled (detail_enabled=False)",
        }
    if options.intrinsics is None or not result.camera_poses:
        # GSD is unmeasurable without calibrated cameras; the assessor
        # refuses to guess intrinsics (the same gate the sidecar depth
        # stage applies). Visible skip, never fabricated budgets.
        return {
            "status": "skipped",
            "note": "no trusted intrinsics (options.intrinsics) -- evidence "
                    "quality (GSD) is unmeasurable; detail chain skipped",
        }

    from reconstruction.calibration.camera import (
        CameraIntrinsics,
        camera_from_pose,
    )

    fx, fy, cx, cy = options.intrinsics
    width, height = options.image_size
    intrinsics = CameraIntrinsics(
        fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height
    )
    cameras = [
        camera_from_pose(intrinsics, pose)
        for pose in result.camera_poses
    ]

    try:
        from perception.detail.pipeline import run_detail_pipeline
    except ImportError as exc:
        return {
            "status": "skipped",
            "note": f"optional detail dependencies unavailable: {exc}",
        }

    voxel, voxel_basis = _detail_voxel(result, options, scale_state)
    try:
        report = run_detail_pipeline(
            result,
            cameras,
            # Pass None so the pipeline derives the voxel from the scale
            # state itself (metric default vs. scene-extent fraction) and
            # records an honest basis in summary["voxel"]["basis"]. The
            # legacy recorded voxel_size/voxel_basis above are kept for the
            # facts dict (test_detail_refinement contract).
            voxel_size=None,
            up=options.up,
            build_world_ir=True,
            world=world,
            scale_state=scale_state,
        )
    except ValueError as exc:
        # Assessor/budget contract refusals are honest, visible skips.
        return {
            "status": "skipped",
            "note": f"detail chain refused: {exc}",
        }

    facts = {
        "status": "ran",
        "quality": report.quality.to_dict(),
        "summary": dict(report.summary),
        "n_candidates": len(report.candidates),
        "voxel_size": voxel,
        "voxel_basis": voxel_basis,
        "budget_units": "model-unit mm/px: GSD level bands are NOT metric" if scale_state == "relative" else "metric",
        "rois": [r.to_dict() for r in report.rois],
        "outcomes": [o.to_dict() for o in report.outcomes],
        "note": (
            "discovery budgets derive from the measured evidence-quality "
            "report; refinement consumes resolvable evidence only -- "
            "refusals are recorded, never retried with invented geometry"
        ),
    }
    world.metadata["detail"] = facts
    return facts


def _depth_stage(result, evidence_items, options, scale_state: str):
    """Optional MiDaS depth -> metric dense points appended to the result.

    Returns (facts_dict, metric_depth_maps). The maps are also returned so
    the perception stage can lift object masks against the SAME metricized
    maps -- one owner of depth state, never re-inferred. Empty list when
    the stage is disabled/unavailable (a skip is visible, never silent).
    The stage itself never raises: depth is an enhancement, and its
    failure must not lose the sparse reconstruction world.

    RGB-D priority (P1.4): when the capture carries real device depth
    sidecars (16-bit PNG per Decision 020), THOSE are unprojected
    directly -- device-metric, no per-view alignment approximation --
    and the MiDaS relative-depth path is not run for matched frames.
    Sidecar depth is coherent with the reconstruction only when the
    world is METRIC-anchored (device meters must not be mixed into a
    unit-less model frame); otherwise the sidecar path reports an
    honest skip and MiDaS handling applies as before.
    """
    # ---- RGB-D sidecar path first (real sensor depth beats estimation) ----
    sidecar_facts = _sidecar_depth_stage(result, evidence_items, options, scale_state)
    if sidecar_facts is not None:
        return sidecar_facts

    # Ensemble depth: multiple backends fused by weighted median across families.
    if options.ensemble_depth:
        return ensemble_depth_stage(result, evidence_items, options, scale_state)

    if options.depth_model is None:
        return {"status": "skipped", "note": "disabled (depth_model=None)"}, []

    try:
        from reconstruction.calibration.camera import CameraIntrinsics, camera_from_pose
        from reconstruction.depth_to_points import depth_map_to_points, metricize_all
    except ImportError as exc:
        return {
            "status": "skipped",
            "note": f"optional perception dependencies unavailable: {exc}",
        }, []
    if options.intrinsics is None:
        return {
            "status": "skipped",
            "note": "no trusted intrinsics (options.intrinsics) -- unprojection "
            "needs a camera model; refusing to guess one",
        }, []

    fx, fy, cx, cy = options.intrinsics
    width, height = options.image_size
    intrinsics = CameraIntrinsics(
        fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height
    )

    backend: Any
    try:
        model_name = str(options.depth_model or "").lower()
        if "depth_anything" in model_name:
            from perception.depth.depth_anything_backend import DepthAnythingV2Backend
            backend = DepthAnythingV2Backend()
        else:
            from perception.depth.midAS_backend import MiDaSDepthBackend
            backend = MiDaSDepthBackend(model_type=options.depth_model)
        from engine.core.device import unloading
        with unloading(backend):
            depth_maps = backend.estimate_depth(list(evidence_items))
    except Exception as exc:  # noqa: BLE001 -- model/dep failures are a skip, not a crash
        return {
            "status": "skipped",
            "note": f"depth backend failed: {exc}",
            "model": options.depth_model,
        }, []

    metric_maps, alignments, failed = metricize_all(depth_maps, result, intrinsics)

    dense: List = []
    for dm in metric_maps:
        _cancel_checkpoint()  # per-view/per-map boundary: an abandoned stage starts no further iteration
        camera = None
        for pose in result.camera_poses:
            if pose.evidence_id == dm.evidence_id:
                camera = camera_from_pose(intrinsics, pose)
                break
        if camera is None:
            continue  # metricize_all guarantees a pose; belt and braces
        dense.extend(depth_map_to_points(dm, camera, stride=options.depth_stride,
                                         image_rgb=_photo_rgb_or_none(evidence_items, dm.evidence_id)))

    from reconstruction.depth_to_points import trim_to_scene

    dense, trimmed = trim_to_scene(dense, result.points)   # result.points is still the sparse cloud here
    result.points.extend(dense)
    residuals = sorted(a.residual_median_m for a in alignments)
    median_residual = residuals[len(residuals) // 2] if residuals else None
    facts = {
        "status": "ran",
        "model": options.depth_model,
        "maps": len(depth_maps),
        "metricized": len(metric_maps),
        "metricize_failed": failed,
        "dense_points": len(dense),
        "dense_points_trimmed_outside_scene": trimmed,
        "dense_points_with_colour": sum(1 for p in dense if p.color is not None),
        "stride": options.depth_stride,
        "residual_median_m": median_residual,
        "alignments": [a.to_dict() for a in alignments],
        "note": (
            "relative monocular depth metricized per-view against the SfM "
            "sparse cloud (documented approximation, see "
            "reconstruction.depth_to_points)"
        ),
    }
    return facts, metric_maps


def ensemble_depth_stage(result, evidence_items, options, scale_state: str):
    """Run several depth models, metricize EACH against the SfM sparse cloud, then fuse per view across model families.

    Mirrors ``_depth_stage``'s contract: returns (facts_dict, metric_depth_maps). Never raises for a model or view
    failure: it is recorded and no other provider silently takes its place. With nothing usable it reports "skipped"
    (there is no fallback to the single-model path); with one family it says so -- that is not an ensemble.
    """
    try:
        import hashlib
        from dataclasses import replace

        from engine.multiengine import hub_models as hub
        from engine.multiengine.depth_ensemble import MAX_DISAGREEMENT, fuse_metric
        from engine.multiengine.ensemble import HypothesisStore, family
        from reconstruction.calibration.camera import CameraIntrinsics, camera_from_pose
        from reconstruction.depth_to_points import (
            depth_map_to_points, load_image_rgb, metricize_all, trim_to_scene)
        from world_ir.depth import DepthMap
    except ImportError as exc:
        return {"status": "skipped", "note": f"ensemble depth dependencies unavailable: {exc}"}, []

    if options.intrinsics is None:
        return {"status": "skipped",
                "note": "no trusted intrinsics (options.intrinsics) -- ensemble depth needs a camera model"}, []
    fx, fy, cx, cy = options.intrinsics
    width, height = options.image_size
    intrinsics = CameraIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height)

    # Every key here outputs RELATIVE INVERSE depth (larger = nearer). A metric or depth-like model must not be added
    # without handling its own quantity/unit below.
    candidate_keys = ["depth_anything_v2_small", "depth_anything_v2_base", "dpt_hybrid", "dpt_large"]
    available = [k for k in candidate_keys
                 if k in hub.BY_KEY and hub.downloaded(k) and (hub.BY_KEY[k].commercial or hub.dev_mode())]
    if not available:
        return {"status": "skipped", "note": "no ensemble depth members available (downloaded + product-cleared)"}, []

    failed_members: dict[str, str] = {}
    images: dict = {}  # evidence id -> (oriented RGB, content hash)
    for ei in evidence_items:
        if ei.kind not in (EvidenceKind.PHOTO, EvidenceKind.VIDEO):
            continue
        try:
            rgb = load_image_rgb(ei.source_uri)
        except ValueError as exc:
            failed_members[f"image:{ei.id}"] = str(exc)[:200]
            continue
        digest = hashlib.sha256(f"{rgb.shape}".encode() + rgb.tobytes()).hexdigest()
        images[ei.id] = (rgb, digest)

    # One model in memory at a time; only the store records are kept, the arrays are reloaded per view.
    records: dict[str, dict] = {eid: {} for eid in images}
    store = None
    for key in available:
        revision = hub.BY_KEY[key].revision
        loaded = None
        try:
            store = store or HypothesisStore(Path.home() / ".reality_engine" / "hypotheses")
            for eid, (rgb, digest) in images.items():
                _cancel_checkpoint()
                record = store.find(key, revision, digest)
                if record is None:
                    loaded = loaded or hub.load(key)
                    record = store.put(key, revision, digest, hub.infer(key, loaded, [Image.fromarray(rgb)])["depth"])
                records[eid][key] = record
        except Exception as exc:  # noqa: BLE001 -- one member failing is recorded
            failed_members[key] = f"{type(exc).__name__}: {str(exc)[:200]}"
        finally:
            loaded = None
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass

    metric_maps: list = []
    dense: list = []
    alignments: list = []
    views: list = []
    members_used: set = set()
    failed = 0
    for eid, by_model in records.items():
        _cancel_checkpoint()
        aligned: dict = {}
        fits: dict = {}
        for key, record in sorted(by_model.items()):
            try:
                raw = store.depth(record)
                if raw.shape != (height, width):
                    failed_members[f"{key}:{eid}"] = (
                        f"depth {raw.shape[1]}x{raw.shape[0]} does not match intrinsics {width}x{height}")
                    continue
                relative = DepthMap(evidence_id=eid, width=width, height=height, values=raw,
                                    unit="relative", quantity="inverse_depth")
                maps, fit, _ = metricize_all([relative], result, intrinsics)
                if maps:
                    aligned[key] = maps[0].values
                    fits[key] = fit[0]
            except Exception as exc:  # noqa: BLE001
                failed_members[f"{key}:{eid}"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        if not aligned:
            failed += 1
            continue
        fused, stats = fuse_metric(aligned)
        if stats["valid_pixels"] == 0:
            failed += 1
            continue
        pose = next(p for p in result.camera_poses if p.evidence_id == eid)  # metricize_all required it
        dm = DepthMap(evidence_id=eid, width=width, height=height, values=fused, unit="meters", quantity="depth",
                      valid_mask=np.isfinite(fused))
        members_used.update(aligned)
        views.append({"evidence_id": eid, **stats})
        alignments.extend({"member": k, **a.to_dict()} for k, a in fits.items())
        dense.extend(depth_map_to_points(dm, camera_from_pose(intrinsics, pose), stride=options.depth_stride,
                                         image_rgb=_matching_aspect(images[eid][0], dm)))
        # unprojection works in the world's working unit; the map handed on only says metres when the world scale is metric
        metric_maps.append(dm if scale_state == "metric" else replace(dm, unit="sfm_gauge"))

    if not metric_maps:
        return {"status": "skipped", "note": "ensemble depth produced no usable view", "members_failed": failed_members,
                "metricize_failed": failed}, []

    dense, trimmed = trim_to_scene(dense, result.points)  # result.points is still the sparse cloud here
    result.points.extend(dense)
    residuals = sorted(a["residual_median_m"] for a in alignments)
    families = sorted({family(k) for k in members_used})
    facts = {
        "status": "ran",
        "model": "ensemble_fused" if len(families) > 1 else "single_family",
        "members": sorted(members_used),
        "families": families,
        "members_failed": failed_members,
        "maps": len(images),
        "metricized": len(metric_maps),
        "metricize_failed": failed,
        "dense_points": len(dense),
        "dense_points_trimmed_outside_scene": trimmed,
        "dense_points_with_colour": sum(1 for p in dense if p.color is not None),
        "stride": options.depth_stride,
        "max_disagreement": MAX_DISAGREEMENT,
        "scale_state": scale_state,
        "units": "meters" if scale_state == "metric" else "sfm_gauge",
        "residual_median": residuals[len(residuals) // 2],  # in "units"
        "views": views,
        "alignments": alignments,
        "note": (
            "each model metricized per view against the SfM sparse cloud, then median across model families; "
            "pixels the families disagree on are dropped. Agreement between models is not measured accuracy."
        ),
    }
    return facts, metric_maps


def _matching_aspect(rgb, dm):
    """``rgb`` for dense-point colour, or None (colour not measured) when its aspect ratio differs from the depth map."""
    ratio = dm.width / dm.height
    return rgb if abs(rgb.shape[1] / rgb.shape[0] - ratio) <= 0.01 * ratio else None


def _mesh_manifold_status(mesh) -> dict:
    """manifold3d's verdict on a reconstructed surface mesh; a failure to even run the check is recorded, never raised."""
    try:
        from geometry.mesh_boolean import manifold_status

        return manifold_status(mesh.vertices, mesh.faces)
    except Exception as exc:  # noqa: BLE001 -- a diagnostic must not lose the mesh
        return {"backend": "manifold3d", "manifold": None, "status": "error", "note": f"{type(exc).__name__}: {exc}"}


def _detections_2d(seg_results, image_size):
    """Per-photograph 2D detections for human review: ``{evidence_id: [{region_id, label, confidence, bbox_px}]}``. The box is the
    mask's bounding box scaled from the mask grid (the depth map's) to the photograph's pixel size; empty masks are skipped."""
    import numpy as np

    width, height = image_size
    out: dict = {}
    for seg in seg_results:
        _cancel_checkpoint()  # per-view/per-map boundary: an abandoned stage starts no further iteration
        rows = []
        for region in seg.regions:
            m = np.asarray(region.mask, dtype=bool)
            if m.ndim != 2 or not m.any():
                continue
            ys, xs = np.nonzero(m)
            sx, sy = width / m.shape[1], height / m.shape[0]
            rows.append({"region_id": region.region_id, "label": region.label, "confidence": round(float(region.confidence), 4),
                         "bbox_px": [round(float(xs.min() * sx), 1), round(float(ys.min() * sy), 1),
                                     round(float((xs.max() + 1) * sx), 1), round(float((ys.max() + 1) * sy), 1)]})
        if rows:
            out[seg.evidence_id] = rows
    return out


def _second_opinion_facts(enabled, evidence_items, detections_2d):
    """Florence-2 against the pipeline's own 2D detections, per photograph: ``matched`` / ``primary_only`` / ``second_only`` for a
    human to look at. None when not requested. Never raises: a missing checkpoint or a failure is a recorded status."""
    if not enabled:
        return None
    try:
        from engine.core.image_io import open_oriented
        from engine.pipeline.open_vocab_furniture import item_path
        from perception.detection import florence2_detector as f2

        detector, per_view, totals = f2.Florence2Detector(), {}, {"matched": 0, "primary_only": 0, "second_only": 0}
        try:
            for item in evidence_items:
                _cancel_checkpoint()  # per-view/per-map boundary: an abandoned stage starts no further iteration
                eid = getattr(item, "id", None) or item.evidence_id
                if eid not in detections_2d:
                    continue
                agreement = f2.box_agreement(detections_2d[eid], detector.detect(open_oriented(item_path(item)).convert("RGB")))
                per_view[eid] = agreement
                for k in totals:
                    totals[k] += len(agreement[k])
        finally:
            detector.unload()
        return {"status": "ran", "detector": f2.MODEL_ID, "totals": totals, "per_view": per_view,
                "note": "agreement between two detectors for human review; not accuracy, both can be wrong the same way"}
    except Exception as exc:  # noqa: BLE001 -- an enhancement; its failure must not lose the objects
        from perception.detection.florence2_detector import Florence2Unavailable

        if isinstance(exc, Florence2Unavailable):
            return {"status": "unavailable", "note": str(exc)}
        if isinstance(exc, ResourceUnavailable):
            return {"status": "skipped", "note": str(exc)}
        log.warning("second-opinion detector failed", exc_info=True)
        return {"status": "failed", "note": f"{type(exc).__name__}: {exc}"}


@holds_models
def _small_fittings_facts(enabled, evidence_items, depth_by_id, cameras=None, world=None):
    """Tiled small-fittings detections lifted into 3D observations and associated across views into persistent entities.
    None when not requested. Never raises: unavailable or failing is a recorded status."""
    if not enabled:
        return None
    try:
        from collections import Counter

        import numpy as np

        from engine.core.gpu_lock import gpu_lock
        from engine.core.image_io import open_oriented
        from engine.pipeline.open_vocab_furniture import item_path, unload_open_vocab_furniture
        from perception.detection.grounded_small import GroundedSmallDetector
        from perception.entities.small_objects import inspect_small_objects
        from perception.fine_grained.multiview_associator import VisualObservation3D

        with gpu_lock():
            try:
                default_pool().make_room("grounding_dino_tiny_fp16")
                detector, totals, per_view, kept, tiles = GroundedSmallDetector(), Counter(), {}, [], 0
                raw_observations: list[VisualObservation3D] = []

                for item in evidence_items:
                    _cancel_checkpoint()  # per-view/per-map boundary: an abandoned stage starts no further iteration
                    eid = getattr(item, "id", None) or item.evidence_id
                    if eid not in depth_by_id:
                        continue
                    res = inspect_small_objects(np.asarray(open_oriented(item_path(item)).convert("RGB")), detector,
                                                min_score=detector.threshold)
                    if res.status != "ok":
                        return {"status": res.status, "note": res.note, "promoted_to_entities": False}
                    counts = Counter(d.class_id for d in res.detections)
                    per_view[eid], tiles = dict(counts), tiles + res.tiles_run
                    totals.update(counts)
                    kept += [{"view": eid, "class": d.class_id, "box_px": [round(v, 1) for v in d.box], "score": round(d.score, 3),
                              "stage": d.stage} for d in res.detections]

                    if cameras and eid in cameras and eid in depth_by_id:
                        cam = cameras[eid]
                        dm = depth_by_id[eid]
                        vals = getattr(dm, "values", None)
                        if vals is not None:
                            h, w = len(vals), len(vals[0]) if vals else 0
                            for idx, d in enumerate(res.detections):
                                bx = d.box  # [x1, y1, x2, y2]
                                cx_px = int(np.clip((bx[0] + bx[2]) / 2.0, 0, w - 1))
                                cy_px = int(np.clip((bx[1] + bx[3]) / 2.0, 0, h - 1))
                                patch = []
                                for dy in (-1, 0, 1):
                                    for dx in (-1, 0, 1):
                                        py, px = cy_px + dy, cx_px + dx
                                        if 0 <= py < h and 0 <= px < w:
                                            v = vals[py][px]
                                            if np.isfinite(v) and 0.2 <= v <= 12.0:
                                                patch.append(v)
                                if patch:
                                    med_depth = float(np.median(patch))
                                    unproj = cam.unproject(cx_px, cy_px, med_depth)
                                    dim = (0.08, 0.08, 0.03) if ("socket" in d.class_id or "switch" in d.class_id) else (0.15, 0.15, 0.05)
                                    raw_observations.append(VisualObservation3D(
                                        observation_id=f"obs-{eid}-{d.class_id}-{idx}",
                                        class_id=d.class_id,
                                        camera_id=eid,
                                        center_world=(unproj.x, unproj.y, unproj.z),
                                        normal_world=(0.0, 0.0, 1.0),
                                        dimensions_m=dim,
                                        confidence=float(d.score),
                                    ))
            finally:
                unload_open_vocab_furniture()  # inside the lock

        promoted_clusters = 0
        if raw_observations and world is not None:
            from perception.fine_grained.pipeline import FineGrainedPerceptionEngine
            cam_positions = {eid: (c.extrinsics.position.x, c.extrinsics.position.y, c.extrinsics.position.z)
                             for eid, c in cameras.items()} if cameras else {}
            engine = FineGrainedPerceptionEngine()
            _, summary = engine.process_observations_and_promote(raw_observations, world, camera_positions=cam_positions)
            promoted_clusters = summary.total_entities_detected

        return {
            "status": "ran",
            "promoted_to_entities": promoted_clusters > 0,
            "entities_promoted": promoted_clusters,
            "raw_observations_lifted": len(raw_observations),
            "tiles_run": tiles,
            "detections_by_class": dict(totals),
            "per_view": per_view,
            "detections": kept[:300],
            "note": "fine-grained fittings detected, lifted via metric depth and multi-view associated into persistent entities"
                    if promoted_clusters > 0 else "unverified 2D detections (Grounding DINO tiles); not entities, no accuracy claim",
        }
    except ResourceUnavailable as exc:
        return {"status": "skipped", "note": str(exc), "promoted_to_entities": False}
    except Exception as exc:  # noqa: BLE001 -- an enhancement; its failure must not lose the objects
        log.warning("small-fittings pass failed", exc_info=True)
        return {"status": "failed", "note": str(exc), "promoted_to_entities": False}


def _region_appearance(kind, evidence_items, seg_results, hypotheses):
    """DINOv2 embedding of each lifted region's masked crop, keyed like the association observations (``<evidence>|<region>``).

    Returns ``(vectors, facts)``. Never raises: a missing checkpoint or an unreadable image is a recorded skip and association
    stays geometry-only for the whole run (no half-embedded, half-not mixture)."""
    facts = {"requested": kind, "embedded": 0, "skipped": 0, "fallback_reason": None}
    if kind is None:
        return {}, facts
    if kind not in ("dinov2", "dinov2_pooled"):
        raise VerticalSliceError(f"unknown perception_appearance {kind!r}: expected 'dinov2', 'dinov2_pooled' or None")
    try:
        import cv2
        import numpy as np

        from engine.core.image_io import open_oriented
        from engine.pipeline.open_vocab_furniture import item_path
        from perception.instances.dinov2_hf import Dinov2Embedder

        wanted = {(h.evidence_id, h.region_id) for h in hypotheses}
        items = {(getattr(i, "id", None) or i.evidence_id): i for i in evidence_items}
        from world_ir.embedding_store import EmbeddingStore

        embedder, vectors, embedded, skipped = Dinov2Embedder(), {}, 0, 0
        store = EmbeddingStore()          # float16 unit vectors in one matrix; association reads float32 views of its rows
        embed = embedder.embed_pooled if kind == "dinov2_pooled" else embedder.embed_masked_crops
        for seg in seg_results:
            _cancel_checkpoint()  # per-view/per-map boundary: an abandoned stage starts no further iteration
            regions = [r for r in seg.regions if (seg.evidence_id, r.region_id) in wanted]
            if not regions or seg.evidence_id not in items:
                continue
            image = np.asarray(open_oriented(item_path(items[seg.evidence_id])).convert("RGB"))
            h, w = image.shape[:2]
            # region masks are at the depth grid's resolution; the crop needs them at the photo's
            masks = [cv2.resize(np.asarray(r.mask, dtype=np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool) for r in regions]
            for region, vec in zip(regions, embed(image, masks)):
                if vec is None:
                    skipped += 1
                else:
                    vectors[f"{seg.evidence_id}|{region.region_id}"] = store.get(store.add(vec))
                    embedded += 1
        embedder.unload()
        facts.update(embedded=embedded, skipped=skipped, backend=kind, matrix_dtype="float16", matrix_bytes=int(store.matrix().nbytes))
        return vectors, facts
    except Exception as exc:  # noqa: BLE001 -- appearance is an enhancement; its failure must not lose the objects
        log.warning("appearance embedding failed (association stays geometry-only)", exc_info=True)
        facts["fallback_reason"] = str(exc)
        return {}, facts


def _perception_stage(result, world, evidence_items, metric_depth_maps, options):
    """Optional semantic perception -> object entities in the world.

    Real detector (Mask R-CNN) -> per-view instance masks -> lifted via the
    metricized depth maps + registered cameras into 3D hypotheses -> merged
    across views -> promoted into `world` as traceable entities. Skipped
    honestly (status recorded, world untouched) when disabled, when the
    model is unavailable, or when no metric depth survived -- object
    entities require metric lifting, and fabricating them would violate
    the pipeline's contract. Never raises: perception is an enhancement;
    its failure must not lose the structural world.
    """
    skip = {"status": "skipped", "objects": 0}
    if options.perception_model is None:
        return {**skip, "note": "disabled (perception_model=None)"}
    gate = (getattr(world, "metadata", None) or {}).get("scene_gate")
    if gate and gate.get("allow_indoor") is False:
        # the detector vocabulary is indoor furniture; promoting wardrobes / rugs / floor lamps from a facade is wrong
        return {**skip, "note": gate["reason"], "scene_gate": gate}
    if options.intrinsics is None:
        return {**skip, "note": "no trusted intrinsics -- lifting needs a camera model"}
    if not metric_depth_maps:
        return {
            **skip,
            "note": "no metricized depth maps survived -- object lifting needs "
            "metric depth; refusing to lift masks against relative depth",
        }

    try:
        from perception.detection.maskrcnn_backend import MaskRCNNDetector
        from perception.instances.lifting import lift_region_to_3d
        from perception.instances.object_resolution import merge_hypotheses
        from engine.pipeline.dimension_record import fuse_entity_dimensions
        from evidence.promote_objects import promote_object_to_entity
        from world_ir.geometry_data import OBSERVED_POINTS
        from reconstruction.calibration.camera import CameraIntrinsics, camera_from_pose
    except ImportError as exc:
        return {**skip, "note": f"optional perception dependencies unavailable: {exc}"}

    depth_by_id = {dm.evidence_id: dm for dm in metric_depth_maps}
    grounded = options.perception_model == "grounded"
    try:
        if grounded:
            # open-vocabulary scene objects (sofa, coffee table, TV stand, rug, plant ...): COCO has no such classes
            from perception.detection.grounded_scene import GroundedSceneSegmenter
            detector = GroundedSceneSegmenter(depth_by_id, mask_source=options.perception_mask_source)
        else:
            detector = MaskRCNNDetector(score_threshold=options.detection_score_threshold)
    except Exception as exc:  # noqa: BLE001 -- model unavailability is a skip
        return {**skip, "note": f"detector unavailable: {exc}", "model": options.perception_model}

    # Registered-camera lookup: only poses COLMAP actually registered can
    # lift anything (unregistered views have no pose -- lifting there would
    # invent geometry).
    fx, fy, cx, cy = options.intrinsics
    width, height = options.image_size
    intrinsics = CameraIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height)

    try:
        from engine.core.device import unloading
        with unloading(detector):
            seg_results = detector.segment(list(evidence_items))
    except Exception as exc:  # noqa: BLE001
        log.warning("perception segmentation failed (objects skipped)", exc_info=True)   # the note alone hid the cause
        return {**skip, "note": f"segmentation failed: {exc}"}

    hypotheses = []
    masks_total = 0
    for seg in seg_results:
        _cancel_checkpoint()  # per-view/per-map boundary: an abandoned stage starts no further iteration
        depth = depth_by_id.get(seg.evidence_id)
        if depth is None:
            continue  # view's depth never metricized -> cannot lift honestly
        camera = None
        for pose in result.camera_poses:
            if pose.evidence_id == seg.evidence_id:
                camera = camera_from_pose(intrinsics, pose)
                break
        if camera is None:
            continue  # unregistered view
        for region in seg.regions:
            masks_total += 1
            hyp = lift_region_to_3d(region, depth, camera)
            if hyp is not None:
                hypotheses.append(hyp)

    resolution = {"resolver": options.object_resolver}
    assoc = None
    cameras: dict[str, PinholeCamera] = {}      # filled by the association branch; the scale-drift absorb below needs them
    if options.object_resolver == "union_find":
        candidates = merge_hypotheses(hypotheses, options.object_merge_distance_m)
    elif options.object_resolver == "association":
        from collections import Counter

        from perception.instances.association import resolve_hypotheses
        from world_ir.observations import DepthSource

        cam_pos = {p.evidence_id: tuple(float(v) for v in p.position) for p in result.camera_poses}
        # Build PinholeCamera objects from the registered poses so the
        # association resolver can run two-view epipolar geometric
        # verification (instead of depth-only distance gating).
        for pose in result.camera_poses:
            try:
                cameras[pose.evidence_id] = camera_from_pose(intrinsics, pose)
            except Exception:  # noqa: BLE001 -- one bad camera must not kill the whole association stage
                pass
        appearance, resolution["appearance"] = _region_appearance(options.perception_appearance, evidence_items, seg_results, hypotheses)
        # depth is SfM-aligned (metric-by-alignment, approximate), so MVS-grade uncertainty, not metric-sensor grade
        candidates, assoc = resolve_hypotheses(
            hypotheses, DepthSource.MVS, cam_pos, cameras=cameras,
            model="grounding-dino-tiny" if grounded else "mask_rcnn@coco",
            license="Apache-2.0" if grounded else "BSD-3-Clause", world=world, appearance=appearance or None,
        )
        resolution["decisions"] = dict(Counter(d.state.value for d in assoc.decisions))
        resolution["ambiguous_entities"] = sum(1 for e in assoc.entities if e.ambiguous_with)
    else:
        raise VerticalSliceError(f"unknown object_resolver {options.object_resolver!r}: expected 'association' or 'union_find'")

    # one object seen from several photographs can leave the resolver as several heavily overlapping candidates (per-view depth
    # is only approximately aligned); the world validator calls those duplicates, so fuse them by its own rule first
    from perception.instances.object_resolution import fuse_overlapping_candidates

    n_resolved = len(candidates)
    candidates = fuse_overlapping_candidates(candidates)
    resolution["fused_overlapping"] = n_resolved - len(candidates)
    # object_resolution.absorb_scale_drift_duplicates exists but is deliberately NOT applied here: on the 10-photo room it
    # absorbed 0 (confirmed positions project from near to 10,000 px away in the orphans' photographs, so the reprojection test
    # cannot separate "same object, wrong depth" from "another object"); revisit when depth scale is consistent across views
    if grounded:
        # open-vocabulary detectors name things that are not there; an object backed by ONE photograph must be confident
        from perception.detection.grounded_scene import filter_implausible, scene_box
        # the scene box comes from the sparse points; drop statistical outliers first so a few wild points cannot stretch it
        # (Open3D when installed, an equivalent SciPy implementation otherwise; the backend is on the record)
        from reconstruction.pointcloud_clean import remove_statistical_outliers

        keep_mask, resolution["scene_box_cleaning"] = remove_statistical_outliers([tuple(getattr(p, "position", p)) for p in result.points])
        dropped_detail: list = []
        candidates, dropped = filter_implausible(
            candidates, scene_box([p for p, k in zip(result.points, keep_mask) if k]), n_views=len(depth_by_id), detail=dropped_detail)
        resolution["dropped_detail"] = dropped_detail           # what was dropped, so a human can check the filter's calls
        resolution["dropped"] = dropped
        resolution["dropped_weak_single_view"] = dropped.get("weak_single_view", 0) + dropped.get("single_view", 0)

    import re as _re

    # Deterministic, class-slug entity IDs so progressive diffing tracks physical
    # objects by class and spatial order rather than colliding different classes under generic numbers.
    _label_counts: dict[str, int] = {}
    def _pos_key(pos):
        if pos is None:
            return (0.0, 0.0, 0.0)
        if hasattr(pos, "x"):
            return (round(float(pos.x), 2), round(float(pos.y), 2), round(float(pos.z), 2))
        if isinstance(pos, (list, tuple)) and len(pos) >= 3:
            return (round(float(pos[0]), 2), round(float(pos[1]), 2), round(float(pos[2]), 2))
        return (0.0, 0.0, 0.0)

    _sorted_cands = sorted(
        candidates,
        key=lambda c: (c.label, _pos_key(c.position)),
    )
    entity_ids = {}
    for c in _sorted_cands:
        _slug = _re.sub(r"[^a-zA-Z0-9]+", "_", c.label.strip().lower()).strip("_") or "item"
        _idx = _label_counts.get(_slug, 0) + 1
        _label_counts[_slug] = _idx
        entity_ids[c.candidate_id] = f"entity-object-{_slug}-{_idx:02d}" 
    tracks, track_to_entity = {}, {}
    if assoc is not None:
        tracks = {t.entity_id: t for t in assoc.entities}
        for c in candidates:
            first = c.source_hypotheses[0]
            track_to_entity[assoc.assignment[f"{first.evidence_id}|{first.region_id}"]] = entity_ids[c.candidate_id]

    from world_ir.observations import LEDGER_KEY

    entities_before, geometries_before = set(world.entities), set(world.geometries)
    ledger_before = world.metadata.get(LEDGER_KEY)
    promoted = 0
    for cand in candidates:
        promoted_obj = promote_object_to_entity(cand, world, entity_id=entity_ids[cand.candidate_id], artifact_store=options.artifact_store)
        fuse_entity_dimensions(promoted_obj.entity, cand, promoted_obj.geometry)   # B14: per-view measurements, outliers rejected and listed
        if promoted_obj.geometry.data_uri:   # what was seen of the object, not its surface: the box stays its shape
            promoted_obj.geometry.quality_metrics = {"payload_role": OBSERVED_POINTS}
        if grounded:
            from perception.detection.grounded_scene import ENTITY_TYPE_BY_LABEL
            from world_ir import EntityType

            if cand.label in ENTITY_TYPE_BY_LABEL:   # unlisted labels (picture frame, curtain) stay UNKNOWN, honestly
                promoted_obj.entity.type = EntityType(ENTITY_TYPE_BY_LABEL[cand.label])
        if assoc is not None:
            # why this is one entity (viewer: identity line). `ambiguous_with` is mapped from the engine's track ids to the
            # ids these entities actually carry in the world.
            first = cand.source_hypotheses[0]
            track = tracks[assoc.assignment[f"{first.evidence_id}|{first.region_id}"]]
            ambiguous_with = [track_to_entity[t] for t in track.ambiguous_with if t in track_to_entity]
            promoted_obj.entity.custom_properties["association"] = {
                "resolver": "association",
                "observations": cand.observation_count,
                "images": len({h.evidence_id for h in cand.source_hypotheses}),
                "decision": "AMBIGUOUS" if ambiguous_with else (
                    "SAME_ENTITY_CONFIRMED" if cand.observation_count > 1 else "DIFFERENT_ENTITY"),
                "ambiguous_with": ambiguous_with,
            }
        promoted += 1

    # Final gate: the world must still be valid after mutation.
    from world_ir.validation import validate_world_ir
    report = validate_world_ir(world)
    if report.errors:
        # Perception is an enhancement: objects that make the world invalid cost the OBJECTS, never the structural world
        # (same rule as the mesh stage). Everything this stage added is removed and the reason is recorded.
        for eid in set(world.entities) - entities_before:
            del world.entities[eid]
        for gid in set(world.geometries) - geometries_before:
            del world.geometries[gid]
        if ledger_before is None:
            world.metadata.pop(LEDGER_KEY, None)
        else:
            world.metadata[LEDGER_KEY] = ledger_before
        return {
            **skip, "status": "rejected", "model": options.perception_model, "entities_rejected": promoted,
            "hypotheses_lifted": len(hypotheses), "candidates_merged": len(candidates), "resolution": resolution,
            "note": f"object entities rejected by world validation; world left as it was: {[str(i) for i in report.errors[:3]]}",
        }

    small_fittings = _small_fittings_facts(options.perception_small_fittings, evidence_items, depth_by_id, cameras=cameras, world=world)
    detections_2d = _detections_2d(seg_results, options.image_size)
    second_opinion = _second_opinion_facts(options.perception_second_opinion, evidence_items, detections_2d)
    return {
        "status": "ran",
        "model": options.perception_model,
        **({"small_fittings": small_fittings} if small_fittings is not None else {}),
        # what the detector+SAM 2 found in each photograph, as boxes a reviewer can correct (benchmarks/annotation_review.py)
        "detections_2d": detections_2d,
        **({"second_opinion": second_opinion} if second_opinion is not None else {}),
        "views_segmented": len(seg_results),
        "masks_considered": masks_total,
        "hypotheses_lifted": len(hypotheses),
        "candidates_merged": len(candidates),
        "entities_promoted": promoted,
        "resolution": resolution,
        **({"masks": {"requested": options.perception_mask_source, **detector.mask_counts, "fallback_reason": detector.mask_fallback}}
           if grounded and hasattr(detector, "mask_counts") else {}),
        "note": (
            ("Grounding DINO boxes with SAM 2 instance masks (depth-band cut where SAM 2 gave none)"
             if grounded and getattr(detector, "mask_counts", {}).get("sam2")
             else "Grounding DINO boxes cut to the foreground depth band" if grounded else "COCO Mask R-CNN masks")
            + " lifted via SfM-aligned depth (metric-by-"
            "alignment, approximate); merged by the gated association resolver (or label+proximity if "
            "object_resolver='union_find'); provenance "
            "INFERRED with per-entity evidence ids"
        ),
    }


def _quat_matrix(quat):
    """Camera-to-world rotation from a (w, x, y, z) quaternion."""
    import numpy as np

    w, x, y, z = (float(v) for v in quat)
    n = (w * w + x * x + y * y + z * z) ** 0.5 or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _plane_sweep_stage(result, evidence_items, options, scale_state: str):
    """Stage 3.66 (plan F3): CPU plane-sweep dense geometry for textured surfaces.

    The COLMAP dense stage needs a GPU and a COLMAP build with dense support. This stage is the no-CUDA fallback: the
    sparse cloud supplies the depth range (never a guessed default), every registered photo is a reference view, and a
    pixel is kept only where one candidate depth clearly wins the photometric match against the other photos. A plain
    painted wall therefore contributes nothing rather than a fabricated surface; the result is appended to
    ``result.points`` (track ids ``plane_sweep:``) so the normal fusion stage sees it as measured geometry.
    """
    if not options.plane_sweep_enabled:
        return {"status": "disabled", "note": "CPU plane sweep is opt-in (set plane_sweep_enabled=True)"}
    if scale_state != ScaleState.METRIC:
        return {"status": "skipped", "backend": "plane_sweep_cpu",
                "note": f"world scale is {scale_state!r}; a metric depth range cannot be derived from model units"}
    if options.intrinsics is None or not options.image_size:
        return {"status": "skipped", "backend": "plane_sweep_cpu",
                "note": "no trusted intrinsics/image size -- plane sweep cannot warp the views"}

    import numpy as np

    from reconstruction.calibration.camera import CameraIntrinsics

    poses = sorted(result.camera_poses, key=lambda p: p.evidence_id)
    if len(poses) < 2:
        return {"status": "skipped", "backend": "plane_sweep_cpu",
                "note": f"plane sweep needs >=2 registered cameras (have {len(poses)})"}

    # Depth range from the sparse cloud itself: camera-frame z of every registered point. The 2nd/98th percentiles
    # keep a single stray point from spanning the sweep over an absurd range.
    zs = []
    for pose in poses:
        rel = np.asarray([p.position for p in result.points], float) - np.asarray(pose.position, float)
        if not len(rel):
            continue
        z = (rel @ _quat_matrix(pose.rotation))[:, 2]
        zs.extend(z[z > 1e-3].tolist())
    if len(zs) < 10:
        return {"status": "skipped", "backend": "plane_sweep_cpu",
                "note": "too few points in front of the cameras to bound a depth range"}
    lo = max(0.05, float(np.percentile(zs, 2)) * 0.9)
    hi = float(np.percentile(zs, 98)) * 1.1
    if not (hi > lo):
        return {"status": "skipped", "backend": "plane_sweep_cpu",
                "note": f"degenerate depth range from the sparse cloud ({lo:.3f}..{hi:.3f} m)"}

    fx, fy, cx, cy = options.intrinsics
    width, height = options.image_size
    K = CameraIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height)
    views, unreadable = [], []
    for pose in poses:
        rgb = _photo_rgb_or_none(evidence_items, pose.evidence_id)
        if rgb is None:
            unreadable.append(pose.evidence_id)
            continue
        views.append({"id": pose.evidence_id, "K": K, "R": tuple(pose.rotation), "C": tuple(pose.position),
                      "image": np.asarray(rgb)})
    cap = max(2, int(options.plane_sweep_max_views))
    views = views[:cap]
    if len(views) < 2:
        return {"status": "skipped", "backend": "plane_sweep_cpu",
                "note": f"only {len(views)} registered photo(s) could be read; unreadable: {unreadable[:5]}"}

    from reconstruction.backend import plane_sweep
    from reconstruction.backend.interface import ReconstructedPoint

    added, per_view = 0, {}
    for ref in views:
        _cancel_checkpoint()  # per-view/per-map boundary: an abandoned stage starts no further iteration
        neighbours = [v for v in views if v["id"] != ref["id"]][:cap]
        report = plane_sweep.sweep_view(
            ref, neighbours, lo, hi, planes=int(options.plane_sweep_planes),
            stride=max(1, int(options.plane_sweep_stride)),
        )
        sources = [ref["id"]] + [v["id"] for v in neighbours]
        for k, (xyz, rgb) in enumerate(zip(report["points_world"], report["colors"])):
            result.points.append(ReconstructedPoint(
                position=tuple(float(v) for v in xyz),
                track_id=f"plane_sweep:{ref['id']}:{k}",
                source_evidence_ids=list(sources),
                color=tuple(int(v) for v in rgb),
            ))
        added += len(report["points_world"])
        per_view[ref["id"]] = len(report["points_world"])

    from reconstruction.backend.dense_registry import select_dense_backends
    return {"status": "ran" if added else "refused", "backend": "plane_sweep_cpu", "license": "Apache-2.0 (OpenCV)",
            "runnable_dense_backends": list(select_dense_backends()),
            "views": len(views), "points_added": added, "points_per_view": per_view,
            "depth_range_m": [round(lo, 3), round(hi, 3)], "stride": int(options.plane_sweep_stride),
            "planes": int(options.plane_sweep_planes), "unreadable": unreadable[:5],
            "note": ("dense points accepted only where one candidate depth clearly won the photometric match" if added
                     else "no pixel had a clear depth winner (blank / occluded surfaces); no geometry invented")}


def _fusion_stage(result, world, options, scale_state: str):
    """Stage 3.7 (P6-02 tail): plural-source fusion -> WorldIR
    POINTCLOUD geometry.

    The pipeline's fused cloud already IS plural evidence (sparse
    triangulation + depth unprojection + dense MVS, distinguishable by track_id),
    so the consumer associates and fuses them here, then writes the
    result back as a pointcloud geometry artifact attached to the
    world -- the '-> WorldIR geometry' tail the ledger named as the
    missing integration.

    Gates (honest skips, same discipline as _mesh_stage): RELATIVE
    scale would make unit-less lies; too-few points make
    fusion statistical noise; no artifact_store makes the geometry
    untraceable.
    """
    if options.artifact_store is None:
        return {"status": "skipped", "note": "no artifact_store configured"}
    if scale_state != "metric":
        return {
            "status": "skipped",
            "note": "world is not METRIC-scale -- fusing unit-less "
            "ranges would silently claim meters",
        }
    sparse_points = [
        p for p in result.points
        if p.track_id and not p.track_id.startswith("depth-") and not p.track_id.startswith("dense_mvs:")
    ]
    depth_points = [
        p for p in result.points
        if p.track_id and p.track_id.startswith("depth-")
    ]
    dense_mvs_points = [
        p for p in result.points
        if p.track_id and p.track_id.startswith("dense_mvs:")
    ]
    # Need at least two sources with enough points for meaningful fusion
    sources_with_points = [
        (len(sparse_points), "sparse"),
        (len(depth_points), "depth"),
        (len(dense_mvs_points), "dense_mvs"),
    ]
    sources_with_points = [(n, name) for n, name in sources_with_points if n >= 10]
    if len(sources_with_points) < 2:
        return {
            "status": "skipped",
            "note": f"plural fusion needs >=2 sources with >=10 points each "
            f"(sparse={len(sparse_points)}, depth={len(depth_points)}, dense_mvs={len(dense_mvs_points)}) -- "
            "fewer would make association statistical noise",
        }

    try:
        from reconstruction.fusion.consumer import fuse_pipeline_points
    except ImportError as exc:
        return {"status": "skipped", "note": f"fusion deps unavailable: {exc}"}

    # Association tolerance: the depth points' own uncertainty scale,
    # declared once here (0.05 m default matches the consumer's
    # precision default) -- not inferred from the data per-point.
    facts = fuse_pipeline_points(
        sparse_points=sparse_points,
        depth_points=depth_points,
        dense_mvs_points=dense_mvs_points,
        association_tolerance_m=0.05,
    )

    from provenance import Provenance as _Provenance
    from world_ir import Geometry as _Geometry, GeometryType as _GeometryType
    from world_ir import Observation as _Observation, Vector3 as _Vector3

    fused_estimates = facts["fused"]
    n_pts = len(result.points)
    (mnx, mny, mnz), (mxx, mxy, mxz) = _cloud_bounds(result.points)
    payload = repr({
        "n_points": n_pts,
        "fused_estimates": [
            {"quantity": e.quantity, "value": e.value, "unit": e.unit.value,
             "provenance": e.provenance.value, "precision": e.precision}
            for e in fused_estimates
        ],
    }).encode("utf-8")
    data_uri, data_hash = options.artifact_store.put(payload)
    geometry = _Geometry(
        id="geom-fused-pointcloud",
        type=_GeometryType.POINTCLOUD,
        lod_level=0,
        vertex_count=n_pts,
        data_uri=data_uri,
        data_hash=data_hash,
        bounds_min=_Vector3(x=mnx, y=mny, z=mnz),
        bounds_max=_Vector3(x=mxx, y=mxy, z=mxz),
        provenance=_Provenance.ESTIMATED,
        confidence=0.6,
        observations=[_Observation(
            id="obs-fused-pointcloud",
            sensor_type="multi_source_fusion",
            confidence=0.6,
            metadata={
                "n_sparse": facts["n_sparse"],
                "n_depth": facts["n_depth"],
                "n_dense_mvs": facts["n_dense_mvs"],
                "n_associated": facts["n_associated"],
                "n_conflicts": facts["n_conflicts"],
                "n_passthrough_sparse": facts["n_passthrough_sparse"],
                "n_passthrough_depth": facts["n_passthrough_depth"],
                "n_passthrough_dense_mvs": facts["n_passthrough_dense_mvs"],
                "association_tolerance_m": facts["association_tolerance_m"],
                "note": "per-point range fusion of sparse+depth+dense_mvs claims; "
                "conflicts recorded, never winner-picked",
            },
        )],
    )
    world.geometries[geometry.id] = geometry
    return {
        "status": "ran",
        "n_sparse": facts["n_sparse"],
        "n_depth": facts["n_depth"],
        "n_dense_mvs": facts["n_dense_mvs"],
        "n_associated": facts["n_associated"],
        "n_conflicts": facts["n_conflicts"],
        "n_passthrough_sparse": facts["n_passthrough_sparse"],
        "n_passthrough_depth": facts["n_passthrough_depth"],
        "n_passthrough_dense_mvs": facts["n_passthrough_dense_mvs"],
        "artifact_uri": data_uri,
        "artifact_sha256": data_hash,
        "geometry_id": geometry.id,
    }


def _persist_sparse_cloud(result, world, options, scale_state: str) -> None:
    """Keep the triangulated points themselves: they are the evidence, and what the viewer and exporters read."""
    from provenance import Provenance as _Provenance
    from world_ir import Geometry as _Geometry
    from world_ir import GeometryType as _GeometryType
    from world_ir import Vector3 as _Vector3
    from world_ir.geometry_data import PointCloudData

    sparse = [p for p in result.points if not str(p.track_id or "").startswith(("depth-", "dense_mvs:", "plane_sweep:"))]
    if options.artifact_store is None or not sparse:
        return
    positions = [(float(p.position[0]), float(p.position[1]), float(p.position[2])) for p in sparse]
    data_uri, data_hash = options.artifact_store.put(PointCloudData.from_positions(positions).to_bytes())
    if any(g.data_hash == data_hash for g in world.geometries.values()):
        return   # a fully planar capture: a plane already stores exactly these points
    low, high = (tuple(pick(axis) for axis in zip(*positions)) for pick in (min, max))
    metric = scale_state == "metric"
    world.geometries["geom-sparse-pointcloud"] = _Geometry(
        id="geom-sparse-pointcloud", type=_GeometryType.POINTCLOUD, vertex_count=len(positions),
        data_uri=data_uri, data_hash=data_hash, bounds_min=_Vector3(*low), bounds_max=_Vector3(*high),
        provenance=_Provenance.RECONSTRUCTED, units="m" if metric else "sfm_units",
        metric_status="metric" if metric else "relative",
        evidence_ids=sorted({e for p in sparse for e in p.source_evidence_ids}),
    )


def _own_point_clouds(world) -> None:
    """Give every point cloud that no entity or surface references its own holder entity.

    One each: clouds sharing an entity are read as alternative representations of one object, and they are not.
    """
    from provenance import Provenance as _Provenance
    from world_ir import Entity as _Entity
    from world_ir import EntityType as _EntityType
    from world_ir import GeometryType as _GeometryType

    owned = {g for e in world.entities.values() for g in e.geometry_ids} | {s.geometry_id for s in world.surfaces.values()}
    for gid in sorted(g for g, o in world.geometries.items() if o.type == _GeometryType.POINTCLOUD and g not in owned):
        world.entities[f"entity-{gid}"] = _Entity(
            id=f"entity-{gid}", type=_EntityType.UNKNOWN,   # STRUCTURE would be drawn as a wall
            name="Reconstructed point cloud", semantic_labels=["pointcloud"], geometry_ids=[gid],
            provenance=_Provenance.RECONSTRUCTED, confidence=0.6,
        )
    # the clouds overlap by construction (each samples the same scene): say they are different things, or the
    # duplicate-entity invariant rejects the world
    holders = sorted(i for i, e in world.entities.items() if e.semantic_labels == ["pointcloud"])
    for holder in holders:
        world.entities[holder].custom_properties["distinct_from"] = [i for i in holders if i != holder]


def _dense_mvs_stage(result, world, options, scale_state: str, meters_per_unit,
                     frame_rotation=None, judge: bool = False, unit_k: float = 1.0):
    """Stage 3.65 (P6-01): COLMAP dense MVS as a first-class stage.

    The sparse model that stage 1 just produced is fed to COLMAP's dense
    stereo chain (image_undistorter -> patch_match_stereo ->
    stereo_fusion) and the resulting fused.ply is ingested through the
    canonical chain (dense_ingest -> PointCloudData -> content-addressed
    artifact -> WorldIR POINTCLOUD geometry). This is what turns the
    externally verified GPU dense run (2026-09-15) into an engine
    capability instead of a manual CLI ritual.

    Gates (honest skips, same discipline as _fusion_stage/_mesh_stage):
    - OFF by default: a dense run is heavyweight and GPU-bound, so
      enabling it is an explicit operator decision and "disabled" is
      recorded rather than silently absent;
    - the capture paths (images, sparse model, workspace) must be named:
      a dense run cannot be guessed into existence from a result object;
    - the binary must PROBE as dense-capable (patch_match_stereo listed
      in its own help); a COLMAP on PATH is not evidence of that;
    - scale: fused.ply is in COLMAP's own SfM scale. It is rescaled by
      meters_per_unit ONLY when the pipeline established a MEASURED
      metric anchor; otherwise scale_factor=1.0 is used and recorded,
      which the ingest observation names as "not meters" -- never a
      scale lie.

    The dense points are ALSO parsed into ReconstructedPoint objects and
    appended to result.points with track_id prefix "dense_mvs:" so they
    can participate in cross-source fusion (stage 3.7).

    Frame: fused.ply is in COLMAP's raw SfM frame, while ``result`` has already been scaled and rotated into the
    canonical frame; ``frame_rotation`` puts the dense cloud through the same transform (scale, then rotation).

    ``judge=True`` (the automatic, evidence-gated path) makes the dense cloud a CANDIDATE: it is judged against the
    sparse structure (engine.pipeline.dense_judge) BEFORE anything is written, and a rejected or equivalent cloud
    leaves the world and ``result`` exactly as the sparse pipeline produced them. An explicit operator opt-in
    (``dense_mvs_enabled=True``) is not judged.
    """
    if not options.dense_mvs_enabled:
        return {
            "status": "disabled",
            "note": "dense MVS is off by default (heavyweight GPU stage); "
            "set dense_mvs_enabled=True and name the capture paths to run it",
        }
    if options.artifact_store is None:
        return {"status": "skipped", "note": "no artifact_store configured"}

    unset = [
        name
        for name, value in (
            ("dense_mvs_image_dir", options.dense_mvs_image_dir),
            ("dense_mvs_sparse_model_dir", options.dense_mvs_sparse_model_dir),
            ("dense_mvs_workspace", options.dense_mvs_workspace),
        )
        if value is None
    ]
    if unset:
        return {
            "status": "skipped",
            "note": "dense MVS enabled but capture paths unset: "
            + ", ".join(unset),
        }

    try:
        from reconstruction.dense_pipeline import (
            DenseMVSUnavailableError,
            DenseMVSRunError,
            dense_mvs_available,
            run_dense_mvs,
        )
        from reconstruction.dense_ingest import ingest_fused_ply
    except ImportError as exc:  # pragma: no cover - packaging failure
        return {"status": "skipped", "note": f"dense MVS deps unavailable: {exc}"}

    if not dense_mvs_available(options.colmap_binary):
        return {
            "status": "skipped",
            "note": f"COLMAP binary {options.colmap_binary!r} unavailable or "
            "lacks patch_match_stereo (capability probe failed) -- a "
            "synthetic stand-in would be a fake reconstruction",
        }

    source_evidence_ids = [
        eid
        for eid in (getattr(p, "evidence_id", None) for p in result.camera_poses)
        if eid
    ]
    if len(source_evidence_ids) < 2:
        return {
            "status": "skipped",
            "note": "dense MVS needs >=2 registered cameras to rectify and "
            f"stereo-match against (have {len(source_evidence_ids)})",
        }
    try:
        run = run_dense_mvs(
            image_dir=options.dense_mvs_image_dir,
            sparse_model_dir=options.dense_mvs_sparse_model_dir,
            workspace=options.dense_mvs_workspace,
            binary=options.colmap_binary,
            use_gpu=options.dense_mvs_use_gpu,
            max_image_size=options.dense_max_image_size,
            num_src_images=options.dense_num_src_images,
            geom_consistency=options.dense_geom_consistency,
        )
    except (DenseMVSUnavailableError, DenseMVSRunError) as exc:
        return {"status": "failed", "note": f"{type(exc).__name__}: {exc}"}

    # Metric anchor: only a MEASURED metric world may rescale into meters
    # (this is the ingest's own scale-honesty contract).
    if scale_state == "metric" and meters_per_unit:
        scale_factor = float(meters_per_unit)
        scale_note = "rescaled by the pipeline's measured metric anchor"
    else:
        # a RELATIVE world's sparse points were put in the working unit, so the dense cloud must follow them
        scale_factor = float(unit_k)
        scale_note = (
            f"world scale is {scale_state}: the cloud follows the sparse model's working unit "
            f"(x{scale_factor:.6g} of COLMAP's own SfM scale), recorded and never claimed as meters"
        )

    judged = None
    if judge:
        try:
            judged = _judge_dense_candidate(result, run.fused_ply_path, source_evidence_ids, scale_factor,
                                            frame_rotation)
        except Exception as exc:  # noqa: BLE001 -- an unjudgeable candidate is not a justified one
            return {"status": "failed", "note": f"dense candidate could not be judged: {type(exc).__name__}: {exc}"}
        if judged["verdict"] != "accepted":
            return {"status": judged["verdict"], "judge": judged, "note": judged["why"],
                    "n_fused_points": run.n_fused_points}

    try:
        with open(run.fused_ply_path, "rb") as fh:
            fused_bytes = fh.read()
        geometry = ingest_fused_ply(
            fused_bytes,
            artifact_store=options.artifact_store,
            source_evidence_ids=source_evidence_ids,
            scale_factor=scale_factor,
            rotation=frame_rotation,
        )
    except (OSError, ValueError) as exc:
        return {
            "status": "failed",
            "note": f"ingesting {run.fused_ply_path} failed: "
            f"{type(exc).__name__}: {exc}",
        }

    # Parse fused.ply into ReconstructedPoint objects for cross-source fusion
    # Track IDs are prefixed with "dense_mvs:" to distinguish from sparse/depth points
    fusion_note = ""
    try:
        from reconstruction.backend.dense_output import parse_fused_ply
        dense_points = parse_fused_ply(
            fused_bytes,
            source_evidence_ids=source_evidence_ids,
        )
        # Prefix track_ids to identify dense MVS points in fusion
        dense_points = _place_points(dense_points, scale_factor, frame_rotation, track_prefix="dense_mvs:")
        result.points.extend(dense_points)
    except Exception as exc:  # noqa: BLE001 -- the geometry is still ingested; the gap is logged and reported
        logging.getLogger(__name__).warning("dense points not added to fusion", exc_info=True)
        fusion_note = f"dense points not used in fusion: {type(exc).__name__}: {exc}"

    # The run's own facts (timings, filters, device) are recorded on the
    # geometry's observation so the dense claim stays auditable next to
    # the artifact it produced.
    stage_durations = {k: round(v, 3) for k, v in run.stage_durations_s.items()}
    if geometry.observations:
        geometry.observations[0].metadata["geom_consistency"] = run.geom_consistency
        geometry.observations[0].metadata["use_gpu"] = run.use_gpu
        geometry.observations[0].metadata["stage_durations_s"] = stage_durations
        geometry.observations[0].metadata["scale_state"] = scale_state
        geometry.observations[0].metadata["stereo_device"] = run.stereo_device
        geometry.observations[0].metadata["stereo_compute_app_count"] = run.stereo_compute_app_count
        geometry.observations[0].metadata["peak_gpu_memory_mb"] = run.peak_gpu_memory_mb
    world.geometries[geometry.id] = geometry

    return {
        "status": "ran",
        "n_fused_points": run.n_fused_points,
        "geom_consistency": run.geom_consistency,
        "use_gpu": run.use_gpu,
        "stereo_device": run.stereo_device,
        "stereo_compute_app_count": run.stereo_compute_app_count,
        "peak_gpu_memory_mb": run.peak_gpu_memory_mb,
        "stage_durations_s": stage_durations,
        "scale_factor": scale_factor,
        "scale_note": scale_note,
        "fused_ply_path": run.fused_ply_path,
        "artifact_uri": geometry.data_uri,
        "artifact_sha256": geometry.data_hash,
        "geometry_id": geometry.id,
        "dense_points_added": len(dense_points) if 'dense_points' in locals() else 0,
        "fusion_note": fusion_note,
        "judge": judged,
    }


def _photo_rgb_or_none(evidence_items, evidence_id: str):
    """The view's photo as RGB for sampling dense-point colour, or None when it cannot be read.
    None means those points carry color=None ("colour not measured"); the surface-colour stage then
    reports it instead of inventing a grey."""
    from reconstruction.depth_to_points import DepthToPointsError, load_image_rgb

    item = next((e for e in evidence_items if e.id == evidence_id), None)
    if item is None or not getattr(item, "source_uri", None):
        return None
    try:
        return load_image_rgb(item.source_uri)
    except DepthToPointsError:
        return None


def _place_points(points, scale_factor: float, rotation, track_prefix: Optional[str] = None):
    """Copy ``points`` (COLMAP raw frame) into the world frame: scale, then the canonical-frame rotation.
    ReconstructedPoint is frozen, so re-identifying (``track_prefix``) happens on the copy."""
    import numpy as np

    if not points:
        return list(points)
    xyz = np.asarray([p.position for p in points], dtype=float) * float(scale_factor)
    if rotation is not None:
        xyz = xyz @ np.asarray(rotation, dtype=float).T
    return [dataclasses.replace(p, position=tuple(float(v) for v in q),
                                **({"track_id": f"{track_prefix}{i}"} if track_prefix else {}))
            for i, (p, q) in enumerate(zip(points, xyz))]


def _judge_dense_candidate(result, fused_ply_path, source_evidence_ids, scale_factor: float, rotation):
    """Judge the fused cloud on disk against the sparse SfM structure in ``result`` (same frame and scale)."""
    from engine.pipeline.dense_judge import judge_dense
    from reconstruction.backend.dense_output import parse_fused_ply

    with open(fused_ply_path, "rb") as fh:
        dense = _place_points(parse_fused_ply(fh.read(), source_evidence_ids=list(source_evidence_ids)),
                              scale_factor, rotation)
    sparse = [p.position for p in result.points
              if not (p.track_id or "").startswith(("depth-", "dense_mvs:"))]
    return judge_dense(sparse, [p.position for p in dense])


def _cloud_bounds(points):
    xs = [float(p.position[0]) for p in points]
    ys = [float(p.position[1]) for p in points]
    zs = [float(p.position[2]) for p in points]
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def _mesh_stage(result, world, options, scale_state: str):
    """Stage 3.6: fused metric points -> oriented -> Poisson mesh ->
    real MESH artifact -> WorldIR geometry + entity (P0.11-P0.13).

    `scale_state` is passed in from the scale-anchoring stage (the single
    owner of that fact) -- reading it from world.metadata here would be a
    temporal lie: stage 4 writes that block after this stage runs.

    The cloud is the SAME fused cloud the compiler consumed (sparse +
    metricized depth points): one owner of geometry state. Skips
    honestly -- with an explicit status and reason -- when disabled,
    when the world ended up RELATIVE (meshing unit-less points would
    silently claim meters), when there are too few fused points, or
    when COLMAP/its poisson_mesher is unavailable. Never fabricates a
    fallback mesh.

    Gate order (deliberate, environment-independence matters):
    disabled? -> artifact_store? -> metric? -> POINT COUNT -> meshing
    deps importable? -> COLMAP/poisson_mesher capable? -> execution.
    The point-count gate runs BEFORE the COLMAP capability probe: a
    too-small cloud is a fact about the evidence alone, and checking it
    first means the skip reason is the same on every machine regardless
    of whether COLMAP happens to be installed. (Previously the COLMAP
    probe ran first, so a machine WITH COLMAP installed silently masked
    this ordering -- it fell through to the same "too few" skip either
    way -- while a machine WITHOUT COLMAP would report the wrong reason.)
    """
    if not options.mesh_enabled:
        return {"status": "skipped", "note": "disabled (mesh_enabled=False)"}
    if options.artifact_store is None:
        return {
            "status": "skipped",
            "note": "no artifact_store configured -- a mesh without a "
            "persistent artifact would be untraceable",
        }
    gauge_mesh = scale_state != "metric"  # ScaleState.METRIC.value
    if gauge_mesh and not options.mesh_allow_relative_scale:
        return {
            "status": "skipped",
            "note": "world is not METRIC-scale -- meshing unit-less points "
            "would silently claim meters (set mesh_allow_relative_scale=True to "
            "reconstruct the surface in the declared SfM gauge)",
        }

    # Input quantity/quality gate BEFORE preprocess viability and backend
    # capability: a too-small cloud is a fact about the evidence, knowable
    # immediately, and independent of whether meshing deps or COLMAP happen
    # to be installed on this machine. Checking backend capability first
    # made the diagnostic (and observed test behavior) depend on which
    # machine ran it -- an environment WITH COLMAP silently masked this
    # ordering bug because it fell through to the same "too few" skip
    # either way; an environment WITHOUT COLMAP would report the wrong
    # reason ("COLMAP unavailable") even when the real, environment-
    # independent reason is "not enough points."
    points = [
        (float(p.position[0]), float(p.position[1]), float(p.position[2]))
        for p in result.points
    ]
    if len(points) < 100:
        return {
            "status": "skipped",
            "note": f"only {len(points)} fused points -- too few for "
            "surface reconstruction",
        }

    try:
        import numpy as _np  # noqa: F401 -- preprocess imports it; fail fast
        from reconstruction.meshing.preprocess import (
            camera_envelope_filter,
            estimate_oriented_normals,
            statistical_outlier_filter,
            voxel_downsample,
        )
        from reconstruction.meshing.surface import (
            MeshingError,
            MeshingUnavailableError,
            poisson_mesher_available,
            reconstruct_surface,
        )
    except ImportError as exc:
        return {
            "status": "skipped",
            "note": f"meshing dependencies unavailable: {exc}",
        }

    colmap_binary = options.colmap_binary
    if not poisson_mesher_available(colmap_binary):
        return {
            "status": "skipped",
            "note": f"COLMAP binary {colmap_binary!r} unavailable or lacks "
            "poisson_mesher (capability probe failed)",
        }

    centers = [
        (float(pose.position[0]), float(pose.position[1]), float(pose.position[2]))
        for pose in result.camera_poses
    ]

    if gauge_mesh:
        _p = _np.asarray(points, dtype=float)
        _diag = float(_np.linalg.norm(_p.max(axis=0) - _p.min(axis=0))) if len(_p) else 0.0
        voxel_size = max(_diag * options.mesh_voxel_relative_fraction, 1e-9)
        voxel_size_basis = f"{options.mesh_voxel_relative_fraction:g} x cloud diagonal ({_diag:.6g} gauge units)"
    else:
        voxel_size = options.mesh_voxel_size_m
        voxel_size_basis = "mesh_voxel_size_m"

    try:
        downsampled, _ = voxel_downsample(points, voxel_size)
        kept, outlier_facts = statistical_outlier_filter(downsampled)
        # The triangulated sparse points define the plausible scene
        # envelope; depth-derived points beyond it are unprojection
        # artifacts (observed: extents of kilometers from depth noise).
        sparse_points = [
            (float(p.position[0]), float(p.position[1]), float(p.position[2]))
            for p in result.points
            if p.track_id and not p.track_id.startswith("depth-")
        ]
        if sparse_points:
            kept, envelope_facts = camera_envelope_filter(
                kept, sparse_points, centers
            )
            outlier_facts["camera_envelope"] = envelope_facts
        if len(kept) < 100:
            return {
                "status": "skipped",
                "note": f"only {len(kept)} points after filtering -- too few",
            }
        normals = estimate_oriented_normals(kept, centers)
        mesh = reconstruct_surface(
            kept,
            normals,
            colmap_binary=colmap_binary,
            depth=options.mesh_poisson_depth,
        )
        if gauge_mesh and getattr(mesh, "units", "meter").lower() in {"meter", "meters", "metre", "metres"}:
            # MeshData defaults to ``units="meter"``; the surface itself is fine, the unit label would be
            # a false claim. Re-label the artifact so every reader (export, viewer, report) sees the gauge.
            mesh = type(mesh)(vertices=mesh.vertices, faces=mesh.faces, normals=mesh.normals,
                              uvs=mesh.uvs, units="sfm_gauge", frame=mesh.frame)
    except (MeshingUnavailableError, MeshingError, ValueError) as exc:
        return {"status": "failed", "note": f"{type(exc).__name__}: {exc}"}

    from provenance import Provenance as _Provenance
    from world_ir import Entity as _Entity, EntityType as _EntityType
    from world_ir import Geometry as _Geometry, GeometryType as _GeometryType
    from world_ir import Observation as _Observation, Vector3 as _Vector3
    from reconstruction.meshing.mesh import mesh_summary
    from reconstruction.meshing.validation import validate_mesh as _validate_mesh

    # Measure, don't assume: the quality report is computed at production
    # time and recorded on the geometry as metadata. No expected extent is
    # declared at this seam (the operator hasn't stated one), so the
    # bad-scale check is honestly absent from the report -- not guessed.
    _mesh_quality = _validate_mesh(mesh)

    (mnx, mny, mnz), (mxx, mxy, mxz) = mesh.bounds()
    data_uri, data_hash = options.artifact_store.put(mesh.to_bytes())
    geometry = _Geometry(
        id="geom-mesh-room",
        type=_GeometryType.MESH,
        lod_level=0,
        vertex_count=len(mesh.vertices),
        triangle_count=len(mesh.faces),
        data_uri=data_uri,
        data_hash=data_hash,
        bounds_min=_Vector3(x=mnx, y=mny, z=mnz),
        bounds_max=_Vector3(x=mxx, y=mxy, z=mxz),
        provenance=_Provenance.RECONSTRUCTED,
        confidence=0.6,
        quality_metrics=_mesh_quality.to_dict(),
        observations=[_Observation(
            id="obs-mesh-room",
            sensor_type="surface_reconstruction",
            confidence=0.6,
            metadata={
                **mesh_summary(mesh),
                "outlier_filter": outlier_facts,
                # a measured verdict on watertightness (manifold3d), not the "typically not watertight" assumption below
                "manifold": _mesh_manifold_status(mesh),
                "input_points_fused": len(points),
                "input_points_meshed": len(kept),
                "voxel_size": voxel_size,
                "voxel_size_basis": voxel_size_basis,
                "poisson_depth": options.mesh_poisson_depth,
                "colmap_binary": colmap_binary,
                # the unit contract travels WITH the geometry: a gauge mesh is a valid surface,
                # never a metric one.
                "scale_state": scale_state,
                "length_units": "sfm_gauge" if gauge_mesh else "metres",
                "is_physically_metric": not gauge_mesh,
                "note": "screened Poisson over camera-oriented depth-fused "
                "cloud (" + ("unanchored SfM gauge -- extents are NOT metres" if gauge_mesh
                             else "metric-by-alignment") + "); trimmed surface, "
                "typically not watertight",
            },
        )],
    )
    world.geometries[geometry.id] = geometry

    cx, cy, cz = (
        (mnx + mxx) / 2.0,
        (mny + mxy) / 2.0,
        (mnz + mxz) / 2.0,
    )
    entity = _Entity(
        id="entity-mesh-room",
        type=_EntityType.STRUCTURE,
        name="Reconstructed surface mesh",
        transform={"position": {"x": cx, "y": cy, "z": cz}},
        geometry_ids=[geometry.id],
        semantic_labels=["mesh"],
        provenance=_Provenance.RECONSTRUCTED,
        confidence=0.6,
    )
    world.entities[entity.id] = entity

    from world_ir.validation import validate_world_ir
    report = validate_world_ir(world)
    if report.errors:
        # Roll the mesh back out rather than emit an invalid world.
        del world.entities[entity.id]
        del world.geometries[geometry.id]
        return {
            "status": "failed",
            "note": f"mesh produced an invalid world: {report.errors[:3]}",
        }

    return {
        "status": "ran",
        **mesh_summary(mesh),
        "artifact_uri": data_uri,
        "artifact_sha256": data_hash,
        "outlier_filter": outlier_facts,
        "scale_state": scale_state,
        "length_units": "sfm_gauge" if gauge_mesh else "metres",
        "is_physically_metric": not gauge_mesh,
        "voxel_size": voxel_size,
        "voxel_size_basis": voxel_size_basis,
    }

def _capture_dataset_dirs(evidence_items):
    """Capture roots inferred from evidence source URIs (``.../images/x.jpg`` -> ``...``).

    The dataset loader records ``file:///.../images/x.jpg``, so the dataset root is two levels up from each image.
    url2pathname (not bare urlparse.path) is what makes Windows file URIs work: file:///C:/... -> a drive path.
    """
    dataset_dirs = set()
    for item in evidence_items:
        uri = item.source_uri or ""
        if not uri.startswith("file:"):
            continue
        from urllib.parse import urlparse
        from urllib.request import url2pathname

        images_dir = Path(url2pathname(urlparse(uri).path)).parent
        if images_dir.name.lower() in {"images", "photos", "rgb"}:
            dataset_dirs.add(images_dir.parent)
    return sorted(dataset_dirs)


def _depth_sidecar_frames(evidence_items):
    """Locate + parse the capture's depth sidecars once. Returns (frames_by_evidence, sidecar_count, errors)."""
    dataset_dirs = _capture_dataset_dirs(evidence_items)
    if not dataset_dirs:
        return {}, 0, []

    from evidence.depth_frames import (
        DepthFrameError,
        DepthScaleUnavailable,
        DepthSidecarManifest,
        parse_depth_frames,
    )

    frames_by_evidence = {}
    sidecar_count = 0
    parse_errors = []
    for ds_dir in dataset_dirs:
        depth_dir = ds_dir / "depth"
        if not depth_dir.is_dir():
            continue
        depth_files = sorted(
            str(p) for p in depth_dir.glob("*.png") if not p.name.startswith(".")
        )
        if not depth_files:
            continue
        sidecar_count += len(depth_files)
        manifest = None
        manifest_path = depth_dir / "manifest.json"
        if manifest_path.is_file():
            try:
                manifest = DepthSidecarManifest.load(str(manifest_path))
            except DepthFrameError as exc:
                parse_errors.append(f"manifest: {exc}")
                continue
        if manifest is None:
            parse_errors.append(
                f"{manifest_path}: no depth/manifest.json -- depth_scale is "
                "required (raw 16-bit values are never assumed to be meters)"
            )
            continue
        try:
            frames = parse_depth_frames(depth_files, manifest=manifest)
        except (DepthFrameError, DepthScaleUnavailable, OSError) as exc:
            parse_errors.append(str(exc))
            continue
        for frame in frames:
            frames_by_evidence[frame.frame_id] = frame
    return frames_by_evidence, sidecar_count, parse_errors


def _device_depth_scale(result, evidence_items, options):
    """Plan F2: metres-per-model-unit from the capture's own metric depth frames.

    A phone depth frame is already in metres, so the ratio between its depth and the reconstruction's model depth at the
    same pixels is the scale. The sparse points must project into a frame, the frame is resampled to the photo's camera
    model when the sensor stores it at lower resolution (the depth frame covers the same field of view), and the spread
    gate in ``estimate_scale_from_depth`` decides whether it is one rigid scene. Returns (estimate or None, facts).
    """
    frames, sidecar_count, errors = _depth_sidecar_frames(evidence_items)
    if sidecar_count == 0:
        return None, None
    facts = {"source": "sidecar", "frames_parsed": len(frames), "frames_used": 0,
             "resampled_to_image_size": 0, "errors": errors}
    if not frames:
        return None, {**facts, "status": "failed", "note": "depth sidecars exist but none parsed -- see errors"}
    if options.intrinsics is None:
        return None, {**facts, "status": "skipped",
                      "note": "no trusted intrinsics -- device depth cannot be projected onto the model"}
    fx, fy, cx, cy = options.intrinsics
    width, height = options.image_size
    import numpy as np

    from reconstruction.calibration.camera import CameraIntrinsics
    from reconstruction.depth_scale import estimate_scale_from_depth

    intrinsics = CameraIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height)
    depth_by_id = {}
    for fid, frame in sorted(frames.items()):
        raw = np.asarray(frame.raw, dtype=np.float32) * float(frame.depth_scale)
        raw[raw <= 0.0] = 0.0
        if (frame.width, frame.height) != (width, height):
            try:
                import cv2

                raw = cv2.resize(raw, (width, height), interpolation=cv2.INTER_NEAREST)
                facts["resampled_to_image_size"] += 1
            except ImportError:
                errors.append(f"{fid}: depth is {frame.width}x{frame.height}, image is {width}x{height}, "
                              "and OpenCV is unavailable to resample it -- frame skipped")
                continue
        depth_by_id[fid] = raw
    if not depth_by_id:
        return None, {**facts, "status": "skipped", "note": "no depth frame matches the photo camera model"}
    estimate = estimate_scale_from_depth(result.camera_poses, result.points, depth_by_id, intrinsics)
    return estimate, {**facts, "status": "accepted" if estimate.accepted else "refused",
                      "frames_used": len(estimate.used_views), "estimate": estimate.to_dict()}


def _layout_evidence_stage(result, evidence_items, options):
    """Stage 2.9 (plan F4): project optional single-image layout sidecars onto the floor plane.

    Returns (edges or None, facts). No learned estimator is bundled, so a capture without ``layout/<stem>.json``
    reports the honest UNAVAILABLE status; supplied evidence is projected through the registered pose and only ever
    supports walls nobody's points saw.
    """
    from perception.architecture.layout_evidence import (
        edges_from_hypotheses,
        estimator_status,
        load_layout_sidecars,
    )

    dirs = _capture_dataset_dirs(evidence_items)
    hypotheses, errors = load_layout_sidecars(dirs, default_size=options.image_size)
    if not hypotheses:
        facts = estimator_status()
        facts.update({"hypotheses": 0, "errors": errors[:10],
                      "note": "" if not dirs else "no layout/<stem>.json sidecars in the capture"})
        return None, facts
    if options.intrinsics is None:
        facts = estimator_status()
        facts.update({"status": "skipped", "hypotheses": len(hypotheses), "errors": errors[:10],
                      "note": "no trusted intrinsics -- a boundary line cannot be projected to the floor plane"})
        return None, facts

    # Floor plane from the canonical cloud (+Y up): the 2nd percentile is a robust floor estimate; a capture without
    # floor points simply shifts the projected edges, which then fail the support band and change nothing.
    import numpy as np

    ys = [float(p.position[1]) for p in result.points]
    if len(ys) < 20:
        facts = estimator_status()
        facts.update({"status": "skipped", "hypotheses": len(hypotheses),
                      "note": f"only {len(ys)} points -- no floor plane can be estimated"})
        return None, facts
    floor_y = float(np.percentile(ys, 2))
    edges, facts = edges_from_hypotheses(result, hypotheses, options.intrinsics, floor_y)
    facts["errors"] = (errors + list(facts.get("errors") or []))[:10]
    return (edges or None), facts


def _sidecar_depth_stage(result, evidence_items, options, scale_state: str):
    """RGB-D priority leg of the depth stage (P1.4).

    Parse the capture's 16-bit PNG depth sidecars (Decision 020) and
    unproject them directly as device-metric depth. Returns None when
    the run carries no sidecar depth at all (the caller then falls
    through to the MiDaS path unchanged); returns a facts dict (with
    no dense points added) when sidecars exist but cannot honestly be
    used, so the skip is visible in the report.

    Rules:
      - Device meters never mix into a RELATIVE/UNKNOWN world: the
        scale gate refuses with the reason rather than inventing a
        conversion.
      - Frames match evidence items by stem (frame_0001.png <->
        img_0001); unmatched frames and frames without a registered
        camera are counted, not silently dropped.
      - Unprojection runs through the same PinholeCamera path as the
        MiDaS leg, producing 'depth-'-prefixed track ids so the mesh
        stage's envelope filter treats sidecar and estimated depth
        identically.
      - Never raises: a DepthFrameError/SensorParseError from one bad
        sidecar is recorded as a failed frame; the stage stays an
        enhancement that cannot lose the sparse world.
    """
    frames_by_evidence, sidecar_count, parse_errors = _depth_sidecar_frames(evidence_items)

    if sidecar_count == 0:
        return None

    if not frames_by_evidence:
        return {
            "status": "failed",
            "source": "sidecar",
            "sidecar_files": sidecar_count,
            "frames_parsed": 0,
            "dense_points": 0,
            "errors": parse_errors,
            "note": "depth sidecars exist but none parsed -- see errors",
        }, []

    if options.intrinsics is None:
        return {
            "status": "skipped",
            "source": "sidecar",
            "sidecar_files": sidecar_count,
            "note": "no trusted intrinsics (options.intrinsics) -- sidecar "
            "unprojection needs a camera model; refusing to guess one",
        }, []

    fx, fy, cx, cy = options.intrinsics
    width, height = options.image_size
    from perception.depth.interface import DepthMap
    from reconstruction.calibration.camera import CameraIntrinsics, camera_from_pose
    from reconstruction.depth_to_points import depth_map_to_points

    intrinsics = CameraIntrinsics(
        fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height
    )

    # Scale coherence gate: sidecar depth is in meters. Unprojecting it
    # into a unit-less model frame would invent scale (exactly what the
    # depth_to_points contract forbids), so it only runs when the run
    # is METRIC-anchored. The reconstruction result has been rescaled
    # in place since the metric-branch fix (result = scaled.result).
    if scale_state != ScaleState.METRIC:
        return {
            "status": "skipped",
            "source": "sidecar",
            "sidecar_files": sidecar_count,
            "frames_parsed": len(frames_by_evidence),
            "note": (
                f"world scale is {scale_state!r} -- device-metric sidecar "
                "depth cannot be unprojected into a non-metric frame "
                "without inventing scale; anchor metric scale first"
            ),
        }, []

    poses_by_id = {pose.evidence_id: pose for pose in result.camera_poses}
    unmatched_frames = sorted(
        fid for fid in frames_by_evidence if fid not in poses_by_id
    )
    matched = [
        (fid, frames_by_evidence[fid])
        for fid in sorted(frames_by_evidence)
        if fid in poses_by_id
    ]

    # Convert DepthFrame (raw ints + scale) to DepthMap (metric floats).
    # DepthMap's values are list-of-rows of floats; invalid pixels are
    # 0.0 and skipped downstream by the existing non-positive guard.
    metric_maps = []
    for fid, frame in matched:
        if (frame.width, frame.height) != (width, height):
            parse_errors.append(
                f"{frame.source_path}: dimensions {frame.width}x{frame.height} "
                f"do not match image_size {width}x{height} -- skipped"
            )
            continue
        import numpy as np

        raw = np.asarray(frame.raw)
        values = np.where(raw != frame.invalid_value, raw.astype(np.float64) * frame.depth_scale, 0.0).astype(np.float32)
        metric_maps.append(
            DepthMap(
                evidence_id=fid,
                width=frame.width,
                height=frame.height,
                values=values,
                unit="meters",
                uncertainty=frame.uncertainty,
            )
        )

    dense: List = []
    failed_views = 0
    for dm in metric_maps:
        _cancel_checkpoint()  # per-view/per-map boundary: an abandoned stage starts no further iteration
        camera = camera_from_pose(intrinsics, poses_by_id[dm.evidence_id])
        try:
            dense.extend(depth_map_to_points(dm, camera, stride=options.depth_stride,
                                             image_rgb=_photo_rgb_or_none(evidence_items, dm.evidence_id)))
        except Exception as exc:  # noqa: BLE001 -- per-view isolation
            failed_views += 1
            parse_errors.append(f"{dm.evidence_id}: unprojection failed: {exc}")

    result.points.extend(dense)
    return {
        "status": "ran",
        "source": "sidecar",
        "sidecar_files": sidecar_count,
        "frames_parsed": len(frames_by_evidence),
        "frames_matched": len(metric_maps),
        "frames_unmatched": len(unmatched_frames),
        "unmatched_frame_ids": unmatched_frames,
        "frames_dimension_mismatch": sum(1 for e in parse_errors if "do not match image_size" in e),
        "failed_views": failed_views,
        "dense_points": len(dense),
        "dense_points_with_colour": sum(1 for p in dense if p.color is not None),
        "stride": options.depth_stride,
        "errors": parse_errors,
        "note": (
            "device-metric depth from 16-bit PNG sidecars unprojected "
            "directly (Decision 020); no per-view scale alignment needed"
        ),
    }, metric_maps
