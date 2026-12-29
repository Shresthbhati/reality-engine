# B2 Accuracy Report

Date: 2026-12-29
Branch: feat/studio-visual-intelligence

## 1. Accuracy-claim ledger

| Class | Basis | Evidence | Status |
|---|---|---|---|
| Physical ground truth | surveyed / laser-measured room | `benchmarks/measured_rooms/dataset_verification_report.json`: 6 configured, 0 verified, 6 blocked, `overall_status: BLOCKED` | DOES NOT EXIST. No cm claim allowed. |
| Synthetic benchmark | scripted room fixtures | `accuracy_benchmark_report.json`: mean_wall_error_m 0.0035, physical_count=0, synthetic_count=6 | SYNTHETIC ONLY. |
| COLMAP-reference agreement | COLMAP 4.2.0 / SIFT poses | matching report, 24 pairs, one outdoor building | REFERENCE, not truth. |
| Held-out relative depth | 32 photos, 10 models, mean of 5 splits | `benchmarks/ensemble/south_building_depth.json` | RELATIVE, not metric. |
| Kinect office (7-Scenes) | Kinect depth reference | `DESIGN_DECISIONS.md` run 20: 12 photos, 5.5 cm centre RMSE, scale sfm_gauge | REFERENCE (cm-level noise floor); labelled NOT_MEASURED, not metric-exportable. |

No pipeline-level centimetre accuracy claim exists. `quality_metrics.py`
states `reprojection_error` is self-consistency, not accuracy, and
`registration_rate` does not prove a pose is correct.

## 2. Per-lane accuracy findings

**B2-S1 camera geometry.**
- `measure()` reports per-photo residual recomputed from the model's own pose.
  A camera can show 0.25 px and still be misplaced (the documented 104–129°
  failure). Covisibility groups catch this.
- `camera_degeneracy` reports singular values, extent, `degeneracy_score`, and
  refuses with < 3 cameras or coincident centres (pure rotation).
- **Fixed:** `_verified_pairs` counted unplaced partners as "registered"
  partners. Now counts only placed names. Regression test added.
- `summary["median_reprojection_px"]` is the median of per-photo medians, not
  a pooled median. Documented; not changed.

**B2-S2 depth and metric scale.**
- `depth_scale_readiness` gates: co-observed points >= 15 (2 px match), best
  baseline angle in [5°, 75°], refusal reasons per view. A view can be
  "alignable" relative with no measured anchor. `scale_drift_estimate` is
  hard-coded `None` (not computed yet).
- `depth_to_points` refuses unprojecting relative depth and refuses
  metricising a depth-like (non-inverse) relative map.
- `depth_scale_alignment.validate_metric_anchor` rejects non-positive /
  non-finite distances, forged survey provenance, non-physical anchor types,
  and requires >= 15 inliers, R² >= 0.30, and held-out fit.
- `metric_anchor.MetricScaleFusionEngine` reports
  `estimated_error_pct = min(est_err_pct, target=1.5%)` — the error field is
  capped by the target and is **not** an independent accuracy measurement.
  A single constraint with weight >= 0.8 is accepted as `metric` with
  hard-coded `estimated_error_pct = 1.0`. **Finding, not changed.**
- Entity dimension priors (nominal door height etc.) can make a world "metric"
  from a prior, not a measurement (DESIGN_DECISIONS 023). Documented.

**B2-S3 surface and fusion.**
- Ensemble is gated: fused map is called better only when it beats the best
  single model on held-out fit points. Measured result: 1.07% best single vs
  1.13% weighted vs 1.10% region → **fusion does not beat best single**, and
  the ordering holds on the 24 never-scored photos. Agreement is not accuracy.
- `depth_fusion` preserves per-view and per-component view provenance.
  Components: 24 disconnected components on the committed South Building dense
  mesh, not repaired (asserted by a passing test). Exact-duplicate and
  degenerate triangles are handled; near-coincident double surfaces are not.
  No explicit hole/watertightness metric (proxy: boundary_edges, single-view
  components).

**B2-S4 perception.**
- Detection/segmentation providers sit at LICENCE VERIFIED with blockers.
  None is PRODUCTION APPROVED. Synthetic harness labels itself synthetic and
  reports `confidence = None`. No production-quality claim rests only on
  synthetic evidence.
- Production path (`perception/multi_engine_stage.py`) calls
  `fuse_multi_engine_detections` without a calibrator, so fusion output is
  explicitly `uncalibrated` (`calibrated_confidence = None`). Correct by rule;
  calibration is not yet achieved in production.

**B2-S5 identity and association.**
- Doubt becomes a provisional entity, never a forced merge. Same-image pairs
  cannot merge. Hungarian per-image assignment prevents transitive chaining.
- Validator flags false-merge (same image, or strong appearance with far
  geometry) and false-split (close centroids + shared label). Appearance-only is
  flagged, never promoted. Unmeasured confidence is `None`, not 0.
- Observation: `AssociationVerdict` false-split pass uses an
  appearance-derived flag; epipolar is not recomputed there. Documented.

**B2-S6 semantic lifting.**
- `scale_safety` refuses undeclared/unmetred scale; gauge scale is never called
  metres; underconstrained views are rejected with a reason, not forced.
  Lift output confidence is `None` (estimated hypotheses).

**B2-S7 architecture.**
- `plane_detection` fits planes on the fused mesh in gauge units, labels
  wall/floor/ceiling/support_surface/unknown, and reports all as
  `Provenance.ESTIMATED`, `confidence=None`, `scale_state=SFM_GAUGE`. Room
  dimensions are in `unit="sfm_gauge"` only — never metres. No Manhattan
  forcing; unknown-role planes stay unpromoted.
- Test `test_arch_plane_fitting.py` validates 6-plane synthetic box, dimension
  recovery in gauge units, noise tolerance, and no-fabrication below threshold.

**B2-S8 materials / appearance / water.**
- Observed colour is not albedo (`color_is_albedo = False`); texels no photo
  saw stay alpha 0; roughness/metalness stay `None` with basis `unknown`.
- **Finding:** `classifier.py::assign_pbr_material()` writes measured (capture-
  lit) colour into `Material.color_rgb` / `properties["albedo_rgb"]`, and
  `lighting_estimator.LightingEstimate.to_dict()` has no `estimated`/`basis`
  field. `n_inferred_albedo` is hard-coded 0 and cannot catch this.
  Not changed (would alter material records); recorded as a seam to close.
- Water is a semantic-segmentation inference with `confidence=None`,
  `provenance=INFERRED`; depth/volume/area must be `None` with a reason.

**B2-S9 multi-scale.**
- Frame chain composes Sim(3) leaf→root, propagates uncertainty in quadrature,
  and detects scale drift only on `scale_anchored` links (tolerance 5%).
  All-relative gauge chains never claim physical consistency.
- Georeferencing requires >= 3 matched camera/GNSS pairs and only promotes to
  ENU on success. Coordinates are derived from real GNSS records, not invented.
  Prior-based metric (caveat above) remains.

**B2-S10 evaluation.**
- **Finding:** `benchmarks/measured_rooms/evaluator.py` lines 102–115 default a
  missing wall/height/area/opening check to `0.0` error, so a room with zero
  matching checks can read as zero error instead of BLOCKED/None. Not changed
  in this session because `run_accuracy_benchmark.py` aggregates these fields
  with `np.mean` and expects floats; fixing needs a coordinated Optional type
  change. Recorded as an integrity defect to fix next.
- `test_physical_protocol.py` and `test_synthetic_benchmark_harness.py` enforce
  synthetic vs physical separation. `test_camera_degeneracy.py` asserts the
  South Building baseline and refuses degenerate configurations.

## 3. Uncertainty and refusal semantics (confirmed in code)

- Unmeasured confidence is `None`, not 0, across capability metadata, lifting,
  detection admission, association, water and materials.
- Refusals carry a reason string: depth readiness, metric anchor validation,
  lifting scale safety, georeferencing (<3 pairs), identity ambiguity,
  plane detection (below min inliers).
- Where evidence conflicts, provenance escalates to CONFLICT (identity ledger
  merge, validator flagging).
- Scale states: `sfm_gauge` / `relative` / `SFM_ALIGNED_UNMETRIC` /
  `METRIC_SCALE_ALIGNED` are separated and contradictory combinations raise.
