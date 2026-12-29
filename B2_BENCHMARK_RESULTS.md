# B2 Benchmark Results

Date: 2026-12-29
Branch: feat/studio-visual-intelligence
All figures below are quoted from committed artifacts or from the test run this
session. No synthetic, COLMAP-reference and physical results are mixed.

## 1. Tests run this session (CPU, real output)

```
pytest tests/test_registration_diagnostics.py tests/test_depth_scale_readiness.py \
  tests/test_lifting_scale_safety_ext.py tests/test_association_validator.py \
  tests/test_arch_plane_fitting.py tests/test_frame_chain.py \
  tests/test_appearance_validator.py tests/test_water_validator.py \
  tests/test_detection_admission.py tests/test_synthetic_benchmark_harness.py \
  tests/test_physical_protocol.py tests/test_camera_degeneracy.py \
  tests/test_surface_completeness.py tests/test_measured_room_evaluator.py -q
```
Result: **143 passed, 8 warnings, exit 0** (109.9 s).
Warnings are numpy empty-slice means in lifting fixtures; no failures.

New regression test passed:
`tests/test_registration_diagnostics.py::test_registered_partners_counts_only_placed_photographs`.

## 2. Benchmark matrix (existing data)

| Dataset | Kind | What is measured | What is NOT measured |
|---|---|---|---|
| South Building (32 photos) | real outdoor photos | registration (32/32), sparse points (49,608), residual (~0.433 px), relative depth held-out error, matching vs COLMAP | no survey; no metric accuracy |
| 32 photos × 10 depth models | real, held-out COLMAP sparse points | relative depth abs-rel, mean of 5 splits | not metric; not physical |
| 24 South Building pairs | real, COLMAP/SIFT reference | epipolar inlier ratio, residual, pose rot/trans error | no split; one building; SIFT reference |
| 6 measured rooms | synthetic fixtures | wall/height/area/opening errors (synthetic) | physical ground truth (0/6 verified) |
| 7-Scenes office (12 photos) | real + Kinect reference | 5.5 cm centre RMSE, 3.9 cm median surface distance | gauge units; Kinect noise floor; not metric-exportable |
| Synthetic analytic rooms | synthetic | plane fitting, lift gate, fusion components | no model accuracy claim |

Missing matrix rows (confirmed gap, from AGENT3 audit and code reading):
physical dimensional accuracy in metres; Chamfer/F-score vs surveyed geometry;
absolute ATE/RPE; uncertainty calibration on measured errors; indoor real
dataset (only synthetic `real_room_capture`); low-texture, occlusion-heavy,
reflective/transparent benchmark sets; multi-room and multi-building real sets;
identity/segmentation labelled accuracy.

## 3. Reproduced/historical baseline figures

| Metric | Value | Source | Reproduced this session? |
|---|---|---|---|
| Registered cameras | 32/32 | `test_camera_degeneracy.py` | asserted by a passing CPU test; real run not repeated (GPU lock) |
| Sparse points | 49,608 | same | same |
| Median reprojection residual | ~0.433 px | same | same |
| Relative depth alignable/refused | 15/25 aligned, 10 refused | reported baseline | logic tested CPU; real 25-view run not repeated |
| Depth fusion vs best single | best single 1.07%, weighted 1.13%, region 1.10%, fusion does NOT beat best single | `benchmarks/ensemble/south_building_depth.json`, run in 2 s? no — recorded | not re-run (GPU) |
| Disconnected components | 24 | `test_surface_completeness.py` (asserted, passing) | asserted by passing CPU test |
| Metric scale anchor | none verified | `depth_scale_alignment` tests are synthetic | confirmed by code + tests |

## 4. Metrics to report per benchmark condition (protocol)

Reprojection error; registration rate; pose consistency; relative depth error;
scale error only where ground truth exists; point-cloud completeness; surface
distance where reference geometry exists; segmentation quality; identity
consistency; architectural dimension error; frame-chain drift; runtime and
memory. Metrics from different classes are never compared as one number.

## 5. Findings that limit benchmark validity

1. `benchmarks/measured_rooms/evaluator.py` defaults missing checks to `0.0`
   error (lines 102–115). A room with no matching checks can read as zero
   error. **Not changed** (ripples into `run_accuracy_benchmark.py` aggregation).
2. `metric_anchor.MetricScaleFusionEngine` caps `estimated_error_pct` at the
   1.5% target and accepts a single weight>=0.8 constraint with a hard-coded
   1.0% error. Not an independent accuracy number.
3. `summary["median_reprojection_px"]` is a median of per-photo medians, not a
   pooled residual median.
4. Only one outdoor real dataset exists. No indoor real dataset, no physical
   room.
5. Construction note: a real metric anchor requires >= 2 consistent distance
   anchors or >= 4 point anchors plus held-out validation; a single baseline
   is unvalidated.
