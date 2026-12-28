# B1 Baseline Science Report — Reality Engine Reconstruction

Commander: B1 (Principal Reconstruction Scientist & Swarm Commander)
Branch: `feat/studio-visual-intelligence` (A1's branch — protected)
GPU lock: HELD (`~/.reality_engine/gpu.lock`) — NO GPU inference / COLMAP re-runs this session
Committed test data: `datasets/south_building/` (32 real photos + COLMAP sparse model), `datasets/scene_disjoint_evaluation/` (disjoint splits, GT identities, git-ignored but present locally)

## Method
All baseline figures below are **reproduced from committed artifacts**, not re-derived. No GPU job was launched. No physical ground truth was fabricated. Where the codebase's own honesty rules apply (residuals are self-consistent, not accuracy; relative depth is not metric), they are restated verbatim.

## 1. Camera registration baseline (reproduced CPU-bound)

Source: `datasets/south_building/sparse/` (committed COLMAP text model: cameras.txt, images.txt, points3D.txt)
Tool: `reconstruction.registration_diagnostics.measure` (per-photograph diagnostics)
Artifact: `baseline_registration_diagnostics.json` (repo root)

| Metric | Value |
|---|---|
| Input photographs | 32 |
| Registered cameras | 32 / 32 (registration_fraction 1.0) |
| Unregistered | 0 |
| 3D points | 49,608 |
| Mean track length | 5.31 (COLMAP model header) |
| Median observations per camera | 11,450 |
| Median reprojection residual | 0.433 px (self-consistent; NOT accuracy) |
| Cameras weak / thin / bridged | 0 / 0 / 0 |
| Weakly bridged groups | 0 |
| Thresholds | weak=30 pts, very_weak=15 pts, ransac=4px, bridge=30 shared pts |

Per-camera residuals range 0.289–0.530 px median; p90 0.75–1.48 px; all inlier fractions at 4px = 1.0. No camera is flagged weak/thin/bridged.

**Honesty caveat (verbatim from the code):** "Reprojection residuals are measured with each photograph's own pose, the same pose bundle adjustment optimised: they show internal consistency, not accuracy. A camera can be near-zero and still misplaced; the covisibility groups are what catch that case. No ground truth is used or needed. Nothing here is an accuracy claim."

## 2. Depth baseline (committed benchmark)

Source: `docs/benchmarks/depth_consistency_south_building_25cam.json`, `docs/benchmarks/depth_midas_vs_metric.json`

| Finding | Value |
|---|---|
| Depth backend | Depth-Anything-V2-Small-hf |
| Registered images with depth | 25 |
| Views aligned to SfM gauge | 15 / 25 |
| Views refused (poor fit / local fit failure) | 10 / 25 |
| Aligned views held-out relative RMSE | 0.0172 – 0.1371 |
| Depth scale state | **relative** (requires_scale_anchor=true) |
| Metric scale fidelity | none_relabelled_relative |

Depth is **relative**, not metric. Per-view scale alignment refuses 40% of views. Cross-view consistency is measured (not accuracy).

## 3. Scale baseline

Source: `docs/engineering/MEASURED_ROOMS_DATASET_VERIFICATION.md`, `reconstruction/scale/`

| Finding | Value |
|---|---|
| Measured rooms configured | 6 |
| Physical photos captured | **0** |
| Physical ground truth verified | **0 rooms** |
| Status | BLOCKED — on-site physical capture required |
| Scale states | METRIC / RELATIVE / UNKNOWN (never invented) |

No metric scale can be claimed without an operator-measured camera baseline or physical measurement. The `reconstruction/scale/` module (anchor_metric_scale, RANSAC fusion, TEASER, depth_scale) is implemented and unit-tested, but has no physical reference to anchor against.

## 4. Geometry / fusion baseline

Source: `docs/benchmarks/gauge_mesh_south_building.json`, `docs/benchmarks/mesh_quality_south_building_dense.json`, `docs/engineering/DENSE_AND_SURFACE_MEASUREMENT.md`

| Finding | Value |
|---|---|
| Registered cameras (dense run) | 25 |
| Fused dense points | 259,259 |
| Poisson mesh | 744,370 verts / 1,463,773 faces |
| Non-manifold edges | 0 |
| Boundary edges | 24,897 (open surface) |
| Connected components | 24 (not repaired — real coverage gaps) |
| Surface state | **SfM gauge** (opt-in `mesh_allow_relative_scale`, relabelled `sfm_gauge`) |
| Physically metric | False |

## 5. Semantic / perception baseline

Source: `docs/benchmarks/HELD_OUT_PERCEPTION_ACCURACY_REPORT.md`, `docs/benchmarks/REAL_PERCEPTION_BENCHMARK_REPORT.md`

Perception runs on real images but **no surveyed ground truth**, so no physical accuracy claim. DINOv2 association has a known color-statistic fallback bug (must not be used; PERCEPTION_OBSERVATION_CONTRACT.md).

## 6. What is NOT claimed (verbatim from committed acceptance)

- metric scale
- survey accuracy
- depth accuracy (no ground-truth depth)
- architectural entity accuracy (no surveyed ground truth)

## 7. Swarm waves — what can start CPU-bound vs needs GPU

| Wave | Focus | GPU needed? | Can start now |
|---|---|---|---|
| Wave 0 | Baseline + inventory | No | YES (done) |
| Wave 1 | Measurement + baseline reliability | No | YES (protocol design) |
| Wave 2 | Camera, depth, geometry | COLMAP re-run needs GPU | NO (re-run) |
| Wave 3 | Semantic + identity | DINOv2/SAM need GPU | NO |
| Wave 4 | Architectural + difficult surfaces | rendering/GPU models | NO |
| Wave 5 | Multi-scale registration | No | YES (protocol design) |
| Wave 6 | Production integration | No | YES (integration with A1) |

## 8. Files referenced (all committed)

`datasets/south_building/sparse/{cameras.txt,images.txt,points3D.txt}`
`docs/benchmarks/{depth_consistency_south_building_25cam.json,depth_midas_vs_metric.json,gauge_mesh_south_building.json,mesh_quality_south_building_dense.json,registration_audit_south_building_default.json}`
`docs/engineering/{MEASURED_ROOMS_DATASET_VERIFICATION.md,DENSE_AND_SURFACE_MEASUREMENT.md,PERCEPTION_OBSERVATION_CONTRACT.md,SCIENTIFIC_METHODS.md}`
`reconstruction/{registration_diagnostics.py,scale/,consistency.py}`, `engine/multiengine/depth_fusion.py`
`docs/BUILD_SPEC.md` Section 28 (A1's toggle system — protected)
