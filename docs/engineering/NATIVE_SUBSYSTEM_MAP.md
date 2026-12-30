# Reality Engine Native Subsystem Map

Maps the 15 proposed native subsystems to existing Reality Engine code, identifies production consumers, and states current status.

## 0. Subsystem catalogue

| # | subsystem | existing code paths | production consumer | status | priority |
|---|---|---|---|---|---|
| 01 | Reality Vision | `perception/detection/`, `perception/segmentation/`, `perception/tracking/`, `perception/entities/` | `engine/pipeline/stages/s09_perception.py` | integrated (Grounding DINO, SAM 2, ByteTrack) | P2 |
| 02 | Reality Depth | `perception/depth/`, `engine/multiengine/metric3d.py`, `reconstruction/depth_scale.py` | `engine/pipeline/stages/s06_depth.py` | integrated (relative depth only; metric blocked on licence) | P0 |
| 03 | Reality Geometry | `reconstruction/`, `reconstruction/sfm/`, `reconstruction/mvs/`, `reconstruction/meshing/` | `engine/pipeline/stages/s03_reconstruct.py` | integrated (COLMAP, Poisson) | P0 |
| 04 | Reality Object | `perception/entities/`, `perception/object_reid/`, `perception/object_retrieval/` | `engine/pipeline/stages/s09_perception.py` | partial (no single-image mesh reconstruction) | P1 |
| 05 | Reality Architecture | `world_ir/`, `perception/layout/`, `perception/spatial_intelligence/` | `engine/pipeline/stages/s07_layout.py` | integrated (room layout, plane fitting) | P1 |
| 06 | Reality Material | `perception/materials/`, `engine/materials/` | `engine/pipeline/stages/s12_quality_report.py` | integrated (observed_rgb vs albedo_rgb separation) | P4 |
| 07 | Reality Fusion | `reconstruction/fusion/`, `engine/multiengine/` | `engine/pipeline/stages/s06_depth.py` (depth), `s09_perception.py` | partial (dense fusion gated on metric scale) | P3 |
| 08 | Reality Intelligence | `perception/intelligence/`, `perception/reasoning/`, `perception/spatial_reasoning/` | `engine/pipeline/stages/s09_perception.py` | partial (no persistent identity across frames) | P2 |
| 09 | Reality Compiler | `engine/compiler/`, `world_ir/`, `worldstore/` | `engine/pipeline/stages/s11_compile_validate.py` | integrated (WorldIR canonical, validation) | P1 |
| 10 | Reality Renderer | `engine/render/`, `shaders/`, `engine/renderer/` | `apps/api/studio_quality_summary.py` | partial (gsplat integrated; no CPU fallback) | P5 |
| 11 | Reality Streaming | `engine/streaming/`, `world_ir/spatial_tiles.py`, `worldstore/tiles.py` | not wired (deferred P3-01) | partial (no streaming viewer) | P8 |
| 12 | Reality Physics | none found | none | absent | P7 |
| 13 | Reality Optimizer | `engine/hardware/`, `engine/runtime/`, `model_management/` | `engine/pipeline/stages/s12_quality_report.py` | partial (no Rust kernels yet; hardware scheduling exists) | P6 |
| 14 | Reality Lab | `benchmarks/`, `tests/`, `docs/engineering/` | `scripts/ci_test_registry.py`, `scripts/ci_shard_tests.py` | integrated (test registry, benchmark infrastructure) | P3 |
| 15 | Reality Studio | `frontend/`, `apps/api/studio_*`, `apps/api/routes_engines.py` | `apps/api/main.py` | integrated (inspection, correction, quality summary) | P4 |

## 1. Reality Vision (perception/detection, segmentation, tracking, entities)

**Existing code:**
- `perception/detection/grounded_scene.py` — Grounding DINO integration (language-guided detection)
- `perception/segmentation/sam2_box_prompter.py` — SAM 2 instance masks from boxes
- `perception/tracking/temporal.py` — ByteTrack-style IoU association
- `perception/entities/` — entity extraction, object re-ID, small-object detection
- `perception/contracts/` — perception observation contracts

**Production consumer:** `engine/pipeline/stages/s09_perception.py` (CAP-OBJ-01 toggle-gated)

**Gap:** No persistent object identity across frames; no cross-view appearance association (DINOv2 exists but unverified); no single-image mesh reconstruction from object crops.

**Native implementation priority:** P2 (persistent identity), P1 (single-image mesh)

## 2. Reality Depth (relative depth, metric depth, normals, confidence)

**Existing code:**
- `perception/depth/depth_anything_backend.py` — Depth Anything V2 (relative)
- `perception/depth/midas_backend.py` — MiDaS (relative)
- `engine/multiengine/metric3d.py` — Metric3D (metric, licence blocked)
- `reconstruction/depth_scale.py` — depth-to-metric alignment
- `engine/multiengine/depth_scale_alignment.py` — per-view scale/shift alignment

**Production consumer:** `engine/pipeline/stages/s06_depth.py` (CAP-GEO-06 toggle-gated, admission-gated)

**Gap:** All depth is relative; no metric depth with scale validation; no surface normals from depth; no cross-view depth consistency (metric depth one global scale).

**Native implementation priority:** P0 (metric depth estimation)

## 3. Reality Geometry (SfM, MVS, point clouds, registration, mesh reconstruction)

**Existing code:**
- `reconstruction/backend/colmap_backend.py` — COLMAP SfM + MVS
- `reconstruction/sfm/core_pipeline.py` — pure-numpy essential matrix / triangulation / BA
- `reconstruction/meshing/surface.py` — screened Poisson via COLMAP poisson_mesher
- `reconstruction/meshing/validation.py` — mesh integrity checks
- `reconstruction/registration/kiss_icp.py` — ICP (not verified in production path)
- `reconstruction/fusion/` — point-cloud fusion (gated on metric scale)

**Production consumer:** `engine/pipeline/stages/s03_reconstruct.py` (CAP-GEO-01 toggle-gated)

**Gap:** No native bundle adjustment in Rust; no surface reconstruction for relative-scale worlds (gauge meshing added but opt-in); no TSDF/Poisson from Open3D (not integrated).

**Native implementation priority:** P0 (Rust BA/pose optimisation), P3 (TSDF/Poisson)

## 4. Reality Object (object crops, shape recovery, 3D generation and placement)

**Existing code:**
- `perception/object_reid/` — object re-identification
- `perception/object_retrieval/` — object retrieval
- `perception/entities/` — entity extraction from perception output

**Production consumer:** `engine/pipeline/stages/s09_perception.py`

**Gap:** No single-image mesh reconstruction from object crops; no object-to-3D conversion pipeline; no shape recovery from bounding boxes.

**Native implementation priority:** P1 (single-image mesh reconstruction)

## 5. Reality Architecture (room layouts, building topology, roofs, openings)

**Existing code:**
- `perception/layout/` — room layout estimation
- `perception/spatial_intelligence/` — spatial reasoning
- `world_ir/` — room connectivity, spatial index, hierarchy

**Production consumer:** `engine/pipeline/stages/s07_layout.py`

**Gap:** No roof geometry reconstruction; no staircase/opening detection; no architectural topology validation.

**Native implementation priority:** P1 (architectural topology)

## 6. Reality Material (PBR, surface classification, procedural material detail)

**Existing code:**
- `perception/materials/classifier.py` — material classification with observed_rgb vs albedo_rgb separation
- `perception/materials/appearance_validator.py` — appearance validation, n_inferred_albedo
- `perception/materials/lighting_estimator.py` — lighting estimation
- `perception/materials/segment_material.py` — semantic material segmentation

**Production consumer:** `engine/pipeline/stages/s12_quality_report.py` (plane and appearance metrics)

**Gap:** No roughness/metalness/normal reconstruction (left unknown, never defaulted); no procedural material detail; no inverse rendering without licensed model.

**Native implementation priority:** P4 (material understanding)

## 7. Reality Fusion (multi-view fusion, TSDF, Gaussian and mesh representations)

**Existing code:**
- `reconstruction/fusion/` — point-cloud fusion (gated on metric scale)
- `engine/multiengine/` — ensemble, depth fusion, universal fusion
- `world_ir/spatial_tiles.py` — spatial tiling

**Production consumer:** `engine/pipeline/stages/s06_depth.py`, `s09_perception.py`

**Gap:** Dense fusion gated on metric scale; no TSDF/Poisson from Open3D (not integrated); no Gaussian splatting as world representation.

**Native implementation priority:** P3 (TSDF/Poisson), P5 (Gaussian splatting)

## 8. Reality Intelligence (local semantic reasoning and spatial relationships)

**Existing code:**
- `perception/intelligence/` — semantic reasoning
- `perception/reasoning/` — reasoning about scene content
- `perception/spatial_reasoning/` — spatial relationship inference

**Production consumer:** `engine/pipeline/stages/s09_perception.py`

**Gap:** No persistent object identity across frames; no cross-view association; no local VLM inference (no model integrated).

**Native implementation priority:** P2 (persistent identity)

## 9. Reality Compiler (WorldIR validation and optimised world packaging)

**Existing code:**
- `engine/compiler/` — world compilation
- `world_ir/` — schema, validation, versioning
- `worldstore/` — persistence, lifecycle, health

**Production consumer:** `engine/pipeline/stages/s11_compile_validate.py` (CAP-OBJ-03 toggle-gated)

**Gap:** No world package compilation optimisation; no compression; no incremental world updates.

**Native implementation priority:** P1 (world packaging)

## 10. Reality Renderer (PBR, geometry rendering, lighting and visibility)

**Existing code:**
- `engine/render/` — rendering utilities
- `shaders/` — GLSL shaders
- `engine/renderer/` — renderer implementation

**Production consumer:** `apps/api/studio_quality_summary.py`

**Gap:** No PBR material rendering with reconstructed materials; no lighting simulation; no visibility culling for large scenes.

**Native implementation priority:** P5 (Gaussian splatting as renderer), P4 (PBR)

## 11. Reality Streaming (spatial cells, LOD, culling and asynchronous loading)

**Existing code:**
- `engine/streaming/` — streaming infrastructure
- `world_ir/spatial_tiles.py` — spatial tiling
- `worldstore/tiles.py` — tile storage

**Production consumer:** none (deferred P3-01)

**Gap:** No LOD generation; no spatial culling; no asynchronous loading; no streaming viewer.

**Native implementation priority:** P8 (world partitioning/LOD)

## 12. Reality Physics (collision, rigid bodies, character movement)

**Existing code:** none found

**Production consumer:** none

**Gap:** Entirely absent; research only (B8).

**Native implementation priority:** P7 (deferred; after reconstruction is trustworthy)

## 13. Reality Optimizer (Rust kernels, inference optimisation, memory scheduling)

**Existing code:**
- `engine/hardware/` — hardware-aware execution, VRAM/RAM budgets
- `engine/runtime/` — runtime management
- `model_management/` — model lifecycle

**Production consumer:** `engine/pipeline/stages/s12_quality_report.py`

**Gap:** No Rust kernels; no inference compilation; no model quantisation; no memory scheduling for large models.

**Native implementation priority:** P6 (Rust optimisation)

## 14. Reality Lab (ground-truth datasets, profiling, benchmarks and regression testing)

**Existing code:**
- `benchmarks/` — measured room evaluator, accuracy benchmark runner
- `tests/` — comprehensive test suite
- `docs/engineering/` — CI registry, shard tests

**Production consumer:** `scripts/ci_test_registry.py`, `scripts/ci_shard_tests.py`

**Gap:** No physical measured rooms (0/6); no GPU-dependent benchmarks run under lock; no end-to-end accuracy validation.

**Native implementation priority:** P3 (ground truth capture)

## 15. Reality Studio (inspection, correction, measurement and world editing)

**Existing code:**
- `frontend/` — React/Next.js frontend
- `apps/api/studio_inspection.py` — world inspection
- `apps/api/studio_correction.py` — corrections
- `apps/api/studio_quality_summary.py` — quality summary

**Production consumer:** `apps/api/main.py`

**Gap:** No 3D measurement tools; no visual debugging; no scene correction workflows beyond basic inspection.

**Native implementation priority:** P4 (Studio enhancement)