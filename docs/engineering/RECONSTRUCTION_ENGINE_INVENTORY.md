# Reconstruction Engine Inventory (Phase 0)

Measured by reading the code in this checkout (`origin/main` @ `a70c1490`) and by reading the committed real-data
reports it produced. "Integrated" means the engine is reachable from the production path
(`engine/pipeline/stages/*` via `apps/api/jobs.py`); "measured" means a real-photograph number exists in
`docs/benchmarks/` — a synthetic test alone is **not** counted as accuracy evidence.

Where I did not verify a claim in this pass, the cell says so. Nothing here is copied from a planning document.

## 1. Pipeline stages (the real path)

`engine/pipeline/stages/registry.py` order: evidence → quality → reconstruct(ladder) → pose → scale → depth →
layout → perception → mesh → dense → detail → finalize.

| stage | engine(s) | integrated | real output | evidence |
|---|---|---|---|---|
| feature detection / matching | `reconstruction/matching/{sift,classical,lightglue,dedode,xfeat,mast3r}.py`, `policy.py` | yes, via COLMAP feature/matcher flags and the matcher policy | keypoints + matches | `docs/benchmarks/matching_sift_vs_aliked.json` (existence read, contents not re-verified) |
| camera registration (SfM) | `reconstruction/backend/colmap_backend.py` (real COLMAP) ; `reconstruction/orchestrator.py` selects; `reconstruction/sfm/core_pipeline.py` (pure-numpy essential matrix / triangulation / BA, for the python backend) | yes | poses + sparse points | 25/32 registered, median rotation error 0.12°, 3 cameras > 44° (`docs/benchmarks/real_photo_production_south_building_32_dense.json`) |
| dense MVS | `reconstruction/backend/dense_registry.py`, COLMAP `patch_match_stereo` + `stereo_fusion`; `reconstruction/mvs/dense_cloud.py` | yes, when the dense gate passes | 126,799 dense points, 134.9 s | same report; fusion step itself skipped (non-metric) |
| monocular depth | `perception/depth/depth_anything_backend.py` (Depth Anything V2), `perception/depth/midAS_backend.py`, `engine/multiengine/metric3d.py` | yes (depth stage) | relative depth maps per photo | South Building sequential report: depth ran on 4 photos (1.3 s, 0.15 s, 0.07 s, 0.41 s inference) |
| depth → metric alignment | `engine/multiengine/depth_scale_alignment.py`, `reconstruction/depth_scale.py`, `engine/multiengine/depth_fusion.py` | yes | scale/shift + fused cloud | `DEPTH_CONVENTION` cache-key defect was fixed earlier (`docs/engineering/RECONSTRUCTION_ENGINEERING_REPORT.md` B10) |
| point-cloud fusion | `reconstruction/fusion/{fusion,robust_fusion,multi_source,voxel_cloud}.py`, `engine/multiengine/{statistical_fusion,universal_fusion}.py` | partly: the fuse step refuses non-metric worlds | none on South Building | skip reason recorded in every real run |
| surface reconstruction | `reconstruction/meshing/surface.py` (screened Poisson through COLMAP `poisson_mesher`), `preprocess.py` (voxel, SOR, normals, camera envelope), `validation.py` | **was unreachable for any non-metric capture** — fixed in this change | 5,313 verts / 10,380 faces on the South Building sparse cloud (gauge) | `docs/benchmarks/gauge_mesh_south_building.json` |
| ICP / point-cloud registration | `reconstruction/registration/kiss_icp.py` | present; **not verified** whether the production path calls it | none measured | not measured |
| validation / metrics | `reconstruction/quality_metrics.py`, `reconstruction/meshing/validation.py`, `benchmarks/metrics/geometry.py` | yes | metric registry + mesh integrity | 11 tests (`tests/test_reconstruction_quality_metrics.py`) |
| Gaussian splatting | none found in this checkout | — | — | absent |
| image enhancement | not searched in this pass | unknown | — | not verified |

## 2. What the real-data numbers actually are

From `docs/benchmarks/real_photo_production_south_building_32_dense.json` (32 photographs, COLMAP 4.2.0 CUDA):

* registered: 25/32 (0.781); pose median rotation error 0.12°, three cameras at 44°, 76°, 95° — unresolved outliers.
* scale: `relative`; **no metre claim anywhere**; the reference is a COLMAP model of the same photos, so
  `independent_ground_truth` is false.
* dense: ran, 126,799 points; fused cloud 186,527 points; completeness 0.995 / precision 0.997 at tau = 2 % of the
  reference extent after a Sim(3) fit — shape agreement, not metric accuracy.
* mesh: **skipped** ("world is not METRIC-scale") in every run before this change.
* perception and detail: reported skipped in the earlier report; cause not investigated in this pass.

## 3. The weak points this inventory makes visible

1. **No surface for any un-surveyed capture.** Every real dataset here is `relative`, so the surface stage could
   never run. This is the largest single gap between "a point cloud exists" and "the physical world is reconstructed".
2. **Three outlier cameras** (44°, 76°, 95° vs the reference). Not diagnosed.
3. **Disconnected components** have no relative placement (25/32 registered; 7 images unplaced).
4. **Dense fusion** is gated on metric scale, so the dense stage can ingest a COLMAP cloud but cannot fuse
   multi-source observations on these datasets.
5. **No independent ground truth** for these photographs; shape agreement is the strongest claim available.

## 4. Units discipline (why the mesh gate existed, and what changed)

`MeshData.units` defaults to `"meter"`. The mesh gate refused to run on a `relative` world so a gauge mesh could not be
mistaken for a metric one. That protection was correct but absolute: it produced no surface at all.

This change keeps the protection and removes the dead end: gauge meshing is opt-in
(`mesh_allow_relative_scale=True`), the artifact is re-labelled `units="sfm_gauge"`, the geometry metadata records
`length_units` / `is_physically_metric`, and `mesh_summary` no longer calls a gauge extent `extent_m`.
See `docs/engineering/SURFACE_RECONSTRUCTION_GAUGE.md` for measurements.
