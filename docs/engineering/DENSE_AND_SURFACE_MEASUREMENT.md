# Dense reconstruction and surface measurement — South Building, 25 cameras (program phase 4)

Reproduced on this machine. Every number is from one of the committed JSON files listed below; none is copied from an
earlier report. The sparse model was produced by `scripts/registration_audit.py` (25 of 32 cameras, one model, COLMAP
4.2.0 CUDA, robust SIFT). All work happened in one persistent workspace, so the sparse and dense results share one
frame and need no alignment.

| step | command | result |
|---|---|---|
| sparse | `scripts/registration_audit.py` | 25 cameras, 5,343 points, 130.6 s |
| dense | `reconstruction.dense_pipeline.run_dense_mvs` (undistort → patch_match_stereo → stereo_fusion, geometric consistency) | 259,259 fused points, 376.3 s |
| sparse vs dense | `scripts/sparse_vs_dense.py` | see §2 |
| surface | `colmap poisson_mesher --PoissonMeshing.trim 10` | 744,370 vertices, 1,463,773 faces, 37.6 MB |
| mesh quality | `scripts/mesh_quality_report.py` | see §3 |

Committed reports: `docs/benchmarks/dense_mvs_south_building_25cam.json`,
`docs/benchmarks/sparse_vs_dense_south_building_25cam.json`,
`docs/benchmarks/mesh_quality_south_building_dense.json`.

## 1. Dense MVS (measured)

| fact | value |
|---|---|
| fused points | **259,259** |
| image_undistorter | 0.69 s |
| patch_match_stereo | **368.0 s** |
| stereo_fusion | 7.18 s |
| geometric consistency | on |
| GPU | RTX 4050 Laptop, 6,141 MiB total, 5,722 MiB free before the run; ~370 MiB in use during patch match |
| per-point extras | colours and normals present in `fused.ply` |

`run_dense_mvs` probed `patch_match_stereo --help` and found no `--PatchMatchStereo.use_gpu` option in this build, so no
GPU flag was passed (`gpu_flag_applied: false`). The run is still GPU-bound: COLMAP picked the device itself. The
earlier 32-photo production run reported 126,799 dense points in 134.9 s; this 25-camera run is 2× denser and ~3×
slower, which is a different input (25 vs 32 cameras, different matcher settings), not an improvement claim.

## 2. Sparse versus dense, measured independently

| fact | sparse | dense |
|---|---|---|
| points | 5,343 | 259,259 (48.5×) |
| extent (2–98 % box diagonal) | 5.2575 | 5.5836 |
| colours / normals | no | yes / yes |

* 96.95 % of the sparse points have a dense point within **1 %** of the scene diagonal (97.60 % within 2 %).
* median distance from a sparse point to its nearest dense point: 0.00353 model units.

The dense extent is 6 % larger than the sparse extent. That is expected: the sparse cloud is a set of triangulated
feature points, while the fused cloud also fills low-texture surfaces the sparse model never triangulated. **These are
different objects and the report never combines them into one score.**

One-way distance from dense points to the nearest sparse point is reported in the JSON as a proxy only; a large value
there is expected, not an error.

## 3. Surface and mesh quality (measured)

Poisson surface at trim 10, validated in 49.1 s:

| fact | value |
|---|---|
| vertices / faces | 744,370 / 1,463,773 |
| degenerate triangles | 155 (0.011 %) |
| non-manifold edges | **0** |
| boundary edges (holes) | 24,897 — the mesh is open, as trimmed Poisson output is |
| connected components | 24 |
| candidate self-intersection pairs | capped at 20,000, flagged truncated (see §4) |
| extent | [5.0559, 2.4545, 2.9839] **sfm_gauge** |
| watertight | no (reported, not repaired) |

Units: the mesh is **gauge**, not metres. The PLY itself carries no units; the loader's `"meter"` default was
overridden by the caller's declaration, and the report says so. No scale check is claimed because no surveyed extent
exists for this capture.

Interpretation: the surface exists, it is manifold along its edges (0 non-manifold edges), and it has 24 separate
pieces. The pieces and the 24,897 boundary edges are real gaps in coverage — the same capture gap that leaves 7
photographs unregistered (`docs/engineering/CAMERA_REGISTRATION_AUDIT.md`). They are **not** repaired here.

## 4. Defect found and fixed: the mesh validator could not run on a real mesh

`validate_mesh` compared every triangle pair for candidate self-intersections. On the 1,463,773-triangle Poisson mesh
that is ~1.07e12 comparisons in pure Python; the first attempt ran for more than 10 minutes with no result and had to
be stopped. The mesh quality deliverable was impossible for any real dense capture.

Fix (`reconstruction/meshing/validation.py`):

* a uniform grid broadphase over triangle bounding boxes: two boxes can only overlap when they share a cell, so the
  candidate set is **exact** for the AABB test this module defines — no candidate is missed;
* a triangle too large for the grid (> 4,096 cells) is tested against all triangles instead (correct, rare);
* `max_self_intersection_pairs` (default 20,000) bounds enumeration, and the report carries
  `self_intersection_pairs_truncated` / `self_intersection_pairs_cap` so a sample is never mistaken for the full list.

Before: 1,463,773 faces, no result in 10+ minutes. After: **49.1 s** end-to-end validation of the same file.

Tests (`tests/test_mesh_validation_broadphase.py`, 6 tests): grid candidates equal the brute-force list on random meshes,
the cap is honestly flagged, a cell-spanning triangle is still compared, other measurements are unchanged, and
2,000 / 20,000-triangle meshes complete.

## 5. Limits

* One capture, one GPU, one machine. The 368 s patch-match time is this 25-camera model at 1024×768 on an RTX 4050 with
  a 6 GB budget — not a general throughput figure.
* The mesh is measured against nothing but its own structure. There is no surveyed ground truth for the South Building,
  so no distance-in-metres claim can be made from these artifacts.
* The 24 components are reported, not split into "rooms" or "walls": that needs the layout stage, which is not part of
  this measurement.
* `fused.ply` and `meshed-poisson.ply` are 7 MB and 37.6 MB. They are **not** committed; the commands in §1 regenerate
  them from the stored COLMAP workspace.
