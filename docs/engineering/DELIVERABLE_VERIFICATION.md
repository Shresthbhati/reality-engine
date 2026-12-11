# Deliverable verification (Phase 7)

Status: verified on the 25-camera South Building run, 2026-12-11.

## The gap

Every phase so far recorded what a run produced. Nothing checked the
opposite: that the files a user receives can still be REOPENED by the
project's own loaders, and that they still hold the numbers in the reports.
A report can be right and the artifact gone.

## What was built

`scripts/verify_deliverable.py` runs in a fresh process and checks four
things. A missing file is reported as missing, never as verified.

| Check | How | Against |
|---|---|---|
| mesh reload | `MeshData.from_ply_bytes` (the pipeline's loader) | vertices, faces and extent in `mesh_quality_south_building_dense.json` |
| fused cloud reload | `trimesh.load(process=False)` | point count in `dense_mvs_south_building_25cam.json` |
| sparse model reload | `pycolmap.Reconstruction` | images and points in the depth-consistency record |
| depth record | internal arithmetic: aligned + unaligned rows == registered; status and count agree; unit recorded | the committed benchmark JSON |

It also writes a sha256 manifest of the artifacts it read, so a later run can
detect that a file changed.

`tests/test_verify_deliverable.py` pins the failure direction: missing files,
an `aligned_views` count that disagrees with the rows, and a status that
disagrees with its own contradiction count all fail.

## Measured result

```
python scripts/verify_deliverable.py --out docs/benchmarks/deliverable_verification_south_building_25cam.json
```

All four checks passed (exit 0):

| Artifact | Result | Recorded |
|---|---|---|
| `meshed-poisson.ply` | 744,370 vertices, 1,463,773 faces, extent [5.0559, 2.4545, 2.9839] in `sfm_gauge`; sha256 `0290e946...`; 5.65 s reload | same as the quality report |
| `fused.ply` | 259,259 points; sha256 `006b4d0a...` | same as the dense report |
| `sparse/0` | 25 images, 5,343 points | same as the diagnostics |
| depth record | 15 aligned of 25 views listed; status and counts agree; unit `sfm_units` | 15 of 25 |

The run takes about 10 s, most of it the mesh reload.

## Limits

* This proves **persistence and internal consistency**, not geometric
  accuracy. The reports are compared as recorded; the geometry is not
  re-measured.
* It needs the workspace that produced the reports. The workspace lives in a
  temporary folder and is not committed (about 44 MB of database, sparse
  model and dense output), so the check is reproducible only while that
  folder exists or after a fresh run.
* The depth evidence itself (the per-view `.npy` maps) lives in the depth
  cache, which is not part of the bundle. The record of its alignment is.
