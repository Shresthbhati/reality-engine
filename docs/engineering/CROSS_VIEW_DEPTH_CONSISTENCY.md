# Cross-view depth consistency in the real stage path

Status: measured on the 25-camera South Building workspace, 2026-12-11.
Scope: Phase 3 of the Real-World Reconstruction and Accuracy Program.

## What was missing

`reconstruction/consistency.py` could compare cross-view depth, and
`reconstruction/orchestrator_consistency.py` could attach the verdict to an
orchestrated run. But the production stage path
(`engine.multiengine.spatial_stage`) never called it, and
`engine.multiengine.geometry_report` always wrote
`depth_consistency: unavailable`. The measurement existed; the pipeline did
not use it.

## What was built

| Piece | Role |
|---|---|
| `reconstruction/stage_depth_consistency.py` | Runs the check on a stage's own aligned depth maps; records unit, gate, counts and truncation. |
| `engine/multiengine/spatial_stage.py` | Calls it after depth fusion; publishes `depth_consistency` in the stage report and state. Builds per-point observers from the run's own keypoints. |
| `engine/multiengine/geometry_report.py` | `aligned_depth.depth_consistency` now carries the stage's measured record, or says why it is absent. |
| `scripts/depth_consistency_stage.py` | Reproducible CLI: workspace + sparse model -> depth -> alignment -> verdict, one JSON. |
| `tests/test_stage_depth_consistency.py` | 8 tests: agreement, contradiction with both depths, insufficient evidence, unnamed view skip, gauge gate, occlusion gate, depth holes, refusal of relative maps. |

`check_depth_consistency` gained one additive parameter, `accepted_units`
(default: metric only). The stage's depth is aligned to the job's own SfM
points, so it shares one gauge; the disagreement is normalized by the pair's
scene range and is therefore scale-invariant. The verdict records the unit.

## Two defects found and fixed while measuring

1. **Pixel association was broken on real-size maps.** `_ViewSamples`
   subsampled a view to 4096 depth samples on a stride over row-major pixel
   indices. On a 1024x768 map that leaves samples up to ~100 px apart, while
   co-visibility is a 2 px lookup. The nearest sample was then a different
   part of the scene. On this workspace that produced 162,565 "contradictions"
   out of 194,959 pairs. The pixel tree now holds every measured pixel and a
   world point is unprojected only for the samples a hit returns.
   `MAX_SAMPLES_PER_VIEW` is now a safety cap (8,000,000), not a working limit.

2. **A NaN depth hole crashed the alignment fit.** `align_relative_depth_to_metric`
   validates that NaN is allowed, then fed those NaNs into `np.linalg.lstsq`,
   which raised `LinAlgError: SVD did not converge`. It happened on the real
   workspace. A hole is not a measurement: correspondences on a hole are now
   dropped and counted, and too few usable points is reported as
   `INSUFFICIENT_CORRESPONDENCES`. Two defects in the same file were fixed;
   the existing alignment tests still pass.

## Measured result

Command (depth maps cached to `.npy`, reproducibility only):

```
python scripts/depth_consistency_stage.py \
  --workspace C:/tmp/re_reg/ws_default/staging \
  --depth-cache C:/tmp/re_reg/depth_cache \
  --out docs/benchmarks/depth_consistency_south_building_25cam.json
```

Input: 25 registered photographs, 5,343 sparse points, one SIMPLE_RADIAL
camera (f=856.397, 1024x768, k1=-0.0240), Depth Anything V2 Small
(relative inverse depth, no per-image normalisation).

### Depth alignment (per view, own COLMAP keypoints)

15 of 25 views aligned. 10 refused, and the reasons are kept:

| Reason | Views |
|---|---|
| `POOR_SCALE_ALIGNMENT_FIT` (R^2 0.088 to 0.257, gate 0.30) | 6 |
| `LOCAL_FIT_FAILURE` (leave-region-out error > 0.25) | 3 |
| `POOR_HELD_OUT_FIT` (held-out relative RMSE 0.295, gate 0.25) | 1 |

Held-out relative RMSE of the aligned views: 0.0039 (best, P1180189) to
0.1371 (worst, P1180173).

### Cross-view verdict, occlusion-aware

Only views whose sparse model observed the point form a pair.

| Quantity | Value |
|---|---|
| pairs checked | 3,672 |
| contradictions (> 10 % relative) | 18 (0.5 %) |
| max relative disagreement | 0.443 |
| time | 9.75 s |

### Cross-view verdict, occlusion-blind (the stage default gate)

| Quantity | Value |
|---|---|
| pairs checked | 194,959 |
| contradictions | 162,565 (83.4 %) |
| max relative disagreement | 6.87 |
| time | 151.27 s |

Example contradiction (occlusion-aware): P1180173 reads depth 5.909 and
P1180316 reads 2.572 for the same sparse point, a 44 % relative difference.
Both view their own keypoint RMSE are 0.137 and 0.054, so the point sits on a
surface one view modelled worse, or in a region where the surfaces differ.

## What this measures and what it does not

* It measures **agreement**, in SfM gauge units, between the stage's own
  depth maps. It is **not** metric accuracy: there is no surveyed ground
  truth for this capture, and none was invented.
* The reference is the run's own sparse model. A bias shared by all views is
  invisible to this check.
* The occlusion-blind gate answers "is there a measured depth sample near
  this pixel" in every view. On a real scene that mostly finds occluders: a
  tree or a wall in front of the point is a large disagreement, not a depth
  error. The occlusion-aware gate removes those pairs. The stage now uses
  the occlusion-aware gate whenever the run supplies per-image keypoints, and
  always records which gate produced the verdict.
* 10 of 25 photographs produced no usable aligned depth. That is a property
  of the alignment gates on this outdoors capture, not of the consistency
  check. It is recorded per view, with the reason.
* A contradictory verdict never rewrites geometry. It is recorded, both
  measured depths included, and the caller decides.

## Reproduction and cost

Depth estimation was cached; the run took 0.16 s with cache, 1.74 s to align
15 views and 9.75 s for the occlusion-aware check (151.27 s for the
occlusion-blind reference). A fresh depth run adds the Depth Anything V2
Small inference time for 25 photographs, measured earlier at a few seconds
per image on the RTX 4050.
