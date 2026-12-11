# Dense MVS cap: what a 512 px / 3-source limit costs (Phase 6)

Status: measured on the 25-camera South Building workspace, 2026-12-11.
Result: the cap is **not** a win here. Defaults are unchanged.

## Question

`patch_match_stereo` is 368.0 s of the 376.3 s dense run (97.8 %). The
pipeline already accepts an opt-in cap (`max_image_size`, `num_src_images`)
and passes each only when the installed COLMAP accepts it. This experiment
measures what that cap costs in time and in surface coverage.

## Method

`scripts/dense_cap_experiment.py` runs the real COLMAP dense chain once with
the cap and measures the result with the same definitions the baseline used:

* fused point count from the PLY header and the loader;
* share of sparse SfM points with a dense point within 1 % and 2 % of the
  scene diagonal (the sparse extent, 5.2575 gauge units);
* distance from each dense point to the nearest sparse point (a proxy, not a
  surface error).

The photographs are 1024x768, so a 512 px cap halves each dimension.

```
python scripts/dense_cap_experiment.py \
  --images C:/tmp/re_reg/ws_default/staging/images \
  --model  C:/tmp/re_reg/ws_default/staging/sparse/0 \
  --colmap C:/Users/shres/tools/colmap-extracted/bin/colmap.exe \
  --workspace C:/tmp/re_reg/dense_cap512 \
  --max-image-size 512 --num-src-images 3 \
  --out docs/benchmarks/dense_cap_512_south_building_25cam.json
```

## Measured

| Quantity | Baseline (full res, default sources) | Capped (512 px, 3 sources) | Change |
|---|---|---|---|
| image_undistorter | 0.689 s | 1.127 s | +0.4 s |
| patch_match_stereo | 368.019 s | 752.202 s | **+104 %** |
| stereo_fusion | 7.18 s | 2.513 s | -4.7 s |
| wall time | 376.33 s | 756.4 s | +380 s |
| fused points | 259,259 | 48,315 | **-81 %** |
| sparse covered within 1 % diagonal | 96.95 % | 88.9 % | -8.1 pp |
| sparse covered within 2 % diagonal | 97.6 % | 92.59 % | -5.0 pp |
| dense to sparse, median | 0.02969 | 0.0266 | -0.003 |
| dense to sparse, p90 | 0.1093 | 0.0938 | -0.016 |
| geometric consistency | on | on | — |

## What this shows

1. The cap costs real surface: 81 % fewer points and 8.1 percentage points of
   sparse-point coverage. The remaining points are slightly closer to the
   sparse cloud (median 0.0266 against 0.0297), which is expected: what
   survives is the dense, well-supported part of the scene.
2. The cap did **not** reduce runtime. Four times fewer pixels and two fewer
   source views took twice as long.

## The timing anomaly is unexplained, so no claim is made

Patch match work should scale with pixels x source views. It went the other
way, so the run time is dominated by something this measurement did not
record. The likely cause is which device ran the stereo: COLMAP 4.2 removed
`--PatchMatchStereo.use_gpu` and chooses the device itself, so the pipeline
records `use_gpu: null` and `gpu_flag_applied: false` for **both** runs. It
cannot say today whether patch match used the GPU or the CPU.

Until the device is recorded, a timing comparison between dense runs is not
trustworthy and no speed claim is made. The cap stays opt-in and off.

## Remaining defect (next step)

Record the stereo device in `DenseMVSRun`: sample
`nvidia-smi --query-compute-apps=pid` while `patch_match_stereo` runs and
store the observed process count and peak GPU memory. Then repeat this
experiment with the device known, and only then decide whether the cap, a
GPU setting, or nothing at all is the right fix for the 368 s stage.
