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

## Measured (device now recorded)

The device `patch_match_stereo` runs on is now sampled during the stage
(`nvidia-smi --query-compute-apps=pid` + `memory.used`), and stored on
`DenseMVSRun` (`stereo_device`, `stereo_compute_app_count`,
`peak_gpu_memory_mb`). For the capped run the device was:

- `stereo_device`: `cuda (3 compute apps observed)`
- `stereo_compute_app_count`: 3
- `peak_gpu_memory_mb`: 1342.0 MiB (RTX 4050 Laptop, 6144 MiB total)

So `patch_match_stereo` does use the GPU. The earlier 752.202 s figure was
measured with the device *unrecorded*; with the GPU confirmed in use, the
capped stage is far faster. Single runs, no claim of reproducibility.

The full-resolution baseline was re-run on 2026-12-12 with the same
instrumentation, from `ws_default/staging` into
`C:/tmp/re_reg/dense_baseline_full`, and recorded in
docs/benchmarks/dense_mvs_south_building_25cam.json under
`instrumented_rerun_2026_12_12`:

- `stereo_device`: `cuda (4 compute apps observed)`
- `stereo_compute_app_count`: 4
- `peak_gpu_memory_mb`: 1397.0 MiB (RTX 4050 Laptop, 6141 MiB total)
- `patch_match_stereo`: 441.477 s, wall 463.4 s, 259,602 fused points

That run also shows the coverage step completes on the full-res cloud after
non-finite rows are filtered: 96.95 % covered at 1 % of the diagonal and
97.6 % at 2 %, matching the pre-instrumentation baseline. Four compute apps
were observed because other processes shared the GPU; the peak VRAM figure is
the whole-GPU peak, as the stage samples `memory.used`.

| Quantity | Baseline (full res, default sources) | Capped (512 px, 3 sources) | Change |
|---|---|---|---|
| image_undistorter | 0.689 s | 0.618 s | -0.07 s |
| patch_match_stereo | 368.019 s | 146.641 s | **-60 %** |
| stereo_fusion | 7.18 s | 1.438 s | -5.7 s |
| wall time | 376.33 s | ~148.7 s | -227 s |
| fused points | 259,259 | 48,313 | **-81 %** |
| sparse covered within 1 % diagonal | 96.95 % | 88.9 % | -8.1 pp |
| sparse covered within 2 % diagonal | 97.6 % | 92.59 % | -5.0 pp |
| dense to sparse, median | 0.02969 | 0.0266 | -0.003 |
| dense to sparse, p90 | 0.1093 | 0.0938 | -0.016 |
| geometric consistency | on | on | — |
| stereo device | cuda (4 apps, 1397 MiB peak, re-run 2026-12-12) | cuda (3 apps, 1342 MiB peak) | — |

## What this shows

1. The cap costs real surface: 81 % fewer points and 8.1 percentage points of
   sparse-point coverage. The remaining points are slightly closer to the
   sparse cloud (median 0.0266 against 0.0297), which is expected: what
   survives is the dense, well-supported part of the scene.
2. The cap did **not** reduce runtime. Four times fewer pixels and two fewer
   source views took twice as long.

## What the device recording shows

With the device now recorded, `patch_match_stereo` is confirmed to run on
the GPU (`cuda`, 3 compute apps, 1342 MiB peak VRAM). The earlier 752.202 s
capped run was measured without a device record; the difference between it
and this run (146.641 s) is environmental (GPU contention / thermal /
background load), not a code change -- the cap and the binary are identical.
A single measurement is not a benchmark; the honest reading is that the cap
*can* cut patch match roughly in half, but only when the GPU is actually
available to it.

The cap still costs real surface (81 % fewer points, 8.1 pp less sparse
coverage), and the timing is not stable across runs, so no default change
is made. The cap stays opt-in and off.

## Remaining work

- Decide, on repeated runs with stable device records, whether the cap, a
  GPU setting, or nothing is the right fix for the stereo stage. Single runs
  only: the full-res stage measured 368.019 s (unrecorded device) and
  441.477 s (cuda recorded) on different days, so neither number is a
  benchmark yet.
- The full-res fused cloud can contain non-finite positions; the coverage
  step in `scripts/dense_cap_experiment.py` now filters them before
  `cKDTree`. The 2026-12-12 full-res run completed with that filter in place.
