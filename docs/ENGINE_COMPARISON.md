# Engine Comparison — `test images` real bedroom capture

Evidence: `benchmarks/results/test_images_engines.json` (COLMAP real run + failed CUDA batch), `benchmarks/results/test_images_engines_cuda.json` (fresh CUDA context, COLMAP skipped), `benchmarks/results/test_images_colmap_geometry.json` (persistent sparse/dense geometry, if present). Commands: `python scripts/test_room_engines.py --count 12` then `--skip-colmap`; `python scripts/test_room_colmap_geometry.py --count 12 --dense`. All runs held and released `~/.reality_engine/gpu.lock`.

State ladder: DISCOVERED → INSTALLED → LOADED → INFERENCE VERIFIED → OUTPUT VALIDATED → INTEGRATED → BENCHMARKED → PRODUCTION APPROVED. Only states actually reached are asserted.

## 1. Engine inventory and actual states

| Engine | Capability | Source / checkpoint | Code / weights licence | State reached | Runtime / memory (observed on `test images`) | Output validation | Limitations |
|---|---|---|---|---|---|---|---|
| `colmap` 4.2.0 | SfM camera poses + sparse/dense points | COLMAP binary on PATH | BSD-3-Clause | **BENCHMARKED** (not production approved for this dataset) | 294–297 s, 12 photos, 3–4/12 cameras registered, peak GPU poller 0 MB | 247–467 sparse points, mean reprojection 1.03–1.06 px; `registration_status=partial` | 8–9 of 12 photos unregistered; arbitrary scale (no EXIF intrinsics); two disconnected components in one run |
| `efficientloftr` | Pairwise dense-ish correspondence | `zju-community/efficientloftr@face1a79050f` | Apache-2.0 / Apache-2.0 | **INFERENCE VERIFIED** | 12.185 s, peak GPU used 1513 MB, torch allocated 985.5 MB | 364 correspondences on `photo_1→photo_2` | Native 1928×2560; no geometric inlier check without intrinsics/registered pair |
| `lightglue_disk` | DISK + LightGlue correspondence | `ETH-CVG/lightglue_disk@2df49cd2b07e` | Apache-2.0 / Apache-2.0 | **INFERENCE VERIFIED (NEGATIVE)** | 40.747 s, peak GPU used 5895 MB, torch allocated 11770 MB (OOM retries) | **4 correspondences** on `photo_1→photo_2` | Fails to provide useful matches on this pair at native resolution; 6 GB VRAM exhausted (contrast: 755 median matches, 0.9917 inlier ratio on South Building outdoor pairs at 1024 px) |
| `depth_anything_v2_small` | Relative monocular depth | `depth-anything/Depth-Anything-V2-Small-hf` | Apache-2.0 | **INFERENCE VERIFIED** | 2.24 s, peak GPU 213 MB | shape (2560,1928), range 0.489–4.857, median 2.799 (relative units) | Relative only; not metric without anchoring |
| `depth_pro` | Monocular depth (claimed metric) | `apple/DepthPro-hf@de816c8ce716` | Apple AMLR (**non-commercial**) | **INFERENCE VERIFIED** (dev mode only) | 11.047 s, peak GPU 5881 MB | range 1.599–2.760, median 2.029 | Not production approved; absolute metre claim unverified without measurement |
| `grounding_dino_tiny` | Open-vocab object detection | `IDEA-Research/grounding-dino-tiny@a2bb814dd30d` | Apache-2.0 | **INFERENCE VERIFIED** | 5.184 s, peak GPU 1999 MB | 8 box detections on `photo_1` | No cross-view association or identity validation yet |
| `sam2_small` | Prompted mask segmentation | `facebook/sam2.1-hiera-small@ee5bba1d82bb` | Apache-2.0 | **INFERENCE VERIFIED** | 2.300 s, peak GPU 807 MB | 3 masks on `photo_1` | Transformers warns `sam2_video` checkpoint loaded into `Sam2Model`; prompted single-point masks, not full auto-segmentation |

## 2. Individual comparison on identical input

Pair: `photo_1_2026-12-25_14-23-00.jpg` → `photo_2_2026-12-25_14-23-00.jpg`, native 1928×2560, sequential on CUDA:0, fresh process.

| Matcher | Matches | Runtime | Peak GPU used | Licence |
|---|---:|---:|---:|---|
| `efficientloftr` | **364** | 12.185 s | 1513 MB | Apache-2.0 |
| `lightglue_disk` | **4** | 40.747 s | 5895 MB | Apache-2.0 |

**Negative result preserved:** on this real low-texture/blurred indoor pair, `lightglue_disk` produced 4 matches versus 364 for `efficientloftr` and exhausted the 6 GB GPU with repeated 4.2–9.3 GB allocation attempts. Its strong outdoor result on South Building (`benchmarks/ensemble/matching/south_building.json`: 755 median matches, 0.9917 inlier ratio) does **not** transfer to this indoor capture at native resolution.

**Fusion:** pooling the two outputs yields 368 correspondences, i.e. +4 (1.1%) over `efficientloftr` alone. No geometric inlier/pose comparison could be computed for this pair because COLMAP registered neither filename to a camera with known intrinsics; therefore **no claim that fusion improves pose accuracy is made**.

## 3. Environment-dependent failures (recorded, not hidden)

- First combined batch (`test_images_engines.json`): COLMAP ran first in the same process, after which every CUDA engine failed with `AcceleratorError: CUDA error: out of memory ... cuDevicePrimaryCtxRetain`. A fresh process (`test_images_engines_cuda.json`) ran all 6 neural engines successfully. Root cause is GPU context/resource retention between COLMAP and PyTorch in one process, not missing weights.
- Full API pipeline (`scripts/test_real_room_reconstruction.py`, 6 photos, two attempts): job `FAILED` at stage `deferred_memory:reconstruct` with `admission refused: insufficient memory after waiting 30s: RAM: need 2500 MB + 768 MB reserve, 2524–3041 MB available`. Admission threshold was **not** weakened; host RAM availability (~2.5–3.6 GB of 16 GB) is the blocker.

## 4. Status separation

- **INFERENCE VERIFIED:** colmap, efficientloftr, lightglue_disk (negative quality), depth_anything_v2_small, depth_pro (dev mode), grounding_dino_tiny, sam2_small.
- **OUTPUT VALIDATED:** only geometric sanity (point counts, reprojection error, match counts, depth ranges, detection counts); **no physical/dimensional validation** exists for this dataset.
- **INTEGRATED / BENCHMARKED:** `colmap` relative to its own SfM statistics; no engine is **PRODUCTION APPROVED** on `test images` given the partial registration and missing ground truth.
