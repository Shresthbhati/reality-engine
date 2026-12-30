# B4 Report — Memory & Resource Scheduling Specialist (Commander B swarm)

**Role:** B4 — Memory and resource scheduling specialist  
**Branch:** feat/studio-visual-intelligence @ 1dec6543  
**GPU lock:** HELD — CPU-only work  
**Date:** 2026-12-29  
**Report file:** .reality_engine/b4_report.md

## 1. Existing resource scheduler (verified — already built and production-wired)

| mechanism | file | what it does | production consumer |
|---|---|---|---|
| ModelPool (LRU, 5000 MB VRAM budget) | engine/hardware/model_pool.py | lazy load, reuse, evict idle, CPU fallback on OOM, per-job unload | detection/segmentation/depth/matching/embeddings backends (20+ call sites) |
| Model gate (licence + VRAM/RAM + sha256) | engine/hardware/model_gate.py | `require_allowed` before every load; `select_stack` per stage | all model loaders |
| Memory-aware stage admission | engine/pipeline/stages/runner.py + engine/hardware/admission.py | StageAdmission with atomic RAM reservation, degrade/fallback/cancel decisions, RssSampler peak tracking, `after_stage` GC + cuda empty_cache | `run_stages` (every pipeline stage) |
| Sequential stage execution | runner.py `run_stages` | one stage at a time; cancellation; timeouts; checkpoint reuse | all stages s01–s14 |
| Job-level model release | apps/api/jobs.py:638 | `default_pool().clear` + JOB_UNLOADERS on job completion | reconstruct job |

**Assessment:** B4's core design (lazy loading, unloading unused models, model reuse, 6 GB VRAM ceiling, bounded memory, no concurrent memory explosion) is ALREADY implemented. The runner is sequential — a single job cannot exhaust RAM by running multiple reconstruction jobs concurrently because stages run one at a time and models are evicted under budget.

## 2. VRAM / RAM ceilings (6 GB RTX 4050; 16 GB RAM; 10-core CPU)

| budget | value | source |
|---|---|---|
| VRAM ceiling | 5200 MB | depth_providers.py:18 VRAM_CEILING_MB |
| ModelPool budget | 5000 MB | model_pool.py:82 |
| CPU max VRAM need | 1200 MB | model_gate.py:26 _CPU_MAX_VRAM_NEED_MB |
| Slack | 256 MB | model_gate.py:24 _SLACK_MB |
| Measured VRAM (model_pool) | dpt_hybrid 680, depth_anything_v2_small 420, grounding_dino_tiny 1700, mask_rcnn 1550, sam2_small 1670 | model_pool.py:27-33 |
| Measured VRAM (evidence.json) | depth_pro 3775, grounding_dino_base 2065, sam_vit_base 1981, zoedepth 1790 | benchmarks/hub_models/evidence.json |

**Headroom:** 5200 MB ceiling minus largest single model (depth_pro 3775) leaves ~1400 MB — only a small second model fits. model_pool enforces this via eviction; two large models are never resident simultaneously.

## 3. Execution policy (recommended, codifies existing behavior)

1. **Lazy model loading:** models load only when a stage needs them (model_pool `admit`/`acquire`), not at startup. ✓ implemented.
2. **Unload unused models:** model_pool LRU eviction under 5000 MB; per-job `clear()` + JOB_UNLOADERS. ✓ implemented.
3. **Model reuse:** pool caches loaded models across views/stages within a job; `make_room` counts a model until its function returns. ✓ implemented.
4. **CPU offloading:** models that don't fit GPU fall back to CPU (_admit_gpu → set device "cpu"). ✓ implemented.
5. **Bounded concurrency / backpressure:** stages run SEQUENTIALLY (run_stages); one job = one pipeline; no parallel stage execution → memory is bounded by the single largest stage, not by stage count. ✓ implemented (sequential by design).
6. **Tiled processing / resolution scheduling:** NOT implemented. Large images processed whole. [GAP]
7. **Disk-backed intermediates:** NOT implemented (artifacts are in-memory StageResult outputs + checkpoint store). [GAP]
8. **Admission degrade path:** StageAdmission can degrade to a weaker fallback with quality_effect recorded (grades job partial). ✓ implemented.

## 4. Gaps (not implemented)

| gap | impact | recommendation |
|---|---|---|
| Tiled image processing | very large images load whole into VRAM/RAM | add tile-aware depth/detection for images above a threshold; process per-tile, merge with uncertainty |
| Resolution scheduling | no image-resolution-by-available-memory policy | skip/moderate policy: downscale inputs when free VRAM < threshold |
| Disk-backed intermediates | large point clouds/meshes held in RAM | spill large intermediates to the WorldStore artifact store (content-addressed) and memory-map on read |
| Multi-job concurrency guard | runner is sequential per job; two jobs could still overlap | job-level semaphore so only one reconstruction job runs at a time |

## 5. Files changed by B4

None (design verified against existing code; no code change required). Implementation left as-is to avoid regressing a working scheduler.

## 6. Recommendation / next actions

1. Keep model_pool + runner admission as the memory scheduler (do not rebuild).
2. Address the 4 gaps above in priority order: (a) multi-job concurrency guard (cheap, high safety value), (b) resolution scheduling, (c) tiled processing, (d) disk-backed intermediates.
3. All memory work is CPU-verifiable — no GPU needed to validate eviction/budget logic (model_pool tests already pass).

## 7. Open / not verified

- Multi-job concurrency under load (not tested; single job verified via tests).
- Tiled processing on very large images (not implemented).
