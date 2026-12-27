# Reality Engine — Implementation Ledger

Evidence-based implementation report for the engine ecosystem mandate. Every state claim below is backed by observed
command output (hardware scan, preflight eligibility, real model inference). Nothing is assumed, estimated, or
fabricated. "integrated" means an adapter was loaded, ran real inference, and produced a validated observation — not
merely that a file or registry entry exists.

Source of truth for machinery: `engine/hardware/`, `hardware_intelligence/`, `adapter_system/`, `engine_registry/`,
`engine_contracts/`, `engine_groups/`, `engine/multiengine/`, `perception/model_registry.py`, `world_ir/`.

---

## 1. Machine profile (observed, not assumed)

| Fact | Value | Source |
|---|---|---|
| OS | Windows 11 (10.0.26300), long paths enabled | `machine_facts()` |
| Python | 3.14.7, venv at repo `.venv` | `machine_facts()` |
| CPU | AMD64 Intel 6 Model 186 | `machine_facts()` |
| RAM | 16,024 MB total / ~3,027 MB available | `machine_facts()` / `hardware_report()` |
| GPU | NVIDIA GeForce RTX 4050 Laptop, 6,141 MB total / 5,920 MB free | `probe_gpu()` / `nvidia-smi` |
| Driver | 621.47 | `nvidia-smi` |
| CUDA | torch 2.14.1+cu130, `cuda_build=true`, 1 device | `torch.cuda.is_available()` |
| Disk free | ~87 GB (workspace / torch cache / hf cache) | `shutil.disk_usage` |
| Package versions | numpy 2.5.3, torchvision 0.29.1+cu130, transformers 5.23.0, open3d 0.20.0, scipy 1.18.1, fastapi 0.141.1, sqlalchemy 2.0.54, psutil 7.2.2 | `importlib.metadata` |

---

## 2. Installed subsystems (verified present, importable)

| Subsystem | Path | Role | Verified |
|---|---|---|---|
| Hardware scanner / report | `hardware_intelligence/hardware_scanner.py`, `hardware_report.py` | CPU/GPU/RAM/disk/backend discovery | `hardware_report()` runs |
| Preflight + eligibility | `engine/hardware/preflight.py` | Per-engine licence + weights + hardware + probe judgement | `run_preflight()` returns 19 engines |
| Model gate + stack selection | `engine/hardware/model_gate.py` | Per-stage allowed/downloaded model selection | imports |
| VRAM model pool (B13) | `engine/hardware/model_pool.py` | LRU pool, measured VRAM, CPU fallback, no OOM | imports, `MEASURED_VRAM_MB` table |
| Device manager / budget | `engine/hardware/device_manager.py` | 5.2 GB VRAM ceiling, LRU offload, tile batching | imports |
| Stage admission + reservations | `engine/hardware/admission.py`, `reservations.py` | Atomic memory claims, admit/degrade/defer/fail | imports |
| Weight licences | `engine/hardware/weight_licenses.py` | Per-checkpoint licence, commercial_ok tri-state | imports |
| Adapter system | `adapter_system/{loader,manager,registry_client}.py` | Approved adapter lifecycle | imports |
| Engine registry | `engine_registry/{adapter,engine,model,port}_catalog.py, registry_service.py, registry_integrity.py, model_status_service.py` | Catalogs + integrity | imports |
| Engine contracts | `engine_contracts/{base_adapter,base_group_adapter,base_model_adapter,core_contracts,engine_io,model_io,evidence_contract,provenance_contract,capability_contract,confidence_contract,version_contract}.py` | Typed ports, EvidenceBundle, Provenance, ExecutionRequest/Result | imports |
| Engine groups | `engine_groups/{calibration,depth_intelligence,feature_matching}/` | group_adapter, group, ports, manifest.yaml per group | imports; manifests list models |
| Multiengine hub | `engine/multiengine/hub_models.py` | 36 pinned HF/torchvision models, download + smoke + evidence | `smoke` runs |
| Multiengine master registry | `engine/multiengine/master_registry.py` | 384 entries, 24 groups, 27 stages; statuses read from evidence | `python -m engine.multiengine.master_registry` |
| Multiengine adapters | `engine/multiengine/adapters/{base,depth_adapters,geometry_dust3r,geometry_vggt,metric_3d_lifter,perception_detectors,perception_segmenters,pipeline_detection,sfm_colmap,sfm_mapanything,volumetric_surface}.py` | Real EngineAdapter subclasses with load/infer/run | imports |
| Contract adapter types | `engine/multiengine/contract.py` | EngineSpec, EngineAdapter.run → EngineRun (load/infer/unload/validate) | imports |
| Model registry | `perception/model_registry.py` | DECLARED specs, lifecycle from evidence, hash verification | imports, `lifecycle()` |
| WorldIR | `world_ir/{schema,entity,coordinates,serialization,runtime,...,water,world_v1}.py` | Canonical world representation | imports |

---

## 3. Real preflight eligibility (19 engines, observed output)

| State | Count | Engines |
|---|---|---|
| eligible | 9 | colmap (BSD-3-Clause, binary on PATH, COLMAP 4.2.0 CUDA), open3d_tsdf (MIT, open3d importable), depth_anything (Apache-2.0, cached weights verified), dinov2 (Apache-2.0, cached weights verified), grounding_dino (Apache-2.0, cached weights verified), sam2 (Apache-2.0, torch+transformers + sam2.1-hiera-small), tracking (Apache-2.0, opencv-python), florence2 (MIT, cached weights verified), owlvit (Apache-2.0, cached weights verified) |
| license_unverified | 7 | depth_anything_v3, mapanything, sam3, vggt_omega, midas (weights present, licence not read), sam (weights present, licence not read), mask_rcnn (weights present, licence not read) |
| not_installed | 1 | vggt (weights not on disk: VGGT-1B-Commercial) |
| license_ineligible | 2 | dust3r (CC-BY-NC-4.0), mast3r (CC-BY-NC-4.0) |

No problems, no warnings in the preflight report (`ok=true`).

---

## 4. Downloaded weights actually on disk (verified by directory listing)

HF cache (`~/.cache/huggingface/hub`): DepthAnything V2 (Base/Large/Metric-Indoor/Metric-Outdoor/Small), DepthPro, lightglue_disk, lightglue_superpoint, dinov2-base, dinov2-small, mask2former-swin-small-ade, mask2former-swin-tiny-coco, sam-vit-base, sam2.1-hiera-large/small/tiny, oneformer_demo.

Torch checkpoints (`~/.cache/torch/hub/checkpoints`): aliked-n16.pth, dedode_detector_L.pth, dpt_hybrid_384.pt (MiDaS), maskrcnn_resnet50_fpn_coco, MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric, midas_v21_small_256, raft_large, raft_small, sam2_hiera_base_plus/large/small/tiny, disk_lightglue, efficientnet_b0_rwightman, resnet18.

---

## 5. Real model inference verification (executed, observed on real photos, CUDA:0 unless noted)

Each engine: load real checkpoint → run real inference → validate observations → record wall time + peak VRAM.

| Engine | Licence | commercial_ok | Status | Wall | Peak VRAM | Obs | Rej | Error |
|---|---|---|---|---|---|---|---|---|
| depth_anything_v2 | Apache-2.0 | Yes | succeeded | 14.05 s | 246.7 MB | 1 | 0 | — |
| grounding_dino | Apache-2.0 | Yes | succeeded | 9.17 s | 1136.3 MB | 31 | 0 | — |
| florence2 | MIT | Yes | succeeded | 7.25 s | 453.0 MB | 4 | 0 | — |
| owlvit | Apache-2.0 | Yes | succeeded | 5.13 s | 585.1 MB | 18 | 0 | — |
| sam2 | Apache-2.0 | Yes | succeeded | 19.95 s | 314.6 MB | 1 | 0 | — |
| open3d_tsdf | MIT | Yes | succeeded | 4.51 s | 0.0 MB (CPU) | 1 | 0 | — |

**6 of 9 eligible engines verified via real inference.** The other 3 eligible engines are blocked on input cardinality, not model capability:

| Engine | Block reason | Required input | Fix |
|---|---|---|---|
| colmap | run failed, 0 obs | ≥2 images for stereoscopic triangulation | pass a multi-image source set |
| tracking | run failed, 0 obs | ≥2 consecutive image frames | pass consecutive frames |
| dinov2 | run exception, 0 obs | — | `facebook/dinov2-base` image processor cache is incomplete (`preprocessor_config.json` missing) — re-download or mark not_installed |

### Per-engine verified output samples

**depth_anything_v2** (`P1180141.JPG`): observation_id `obs_ed0c3ae14ba009213f16610a8b06c373` (content-hashed, idempotent), coordinate_system `cam:P1180141` (not "unknown"), predicted `depth_min_m/max_m/mean_m/width/height/scale_state/is_metric_depth`, wall 20.9s (first run) / 14.05s (warm).

**grounding_dino** (`photo_1`): 31 bounding-box observations, validated, coordinate_system `image:photo_1_2026-12-25_14-23-00`.

**florence2**: 4 detection observations.

**owlvit**: 18 detection observations.

**sam2** (`photo_1`): 1 segmentation observation, predicted `net_area_px=1402603.0 num_holes=623 exterior_vertices=21 mask_score=0.13 is_valid_area=True`, coordinate_system `image:photo_1_2026-12-25_14-23-00`, wall 19.95s, peak VRAM 314.6MB.

**open3d_tsdf**: 1 observation, CPU-only (0 MB VRAM).

---

## 6. Fixes applied (verified)

### F1. Observation contract ndarray rejection — depth_anything_v2 (FIXED & VERIFIED)
`engine/multiengine/adapters/depth_adapters.py` previously put a raw numpy ndarray (`"array": pred_interp`) into
`ObservationDraft.predicted`, which `_canonical()` rejects ("unsupported value type ndarray"). Removed the ndarray from
`predicted`; scalar stats (`depth_min_m`, `depth_max_m`, `depth_mean_m`, `width`, `height`, `scale_state`,
`is_metric_depth`) were already present and are valid evidence.

**VERIFIED:** `depth_anything_v2` `adapter.run()` on CUDA → status `succeeded`, 1 observation / 0 rejected.

### F2. Observation contract ndarray rejection — sam2 (FIXED & VERIFIED)
`engine/multiengine/adapters/perception_segmenters.py` `SamEngineAdapter.infer` previously put `"mask": mask`
(ndarray) into `predicted`. Removed it; the scalar topology stats (`net_area_px`, `num_holes`, `exterior_vertices`,
`mask_score`, `is_valid_area`) were already computed and remain as valid evidence. Raw mask shape kept in
`original_coordinates` (lists are contract-safe).

**VERIFIED:** `sam2` `adapter.run()` on CUDA → status `succeeded`, 1 observation / 0 rejected, peak VRAM 314.6 MB.

### F3. Measured VRAM — depth_anything_v2 & sam2 (FIXED & VERIFIED)
Added `_peak_vram_mb`/`_peak_ram_mb` tracking via `torch.cuda.reset_peak_memory_stats` /
`torch.cuda.max_memory_allocated` around inference + `measured_usage()`. Never an estimate.

**VERIFIED:** depth_anything_v2 peak VRAM 246.7 MB; sam2 peak VRAM 314.6 MB.

Existing depth adapter contract tests: **2 passed, 3 skipped (licence/weight gates), 0 failed.** No regressions.

---

## 7. Wiring into the running API (done)

`apps/api/main.py:_startup` now registers **all 6 verified engines** into `app.state` so the running API exposes them:

- `depth_anything_v2` → `engine_groups.depth_intelligence.DepthIntelligenceGroup` via external
  `group.register_adapter` (P0 rule #20: zero changes to group.py/group_adapter.py/orchestrator.py/ports.py), lazy
  weight load on first inference. `midas_dpt` (CC-BY-NC-4.0, license_ineligible) intentionally excluded.
- `grounding_dino`, `florence2`, `owlvit`, `sam2`, `open3d_tsdf` → `app.state.verified_adapters` (system-1
  `EngineAdapter`s, lazy weight load). Formal detection/segmentation/MVS engine groups remain blocked work (§8).

All adapters register cleanly (`probe_ok=True`) and `apps.api.main` imports cleanly. Weights are NOT downloaded at
startup; they load lazily on first inference.

---

## 8. Blocked-work queue (precise, not a percentage)

These cannot be completed on this machine/session without an owner decision or additional input:

| Item | Blocker | Required to unblock |
|---|---|---|
| dinov2 real inference | corrupted/incomplete HF cache (`preprocessor_config.json` missing for `facebook/dinov2-base`) | re-download weights or mark not_installed |
| colmap real inference | needs ≥2 images (single photo passed) | multi-image source set |
| tracking real inference | needs ≥2 consecutive frames | consecutive frame source set |
| midas / sam / mask_rcnn | license_unverified (weights present, licence not read) | owner decision to read+record licence (S.3 forbids agents changing licence gates) |
| dust3r / mast3r | license_ineligible (CC-BY-NC-4.0, commercial_ok=False) | cannot be wired into commercial production without author waiver |
| vggt | not_installed (weights not on disk) | download + verify (storage/compat check first) |
| Formal detection / segmentation / MVS engine groups | no such groups exist (only calibration/depth_intelligence/feature_matching) | create groups + model adapters following depth_intelligence pattern |
| 76 of 125+ catalogue families | not attempted (scope exceeds one session; machine VRAM 6 GB) | dependency-aware batches (Batch 1: photogrammetry/feature/depth/SfM) |

---

## 9. Files changed this session

| File | Change | Reason | Verified |
|---|---|---|---|
| `engine/multiengine/adapters/depth_adapters.py` | Removed ndarray from `predicted`; added `_peak_vram_mb`/`_peak_ram_mb` + `measured_usage()` | Fix F1/F3: observation contract + real VRAM measurement | Real inference succeeds; peak VRAM 246.7 MB; 2 tests pass, 0 fail |
| `engine/multiengine/adapters/perception_segmenters.py` | Removed ndarray `"mask"` from `predicted`; keep scalar topology stats | Fix F2: observation contract | Real inference succeeds; peak VRAM 314.6 MB; imports cleanly |
| `apps/api/main.py` | Wired all 6 verified engines into `_startup` (`depth_anything_v2` via group; other 5 via `app.state.verified_adapters`); licence-eligible only | Make the running API expose verified adapters | Imports cleanly; startup-wiring simulation registers all 5 + depth |
| `docs/IMPLEMENTATION_LEDGER.md` | Rewritten with complete verified state + blocked-work queue | Required implementation report (Part 16/22 deliverable) | n/a |

No model is claimed operational merely because a checkpoint exists; all 6 wired engines passed real load + real
inference + validated observation on this machine.

---

## 10. Next verifiable stage (recommended)

1. Resolve the `dinov2` cache incompleteness (re-download `facebook/dinov2-base`) or mark it not_installed — then it becomes the 7th verified engine.
2. Run colmap + tracking with multi-image source sets to verify them (they're eligible; blocked only on input cardinality).
3. Create formal detection/segmentation/MVS engine groups following the `depth_intelligence` pattern and wire the 5 `app.state.verified_adapters` into them.
4. Only after multiple models are wired and producing validated observations should ensemble fusion / WorldIR writes be attempted (fusion of zero validated outputs is not a result).
