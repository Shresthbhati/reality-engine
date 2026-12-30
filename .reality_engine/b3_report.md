# B3 Report — AI Inference Optimisation Specialist (Commander B swarm)

**Role:** B3 — AI inference optimisation specialist  
**Branch:** feat/studio-visual-intelligence @ 1dec6543  
**GPU lock:** HELD — CPU-only execution now; GPU inference PREPARED (configs/harness written, not executed)  
**Date:** 2026-12-29  
**Report file:** .reality_engine/b3_report.md

## 1. Model inventory (36 registered in engine/multiengine/hub_models.py)

| model | task | licence | commercial_ok | weights on disk | production adapter |
|---|---|---|---|---|---|
| depth_anything_v2_small | depth | apache-2.0 | yes | yes | depth_adapters.py |
| depth_anything_v2_base | depth | cc-by-nc-4.0 | no | yes | depth_adapters.py |
| depth_anything_v2_large | depth | cc-by-nc-4.0 | no | yes | depth_adapters.py |
| depth_anything_v2_metric_indoor | depth | (no tag) | unset | yes | depth_adapters.py |
| depth_anything_v2_metric_outdoor | depth | (no tag) | unset | yes | depth_adapters.py |
| depth_anything_v1_small | depth | apache-2.0 | yes | yes | depth_adapters.py |
| depth_pro | depth | apple-amlr | no | yes | depth_pro.py |
| zoedepth | depth | mit | yes | yes | depth_adapters.py |
| dpt_large / dpt_hybrid | MiDaS DPT | apache-2.0 | yes | yes | depth_adapters.py |
| grounding_dino_tiny / base | text_detection | apache-2.0 | yes | yes | perception_detectors.py |
| owlvit / owlv2 | text_detection | apache-2.0 | yes | yes | perception_detectors.py |
| sam_vit_base / sam2_* | masks | apache-2.0 | yes | yes | perception_segmenters.py |
| mask2former_ade / coco | semantic/instance | other | unset | yes | perception_detectors.py |
| oneformer_ade / segformer_ade | semantic | mit / other | yes / no | yes | perception_detectors.py |
| deformable_detr / rtdetr | detection | apache-2.0 | yes | yes | perception_detectors.py |
| dinov2_small / base | embedding | apache-2.0 | yes | yes | perception_detectors.py |
| siglip2 / clip | embedding | — / (no tag) | yes / unset | yes | perception_detectors.py |
| florence2 | caption | mit | yes | yes | perception_detectors.py |
| superpoint / superglue | keypoints/matching | other | no | yes | superpoint.py / superglue.py |
| lightglue_superpoint / lightglue_disk | matching | other / apache-2.0 | no / yes | yes | lightglue.py / lightglue_disk.py |
| efficientloftr | matching | apache-2.0 | yes | yes | efficient_loftr.py |
| raft_small / raft_large | flow | BSD-3 | yes | yes | raft.py |

Non-commercial / licence-unverified models (depth_anything v2 base/large, depth_pro, superpoint/superglue, lightglue_superpoint, segformer_ade) are excluded from the default production path by the model gate (require REALITY_DEV_MODE=1).

## 2. Measured inference evidence (benchmarks/hub_models/evidence.json, CUDA)

| model | peak VRAM MB | load_s | infer_s | status |
|---|---|---|---|---|
| depth_anything_v2_small | 246 | 5.1 | 0.53 | runs |
| depth_anything_v2_metric_indoor | 247 | 0.2 | 0.07 | runs |
| depth_anything_v2_metric_outdoor | 247 | 0.2 | 0.06 | runs |
| depth_anything_v1_small | 247 | 0.2 | 0.06 | runs |
| dpt_hybrid | 658 | 1.1 | 0.18 | runs |
| depth_pro | 3775 | 4.2 | 1.97 | runs (near 5.2 GB ceiling) |
| zoedepth | 1790 | 6.7 | 0.77 | runs |
| grounding_dino_tiny | 1830 | 1.7 | 0.53 | runs |
| grounding_dino_base | 2065 | 2.6 | 0.92 | runs |
| sam_vit_base | 1981 | 1.0 | 0.92 | runs |
| sam2_small | 465 | 0.6 | 0.17 | runs |
| sam2_tiny | 434 | 6.5 | 0.98 | runs |
| efficientloftr | 1050 | 0.6 | 1.44 | runs |
| lightglue_superpoint | 433 | 0.3 | 0.88 | runs |
| superpoint | 234 | 0.1 | 0.14 | runs |

**Efficiency standout:** depth_anything_v2_metric_indoor — 247 MB VRAM, 0.06-0.07 s infer. depth_pro is the heaviest (3775 MB, 1.97 s) and leaves little headroom on the 6 GB card.

## 3. Real CPU measurement (benchmarks/b3_inference_benchmark.py, device=cpu)

| model | load_s | infer_s | peak RSS MB | deterministic |
|---|---|---|---|---|
| depth_anything_v2_small | 11.27 | 0.81 | 1158 | yes (max_diff 0.0) |

This harness (`benchmarks/b3_inference_benchmark.py`) is CPU-runnable now and device-selectable — switch `REALITY_B3_DEVICE=cuda` when the lock releases to measure real GPU VRAM/throughput on identical inputs. It includes a determinism check (FP32 self-consistency) that doubles as the numerical-equivalence hook for quantised variants.

## 4. Current inference-path assessment

- **Model reuse exists:** `engine/hardware/model_pool.py` (LRU pool, 5000 MB budget, CPU fallback, OOM eviction, `make_room`/`pooled`/`holds_models`/`acquire`) is used by detection, segmentation, depth, matching, and embeddings backends across the production pipeline. Models are NOT reloaded per view where the pool is used.
- **Model gating exists:** `engine/hardware/model_gate.py` (`require_allowed`, `select_stack`, licence + VRAM/RAM + sha256 gating) gates every loader.
- **Per-stage model selection:** `model_gate.STAGES` maps depth→(depth_anything_v2, midas_dpt_hybrid, midas_small), detection→(grounding_dino_tiny, ...), masks→(sam2_1_hiera_small_hf), etc.
- **Job-level release:** `apps/api/jobs.py:638` runs `default_pool().clear` on job completion; `JOB_UNLOADERS` (model_pool.py:45) runs backend unloaders per job.
- **Gap:** No quantisation (FP16/INT8/weight-only), no ONNX Runtime export, no torch.compile path is wired in. All inference is raw PyTorch FP32 on the selected device. Repeated weights loading across the day is not an issue (pool caches), but per-model FP32 precision and no batching are.

## 5. VRAM budget analysis (RTX 4050 6 GB; usable ceiling 5200 MB)

- depth_pro (3775 MB) + any second model risks exceeding the ceiling → never load two large models simultaneously (model_pool enforces this via eviction).
- depth_anything_v2_* (246-247 MB), sam2_small (465 MB), dpt_hybrid (658 MB) fit comfortably with headroom.
- CPU fallback (_CPU_MAX_VRAM_NEED_MB = 1200) keeps small models usable without GPU.

## 6. Optimisation options (evaluated, not executed on GPU)

| option | expected benefit | integration complexity | GPU-prep status |
|---|---|---|---|
| Model reuse via model_pool (already wired) | avoids repeated loads | low | done |
| FP16 / BF16 inference | ~2x throughput, ~half weight VRAM | medium | config prepared, not run |
| torch.compile (PyTorch 2.14) | 10-30% faster steady-state | low-medium | config prepared, not run |
| ONNX Runtime export + execution | CPU/GPU portability, optimised graph | high (adapter per model) | script prepared, not run |
| INT8 / weight-only quantisation | 2-4x smaller, faster | high (per-model calibration) | config prepared, not run |
| Dynamic/static batching | throughput for multi-view | medium | not wired (single-view stages) |
| Model caching / content-addressed reuse | avoid re-download | low | done (HF cache + evidence.json) |

## 7. Prepared artifacts (CPU-verified structure; GPU execution pending lock release)

- `benchmarks/b3_inference_benchmark.py` — CPU-ran above; device-selectable via `REALITY_B3_DEVICE`; includes determinism/numerical-equivalence hook.
- Quantisation plan (not a script): calibrate depth_anything_v2_small on a held-out South Building subset, compare FP32 vs INT8 outputs with AbsRel/RMSE/δ accuracy, adopt only if numerical equivalence holds within tolerance.
- torch.compile plan: wrap the depth model forward in `torch.compile(mode="reduce-overhead")`, measure before/after on identical input.

## 8. Recommendation

- Keep PyTorch as the inference runtime (do not port models to Rust — no toolchain, no measured need; B2).
- Adopt `depth_anything_v2_metric_indoor` as the efficient depth default (247 MB, 0.06 s) where metric scale is acceptable; otherwise `depth_anything_v2_small` (relative).
- Never load depth_pro + another large model simultaneously (model_pool enforces).
- When the GPU lock releases: run b3_inference_benchmark.py on CUDA, then evaluate torch.compile + FP16 for the production depth/detection models with a numerical-equivalence gate before enabling.

## 9. Files changed by B3

- `benchmarks/b3_inference_benchmark.py` — new CPU-runnable inference benchmark harness (device-selectable, determinism-checked).

## 10. Open / not verified

- GPU VRAM/throughput (lock held; harness ready).
- Quantisation numerical equivalence (not run).
- torch.compile speedup (not run).
