# Gap Analysis: GitHub Capability Registry vs Reality Engine Production Code

Compares the GitHub capability registry (from open-source research) against the current Reality Engine production codebase.

## 1. Summary

| category | count | description |
|---|---|---|
| Already implemented (G) | 15 | Sufficient coverage in Reality Engine |
| Directly implementable (A) | 0 | No pure-algorithm gaps identified that are not already covered |
| Rust implementation (B) | 4 | Point-cloud ops, mesh processing, spatial indexes, world packaging |
| Inference integration (C) | 8 | Metric depth, single-image mesh, tracking, language-guided detection, Gaussian splatting, NeRF, appearance association, scale validation |
| Requires trained weights (D) | 2 | Metric3D, Depth Pro (research-only) |
| Requires substantial training (E) | 1 | VGGT-style multi-view geometry (large foundation model) |
| Not worth implementing (F) | 6 | AGPL/non-commercial, redundant, or no measurable gain |
| Already sufficiently implemented (G) | 15 | Core pipeline, WorldIR, WorldStore, Studio, etc. |

## 2. Detailed gap table

| gap_id | capability | current state | missing | classification | priority | proposed native implementation |
|---|---|---|---|---|---|---|
| GAP-01 | Native metric depth estimation | Relative depth only (Depth Anything V2 Small, MiDaS); Metric3D licence blocked | Metric depth with scale validation; surface normals; cross-view consistency | C | P0 | Implement Depth Anything V2 Small in Rust with quantisation; add metric alignment pipeline using COLMAP + depth scale; benchmark against DPT_Hybrid |
| GAP-02 | Single-image mesh reconstruction | Poisson reconstruction from COLMAP sparse/dense clouds only | Mesh from single image; UV unwrapping; material prediction | C | P1 | Implement encoder–decoder pipeline; integrate material prediction head; expose as perception subsystem capability |
| GAP-03 | Persistent object identity across frames | ByteTrack-style IoU association (test-only, not wired into API) | Frame-to-frame tracking; keyframe memory; persistent identity | C | P2 | Implement CoTracker3-inspired tracking in Rust; design keyframe memory system; integrate as local visual intelligence subsystem |
| GAP-04 | Language-guided object detection beyond fixed classes | Grounding DINO via transformers (already integrated) | Native Rust implementation; ONNX export; latency improvement | C | P3 | Implement native Grounding DINO in Rust with ONNX export; integrate into perception pipeline; benchmark inference latency |
| GAP-05 | Real-time Gaussian splatting rasterisation (CPU fallback) | gsplat integrated (GPU-only); graphdeco_3dgs not integrated | CPU fallback rasteriser; tiled rendering; memory scheduling | B | P5 | Implement tiled Gaussian rasteriser in Rust; add as renderer capability; benchmark against gsplat/CUDA |
| GAP-06 | NeRF-based novel view synthesis | Not integrated | NeRF training pipeline; Instant-NGP; view interpolation | C | P6 | Expose Instant-NGP training pipeline as optional stage; integrate as world generation subsystem |
| GAP-07 | Cross-view appearance-based association | DINOv2 embeddings integrated but unverified (no measured gain) | Verified appearance embeddings; association resolver integration | C | P5 | Implement DINOv2 embedding extraction in Rust; enable association resolver; benchmark inference latency and memory |
| GAP-08 | Metric scale validation and ground truth anchoring | All reconstructions relative; no metric claim possible | Metric alignment pipeline; ground truth anchoring; scale consistency checking | C | P6 | Add metric alignment pipeline using COLMAP + depth scale; integrate with quality report; add ground truth anchoring |
| GAP-09 | Native Rust port of bundle adjustment / pose optimisation | Pure-numpy BA in reconstruction/sfm/core_pipeline.py; COLMAP binary for production | Rust BA; essential matrix; triangulation; performance improvement | B | P7 | Profile and optimise essential matrix / triangulation / BA in Rust; integrate as pipeline stage; benchmark against numpy |
| GAP-10 | World partitioning / LOD generation for large scenes | Spatial tiles exist but no streaming viewer; no LOD generation | LOD generation; spatial culling; asynchronous loading; streaming viewer | B | P8 | Implement spatial tile engine in Rust; integrate with WorldStore and streaming pipeline; add LOD generation |
| GAP-11 | Native Rust port of point-cloud operations | Open3D integrated (outlier removal); TSDF/Poisson not integrated | TSDF integration; Poisson reconstruction; voxel operations; coordinate transforms | B | P3 | Implement voxel operations, TSDF integration, coordinate transforms in Rust; integrate with point-cloud fusion pipeline |
| GAP-12 | Native Rust port of mesh processing | trimesh integrated (mesh I/O); manifold booleans available but not used | Mesh simplification; decimation; compression; watertight checks | B | P4 | Implement mesh simplification, decimation, compression in Rust; integrate with meshing stage; add watertight checks |
| GAP-13 | Architectural topology reconstruction | Room layout estimation exists; no roof/opening/staircase detection | Roof geometry; opening detection; staircase reconstruction; architectural topology validation | C | P1 | Implement architectural topology reconstruction; integrate with layout stage; add validation rules |
| GAP-14 | Material understanding (roughness/metalness/normal) | Observed RGB separated from albedo; roughness/metalness left unknown | Roughness/metalness/normal reconstruction; inverse rendering without licensed model | C | P4 | Investigate inverse rendering without licensed model; design material reconstruction pipeline; integrate with material stage |
| GAP-15 | Local VLM inference | No VLM integrated | Small vision-language model; semantic reasoning; asset retrieval | D | P7 | Investigate local VLM options (licence, size, memory); design integration; benchmark inference latency |
| GAP-16 | Model quantisation and inference compilation | No quantisation; no ONNX/TensorRT conversion | Quantisation; ONNX export; TensorRT conversion; inference compilation | B | P6 | Implement quantisation pipeline; add ONNX export; benchmark accuracy before/after conversion |

## 3. Production integration gaps

| gap_id | module | status | issue |
|---|---|---|---|
| INT-01 | `engine/multiengine/admission_audit.py` | disconnected | test-only imports; zero production consumers |
| INT-02 | `world_ir/lift_integration.py` | disconnected | test-only imports; zero production consumers |
| INT-03 | `world_ir/plane_integration.py` | disconnected | test-only imports; zero production consumers |
| INT-04 | `worldstore/persistence_integration.py` | disconnected | test-only imports; zero production consumers |
| INT-05 | `world_ir/frame_validator.py` | disconnected (transitive) | used by test-only local_frame_preservation.py |
| INT-06 | `apps/api/job_pipeline_contract.py` | disconnected | function-based API, not router |
| INT-07 | `engine/multiengine/evidence_aggregator.py` | wired | wired into s09_perception.py (A2) |
| INT-08 | `engine/multiengine/admission_gate.py` | wired | imported by s06_depth.py (A2) |
| INT-09 | `engine/capability/toggle.py` | wired | stage_toggle_verdict in s03/s06/s09/s11 (A2) |
| INT-10 | `engine/multiengine/ensemble.py` | CLI-only | not wired into pipeline (P0-02) |

## 4. Licence gaps

| gap_id | model | licence status | issue |
|---|---|---|---|
| LIC-01 | VGGT (facebook/VGGT-1B) | cc-by-nc-4.0 | non-commercial; cannot be default in commercial product |
| LIC-02 | Depth Anything V2 Base/Large | cc-by-nc-4.0 | non-commercial; Small is Apache-2.0 |
| LIC-03 | InstantMesh | CC-BY-NC | non-commercial |
| LIC-04 | Stable Fast 3D | Stability AI Community License | community licence; review required |
| LIC-05 | Metric3D V2 | unknown | weights host returned HTTP 401 |
| LIC-06 | UniDepth V2 | unknown | weights not verified |
| LIC-07 | SAM 3D Objects | SAM License (gated) | gated; licence terms apply |
| LIC-08 | Hunyuan3D-2/2.1 | Tencent Hunyuan Community Licence | territory excludes EU/UK/South Korea |
| LIC-09 | VGGT-Small | apache-2.0 | commercial use possible |
| LIC-10 | Depth Anything V2 Small | apache-2.0 | commercial use possible |
| LIC-11 | Grounding DINO | apache-2.0 | commercial use possible |
| LIC-12 | SAM 2 | apache-2.0 | commercial use possible |

## 5. Hardware gaps

| gap_id | constraint | issue |
|---|---|---|
| HW-01 | GPU lock held | `~/.reality_engine/gpu.lock` (owner shres) blocks all GPU work |
| HW-02 | 6 GB VRAM ceiling | device_manager usable 5200 MB; ModelPool 5000 MB; admission reserves 512 MB VRAM |
| HW-03 | 16 GB RAM ceiling | device_manager usable 12000 MB; admission reserves 768 MB RAM |
| HW-04 | Tile threshold | 2M points; engine wave max_concurrent_engines=1 |
| HW-05 | Model residency | lazy loading, model residency management, tiled processing required |

## 6. Ground truth gaps

| gap_id | issue | impact |
|---|---|---|
| GT-01 | 0 measured rooms | no metric accuracy claim possible |
| GT-02 | No annotated data | all perception metrics blocked |
| GT-03 | Synthetic renders only | cannot validate real-world accuracy |
| GT-04 | COLMAP as sole reference | not independent ground truth; shape agreement only |