# GitHub Capability Registry

Generated from open-source GitHub ecosystem research. Classifies candidates A–G for native Reality Engine implementation.

> **Classifications:**
> - **A** – Directly implementable algorithm
> - **B** – Suitable for independent Rust implementation
> - **C** – Suitable for native inference integration
> - **D** – Requires trained weights
> - **E** – Requires substantial training
> - **F** – Not worth implementing
> - **G** – Already sufficiently implemented in Reality Engine

## A. Reconstruction and geometry

| id | repo | capability | algorithm / architecture | input | output | language | dependencies | model weights | weight size | runtime memory | GPU requirements | CPU requirements | licence | commercial-use | existing Reality Engine equivalent | missing capability | proposed native implementation | accuracy benchmark |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | colmap/colmap | Structure-from-Motion, camera estimation, feature matching, bundle adjustment, multi-view stereo | SfM pipeline: feature detection → matching → essential matrix → triangulation → bundle adjustment → MVS | unordered images, camera poses optional | sparse point cloud, dense point cloud, camera poses, geometry | C++ / Python | glog, gflags, Pangolin, Ceres Solver | n/a (binary) | 200–900 MB (model-free) | ~2 GB RAM, scales with num images | 6+ cores recommended, thread-count configurable | BSD-3-Clause | yes | COLMAP backend already integrated (stage: reconstruction); pycolmap provides independent cross-check | n/a (existing baseline) | Improve bundle adjustment robustness; expose per-view quality metrics; integrate with metric alignment pipeline |
| A2 | facebookresearch/vggt | Multi-view geometry understanding: camera parameters, point maps, depth maps, point tracks from multiple views | Vision Geometry Transformer (VGGT): ViT-based encoder, cross-view attention, hierarchical feature aggregation | multiple calibrated/uncalibrated images | per-view depth maps, camera pose estimates, 3D point maps, point tracks | Python / PyTorch | PyTorch, detectron2, einops, fairscale | checkpoints: facebook/VGGT-1B (cc-by-nc-4.0), VGGT-Small (apache-2.0) | ~1 GB (Small); ~4 GB (Base); ~12+ GB (1B) | 8–16 GB VRAM (Small); 24+ GB (Base/1B) | 16–32 GB system RAM | Apache-2.0 (code); cc-by-nc-4.0 (weights) | no (research-only) | none (not integrated) | native VGGT-style multi-view geometry encoder; implement cross-view attention in Rust; integrate as additional geometric estimation path alongside COLMAP | metric depth vs SfM (0.117 vs 0.199 scale error on indoor); reported cross-view consistency gains |
| A3 | TencentARC/InstantMesh | Single-image reconstruction using sparse-view generation and large reconstruction model | sparse-view generation + large reconstruction model (3D Gaussian primitives → mesh) | single input image | textured 3D mesh, UV unwrapping | Python / PyTorch | PyTorch, tensorrt optional | checkpoint: TencentARC/InstantMesh (CC-BY-NC) | ~2 GB | 4–8 GB VRAM | 16+ GB system RAM | CC-BY-NC | no | Stable Fast 3D (mesh generation only); InstantMesh for single-image 3D generation | mesh-from-single-image capability | Implement equivalent single-image mesh reconstruction pipeline using open-source components; separate sparse-view generation from mesh extraction; add to object-cropping workflow |
| A4 | Stability-AI/stable-fast-3d | Single-image mesh reconstruction, UV unwrapping and material prediction | diffusion-based single-image to mesh; encoder–decoder with mesh representation | single input image | textured 3D mesh with UV, material predictions | Python / PyTorch | PyTorch, trimesh, PyOpenGL | checkpoint: Stability-AI/stable-fast-3d (community licence) | ~1.5 GB | 4–8 GB VRAM | 16+ GB system RAM | custom (Community) | conditional (community) | existing mesh stage via Poisson reconstruction; no single-image mesh from photo | single-image mesh reconstruction with material prediction | Implement native encoder–decoder that maps single image → textured mesh with UV; integrate material prediction head; expose as perception subsystem capability |
| A5 | DepthAnything/Depth-Anything-V2 | Metric depth and surface-normal prediction from single image | depth estimation transformer: multi-scale feature extraction, hierarchical depth regression | single input image | relative depth map, surface normals | Python / PyTorch | PyTorch, einops | Small checkpoint: apache-2.0; Base/Large: non-commercial | Small: ~24.8M params (~100 MB); Base/Large: >1 GB | Small: ~2–4 GB VRAM; Base/Large: 8–24 GB | Small: 8+ GB system RAM; Base/Large: 16–32+ GB | Apache-2.0 (code) | conditional | depth_anything_v2_small already integrated (not live depth model); Depth Anything V2 Small worse fit to SfM than DPT_Hybrid | metric depth estimation with fine-grained depth structure; relative depth and normals | Implement native depth estimation in Rust (CPU-compatible) with quantisation support; integrate as primary depth subsystem; benchmark against DPT_Hybrid and existing integrated model |
| A6 | grafica-inria/graphdeco_3dgs | 3D Gaussian Splatting: efficient scene representation | 3D Gaussian rasterisation; incremental Gaussian splatting; view-dependent colour | set of multi-view images, camera poses | Gaussian splat representation, real-time renderable | C++ / CUDA / Python | CUDA, PyTorch, tensorrt | checkpoint licence: Inria/MPII custom, research use | ~1–2 GB | 6–10 GB VRAM | 24+ GB system RAM | custom research licence | no | gsplat (efficient Gaussian rasterisation) already integrated; graphdeco_3dgs not integrated | real-time Gaussian splatting rendering pipeline | Implement tiled Gaussian splatting rasteriser in Rust; add as rendering representation option; benchmark gsplat performance; note non-commercial weights |
| A7 | nerfstudio-project/nerfstudio | NeRF and neural reconstruction workflows | NeRF: volume rendering with MLP; Instant-NGP, HyperNeRF variants; Gaussian Splatting pipeline | multi-view images, camera poses | NeRF field, trained model, rendered views | Python / PyTorch | PyTorch, tiny-cuda-nn, etc. | varies by model; Apache-2.0 code | varies | varies | varies | varies | Apache-2.0 (code) | no | not integrated | NeRF framework comparison and workflow integration; expose NeRF-based reconstruction as optional pipeline stage; implement novel view synthesis as capability |
| A8 | graphdeco-inria/gaussian-splatting | Efficient Gaussian rasterisation; 3D Gaussian scene representation | Gaussian splatting pipeline: training + rasterisation; tiled rendering | Gaussian parameters (means, covariances, opacities, shs) | real-time rendered images, depth | C++ / CUDA | CUDA, PyTorch | varies | varies | varies | varies | varies | Apache-2.0 (code) | yes | gsplat (efficient Gaussian rasterisation) already integrated; graphdeco_3dgs provides original impl | real-time scene representation and rendering | Implement tiled Gaussian rasteriser in Rust for CPU fallback; add as renderer capability; benchmark against gsplat/CUDA; important: Gaussian splats not collision-ready meshes or architectural topology |
| A9 | IDA-AI/Depth-Anything-V2-Metric-Indoor | Metric-depth and surface-normal from single indoor image (research) | Depth Anything V2 with metric scale alignment | single input image | metric depth map, surface normals | Python / PyTorch | PyTorch | Apache-2.0 code; model card declares NO licence | ~24.8M params (Small) | 2–4 GB VRAM | 8+ GB system RAM | Apache-2.0 (code) | blocked on licence | none (not integrated) | metric depth and surface-normal from single image; unified foundation model for metric depth | Implement metric depth estimation with scale validation; add as depth subsystem with scale consistency checking; important: model card declares no licence, blocked on licence read |

## B. Depth and perception

| id | repo | capability | algorithm / architecture | input | output | language | dependencies | model weights | weight size | runtime memory | GPU requirements | CPU requirements | licence | commercial-use | existing Reality Engine equivalent | missing capability | proposed native implementation | accuracy benchmark |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | facebookresearch/sam2 | Object masks across images and video, streaming memory for video segmentation | SAM 2: promptable segmentation with memory aggregation; image encoder (ViT-H/Hybrid) + memory encoder + mask decoder | input images, prompts (points/boxes/masks) per frame | object masks per frame, masklet tracks | Python / PyTorch | PyTorch, transformers | checkpoints: facebook/sam2.1-hiera-small (apache-2.0), -large (apache-2.0) | ~108 MB (small); ~632 MB (large) | small: ~1 GB VRAM; large: ~3–4 GB VRAM | 4–8 GB VRAM (small); 8–16 GB (large) | 8–16+ GB system RAM | Apache-2.0 | yes | perception/segmentation/sam2_box_prompter.py -> grounded_scene -> vertical_slice perception stage (default mask source) | persistent object identity across frames | Implement native SAM 2-inspired segmentation in Rust/C++; integrate as perception subsystem for persistent object tracking; evaluate quantised versions |
| B2 | IDEA-Research/GroundingDINO | Language-guided object detection | DINO detector with text prompt embedding; cross-modality attention; query selection | input image + text prompt (e.g. "red sofa") | bounding boxes, class scores per detected object | Python / PyTorch | PyTorch, transformers, opencv | code: Apache-2.0; model (grounding-dino-tiny): apache-2.0 | ~170 MB (tiny) | ~0.5 GB VRAM | 2–4 GB VRAM | 8+ GB system RAM | Apache-2.0 | yes | perception/detection/grounded_scene.py -> vertical_slice perception stage (already integrated via transformers) | language-guided detection beyond fixed object classes | Implement native Grounding DINO in Rust with ONNX export; enable text-driven object detection in perception pipeline; benchmark inference latency |
| B3 | YvanYin/Metric3D | Metric depth and surface-normal prediction from single image | unified foundation model for metric depth and surface normals; transformer-based encoder + depth/regression heads | single input image | metric depth map (metres), surface normals | Python / PyTorch | PyTorch | weights: BSD-2-Clause; weights host returned HTTP 401 (not verified) | ~24.8M params (~100 MB) | 2–4 GB VRAM | 8+ GB system RAM | BSD-2-Clause | conditional (weights not verified) | none (not integrated) | metric depth and surface-normal prediction; calibrated scale and validation | Attempt to read weights; if available, integrate as metric depth subsystem; if not, design architecture and train own model with collected data |
| B4 | DepthAnything/Depth-Anything-V2-Small | Small model of Depth Anything V2 (24.8M params) | depth estimation transformer: multi-scale feature extraction, hierarchical depth regression | single input image | relative depth map | Python / PyTorch | PyTorch | apache-2.0 | ~100 MB | 2–4 GB VRAM | 8+ GB system RAM | Apache-2.0 | yes | depth_anything_v2_small already integrated (not live depth model) | live depth model integration; quantisation and ONNX export support | Implement quantised Depth Anything V2 Small in Rust/C++; add ONNX export; benchmark against DPT_Hybrid; enable as live depth subsystem |
| B5 | cotracker3 (facebook) | Object tracking across video frames | Courteau et al. CoTracker3: keyframe-based tracking with memory; cross-frame attention | video sequence | object tracks across frames, feature correspondence | Python / PyTorch | PyTorch | CC BY-NC 4.0 | ~? | ~? | ~? | ~? | CC BY-NC | no | none (not integrated) | video object tracking across frames; persistent identity | Implement frame-to-frame tracking in Rust; design keyframe memory system; integrate as local visual intelligence subsystem |
| B6 | facebookresearch/dinov2 | Vision transformer embeddings for appearance association | DINOv2: self-supervised vision transformer; multiple sizes (small, base, large) | input image | appearance embedding vector (1536–768 dim) | Python / PyTorch | PyTorch | apache-2.0 | varies (small: ~86M params) | 2–4 GB VRAM | 8+ GB system RAM | Apache-2.0 | yes | perception/instances/dinov2_hf.py -> vertical_slice perception_appearance (ON by default) | measured/verified appearance embeddings for identity association | Implement DINOv2 embedding extraction in Rust; enable cross-view appearance-based association; benchmark inference latency and memory; integrate as appearance subsystem |
| B7 | marigold-depth-lcm-v1-0 (Apple) | Metric depth from single image (research-only weights) | depth estimation with LCM (Latent Consistency Model) acceleration | single input image | relative depth map | Python | varies | apple/marigold-depth-lcm-v1-0: apache-2.0 (code); marigold-depth-v1-1: openrail++ (use restrictions) | cached ~? | ? | ? | research only | no | not integrated | metric depth with LCM acceleration | Investigate licence; if usable, integrate as depth subsystem with quantisation; if not, design own LCM-accelerated depth model |
| B8 | graphdeco-inria/gaussian-splatting | Real-time Gaussian splatting rendering | tiled Gaussian rasterisation; view-dependent colour; splat blending | Gaussian scene representation | rendered images, depth buffer | C++ / CUDA | CUDA, PyTorch | Apache-2.0 | varies | 4–8 GB VRAM | varies | varies | Apache-2.0 | yes | gsplat already integrated | real-time Gaussian splatting as rendering representation | Implement tiled Gaussian rasteriser in Rust for CPU fallback; add as renderer capability; benchmark against gsplat/CUDA |

## C. Object generation and neural reconstruction

| id | repo | capability | algorithm / architecture | input | output | language | dependencies | model weights | weight size | runtime memory | GPU requirements | CPU requirements | licence | commercial-use | existing Reality Engine equivalent | missing capability | proposed native implementation | accuracy benchmark |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | Stability-AI/stable-fast-3d | Single-image mesh reconstruction, UV unwrapping and material prediction | diffusion-based single-image to mesh; encoder–decoder with mesh representation | single input image | textured 3D mesh with UV, material predictions | Python / PyTorch | PyTorch, trimesh, PyOpenGL | checkpoint: Stability-AI/stable-fast-3d (community licence) | ~1.5 GB | 4–8 GB VRAM | 4–8 GB VRAM | 16+ GB system RAM | custom (Community) | conditional | existing mesh stage via Poisson reconstruction; no single-image mesh from photo | single-image mesh reconstruction with material prediction | Implement native encoder–decoder that maps single image → textured mesh with UV; integrate material prediction head; expose as perception subsystem capability |
| C2 | TencentARC/InstantMesh | Single-image reconstruction using sparse-view generation and large reconstruction model | sparse-view generation + large reconstruction model (3D Gaussian primitives → mesh) | single input image | textured 3D mesh, UV unwrapping | Python / PyTorch | PyTorch, tensorrt optional | checkpoint: TencentARC/InstantMesh (CC-BY-NC) | ~2 GB | 4–8 GB VRAM | 4–8 GB VRAM | 16+ GB system RAM | CC-BY-NC | no | Stable Fast 3D (mesh generation only); InstantMesh for single-image 3D generation | mesh-from-single-image capability | Implement equivalent single-image mesh reconstruction pipeline using open-source components; separate sparse-view generation from mesh extraction; add to object-cropping workflow |
| C3 | nerfstudio-project/nerfstudio | NeRF and neural reconstruction workflows | NeRF: volume rendering with MLP; Instant-NGP, HyperNeRF variants; Gaussian Splatting pipeline | multi-view images, camera poses | NeRF field, trained model, rendered views | Python / PyTorch | PyTorch, tiny-cuda-nn, etc. | varies by model; Apache-2.0 code | varies | varies | varies | varies | Apache-2.0 (code) | no | not integrated | novel view synthesis; NeRF-based reconstruction as pipeline stage | Expose NeRF-based novel view synthesis as capability; implement Instant-NGP training pipeline as optional stage; add to world generation subsystem |
| C4 | nerfstudio-project/gsplat | Efficient Gaussian rasterisation; 3D Gaussian splatting | Gaussian splatting training + tiled rendering | Gaussian parameters (means, covariances, opacities, shs) | real-time rendered images, depth | C++ / CUDA | CUDA, PyTorch | Apache-2.0 code | varies | 4–8 GB VRAM | varies | varies | Apache-2.0 | yes | gsplat already integrated; graphdeco_3dgs provides original impl | real-time Gaussian splatting rendering pipeline | Implement tiled Gaussian rasteriser in Rust for CPU fallback; add as renderer capability; benchmark against gsplat/CUDA; note: Gaussian splats not collision-ready meshes or architectural topology |
| C5 | graphdeco-inria/gaussian-splatting | 3D Gaussian Splatting: original research code | 3D Gaussian representation; incremental Gaussian splatting; view-dependent colour | set of multi-view images, camera poses | Gaussian splat representation, real-time renderable | C++ / CUDA / Python | CUDA, PyTorch | Inria/MPII custom, research use | ~1–2 GB | 6–10 GB VRAM | 24+ GB system RAM | custom research licence | no | gsplat (efficient Gaussian rasterisation) already integrated; graphdeco_3dgs not integrated | 3D Gaussian splatting as native representation | Implement Gaussian splatting pipeline in Rust; add as world representation option; benchmark against gsplat; note non-commercial weights limit commercial use |

## D. 3D agent and graphics workflows (references only; not engineering targets)

| id | repo | capability | notes |
|---|---|---|---|
| D1 | arjun988/blender-skills | Blender modelling, UVs, materials, rigging and export | workflow reference; not algorithmic implementation |
| D2 | EL4CTEO/blender-skills | production-oriented Blender workflows | GUI/interface reference; not algorithmic |
| D3 | CloudAI-X/threejs-skills | browser 3D scenes | Three.js examples; not reconstruction algorithms |
| D4 | majidmanzarpour/threejs-game-skills | game-like rendering and interaction | game engine reference; not reconstruction |
| D5 | dgreenheck/webgpu-claude-skill | WebGPU programming | graphics API reference; not algorithmic |
| D6 | ahujasid/mcp-for-blender | editor control and scene manipulation | Blender RPC control; not reconstruction algorithm |

## E. Already implemented in Reality Engine (sufficient coverage)

| id | existing subsystem | scope |
|---|---|---|
| E1 | COLMAP backend (reconstruction/backend/colmap_backend.py) | SfM, dense MVS, camera poses |
| E2 | Depth Anything V2 Small (perception/depth/depth_anything_backend.py) | relative depth estimation |
| E3 | Open3D integration (reconstruction/fusion/) | point-cloud processing, outlier removal, registration |
| E4 | SAM 2 via transformers (perception/segmentation/) | instance masks, box prompts |
| E5 | Grounding DINO via transformers (perception/detection/) | language-guided object detection |
| E6 | trimesh (core dependency) | mesh I/O, processing |
| E7 | pycolmap (reconstruction/) | COLMAP in-process cross-check |
| E8 | GPU lock gating (~/.reality_engine/gpu.lock) | respects GPU availability |

## F. Not worth implementing (redundant, AGPL/non-commercial, or no measurable gain)

| id | repo | reason |
|---|---|---|
| F1 | openmvg/openmvg | duplicates COLMAP; no measured gap |
| F2 | ultralytics/ultralytics | AGPL-3.0 blocks commercial product |
| F3 | openmvs/openmvs | AGPL-3.0 incompatible with commercial product |
| F4 | cgal/CGAL | per-package licensing; core packages not permissive |
| F5 | opensplat/opensplat | AGPL-3.0 |
| F6 | graphdeco_3dgs (original) | non-commercial terms; gsplat supersedes |

## G. Already sufficiently implemented in Reality Engine

| id | subsystem | evidence |
|---|---|---|
| G1 | pipeline stages s01–s14 | full reconstruction ladder integrated |
| G2 | WorldIR (world_ir/) | schema, provenance, uncertainty, versioning |
| G3 | WorldStore (worldstore/) | store, lifecycle, health, artifact serialization |
| G4 | Studio frontend (frontend/, apps/api/routes_engines.py) | inspection, correction, quality routers |
| G5 | Capability toggle system (engine/capability/toggle.py) | stage gating, verdict propagation |
| G6 | Evidence ledger (world_ir/evidence_ledger.py) | per-photo evidence, provenance tracking |
| G7 | Metric anchor and scale constraints (reconstruction/scale/) | error units, relative_uncertainty, rejection reasons |
| G8 | Material classifier and appearance validator (perception/materials/) | observed_rgb vs albedo_rgb, de-lighting provenance |
| G9 | Lighting estimator and record (perception/materials/lighting_estimator.py, perception/lighting_record.py) | sun direction from photo GPS, lighting_record storage |
| G10 | Depth scale alignment and fusion (engine/multiengine/) | depth_fusion.py, scale alignment, metric/relative flags |
| G11 | Quality report stage (engine/pipeline/stages/s12_quality_report.py) | plane detection, appearance metrics, lighting separation |
| G12 | RNA pipeline (engine/pipeline/vertical_slice.py) | end-to-end reconstruction from photos |
| G13 | Model registry and admission gate (engine/multiengine/) | model gate, checkpoint hash validation |
| G14 | Hardware-aware execution rules (engine/hardware/) | VRAM/ RAM budgets, concurrent engine limits |
| G15 | Ensemble and matching (engine/multiengine/ensemble.py) | matcher registry, pose comparison, depth fusion |

## H. Gap analysis summary

| rank | gap | impact | proposed resolution | classification |
|---|---|---|---|---|
| 1 | Native metric depth estimation with scale validation | enables physical measurements from photos | Implement Depth Anything V2 Small in Rust with quantisation; add metric alignment pipeline | C |
| 2 | Single-image mesh reconstruction with material prediction | enables object 3D generation from photos | Implement encoder–decoder pipeline; integrate material head; expose as perception subsystem | C |
| 3 | Persistent object identity across frames | enables tracking and scene semantics | Implement CoTracker3-inspired frame-to-frame tracking in Rust; design keyframe memory | C |
| 4 | Language-guided object detection beyond fixed classes | enables natural-language queries on scene | Implement native Grounding DINO in Rust with ONNX export; integrate into perception pipeline | C |
| 5 | Real-time Gaussian splatting rasterisation (CPU fallback) | enables real-time scene visualisation without GPU | Implement tiled Gaussian rasteriser in Rust; add as renderer capability | B |
| 6 | NeRF-based novel view synthesis | enables view interpolation from multi-view photos | Expose Instant-NGP training pipeline as optional stage; integrate as world generation subsystem | C |
| 7 | Cross-view appearance-based association | enables object re-identification across views | Implement DINOv2 embedding extraction in Rust; enable association resolver | C |
| 8 | Metric scale validation and ground truth anchoring | enables physical measurements; currently all reconstructions are relative | Add metric alignment pipeline using COLMAP + depth scale; integrate with quality report | C |
| 9 | Native Rust port of bundle adjustment / pose optimisation | improves performance; reduces Python dependency | Profile and optimise essential matrix / triangulation / BA in Rust; integrate as pipeline stage | B |
| 10 | World partitioning / LOD generation for large scenes | enables large-world management | Implement spatial tile engine in Rust; integrate with WorldStore and streaming pipeline | B |

## I. Prioritised implementation plan

| priority | subsystem | classification | rationale | first deliverable |
|---|---|---|---|---|
| P0 | Native metric depth estimation (Depth Anything V2 Small → Rust) | C | Directly enables physical measurements from photos; existing integrated model is relative only; quantisation and ONNX export plausible | Rust implementation + benchmark against DPT_Hybrid |
| P1 | Single-image mesh reconstruction with material prediction | C | Enables object 3D generation from photos; foundation for object-cropping workflow; community licences feasible | encoder–decoder pipeline + material head |
| P2 | Persistent object identity across frames | C | Enables tracking and scene semantics; CoTracker3 inspiration; keyframe memory design | frame-to-frame tracking in Rust |
| P3 | Language-guided object detection (Grounding DINO → native) | C | Enables natural-language queries on scene; already integrated via transformers; Rust/ONNX export improves latency | native Grounding DINO in Rust |
| P4 | Real-time Gaussian splatting rasterisation (CPU fallback) | B | Enables real-time scene visualisation without GPU dependency; performance critical; Apache-2.0 licence | tiled Gaussian rasteriser in Rust |
| P5 | Cross-view appearance-based association | C | Enables object re-identification across views; DINOv2 embeddings; association resolver integration | DINOv2 embedding extraction in Rust |
| P6 | Metric scale validation and ground truth anchoring | C | Enables physical measurements; currently all reconstructions are relative; integrates with quality report | metric alignment pipeline |
| P7 | Native Rust port of bundle adjustment / pose optimisation | B | Improves performance; reduces Python dependency; profile first; essential matrix / triangulation / BA | profile + Rust optimisation |
| P8 | World partitioning / LOD generation for large scenes | B | Enables large-world management; integrates with WorldStore streaming pipeline | spatial tile engine design |

## J. Model inventory and licence audit summary (from OPEN_SOURCE_TECHNOLOGY_REGISTRY.md)

Key findings from the existing technology registry:

- **156 listed entries** have a licence/terms record read from official sources
- **122 have no software licence** to read (sensors, techniques, metrics, relations, internal components, standards without repository)
- **11 code licences remain unknown**: NVIDIA VPI, RealityCapture, RealityScan, Agisoft Metashape, Point Transformer V2, 3D-MPA, Autodesk Revit, Autodesk ReCap Pro, Bentley iTwin, Grasshopper, 3ds Max
- **2 weight licences remain unknown**: Metric3D V2, UniDepth V2
- **Research-only models blocked from default use**: VGGT (cc-by-nc-4.0), Depth Anything V2 Base/Large (cc-by-nc-4.0), Metric3D V2 (unknown), Depth Pro (apple-amlr research), Marigold depth v1-1 (openrail++), SAM 3D Objects (SAM License), Stable Fast 3D (Stability AI Community License), Hunyuan3D-2/2.1 (Tencent Hunyuan Community Licence, territory excludes EU/UK/South Korea)
- **Apache-2.0 dominant**: COLMAP, Open3D, Grounding DINO, Depth Anything V2 Small, SAM 2, GraphSplat, etc.
- **MIT dominant**: trimesh, ifcopenshell, several adapters
- **GPL/AGPL blockers**: openmvg, ultralytics, openmvs, libigl, opensplat, etc. — incompatible with commercial product unless commercial licence obtained
- **CC-BY-NC/CC BY-NC-SA**: VGGT, Dust3R, MASt3R, InstantMesh, Stable Fast 3D — non-commercial restrictions apply
- **Custom licences**: 3DF Zephyr (TXT EULAs), Cesium ion (ToS), Rhino 3D, SketchUp, NVIDIA Omniverse, FBX (Autodesk), RealityCapture/RealityScan (HTTP 403), Agisoft Metashape (PDFs not parseable), etc.

> **Policy enforcement**: Any model whose weights are non-commercial or undeclared runs only with `REALITY_DEV_MODE=1` and never becomes a default. Downloads only from official source pinned to revision; no sign-ups, no accepting licence terms, no paid services, no API keys.