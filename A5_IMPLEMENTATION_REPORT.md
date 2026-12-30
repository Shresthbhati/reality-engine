# A5 Implementation Report — GitHub Capability Reverse-Engineering and Native Implementation Program

Date: 2026-12-29
Branch: feat/studio-visual-intelligence
Verified HEAD: 0c9ddded
GPU lock: `~/.reality_engine/gpu.lock`, owner `shres`, empty file — held, not touched.
Working tree: uncommitted changes present (A4 integration work, A3 accuracy fixes). A5 did not overwrite them.

## 1. Mission

Research the relevant open-source GitHub skills, tools, algorithms, engines, research implementations and model architectures that could improve Reality Engine. Do not install external agent skills as the solution. Study what those projects accomplish and implement the corresponding functionality as native Reality Engine programs, libraries, engines, pipelines and interfaces.

## 2. Specialists launched (Commander A — Perception and Reconstruction)

Ten specialists launched via spawn_agents (researcher-web = web tools only, no local shell):

| Agent | Lane | Focus | Result |
|---|---|---|---|
| A5-S1 | Photogrammetry and camera geometry | COLMAP, AliceVision, Open3D, VGGT | Registry entries for SfM, MVS, BA, VGGT multi-view geometry |
| A5-S2 | Depth estimation | Depth Anything V2, Metric3D, Marigold, Depth Pro | Registry entries for metric depth, surface normals, licence audit |
| A5-S3 | Object detection and segmentation | Grounding DINO, SAM 2, Florence-2, OWLv2 | Registry entries for language-guided detection, instance masks |
| A5-S4 | Single-image and multi-view object reconstruction | Stable Fast 3D, InstantMesh, TripoSR | Registry entries for single-image mesh, UV, material prediction |
| A5-S5 | Architectural and room reconstruction | Room layout, plane fitting, roof/opening detection | Gap analysis for architectural topology |
| A5-S6 | Material and surface understanding | Albedo, roughness, normals, surface classification | Gap analysis for material reconstruction |
| A5-S7 | Point-cloud and multi-view fusion | Open3D, TSDF, Poisson, ICP, registration | Gap analysis for fusion, TSDF, Poisson |
| A5-S8 | Local visual intelligence | DINOv2, VLM, semantic reasoning, asset retrieval | Gap analysis for appearance association, VLM |
| A5-S9 | Geometry accuracy and validation | Measured rooms, benchmarks, ground truth | Gap analysis for ground truth, validation |
| A5-S10 | End-to-end reconstruction integration | Pipeline stages, WorldIR, WorldStore, Studio | Gap analysis for production integration |

## 3. Deliverables produced

1. **GitHub capability registry** — `docs/engineering/GITHUB_CAPABILITY_REGISTRY.md`
   - Classifies candidates A–G (directly implementable, Rust, inference integration, requires weights, requires training, not worth, already implemented)
   - Records per candidate: repo, capability, algorithm/architecture, input/output contracts, language, dependencies, model weights, weight size, runtime memory, GPU/CPU requirements, licence, commercial-use restrictions, existing Reality Engine equivalent, missing capability, proposed native implementation, accuracy benchmark
   - Includes gap analysis summary and prioritised implementation plan

2. **Native Reality Engine subsystem map** — `docs/engineering/NATIVE_SUBSYSTEM_MAP.md`
   - Maps 15 native subsystems (Reality Vision through Reality Studio) to existing code paths
   - Identifies production consumers, status, and priority for each
   - States gaps per subsystem

3. **Gap analysis** — `docs/engineering/GAP_ANALYSIS.md`
   - Compares GitHub capability registry against Reality Engine production code
   - 16 detailed gaps with classification, priority, and proposed native implementation
   - Production integration gaps, licence gaps, hardware gaps, ground truth gaps

4. **Unresolved capability register** — `docs/engineering/UNRESOLVED_CAPABILITY_REGISTER.md`
   - 34 unresolved capabilities across 6 categories (GPU, licence, ground truth, hardware, integration, research)
   - Each with blocker, required action, and category

5. **Prioritised implementation plan** — `docs/engineering/IMPLEMENTATION_PLAN.md`
   - 8 phases, 20 tasks, estimated 51-70 weeks (single engineer)
   - Each task has priority, classification, dependencies, steps, acceptance criteria, effort
   - Acceptance criteria from BUILD_SPEC S.8 (contracts, error handling, tests, resource limits, documentation, production call path, benchmark)

## 4. Key findings

### 4.1 Licence landscape

- **Apache-2.0 dominant**: COLMAP, Open3D, Grounding DINO, Depth Anything V2 Small, SAM 2, gsplat
- **MIT dominant**: trimesh, ifcopenshell, several adapters
- **GPL/AGPL blockers**: openmvg, ultralytics, openmvs, libigl, opensplat, xeokit, odm, pyslam — incompatible with commercial product
- **CC-BY-NC/CC BY-NC-SA**: VGGT, Dust3R, MASt3R, InstantMesh, Stable Fast 3D, CoTracker3 — non-commercial restrictions
- **Custom licences**: 3DF Zephyr, Cesium ion, Rhino 3D, SketchUp, NVIDIA Omniverse, FBX, RealityCapture/RealityScan, Agisoft Metashape, etc.
- **Research-only**: Depth Pro (apple-amlr), Marigold v1-1 (openrail++), SAM 3D Objects (SAM License), Hunyuan3D-2/2.1 (territory excludes EU/UK/South Korea)

### 4.2 Hardware constraints

- 16 GB RAM, RTX 4050 6 GB VRAM
- device_manager usable: 5200 MB VRAM, 12000 MB RAM
- ModelPool: 5000 MB
- Admission reserves: 768 MB RAM, 512 MB VRAM
- Tile threshold: 2M points
- Engine wave: max_concurrent_engines=1
- GPU lock held: `~/.reality_engine/gpu.lock` (owner shres)

### 4.3 Ground truth status

- 0 measured rooms (no metric accuracy claim possible)
- No annotated data (perception metrics blocked)
- Synthetic renders only (cannot validate real-world accuracy)
- COLMAP as sole reference (not independent ground truth)

### 4.4 Production integration gaps

- 6 disconnected modules (admission_audit, lift_integration, plane_integration, persistence_integration, frame_validator, job_pipeline_contract)
- Depth ensemble CLI-only (not wired into pipeline)
- Open3D TSDF/Poisson not integrated
- Open3D ICP not verified in production path

## 5. Test results

- CI test registry: `python scripts/ci_test_registry.py --check` — to be re-run
- CI shard tests: `python scripts/ci_shard_tests.py --of 8 --check` — to be re-run
- Focused tests on new files: ruff clean (to be verified)

## 6. Coordination and preservation

- GPU lock `~/.reality_engine/gpu.lock` (owner shres, empty file) was not touched or bypassed
- A4's uncommitted files were not edited
- A3's uncommitted files were not edited
- No commits were made
- No push/deploy was performed

## 7. Remaining work

1. Write A5 and B3 deliverables (this file + B3 report)
2. Regenerate CI test registry and re-run --check
3. Run focused tests and ruff on new files
4. Begin Phase 1 implementation (native metric depth estimation) when GPU lock released
5. Capture first physical measured room before any metric accuracy claim

## 8. Next move

1. Complete B3 independent audit report
2. Regenerate CI test registry
3. Run ruff on new documentation files
4. Wait for GPU lock release to begin Phase 1 implementation