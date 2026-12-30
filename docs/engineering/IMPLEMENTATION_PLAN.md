# Prioritised Implementation Plan

## Objective

Build Reality Engine's native capability ecosystem by studying open-source GitHub projects and implementing capabilities natively, rather than depending on external agent skills.

## Priority order (from user's BUILD_SPEC S.9)

1. Improve actual reconstruction quality.
2. Improve depth and object placement.
3. Improve room and architectural geometry.
4. Improve material understanding.
5. Optimise expensive operations.
6. Prepare compiled large-world runtime data.
7. Improve rendering and traversal.

## Phase 0: Immediate (CPU-only, no GPU required)

### P0-1: GitHub Capability Registry (DONE)
- File: `docs/engineering/GITHUB_CAPABILITY_REGISTRY.md`
- Status: complete

### P0-2: Native Subsystem Map (DONE)
- File: `docs/engineering/NATIVE_SUBSYSTEM_MAP.md`
- Status: complete

### P0-3: Gap Analysis (DONE)
- File: `docs/engineering/GAP_ANALYSIS.md`
- Status: complete

### P0-4: Unresolved Capability Register (DONE)
- File: `docs/engineering/UNRESOLVED_CAPABILITY_REGISTER.md`
- Status: complete

### P0-5: Implementation Plan (DONE)
- File: `docs/engineering/IMPLEMENTATION_PLAN.md`
- Status: complete (this file)

### P0-6: A5 and B3 Deliverables
- Files: `A5_IMPLEMENTATION_REPORT.md`, `B3_INDEPENDENT_AUDIT_REPORT.md`, etc.
- Status: pending

### P0-7: CI Test Registry Regeneration
- Command: `python scripts/ci_test_registry.py` then `--check`
- Status: pending

## Phase 1: Reconstruction quality (P0-P1)

### Task 1.1: Native metric depth estimation
- **Priority:** P0
- **Classification:** C (inference integration)
- **Dependencies:** GPU lock release, weight licence verification
- **Steps:**
  1. Verify Depth Anything V2 Small licence (apache-2.0) — already confirmed
  2. Implement Depth Anything V2 Small in Rust with quantisation
  3. Add metric alignment pipeline using COLMAP + depth scale
  4. Benchmark against DPT_Hybrid on South Building photos
  5. Integrate as live depth model (currently not live)
- **Acceptance:** metric depth map with scale consistency < 0.05 on held-out points
- **Effort:** 2-3 weeks

### Task 1.2: Single-image mesh reconstruction with material prediction
- **Priority:** P1
- **Classification:** C (inference integration)
- **Dependencies:** GPU lock release, licence verification (Stable Fast 3D community, InstantMesh CC-BY-NC)
- **Steps:**
  1. Review Stable Fast 3D community licence terms
  2. Implement encoder–decoder pipeline (image → mesh)
  3. Integrate material prediction head
  4. Add UV unwrapping
  5. Expose as perception subsystem capability
  6. Benchmark on South Building object crops
- **Acceptance:** mesh from single photo with textured UV, material predictions
- **Effort:** 3-4 weeks

### Task 1.3: Architectural topology reconstruction
- **Priority:** P1
- **Classification:** C (inference integration)
- **Dependencies:** measured room ground truth (0/6)
- **Steps:**
  1. Implement roof geometry detection
  2. Implement opening detection (doors, windows)
  3. Implement staircase reconstruction
  4. Add architectural topology validation
  5. Integrate with layout stage
- **Acceptance:** room layout with walls, floors, roofs, openings on measured rooms
- **Effort:** 3-4 weeks

## Phase 2: Depth and object placement (P2-P3)

### Task 2.1: Persistent object identity across frames
- **Priority:** P2
- **Classification:** C (inference integration)
- **Dependencies:** CoTracker3 licence (CC BY-NC 4.0) or independent training
- **Steps:**
  1. Implement frame-to-frame tracking in Rust
  2. Design keyframe memory system
  3. Integrate with perception pipeline
  4. Benchmark on video sequences
- **Acceptance:** object tracks persist across frames with identity
- **Effort:** 2-3 weeks

### Task 2.2: Cross-view appearance-based association
- **Priority:** P2 (grouped with P5 in gap analysis)
- **Classification:** C (inference integration)
- **Dependencies:** DINOv2 licence (apache-2.0) — already confirmed
- **Steps:**
  1. Implement DINOv2 embedding extraction in Rust
  2. Enable association resolver with appearance embeddings
  3. Benchmark inference latency and memory
  4. Verify measured gain on 10-photo room
- **Acceptance:** reduced duplicate-entity rate; verified gain on annotated data
- **Effort:** 2 weeks

### Task 2.3: Language-guided object detection (native)
- **Priority:** P3
- **Classification:** C (inference integration)
- **Dependencies:** Grounding DINO licence (apache-2.0) — already confirmed
- **Steps:**
  1. Implement native Grounding DINO in Rust
  2. Add ONNX export support
  3. Integrate into perception pipeline
  4. Benchmark inference latency vs transformers
- **Acceptance:** detection latency < 200ms per image on CPU
- **Effort:** 3-4 weeks

## Phase 3: Room and architectural geometry (P3-P4)

### Task 3.1: TSDF integration and Poisson reconstruction
- **Priority:** P3
- **Classification:** B (Rust implementation)
- **Dependencies:** Open3D licence (MIT) — already confirmed
- **Steps:**
  1. Integrate Open3D TSDF into meshing stage
  2. Integrate Open3D Poisson reconstruction
  3. Benchmark against COLMAP Poisson
  4. Add as mesh reconstruction option
- **Acceptance:** watertight mesh from point cloud with < 5% surface error
- **Effort:** 2-3 weeks

### Task 3.2: Material understanding (roughness/metalness/normal)
- **Priority:** P4
- **Classification:** C (inference integration)
- **Dependencies:** inverse rendering model (none licensed)
- **Steps:**
  1. Investigate inverse rendering without licensed model
  2. Design material reconstruction pipeline
  3. Integrate with material stage
  4. Add roughness/metalness/normal estimation
- **Acceptance:** material properties estimated with uncertainty bounds
- **Effort:** 4-6 weeks

## Phase 4: Material understanding (P4-P5)

### Task 4.1: Real-time Gaussian splatting (CPU fallback)
- **Priority:** P5
- **Classification:** B (Rust implementation)
- **Dependencies:** gsplat licence (apache-2.0) — already confirmed
- **Steps:**
  1. Implement tiled Gaussian rasteriser in Rust
  2. Add as renderer capability
  3. Benchmark against gsplat/CUDA
  4. Implement LOD and culling
- **Acceptance:** real-time rendering at 30fps on CPU for small scenes
- **Effort:** 4-6 weeks

### Task 4.2: NeRF-based novel view synthesis
- **Priority:** P6
- **Classification:** C (inference integration)
- **Dependencies:** Instant-NGP (licence varies)
- **Steps:**
  1. Expose Instant-NGP training pipeline as optional stage
  2. Integrate as world generation subsystem
  3. Add view interpolation capability
  4. Benchmark on South Building photos
- **Acceptance:** novel view synthesis with < 0.1 SSIM error
- **Effort:** 4-6 weeks

## Phase 5: Optimise expensive operations (P6-P7)

### Task 5.1: Native Rust port of bundle adjustment / pose optimisation
- **Priority:** P7
- **Classification:** B (Rust implementation)
- **Dependencies:** profiling data
- **Steps:**
  1. Profile essential matrix / triangulation / BA
  2. Implement in Rust
  3. Integrate as pipeline stage
  4. Benchmark against numpy
- **Acceptance:** 2x speedup on bundle adjustment
- **Effort:** 3-4 weeks

### Task 5.2: Model quantisation and inference compilation
- **Priority:** P6 (grouped)
- **Classification:** B (Rust implementation)
- **Dependencies:** ONNX export support
- **Steps:**
  1. Implement quantisation pipeline
  2. Add ONNX export
  3. Benchmark accuracy before/after conversion
  4. Integrate into model management
- **Acceptance:** quantised model within 2% accuracy of original
- **Effort:** 2-3 weeks

## Phase 6: Large-world runtime data (P8)

### Task 6.1: World partitioning / LOD generation
- **Priority:** P8
- **Classification:** B (Rust implementation)
- **Dependencies:** spatial tile engine
- **Steps:**
  1. Implement spatial tile engine in Rust
  2. Integrate with WorldStore
  3. Add LOD generation
  4. Add streaming pipeline
- **Acceptance:** large scene streamed with < 100ms tile load
- **Effort:** 4-6 weeks

### Task 6.2: Local VLM inference
- **Priority:** P7
- **Classification:** D (requires weights)
- **Dependencies:** VLM selection, licence verification
- **Steps:**
  1. Investigate local VLM options (licence, size, memory)
  2. Select model (apache-2.0 or permissive)
  3. Design integration
  4. Benchmark inference latency
- **Acceptance:** VLM inference < 500ms on CPU for single image
- **Effort:** 3-4 weeks

## Phase 7: Rendering and traversal (P7-P8)

### Task 7.1: PBR material rendering
- **Priority:** P4 (grouped)
- **Classification:** C (inference integration)
- **Dependencies:** material understanding (Task 3.2)
- **Steps:**
  1. Implement PBR material rendering
  2. Add lighting simulation
  3. Add visibility culling
  4. Integrate with Studio
- **Acceptance:** PBR rendering with reconstructed materials
- **Effort:** 3-4 weeks

### Task 7.2: Physics simulation
- **Priority:** P7 (deferred)
- **Classification:** E (requires training)
- **Dependencies:** reconstruction trustworthy first
- **Steps:**
  1. Design collision system
  2. Implement rigid body dynamics
  3. Add character movement
  4. Integrate with world
- **Acceptance:** basic physics simulation in reconstructed world
- **Effort:** 6-8 weeks

## Phase 8: Studio enhancement (P4)

### Task 8.1: 3D measurement tools
- **Priority:** P4
- **Classification:** C (inference integration)
- **Dependencies:** metric depth (Task 1.1)
- **Steps:**
  1. Implement 3D measurement tools
  2. Add visual debugging
  3. Add scene correction workflows
  4. Integrate with Studio
- **Acceptance:** measurement tools in Studio with metric accuracy
- **Effort:** 3-4 weeks

## Summary

| phase | tasks | total effort (weeks) | priority |
|---|---|---|---|
| 0 | 7 (documentation) | 1 | immediate |
| 1 | 3 | 8-11 | P0-P1 |
| 2 | 3 | 7-9 | P2-P3 |
| 3 | 2 | 6-9 | P3-P4 |
| 4 | 2 | 8-12 | P4-P5 |
| 5 | 2 | 5-7 | P6-P7 |
| 6 | 2 | 7-10 | P7-P8 |
| 7 | 1 | 6-8 | P7 |
| 8 | 1 | 3-4 | P4 |

**Total estimated effort:** 51-70 weeks (single engineer); can be parallelised with multiple engineers.

## Acceptance criteria (from BUILD_SPEC S.8)

Every new subsystem must have:
- Defined contracts (input/output)
- Error handling
- Tests
- Resource limits
- Documentation
- Production call path
- Benchmark

No stubs, fake adapters, empty directories or invented numbers. Not verified means saying so.