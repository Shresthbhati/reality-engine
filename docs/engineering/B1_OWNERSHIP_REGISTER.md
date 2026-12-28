# B1 Swarm Ownership Register — Reality Engine Reconstruction Science

Commander: B1 (Principal Reconstruction Scientist & Swarm Commander)
Branch: `feat/studio-visual-intelligence` (A1's branch — protected; B1 works on top, does not overwrite A1)
GPU lock: HELD (`~/.reality_engine/gpu.lock`) — NO GPU inference / COLMAP re-runs in this session
Committed test data: `datasets/south_building/` (32 real photos + COLMAP sparse model), `datasets/scene_disjoint_evaluation/` (disjoint splits, GT identities, git-ignored but present locally)

## Sub-role assignments

| Sub-role | Focus | CPU-bound in this session | GPU needed for full eval | Primary datasets |
|---|---|---|---|---|
| B1-S1 | Multi-View Geometry & Camera Recovery — BA, feature matching, pose recovery, bundle adjustment, loop closure, degeneracy, distortion | YES — BA + Umeyama/TEASER component alignment on committed south_building sparse model | COLMAP re-run | `datasets/south_building/` sparse |
| B1-S2 | Depth Estimation & Metric Scale — metric vs relative, scale alignment, calibration, uncertainty | PARTIAL — scale anchoring + depth fusion are CPU; depth-model inference needs GPU | depth models | `datasets/south_building/`, synthetic |
| B1-S3 | Multi-Model Geometry Fusion — depth fusion, point-cloud fusion, confidence weighting, edge-aware fusion, occlusion | YES — already implemented (depth_fusion.py + consistency.py); verify, don't rewrite | NO | committed benchmarks |
| B1-S4 | Detection, Open Vocabulary & Segmentation — Grounding DINO, Florence-2, OWLv2, SAM, SAM2 | NO — model inference needs GPU download | YES | none committed usable |
| B1-S5 | Cross-View Identity & Association — DINOv2, local features, appearance embeddings, re-ID, split/merge | PARTIAL — geometry-only exists; DINOv2 color-stat fallback bug is a known gap | DINOv2 needs GPU | `scene_disjoint_evaluation` GT identities |
| B1-S6 | 3D Semantic Reconstruction & Object Lifting — 2D->3D lifting, 3D instance segmentation, boxes | PARTIAL — lifting scale-safety exists; needs depth+GPU | depth+GPU | synthetic fidelity_room |
| B1-S7 | Architectural & Parametric Geometry — walls/floors/ceilings/openings/topology/thickness | YES — plane detection exists; verify on fixtures | NO | `synthetic/fidelity_room` |
| B1-S8 | Materials, Texture, Colour & Lighting — multi-view texture, UVs, colour consistency, reflectance | PARTIAL — needs rendering/GPU for full eval | rendering/GPU | none |
| B1-S9 | Difficult Surfaces — water, glass, mirrors, reflections, vegetation | NO — needs GPU models | YES | none committed |
| B1-S10 | Ground Truth, Benchmarking & Calibration — measurement protocol, accuracy ledgers, release gates | YES — document baselines, physical measurement protocol | NO | measured_rooms (blocked: 0 physical) |

## Gap status (from Wave 0 inspection)

- Physical ground truth: **BLOCKED** — 0 measured rooms (`docs/engineering/MEASURED_ROOMS_DATASET_VERIFICATION.md`); `datasets/real_room/` user-supplied, not fabricated
- Surface for relative captures: gauge meshing opt-in, not in product path (`SURFACE_RECONSTRUCTION_GAUGE.md`)
- Association: geometry-only → splits/merges; `dinov2_reid.py` color-stat fallback must not be used (PERCEPTION_OBSERVATION_CONTRACT.md)
- Depth fusion: 1.13% vs best single 1.07% on South Building — NOT superior; do not enable by default
- Depth scale drifts ~2x across views; Marigold shift made objects WORSE (20 vs 16 objects)

## Baseline infrastructure (all implemented, unit-tested)

Bundle adjustment (`engine/core/bundle_adjustment.py`), scale anchoring + RANSAC fusion + TEASER (`reconstruction/scale/`), depth fusion w/ cross-view consistency (`engine/multiengine/depth_fusion.py`, `reconstruction/consistency.py`), Umeyama Sim(3) (`reconstruction/similarity.py`, `reconstruction/evaluation.py`), FrameGraph (`engine/multiengine/alignment.py`), scale anchors (`engine/multiengine/scale_anchors.py`).

## B1 Commander's immediate CPU-bound work

1. This ownership register
2. Parse committed south_building COLMAP sparse model; identify component structure
3. Implement multi-component gauge alignment (Umeyama/TEASER on shared points) as a BA post-step
4. Test against committed sparse model + synthetic multi-component fixtures
5. Document honest results (no physical accuracy claims without measured rooms)

## Protected (A1-owned, do not touch)

- `engine/capability/toggle.py`, `pipeline_integration.py` (A1's Section 28 toggle system)
- `docs/BUILD_SPEC.md` Section 28
- `docs/integration/*` (A1's contracts/gap register)
