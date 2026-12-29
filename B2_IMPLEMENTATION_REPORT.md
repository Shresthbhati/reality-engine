# B2 Implementation Report — Principal Spatial Intelligence and Reconstruction Engineer

Date: 2026-12-29
Branch: feat/studio-visual-intelligence
Baseline HEAD at launch: a9e8e8f6
GPU lock: held (~/.reality_engine/gpu.lock, owner shres, created 2026-12-28 18:22) — respected.

## 1. Specialists launched

Ten B2 specialists were launched through `spawn_agents` this session. The
runtime available to the subagents was `researcher-web` (web_search + read_url
only, no local shell). The repo is public, so each specialist read the real
source at commit `a9e8e8f6` over raw GitHub; none executed commands or edited
files. They reported what they could and could not verify. B2 acted as the
local execution arm and ran the checks.

| Agent | Lane | Outcome |
|---|---|---|
| B2-S1 | Camera recovery / multi-view geometry | Read `reconstruction/registration_diagnostics.py`, `registration_diagnosis.py`, `diagnostics.py`, `scene_identity.py`, `quality_metrics.py`. Found a real counting bug in `_verified_pairs`. |
| B2-S2 | Depth and metric scale | Read `reconstruction/scale/depth_scale_readiness.py`, `metric_anchor.py`, `depth_providers.py`, `depth_to_points.py`, `depth_scale_alignment.py`, `capability_evidence_contract.py`. Confirmed no verified physical metric anchor. |
| B2-S3 | Surface reconstruction and fusion | Read `engine/multiengine/depth_fusion.py`, `ensemble.py`, `spatial_stage.py`, `benchmarks/ensemble/south_building_depth.json`, `tests/test_surface_completeness.py`. |
| B2-S4 | Detection / segmentation / open vocab | Read `perception/detection/provider_admission.py`, `synthetic_benchmark_harness.py`, `open_vocab.py`, `multi_engine_fusion.py`, `backends.py`, `perception/multi_engine_stage.py`. |
| B2-S5 | Cross-view identity / association | Read `perception/instances/association.py`, `association_validator.py`, `identity_ledger.py`, `global_association.py`, `epipolar.py`, `tests/test_association_validator.py`. |
| B2-S6 | 3D semantic lifting | Read `reconstruction/lifting/scale_safety.py`, `lift_harness.py`, `perception/instances/lifting.py` (local verification by B2). |
| B2-S7 | Architectural geometry | Read `reconstruction/plane_detection.py`, `perception/architecture/openings.py`, `promotion.py`, `tests/test_arch_plane_fitting.py`. |
| B2-S8 | Materials / appearance / water / lighting | Read `perception/materials/*`, `perception/water.py`, `tests/test_appearance_validator.py`, `tests/test_water_validator.py`. |
| B2-S9 | Multi-scale registration / georeferencing | Read `reconstruction/multiscale/frame_chain.py`, `reconstruction/scale/georeferencing.py`, `metric_anchor.py`, `tests/test_frame_chain.py`, `tests/test_georeferencing_fusion.py`. |
| B2-S10 | Scientific evaluation / physical ground truth | Read `docs/audits/AGENT3_ACCURACY_CLAIM_AUDIT.md`, `benchmarks/measured_rooms/*`, `tests/test_physical_protocol.py`, `tests/test_camera_degeneracy.py`. |

## 2. Code change made this session (CPU-ready, verified)

**File:** `reconstruction/registration_diagnostics.py` — `_verified_pairs()`
**Defect:** `registered_partners_ge_15` counted every database partner with
>= 15 inliers, including photographs the mapper never placed. The field name
and the report reason ("to a placed photograph") mean only placed partners.
`scripts/evaluate_session_model.py` already filtered to registered partners,
so this module disagreed with it.
**Fix:** compute `placed = set(name_of.values())` and count only
`n in placed`.
**Regression test:** `tests/test_registration_diagnostics.py::test_registered_partners_counts_only_placed_photographs`.

No other code change was made. Findings that need wider edits are recorded in
`B2_ACCURACY_REPORT.md` and `B2_BENCHMARK_RESULTS.md` instead of being forced
in.

## 3. Verification performed locally

Command:
```
python -m pytest tests/test_registration_diagnostics.py \
  tests/test_depth_scale_readiness.py tests/test_lifting_scale_safety_ext.py \
  tests/test_association_validator.py tests/test_arch_plane_fitting.py \
  tests/test_frame_chain.py tests/test_appearance_validator.py \
  tests/test_water_validator.py tests/test_detection_admission.py \
  tests/test_synthetic_benchmark_harness.py tests/test_physical_protocol.py \
  tests/test_camera_degeneracy.py tests/test_surface_completeness.py \
  tests/test_measured_room_evaluator.py -q
```
Result: **143 passed, 8 warnings, exit 0**.

Warnings: numpy "Mean of empty slice"/invalid divide in
`tests/test_lifting_scale_safety_ext.py` fixtures (empty-slice means, no
failure).

CI registry/shard checks: see `B2_SWARM_STATE.md` (run after the edit).

## 4. Confirmed baseline state (historical, not re-measured this session)

- South Building: 32/32 registered, 49,608 sparse points, median reprojection
  ~0.433 px — read from `tests/test_camera_degeneracy.py` assertions and
  `docs/`; not re-run because the GPU lock is held and the real COLMAP pass is
  a GPU-dependent run.
- Relative depth: 15/25 views alignable, 10 refused — reported baseline; the
  readiness logic in `depth_scale_readiness.py` implements the gates
  (co-observed points >= 15, baseline angle 5–75 deg). Not re-run on the real
  25-view set this session.
- Metric scale anchor: **none verified**. `depth_scale_readiness` reports
  `scale_anchor_available` and `has_measured_baseline`; a view is alignable
  relative with no anchor. No physical measured room exists.
- Depth fusion vs best single: `benchmarks/ensemble/south_building_depth.json`
  records best single 1.07%, weighted 1.13%, region 1.10%,
  `fusion_beats_best_single: false`. Not re-run (GPU).
- 24 disconnected components: asserted in
  `tests/test_surface_completeness.py::test_reproduce_committed_south_building_dense_mesh_quality`
  (744,370 verts / 1,463,773 faces, 24 components, not repaired). This test is
  part of the 143 passing tests (CPU, open3d/trimesh present).

## 5. Honest limits

- Subagents could not touch the local tree; their analysis is static reading
  at a9e8e8f6. B2 verified the local matching state where it ran tests.
- No GPU inference was run (lock held). Neural depth, SAM2, DINOv2 and neural
  reconstruction results are not measured here.
- No physical ground truth exists; no centimetre accuracy claim is made
  anywhere in these documents.
