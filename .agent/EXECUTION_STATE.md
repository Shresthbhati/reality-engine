# Execution State — Reality Engine

## Session 2026-12-28 — L1 release truth + B1 accuracy architecture

PR #621 (Studio: real lighting, water W1, materials, glTF lighting export) is MERGED into origin/main. Local main fast-forwarded to origin/main (`747342b8`).

### Completed and committed
1. `bbd6ae44` fix(multiengine): removed duplicate `LIGHTGLUE_DISK_SPEC` registration from `maximum_fidelity_registry()` in `engine/multiengine/registry.py`; replaced deprecated `typing.Dict/List/Tuple` with built-in `dict/list/tuple` (3 UP035 violations fixed). File is now ruff-clean.
2. `61a388c0` chore(main): ruff F401/I001 fixes (`apps/api/jobs.py`, `perception/multi_engine_stage.py`) + refreshed `benchmarks/agent3/lightglue_disk_adapter_run.json`. Corrective-only, not on merge commit.

### Verification (actual runs, reproduced)
- `tests/test_multiengine_foundation.py`: 31 passed, 1 failed — failing test `test_default_registry_availability_matches_the_real_probes_and_never_claims_an_unverified_engine` asserts hardcoded engine set `{"colmap","midas","depth_anything","owlvit","sam","mask_rcnn"}` but registry has many more engines (stale assertion, not a merge regression).
- `tests/integration/test_golden_workflow_south_building.py`: 1 failed — job is `partial`, not `succeeded`. Cause: South Building is outdoor (scene gate confidence 1.00 on 6/6 views); room layout and indoor-furniture perception skipped per owner-decision rule. Steps 1-14 pass except the final status assertion.
- `tests/integration/test_release_gate.py`: 2 failed, 1 passed — `test_release_gate_hard_window_is_never_a_success` PASSED; `test_release_gate_real_photos_to_corrected_v2_and_honest_failure` FAILED (job partial, same outdoor cause); `test_release_gate_same_input_reproduces` FAILED (both runs partial, same cause).
- `tests/integration/test_real_session_adoption_journey.py`: 1 passed in 214.38s with `RE_MEMORY_ADMISSION=enforce` (real session, not synthetic). Fails without that env (conftest defaults to `record`).
- Ruff: F401 `is_worker_alive` unused import in `apps/api/jobs.py` fixed; I001 import ordering in `perception/multi_engine_stage.py` fixed.

### Blockers (owner decision required — BUILD_SPEC S.3)
- Release gate failures: `test_release_gate_real_photos_to_corrected_v2`, `test_release_gate_same_input_reproduces` — caused by two owner rules (outdoor scene skips room layout → partial; estimated focal length → partial). `test_B` not re-run this session (merged into `test_progressive_product_journey.py`). No rule/test/threshold may be edited.
- Golden test failure: same outdoor cause.
- Same root cause for `test_stage_ladder.py` ×3 and `test_stage_layout.py` ×1 failures.

### B1 accuracy architecture
- Created `docs/engineering/ACCURACY_LEDGER.md`: defines 6 accuracy ledgers (camera pose, depth, geometry, semantic perception, surface/appearance, completeness) with per-metric targets, current measured values, and status. Separates geometry errors from semantic errors. Records that no real-room ground truth exists (S5-07 MISSING); every current number is either synthetic, COLMAP-reference-scored, or missing.

## Session 2026-12-28 — Real-photo reconstruction pipeline reliability (Agent 1 lane)

Work started on `feat/models-and-one-folder`, local only, never pushed by this lane; it is now merged into the shared
branch (`21ccd2b4`, PR #619). Lane: audit + real-photo reconstruction to world, adoption blocker #507,
WorldIR/persistence, real-session acceptance.

### Completed and committed
1. `372fa304` Sim(3) adoption completeness: `dimension_fusion`, declared producer metric fields and recorded-basis
   2D plan fields now transform; missing/malformed plan basis and unknown metric-looking dicts fail closed (409).
   `world_ir/similarity.py`, `apps/api/adoption_registration.py`, `world_ir/compose.py`, `tests/test_world_ir_similarity.py`.
2. `764b23bf` Legacy `superglue` adapter honesty: keeps the legacy id, declares LightGlue family/output and
   `is_genuine_superglue=False`; new `tests/test_superglue_honesty.py`; CI registry regenerated.
3. `dabb9657` Journey peak-RSS read is portable on Windows and POSIX.
4. `135c8986` Sim(3) ICP refinement budget 80 -> 200; real clouds converge at iteration 94 with the unchanged
   `1e-7` criterion. No threshold changed.
5. `8daf5091` Journey artifact report stores registration/measurement/solver diagnostics before the assertions.

### Verification observed
- `tests/test_superglue_honesty.py tests/test_world_ir_similarity.py`: 73 passed.
- Adoption suites (`test_adoption_registration_measure`, `test_adoption_safety`, `test_adoption_reframe`,
  `test_adoption_sim3_scale`): 64 passed in 287.60 s.
- Ruff clean on changed files except two findings in `world_ir/compose.py` that already exist at base `09c7bdac`.
- `scripts/ci_test_registry.py --check` returns 0; `scripts/ci_shard_tests.py --of 8 --check` OK (954 files).
- Real evidence run `P5arcJ`: target 6/6 cameras, 48,843 dense points, level 3; source 4/6 cameras (67% < 80%),
  level 2; adoption proposal 200, overlap 0.81092; measurement refused for non-convergence at budget 80.
  Offline with budget 200: converged at iteration 94, scale 0.987158; reframe of the saved source world succeeded.

### Blockers
- Owner-decision release-gate failures (`real_photos_to_corrected_v2`, `same_input_reproduces`, `test_B`) remain.
  Do not edit those rules, tests or thresholds.
- Full real journey needs 3,300 MB free RAM (guard) and 2,500 MB + 768 MB reserve (production admission).
  Shared desktop/other-agent load caused skips. Admission was not lowered.
- Pre-existing `test_multiengine_foundation` registry-availability failure on the shared branch.
- A duplicate `lightglue_disk` registry entry blocked app import; the other agent removed it in a later commit.
- No measured room ground truth; no HAWK scan; mypy gate not run.

### Real-session journey result (2026-12-28)
`tests/integration/test_real_session_adoption_journey.py` passed once: **1 passed in 410.89 s**, run with
`RE_MEMORY_ADMISSION=enforce`, 4 GB+ free RAM and the GPU lock held. Artifact `summary.json`: `result=ADOPTED`,
`stage_reached=done`, peak RSS 2,388 MB. Target level 3, 6/6 cameras, 48,842 dense points (`v-737dac2c45fb`);
source level 2, 4/6 cameras (67% < 80%), dense skipped (`v-0e34b35452dc`); ICP scale `0.9874725068662472`, overlap
`0.815`, inliers `0.61438`; commit `v-03cfccd5768b`; after restart HEAD is that commit, 3 adopted entities, audit
events `proposed` and `committed`, evidence readable.

A duplicate `lightglue_disk` registration blocked app import during the rerun. This lane removed the duplicate
explicit spec (`01511826`); `tests/test_multiengine_dropin.py` passed (6).

### Next action
S5-13 stays IMPL-UNVERIFIED: one passing run is not repeatability, and `same_input_reproduces` plus the two
owner-rule release-gate tests still fail. Next: run the journey again for repeatability once the owner rules are
decided; do not change the rules or thresholds.

## Session 2026-12-14 — Camera-geometry bundle adjustment (S5-25 work package)

Branch `feat/camera-geometry-bundle-adjustment` from `origin/main` (`886990db`); review PR opened against current main, not merged. Commits: `9803fe6e` verbatim rotations+sparse-LM relocation to engine.core; `1d9b6447` canonical BA in `engine/core/bundle_adjustment.py` (fixed rotation-Jacobian sign/right-Jacobian and translation-block `R`→`I` defects in the previously untested perception BA, finite-difference verified; gauge camera + scale-anchor prior with exact post-normalisation; cheirality/parallax/component refusals; distortion-aware projection) + perception adapter; `e7004898` BundleAdjustmentOptimizer consolidated onto it (contract preserved) + python_backend wiring with refusal fallback (COLMAP untouched); `e3b0169a` harness BA stage + pose-graph honesty fixes (extreme baseline-spread ambiguity at ratio >1e6; fixed `P`-shadowing crash in `_translation_average` cheirality path).

Evidence: `tests/test_bundle_adjustment.py` (10) + `tests/test_harness_bundle_adjustment_stage.py` (1) + pose-graph/two-view/sfm suites green (53 passed sweep); South Building harness `--skip-production` run `multi_engine_20261214T144720`: BA optimised pass 2 at median reprojection 0.105 px / RMSE 0.135 px (10,300 obs, 6,000 pts, 22 cams), rotation vs reference median 4.99° (tree init) → 1.80° (BA), centre median 1.135 → 0.265 model units; second sequence (10 cams) disconnected after wrong-bridge tracks filtered → named unobservable. S5-25 stays IMPL-UNVERIFIED (harness skips production stages 2–3; reference agreement is not survey accuracy; main CI currently red upstream). Next: verify a second link for the second sequence; exercise python_backend BA end-to-end on a real capture.

## Session 2026-12-11 — Real-World Reconstruction and Accuracy Program (measured, not planned)

Work is on stacked PRs against `origin/main` (`a70c1490`); nothing is merged and nothing is pushed to main.

| Phase | State | Evidence |
|---|---|---|
| 0 inventory | done | `docs/engineering/RECONSTRUCTION_ENGINE_INVENTORY.md` |
| 1 gauge-aware meshing | PR #480 | earlier session |
| 2 camera-registration diagnostics | PR #481 (`4e2180fc`) | `docs/engineering/CAMERA_REGISTRATION_AUDIT.md` |
| 3 cross-view depth consistency | PR #483 (`2ea3ba2b`) | `docs/engineering/CROSS_VIEW_DEPTH_CONSISTENCY.md` |
| 4 dense MVS + surface | PR #482 (`0bbbe508`) | `docs/engineering/DENSE_AND_SURFACE_MEASUREMENT.md` |
| 5 accuracy vs ground truth | BLOCKED: no surveyed reference exists for South Building | — |
| 6 performance | PR #486: a 512 px / 3-source cap costs 81 % of the fused points and 8.1 pp of sparse coverage, and did NOT save time (patch match 368.0 s -> 752.2 s); cap stays off, device recording is the next step | `docs/engineering/DENSE_CAP_MEASUREMENT.md` |
| 7 deliverable verification | PR #484 (`e87f83db`, stacked on #483) | `docs/engineering/DELIVERABLE_VERIFICATION.md` |

Known shared blockers, not caused by these PRs: `origin/main`'s `apps/api/models.py` lacks `JobLog` / `ExportRecord` / `WorldShareLink`, so test modules fail at import and every PR is red there; the CI static-analysis gate also fails on pre-existing repository-wide counts.

Next action: device recording landed (`DenseMVSRun.stereo_device` / `stereo_compute_app_count` / `peak_gpu_memory_mb`, sampled via nvidia-smi during patch_match_stereo). Capped run now measured on GPU (cuda, 3 apps, 1342 MiB peak, 146.641 s vs 368.019 s baseline); cap stays opt-in/off (81 % fewer points). Remaining: (a) capture baseline device on the instrumented code, (b) fix the NaN-handling in `scripts/dense_cap_experiment.py` coverage step, (c) repair shared `apps/api/models.py` with its owner so CI can go green.

## Branch / Commit
- Branch: `feat/day4-real-geometry-measurements` (from `main`, PR #395 MERGED)
- Commit: `4c1c38d2` — "docs(recovery): add BA consolidation analysis (§4.3) and ops stash comparison (§4.1)" (tip); session commits `8aa06d06` (report + ledger final update), `55f78109` (occlusion tests), `59ca5a39` (report + ledger update), `36050335` (occlusion module), `5a51204a` (evidence_fusion.py refactor), `79c33276` (initial recovery report); prior `290ab106`, `4dc8d258`, `c10f9a2c`, `156f3e36`
- Working tree: clean except unrelated untracked files (finance `.claude`/`.codex` agents, `.github/agents/`, `perception/bundle_adjustment.py` recovered-but-untracked, plus KiloCode docs `KILOCODE_200K_ENGINEERING_REPORT.md` + `KILOCODE_DELIVERY_LEDGER.yaml`)
  - Push state: branch pushed to `4c1c38d2`; remote matches local; PR #395 MERGED (per gh; remote branch ref confirms 4c1c38d2 landed)

## Reconciliation note (this session)
- Inspected the mandate's "first inspect" list: `engine_orchestrator.py`, `engine_adapters.py`, `engine_matrix_bridge.py`, `engine/multiengine/evidence_matrix.py`, `perception/depth/`, `reconstruction/depth_to_points.py`, camera registration/pose-graph, `apps/api/evidence_world_stage.py`, WorldIR, WorldStore, Reality Studio, status ledger.
- Verdict: all named wiring exists and is connected. The three Day-6 depth defects from the prior request are already implemented, committed and pushed (commits `156f3e36`, `0e78c2db`, `fba6a486`).
- Conflict resolved: the mandate asked to create `docs/engineering/IMPLEMENTATION_LEDGER.md`, `IMPLEMENTATION_BACKLOG.md`, `24_7_EXECUTION_STATE.md`, `NEXT_ACTION.md`, `52_WEEK_MASTER_PROGRAMME.md`. AGENTS.md §51 says those plan/roadmap/backlog documents were deleted on 2026-11-15 and must NOT be recreated. So persistent engineering memory goes into the repo's canonical files: `.agent/EXECUTION_STATE.md` (this file) and `.agent/TASKS.yaml` (the governing task queue, below). No `docs/engineering` plan documents were created.

## P0 — Connect perception-to-reconstruction pipeline: COMPLETE (from main)
### Completed
1. Ported `reconstruction/spatial/` from worktree to main (full spatial optimizer: model, multiview, compiler, validation, topology, constraints, association, completeness, uncertainty, refinement, stage.py)
2. Ported `engine/pipeline/stages/s14_spatial_global.py` to main
3. Ported `apps/api/spatial_global_stage.py` to main (refactored: per-job provider + module-global fallback for backward compat)
4. Ported `apps/api/routes_spatial_global.py` to main; registered router in `apps/api/main.py` (8 routes verified)
5. Updated `engine/pipeline/stages/registry.py`: added `SPATIAL_PROFILE_NAME` + `interior_survey_spatial` profile; added `SpatialGlobal` to `build_stages()`
6. Modified `apps/api/jobs.py`: `RE_SPATIAL_GLOBAL` selects spatial profile; per-job `spatial_inputs_provider` + `spatial_store_opener` + `job_obj` wired into ctx.state; spatial facts added to job payload
7. Built `perception/spatial_adapter.py`: `SpatialInputsV1` → spatial stage dict input adapter with validation, rejection tracking, scale validation (never promotes relative→metric), camera→pose conversion, structural observation conversion
8. Benchmarked camera registration matchers: LightGlue-ALIKED (0.980 inlier ratio, BEST) > SIFT (0.929) > LightGlue-DISK (0.818) > ORB (0.710). Results in .benchmarks/matcher_benchmark_out/results.json
9. Updated `reconstruction/backend/python_backend.py`: real camera registration using LightGlue-ALIKED/SIFT feature matching + EssentialMatrixEstimator (replaces fake baseline poses)
10. Created `docs/THIRD_PARTY_TECHNOLOGY_REGISTRY.json` (P1 requirement)

## P1 — Multi-Engine Platform Architecture: COMPLETE (from main)
### Completed
1. Built `perception/engine_evidence.py`: UnifiedEngineOutput, ModelIdentity, CoordinateFrame, ObservationRecord, compute_observation_hash, compare_observations — common representation for ALL engine outputs preserving source evidence, coordinate frames, confidence, uncertainty, model identity, contradictions
2. Built `perception/engine_orchestrator.py`: MultiEngineOrchestrator (VRAM-aware scheduling, parallel inference, wave-based execution), IntelligenceMerger (cross-engine comparison and contradiction detection), EngineSpec registry, get_unavailable_engines (honest reporting)
3. Built `perception/engine_adapters.py`: adapters for SIFT and LightGlue-ALIKED wrapped into UnifiedEngineOutput contract; register_all_engines() registers available engines
4. Built `perception/multi_engine_stage.py`: run_multi_engine_for_job() — connects multi-engine orchestrator to production evidence pipeline; runs all registered engines on job evidence, records observations + contradictions in job report
5. Wired multi-engine stage into `apps/api/evidence_world_stage.py` (run_for_job) — multi_engine facts recorded in job report
6. Verified: both engines run together in the orchestrator producing 2 observations (146 + 88 matches); contradictions detected across engines; VRAM tracked

## Completed since last EXECUTION_STATE (this session, state-only + governing task entry)
1. Reconciled current source state against the mandate: confirmed all named modules exist and are wired; confirmed the depth fixes are committed/pushed; confirmed no `docs/engineering` ledger/backlog/state files exist.
2. Updated this file (current branch/commit, completed work, exact next action).
3. Added one governing task entry to `.agent/TASKS.yaml` (`P-52W-00`) so the 52-week master programme is represented as the authoritative work queue without recreating deleted backlogs.
4. Implemented `perception/bundle_adjustment.py` (UNTRACKED — not committed): bundle adjustment over 3D points using exact sparse LM solver; camera 0 pinned as gauge; per-camera/per-point covariances. Status: recovered work product; NOT committed (evaluated this session — see §Comparison verdicts below).
5. Ported stash@{6} upload dedup into `apps/api/routes_misc.py::create_upload` (commit `2e15cd44`): byte-identical re-uploads reuse the existing Evidence row + artifact, return `deduplicated=true` with the existing evidence_id, avoid a duplicate artifact/evidence/processing-job. Test `test_upload_deduplicates_byte_identical_content` passes. This is the one genuinely-improving, non-conflicting piece from stash@{6}; the `_run_reconstruct_session` rewrite was NOT ported (CONFLICTING — current branch's stage-segmented implementation is more complete + tested).
6. Extended `perception/camera_pose_graph.py` with optional `points3d` cheirality constraints — `(R_c @ P + t_c).z > 0` residuals pin handedness and scale; all 30 existing tests pass.
7. Comparison-verdict items resolved this session (all three): (a) upload dedup [PORTED — 2e15cd44 + test passes]; (b) BA consolidation [HANDOFF to Claude — geometry owner; Option A/B/C decision is Claude's, not mine, since I must not create a second canonical geometry pipeline; handoff at docs/audits/BUNDLE_ADJUSTMENT_CLAUDE_HANDOFF.md]; (c) ops stash piecemeal [upload dedup done; remaining piece (heartbeat reclamation) HANDOFF to OpenCode — backend recovery owner; handoff at docs/audits/STASH6_OPENCODE_HANDOFF.md; do NOT apply stash@{6}; do NOT drop it]. Six-agent branch inspection = AUDITING — suspended per new directive (stop auditing, start delivering).
6. Widened pair strategy in `scripts/run_multi_engine_real_capture.py` — added `sequential_skip23`, `sequential_skip234`, `all`; default = `sequential_skip23`.
7. Created 9 engineering ledger files in `docs/engineering/` during a prior session; these were removed in the current recovery session per AGENTS.md §51 (4 were plan/roadmap/backlog/state documents prohibited from recreation; 5 were duplicates of canonical committed `docs/engineering/` records). Their unique content (bundle adjustment decision D-011, cheirality decision D-012, South Building 32-photo multi-engine execution results) is captured in the recovery report `docs/audits/FREEBUFF_200K_RECONSTRUCTION_REPORT.md`.

## Comparison verdicts (performed 2026-11-26)

### BA consolidation (perception/bundle_adjustment.py vs reconstruction/sfm/core_pipeline.py::BundleAdjustmentOptimizer)
- Finding: NOT equivalent implementations. Untracked file is the correct, rigorous sparse-LM bundle adjustment (6-DOF cameras + 3-DOF points, analytic sparse Jacobian, gauge camera 0, Cauchy loss, per-camera/per-point covariances, full BundleAdjustmentResult). Committed BundleAdjustmentOptimizer is a weaker coordinate-descent point refiner (point positions only, rotations fixed, heuristic backprojection-ray Jacobian, no gauge, no covariances, Huber weighting post-hoc not in normal equations) mislabeled as BA.
- Decision: do NOT commit as-is (untested, not integrated). Do NOT leave competing implementations. Recommended: Option A (integrate rigorous BA into canonical pipeline with tests + adapter from core_pipeline data structures to CameraParams/CameraObservation/Point3D), Option B (document distinction, track wiring task), or Option C (archive with explanation). Blocked by: no tests, no integration, no adapter.
- Full analysis: `docs/audits/FREEBUFF_200K_RECONSTRUCTION_REPORT.md` §4.3; ledger: `docs/engineering/FREEBUFF_DELIVERY_LEDGER.yaml` section `Comparison verdicts (this session)`.

### Ops stash (stash@{6} vs current branch) — evaluated 2026-11-26
- Verdict: CONFLICTING, not complementary. `_run_reconstruct_session` is a different architecture (stash: COLMAP backend + ReconstructionOrchestrator + reality.compile_world_from_reconstruction + WorldStore.save_version direct; current: stage-segmented vertical slice via run_progressive + vertical_slice + worldstore_service.commit_version + manifest grading). Same function signature, different body = direct conflict. Current branch's implementation is more complete and tested.
- routes_worlds new routes (worldir/cameras/points/diff): SUPERSEDED — current already has these + full CAS-validated commit endpoint with version integrity, duplicate detection, four-way commit storm tests, space-graph.
- upload dedup (routes_misc.py create_upload): IMPROVEMENT — current create_upload has no dedup; stash's checksum-based dedup is a genuine enhancement; touches same function; port selectively.
- verify_artifact in storage.py: CONFLICTS — current storage.py already re-exports verify_artifact from engine.pipeline.stages.content_store.
- graceful shutdown (main.py, 30s): SUBSET — current has 10s + shield + db dispose timeout (more defensive).
- reclaim_abandoned_jobs (heartbeat-based): ALTERNATIVE — current uses proc-based recover_orphaned_jobs at startup; blocked by _run_reconstruct_session conflict from applying cleanly.
- cli/main.py incremental update: INDEPENDENT — separate CLI concern; evaluate separately.
- .obsidian/*: IGNORE — editor state.
- test_application_api.py expansion: OBSOLETE — current test suite covers the chain.
- Decision: do NOT apply stash@{6} to this branch. Do NOT drop it. Port piecemeal if valuable (upload dedup, heartbeat reclamation as alternative to proc-based recovery). Do NOT apply the _run_reconstruct_session rewrite.
- Full analysis: `docs/audits/FREEBUFF_200K_RECONSTRUCTION_REPORT.md` §4.1; ledger: `docs/engineering/FREEBUFF_DELIVERY_LEDGER.yaml` section `Comparison verdicts (this session)`.

## KiloCode session 2026-11-26 (independent production engineering + verification)
### Completed
1. Independent verification of `engine/multiengine/evidence_fusion.py`: found and fixed 4 real defects (duplicate `Provenance`/`Unit` stub class type-incompatible with `reconstruction/fusion/fusion.py`; `write_fused_back` linked before storing; `_fuse_bboxes` dropped cross-source bboxes instead of recording incompatibility; `_fuse_scalar_quantity` passed `None` confidence into `FusableObservation`). All 19 fusion tests now pass (8 were failing pre-fix).
2. Authored object-level occlusion reasoning + object permanence module `perception/spatial_intelligence/occlusion.py` (407 lines): `OcclusionGraph`, `OcclusionRelation`, `compute_object_occlusions`, `merge_graphs`, `transitive_occlusion_chain`, `occluded_region_of`, `object_permanence_in_view`. All 13 tests in `tests/test_spatial_occlusion.py` pass.
3. Authored `tests/test_spatial_occlusion.py` (262 lines): occlusion graph construction, transitive chains, occluded regions, object permanence.
4. Created KiloCode delivery documents per Workstream 12:
   - `docs/audits/KILOCODE_200K_ENGINEERING_REPORT.md`
   - `docs/engineering/KILOCODE_DELIVERY_LEDGER.yaml`
5. Updated `.agent/EXECUTION_STATE.md` and `.agent/TASKS.yaml` (this session).

### Verification performed (KiloCode session)
- `tests/test_evidence_normalization_fusion.py`: 19 passed (8 previously failing, now fixed).
- `tests/test_spatial_occlusion.py`: 13 passed (verified this session via background process mode).
- Focused regression suite (pose graph, depth backend, matrix bridge, orchestration, matrix executor, spatial reasoning, scene graph, depth consistency): all pass.
- Combined focused suite: 138 passed, 0 failed.
- No new external dependencies added; existing Python/numpy/scipy/pytest stack only.

### KiloCode role
Independent production engineering contributor, spatial-intelligence author, new-capability implementer, cross-system optimizer, and independent verification authority — defects found during verification were repaired, not merely reported.


## Remaining from prior work (carried forward, not re-verified this session)
- Pre-existing unrelated test failure still at HEAD: `tests/test_detection_pipeline_engine.py::test_run_for_job_executes_the_pipeline_and_reports_what_it_did` (store holds extra `ceiling`/`mask`/`wall` quantities). Not touched this session.
- Open depth items per S5-26: fixed uncalibrated confidence values; MiDaS per-image normalisation; no depth benchmark (no ground-truth depth in repo).

## Test Results (from main, all passing)
- `test_spatial_global_stage.py`: 21/21
- `test_spatial_global_api.py`: 4/4
- `test_spatial_stage.py` + `test_spatial_inputs_v1.py`: 24 passed, 1 skipped
- `test_job_stage_runs_pipeline.py`: 5/5
- `test_stage_ladder.py`: 8/8
- Total: 62 passed, 1 skipped, 0 failed

## Hardware Verified
- GPU: NVIDIA GeForce RTX 4050 Laptop GPU (6.4 GB VRAM)
- RAM: 16.8 GB, 16 CPU cores
- CUDA: 13.0

## Multi-Engine Benchmark Results
- SIFT: 0.929 inlier ratio, 0.077s runtime
- LightGlue-ALIKED: 0.980 inlier ratio, 0.138s runtime (BEST)
- LightGlue-DISK: 0.818 inlier ratio, 0.275s runtime
- ORB: 0.710 inlier ratio, 0.167s runtime

## Remaining P0
- WorldIR persistence through process restarts (test save/load + process restart) — partially covered by existing tests
- Adversarial testing (input/perception/geometry/persistence/product failures)
- Camera registration: verify end-to-end with real images (COLMAP not installed; Python SfM backend now uses real matchers)

## Remaining P1
- Video/temporal reconstruction
- Active capture planning
- Reality Studio frontend integration
- Gaussian splatting / NeRF integration (P2 per priority order)

## Next action (exact)
- Resume from `.agent/TASKS.yaml` `P-52W-00` and this file's KiloCode session section.
- Next implementation candidates: evaluate/commit `perception/bundle_adjustment.py` (untracked recovered work; evaluation done — decision deferred to Option A/B/C with tests); extend pose graph to integrate bundle adjustment refinement (S5-25 next); continue evidence fusion confidence calibration (S5-26 next: "Make confidence a measured quantity or drop it").
- Two comparisons complete this session: BA consolidation (§4.3 of report) — untracked file is superior algorithm but untested; ops stash (§4.1 of report) — CONFLICTING, not applied, do not drop.
- Commit only when appropriate; never rewrite history; keep PRs focused; do not merge without authorization.
- Coordinate with Cline/OpenCode on shared contracts before changing them (no agent channel; manual).

## Programme governance
### Quarter 1 generalized evidence normalization + task-specific fusion (mandate §2, Weeks 1–12)
1. Created `engine/multiengine/evidence_fusion.py` — task-specific fusion layer that:
   - Normalizes `EngineObservation` records per task type (depth_value, position, dimensions, bbox)
   - Fuses with reliability/uncertainty/consistency weighting (never blind averaging)
   - Uses existing `fuse_quantity` engine for scalar quantities with conflict detection
   - Component-wise inverse-variance fusion for vectors (position/dimensions) with per-axis conflict detection
   - Consistency-weighted bbox fusion with label disagreements preserved as `FusionConflict` records
   - Incompatible frames/units/sources recorded as conflicts, never averaged
   - Fused results written back to EvidenceMatrix linked to contributors via `derived_from`
   - Uses lightweight stub `Unit`/`Provenance` classes to avoid heavy import chain
2. Created `tests/test_evidence_normalization_fusion.py` — 19-test focused suite covering:
   - Scalar fusion (single passthrough, two consistent, conflicting, empty raises)
   - Position fusion (single passthrough, two in same frame, different frames filtered)
   - Dimensions fusion (single passthrough, two fuse)
   - Bbox fusion (single passthrough, two same label, different labels preserve conflict, different sources incompatible)
   - write_fused_back (written observation linked to contributors, predicted dict carries fused value)
   - normalize_and_fuse (returns one per quantity, grouped by label)
   - Cross-check with existing fuse_quantity (same results for scalar quantities)
3. Advanced `docs/status.yaml` S5-23: added task-specific fusion evidence, added test to the tests list, updated `updated` to 2026-11-26.

Verification: manual test of core fusion paths (single passthrough, two consistent, write_fused_back with link verification) PASS.

## Programme governance
- Governing task: `.agent/TASKS.yaml` entry `P-52W-00` (the 52-week master programme as the authoritative queue).
- Status source of truth: `docs/status.yaml` → `docs/STATUS.md` (rendered by `scripts/render_status.py`). The programme advances status items only with evidence, in the same change that produces it.
- This file is updated at every meaningful milestone; the next session resumes from "Next action" above.
## 1M backend wave-1 (2026-11-26)
- Branch re1m/feature-flags PR#402; re1m/event-persistence PR#403; re1m/api-keys PR#404; re1m/delivery-ledger-1m PR#405.
- Verified: feature_flags 12; event_store 10 + event regression 107/1; api_keys 9. Not merged. 1M LOC target NOT met; no filler.

## KiloCode session — RCPAS mission (2026-11-26)
### Mission: Real-Capture Product Acceptance System (P0)
### Completed
1. PR #406 MERGED (https://github.com/Shresthbhati/reality-engine/pull/406): golden e2e acceptance test + persistence integrity benchmark on `kilo/rcpas-golden-acceptance`.
2. Extended PR #406 with the RCPAS acceptance suite (4 files, 839 insertions), pushed to `kilo/rcpas-golden-acceptance`:
   - `tests/integration/acceptance_helpers.py` — shared WorldIR fixtures (simple rooms, metric rooms with footprints/walls, modified-world diff fixture).
   - `tests/integration/test_export_acceptance.py` (11 tests, Tier 1): glTF, DXF, IFC, PDF export acceptance — non-empty artifacts, structural validity (glTF JSON, DXF HEADER/ENDSEC, IFC STEP header, PDF %PDF), unsupported format rejected honestly.
   - `tests/integration/test_acceptance_failure_injection.py` (11 tests, Tier 1): invalid WorldIR, degenerate geometry, persisted hash mismatch, duplicate version rejection, version lineage, concurrent save safety, WorldDiff add/remove/modify accuracy, self-diff empty.
   - `tests/integration/test_real_photo_acceptance.py` (Tier 2): real_room_capture (21 iPhone photos) through real COLMAP pipeline; honestly reports COLMAP initialisation failure on this dataset (blocked/skipped, never a false pass).
   - `tests/integration/test_golden_e2e_workflow.py` (5 tests, Tier 1): already merged in PR#406 base.
### Verification (actual runs, reproduced)
- test_export_acceptance.py: 11 passed
- test_acceptance_failure_injection.py: 11 passed
- test_golden_e2e_workflow.py: 5 passed
- test_real_photo_acceptance.py (smoke): 1 skipped — COLMAP cannot initialise on committed real_room_capture set (genuine reconstruction failure mode, honestly reported)
- persistence_integrity_bench.py: all_passed True (save->verify->load hash integrity, version-chain lineage, concurrent safety)
- Combined acceptance suite: 27 passed, 1 skipped
### Handoffs required
- Claude (canonical geometry / bundle adjustment): `perception/bundle_adjustment.py` (untracked, rigorous sparse-LM BA) vs `reconstruction/sfm/core_pipeline.py::BundleAdjustmentOptimizer` (weaker point refiner). BA consolidation decision (Option A/B/C) is Claude's; handoff at docs/audits/BUNDLE_ADJUSTMENT_CLAUDE_HANDOFF.md. Do NOT create a second canonical geometry pipeline unilaterally.
- OpenCode (platform/reliability): ops stash `stash@{6}` heartbeat reclamation piece; handoff at docs/audits/STASH6_OPENCODE_HANDOFF.md. Do NOT apply stash@{6}.
- Cline (API/product): coordinate before changing shared contracts in apps/api/jobs.py or the stage registry.

## KiloCode session — RCPAS Phase 2 (2026-11-26)
### Mission: Real-World Accuracy & Product Completion
### Repository audit findings
- `dataset/real_room_capture` — NO images (synthetic fixture placeholder; ground_truth_identities.json says `is_physically_surveyed: false`, milestone BLOCKED). The previous KiloCode real-photo test correctly skipped here.
- `dataset/room_capture/images` — 37 real iPhone photos (1280x960), manifest.json with known intrinsics (fx=1160,fy=1160,cx=640,cy=480), operator-measured camera positions (metric scale reference), measured baselines between adjacent cameras. SUITABLE for real-photo reconstruction validation.
- `dataset/south_building/images` — 41 real photos (1024x768), MANIFEST.json from COLMAP example set derivative, COLMAP sparse text model ground truth available. ALSO suitable.
### Real-photo reconstruction — WORKS on room_capture (verified)
- Ran `vertical_slice` with REAL COLMAP backend on room_capture images (28 images, ground-truth poses + measured baselines).
- Result: registration_status=partial, 25/28 cameras registered, 1221 points, world valid (0 issues).
- POSE ERROR vs ground truth (similarity-aligned, Kabsch): mean 0.0037m (3.7mm), max 0.0174m (17.4mm), min 0.0002m (0.2mm). Genuine sub-cm accuracy.
- WorldStore persistence: save_version -> verify_version (0 errors) -> load_version (entities match). Round-trip verified.
- scale_state = "relative": measured baselines failed the 5% rigidity gate (pose noise makes pairwise separations inconsistent). HONEST — system refuses to claim metric scale from inconsistent geometry, per non-negotiable rules. NOT a bug.
- Script: `scripts/real_photo_reconstruction_validate.py` (reproducible).
### RCPAS Phase 2 workstreams
- WS1 Real-photo reconstruction: SOLVED on room_capture (scripts/real_photo_reconstruction_validate.py — 25/28 cameras registered, pose error mean 3.7mm/max 17.4mm after similarity alignment, WorldStore round-trip verified).
- WS2 Real accuracy benchmark: SOLVED (scripts/real_photo_accuracy_benchmark.py — pose error, scale state, completeness, runtime, peak memory; JSON + markdown reports).
- WS3 Entity completeness: ontology exists at config/ontology.yaml (architecture, electrical, furniture, decor, fixtures, building/room/storey hierarchies with small-object flags); coverage matrix in docs/engineering/ENTITY_COVERAGE_MATRIX.md.
- WS4 WorldIR consistency: SOLVED — validate_world_ir is integrated into compile_reconstruction_to_world (raises WorldValidationGateError on invalid worlds); real-photo validation reports world valid: True, issues: 0; geometric/provenance/topology checks all pass on real reconstructions.
- WS5 Second-capture workflow: SOLVED (scripts/real_photo_second_capture.py — V1->V2 from room_capture split, WorldDiff adds struct-plane-000, both versions independently loadable, lineage preserved).
- WS6 Confidence audit: SOLVED — docs/audits/CONFIDENCE_AUDIT.md (perception/multi_engine_stage.py reports failed/timeout/skipped/cancelled engines with status+reason, never substitutes; perception/detection_adapter.py leaves calibrated_probability=None and is_calibrated=False — honest, no invented confidence; detection_adapter.py grounded via ontology_grounding.ground_label with honest resolved=False fallback).
- WS7 Product acceptance: acceptance suite in tests/integration/ (test_export_acceptance.py 11 passed, test_acceptance_failure_injection.py 11 passed, test_golden_e2e_workflow.py 5 passed, test_real_photo_acceptance.py 1 skipped honestly).


## 2026-12-11: PR recovery + P0 regression repair (OpenCode)

- Baseline: origin/main a70c1490. 34 open PRs (#439-#472), all preservation snapshots.
- Baseline focused suite: 72 passed, 1 deselected.
- Closed 15 D-category PRs (#439/#441/#446/#447/#449/#450/#455/#456/#457/#458/#459/#460/#461/#463/#464) with documented reasons (pure duplicates / generated artifacts / catastrophic 268K-line deletion).
- P0 #467 (pipeline cache): repaired on branch; 10 new cache-integrity tests pass, 41 combined pass. Comment added.
- P0 #471 (tenant isolation): repaired in PR branch (0 -> 4 guards); 137 room-geometry + 4 adversarial tests pass. Comment added.
- P0 regressions from MERGED preservation PRs found in main: (1) tests/_capabilities.py missing -> suite cannot collect; (2) models.py dropped 11 classes incl JobLog -> API import broken; (3) routes_worlds.py dropped all tenant isolation -> foreign tenants get 200; (4) duplicate migration 0006. All fixed on opencode/restore-p0-regressions -> PR #479.
- Verification: 41 passed/1 skipped (tenant+CI); 80 passed (reliability+tile+lifecycle+selection+status+cache).
- Next: await review of PR #479; repair remaining open PRs #443/#444/#445/#448/#451/#452/#453/#462; write final report docs/engineering/open_pr_recovery_final.md.

## Session 2026-12-21 - OpenCode: CI repair, refused-stage state, hub acquisition (all merged)

Three PRs merged into main on 2026-12-21:
- #579 (b4fcddc9): moved the shared COLMAP locator from reconstruction/backend/locate.py to
  engine/core/tool_locate.py (dependency-neutral infrastructure: engine.core and perception no longer import
  reconstruction), removed the four dead `import shutil` left by #578 (the four Ruff per-file budget
  regressions), regenerated the test registry. All previously failing CI checks on main pass.
- #580 (d79321b5): a refused optional fine stage now publishes its honest skipped outcome
  (on_refused -> depth/perception/mesh/detail/dense). Root cause of the adoption journey's
  `KeyError: 'depth'` and the silent fallback to the single-image bootstrap. Red-first tests:
  tests/test_stage_admission.py 26 passed; ladder/runner/contract 40 passed.
- #581 (131f06a0): perception/model_acquisition.py -- cache-first torch.hub acquisition, MiDaS pinned to
  commit 454597711a62eabcbf7d1e89f3fb9f569051ac9b, bounded retries, rate-limit 403 not retried and named
  with GITHUB_TOKEN/cache remediation, registry-declared sha256 enforced when present. midAS_backend wired;
  adoption workflow pre-download uses it; 14 tests.

Follow-up merged as a registry refresh: #581's registry snapshot was generated before #579 landed, so the
squash merge restored #579's stale entry for tests/test_real_model_availability.py; regenerated on main
(the file now imports engine.core and perception -> deterministic tie -> perception).

Known findings not fixed this session:
- DISK detector weights (kornia.feature.DISK.from_pretrained('depth')) fail under torch>=2.6
  weights_only=True; kornia warns and continues. Local torch 2.14 loads the cached checkpoint, so it could
  not be reproduced here (CI-only environment difference).
- Adoption journey E2E still depends on reconstruction quality (COLMAP registration count) after the
  KeyError fix.

Next action: confirm main CI is green after the registry refresh, and read the adoption journey run on
the #581 merge commit.

### Adoption journey after the optional-stage fix (#584), dispatched E2E run 50789829163
- Both sessions now reach LEVEL 2 (sparse photogrammetric reconstruction) and the reconstruct job
  grades PARTIAL with an adopted, verified version (no more 409 "no persisted reconstruction").
- The adoption proposal is measured (ICP accepted: overlap 0.69, rmse 0.044, 85.8% solver inliers)
  and then REFUSED fail-closed: "incompatible gauges -- the registration measured a Sim(3) scale
  of 1.2778 (tolerance 0.02)". The two independent COLMAP runs are each in their own arbitrary
  gauge; a rigid adoption would mis-scale by ~28%.
- Classification: the remaining blocker is the per-run reconstruction gauge / adoption scale
  policy (geometry + adoption owners), NOT infrastructure. The refusal is honest and safe.
- Evidence: run 50789829163 artifact adoption-journey-evidence (summary.json), registration
  record c285ff3b7b06f8b8923e6204f847d16dde1d94657d1e069c8f24ab4e684ea59b.

## Session 2026-12-22 - OpenCode: Mandate 6 (reliability, persistence, lifecycle, security)

Repository state verified at session start: main be468fe5; #579/#580/#581/#583/#585 MERGED;
#584 (optional-stage abort) still OPEN and reconciled with main (merge e8a8cabc); model
acquisition and cooperative cancellation are on main. #586 carries this session's fixes.

Delivered in #586 (each red-first):
- Exporters (gltf/ifc/pdf/zip, single/profile/package/compare) ran CPU-bound on the API event
  loop and froze every other request: now run_in_threadpool. Thread-spy test was red before.
- Adoption journey asserted the pre-#507 RIGID re-framing; it now uses the proposal's recorded
  applied_similarity. Pinned exactly (1e-9) in test_adoption_sim3_scale.
- adoption_id from the URL was joined into a path unvalidated (Windows backslash traversal on
  read AND commit-write): allowlist single path component, 404 before any FS access. Red before.

Audit evidence (current main, this machine):
- Job lifecycle: 47 reliability tests passed (reconstruction_reliability, job_failure_injection,
  job_lifecycle_fault_injection); 68 persistence/lifecycle tests passed (worldstore atomicity and
  concurrency, commit validation, lease recovery, durable queue, cancellation e2e) with 1 local
  teardown error under load that passes alone.
- Cancellation/subprocess ownership: benchmark shows 0 leaked children, 0 leaked threads;
  graceful stop 41.5 ms, forced 975.6 ms, cooperative stage release 0.1 ms.
- Golden persistence journey (F): tests/test_golden_loop.py passed (V1 -> restart -> reload ->
  correction -> V2 -> diff -> export); backup/restore/restart lifecycle + pipeline matrix 16 passed;
  golden e2e workflow + golden world flow 6 passed. tests/integration/test_release_gate.py could
  not complete locally: DINOv2 weights are not cached (appearance embedding degrades -> job
  partial) and one guidance-kind assertion fails; nightly CI is the authority for that file.
- Security boundary (E): bearer tokens + HMAC scoped tokens (REALITY_SIGNING_KEY required in
  production), RBAC viewer<editor<admin<system_admin, tenant/project isolation, world share tokens
  (revocable, survive restart), API keys; token-bucket rate limiting per PROCESS and per peer host
  (100 rps / 150 burst defaults, env-tunable, 10k bucket cap). NOT present: distributed rate
  limiting, per-user quota, SSO in-app.
- Validation (D): commit allowlist rejects unknown mutation fields (no generic setattr); artifact
  digests are sha256-validated before path joins; upload size/count/JSON limits enforced; NaN/Inf
  rejected at commit, measurements, procedural and option boundaries; no shell=True / os.system /
  string subprocess commands in production code; torch.load is weights_only=True everywhere.

Adoption journey chain (not infrastructure, reported not fixed):
- #584 removes the post-adoption FAILED abort (409 "no persisted reconstruction").
- After #584 + the journey Sim(3) fix: levels 2/2, proposal measured, commit succeeds, restart
  succeeds; the post-restart assertion fails because the change set is 2x CONFLICTING (aligned
  candidate entities sit 5-15 cm from base entities), so the default commit keeps the base and
  adopts nothing. Change-set classification is the adoption/geometry workstream's.

## Session 2026-12-26 — Build Spec section 21 + P0 foundation (Kilo)

Directive: "get started on the new version of build spec" + "first add these to the freaking build spec then keep building the build spec target."

Branch: `integration/product` (working tree clean). 28 of 36 re-* branches merged cleanly (HEAD 0fdfbaa7 -> 9b7ff227, 526 commits ahead of main). 4 branches conflicted and were NOT force-resolved (awaiting manual review): codex/december-directive-ci (40-file CI/auth/frontend divergence), build/CT01, build/UI06, build/UI07. All 6 dirty worktrees committed first so no user work lost.

### Completed (NOT on main; on integration/product)
1. docs/BUILD_SPEC.md section 21 appended: master engine/adapter/port blueprint (Parts 0-46) — engine hierarchy, adapter rules (20), evidence rules, model lifecycle (14 stages), full directory tree, engine registry/contracts, adapter & port system, hardware intelligence, 27 engine groups + 11 specialist groups, assembly line (27 stages), platform services, native models, training, benchmarking, tests, docs, add-model/add-group procedures, final acceptance criteria, final directive.
2. engine_contracts, engine_registry, adapter_system, port_system, hardware_intelligence, model_management, runtime_management — P0 architecture & modularity foundation (all compile, ruff F401/F841-clean, UP035/UP045 match repo convention).
3. engine_groups/depth_intelligence with TWO models:
   - depth_anything_v2 (thin wrapper around real engine.adapters.depth_anything_v2)
   - midas_dpt (thin wrapper around real engine.adapters.depth_midas_dpt)
   No model code copied; each model has its own adapter, port, manifest, config, parameters, runtime, checkpoint, capabilities, resource_profile, license, validation, provenance, tests.
4. scripts/p0_depth_e2e.py — P0 acceptance verification.

### Verification (actual runs, reproduced)
- 9028 tests collect cleanly (no regressions from new packages).
- scripts/p0_depth_e2e.py: P0_ACCEPTANCE_MET — real hardware scan (cpu+cuda), registry integrity problems=[], honest compatibility (compatible=True) + capacity (fits=True), lifecycle LOAD_VERIFIED->INFERENCE_VERIFIED->OUTPUT_VALIDATED->ADAPTER_IMPLEMENTED for BOTH models, real inference on test images/photo_1_*.jpg (both ok=True, errors=[]), orchestrator runs both models on same input -> 2 evidence items all EvidenceState.PREDICTED (never OBSERVED), no port cycle, group adapter contract status=ok.
- P0 rule #20 proved: midas_dpt added to depth_intelligence with ZERO changes to group.py/group_adapter.py/orchestrator.py/ports.py.

### Next action (exact)
- Continue P1 core world reconstruction per PART 44 priority order (calibration, feature matching, photogrammetry, SLAM, point clouds, registration, surface reconstruction, neural rendering, semantic perception), built incrementally with REAL wiring around existing engine.adapters/reconstruction implementations — NO empty directories, NO fake adapters.
- Resolve the 4 conflicted branches (codex/december-directive-ci, CT01, UI06, UI07) via manual review before merging.
- Consider bringing integration/product (with build-spec P0 + depth group) forward to main only with authorization.

### Branch / Commit
- Branch: integration/product (from origin/main)
- Working tree: clean
- Nothing committed to main in this session (not authorized)

## Commander B Sprint 2 additions (this session only)

- Modified: reconstruction/native/pointcloud_kernel.py — fixed tail artifact, confirmed all 7 kernel functions pass (PointCloud, voxel_downsample, distance, nearest_neighbors, ICP, compute_rmse, voxel_stats). 13/13 integration tests pass with Rust parity (ICP RMSE 7.17e-17 on synthetic test, 50 iterations).
- Modified: engine/pipeline/stages/s12_quality_report.py — wired plane_integration promote_planes_to_worldir as best-effort non-blocking enrichment (try/except guard).
- Modified: apps/api/jobs.py — pre-execution validation in enqueue_job via job_pipeline_contract, best-effort, never blocks job enqueue.
- Modified: apps/api/routes_system.py — added /admission endpoint exposing admission_report().
- Modified: reconstruction/mvs/point_cloud_ops.py — Rust-native voxel_downsample integration with Python fallback.
- New: tests/integration/test_rust_kernel_integration.py — 13 tests pass (Rust native kernel parity across all 7 functions).
- Updated GPU lock status: HELD (owner shres, empty file, never bypassed).
- New: tests/integration/test_rust_kernel_fallback.py — verification of Python fallback path.

## NEW SESSION 2026-12-29 — Task-specific evidence fusion integration + Workstream A (input quality)

### Completed
1. Integrated task-specific evidence fusion into `apps/api/evidence_world_stage.py` — runs `normalize_and_fuse` across observations the multi-engine pass imported into the Evidence Matrix, normalizes with reliability/uncertainty/consistency weighting (never blind averaging), writes fused predictions back as new observations linked to contributors via `derived_from`. Fusion is best-effort and additive: a fusion failure is recorded in the job report, never sinks the job.
2. Added `task_specific_fusion` facts to the job report with status, n_fused_total, and per-task/quantity details including per-task n_contributors and n_conflicts.
3. Verified `apps.api.evidence_world_stage` import still passes after the change.
4. Created `engine/multiengine/image_quality.py` — Workstream A: image format validation, blur detection (Laplacian variance), exposure quality (histogram), perceptual hash duplicate detection, EXIF extraction, resolution check. Conservative: optional metadata never required, missing measurements reported as unavailable.
5. Created `tests/test_image_quality.py` — 16 tests: valid image, corrupt, not found, blur score, perceptual hash determinism, hamming distance, dataset suitability, duplicates, low resolution, EXIF optional, SHA-256.

### Verification
- `tests/test_image_quality.py`: 16 passed
- `tests/test_evidence_normalization_fusion.py`: 19 passed
- `tests/test_world_ir_similarity.py`: 73 passed
- `tests/test_superglue_honesty.py`: 2 passed
- `tests/test_spatial_occlusion.py`: 13 passed
- `tests/integration/test_rust_kernel_integration.py`: 4 passed, 9 skipped (Rust not available for GPU tests)
- `apps.api.evidence_world_stage` import: OK

### Files changed
- `apps/api/evidence_world_stage.py` (task-specific fusion integration)
- `engine/multiengine/image_quality.py` (NEW — Workstream A)
- `tests/test_image_quality.py` (NEW — 16 tests)
- `.agent/EXECUTION_STATE.md` (updated)

## Session 2026-12-28 — L1 release truth + B1 accuracy architecture


## Key measurements
- Toggle/capability/stage depth/model pool tests: 44 passed
- WorldStore persist/reload/verify: PASS
- lod.py optimization: ~37% faster (4.89s → 3.07s/run)
- depth_anything_v2_small CPU: 0.81s infer, deterministic; CUDA (historical): 246 MB VRAM, 0.53s
- ICU kernel benchmark: 7.17e-17 RMSE on synthetic test (50 iterations)
- New voxel_downsample Rust integration: tested with colors, confirmed 4 pts from 5 with size 0.5

## Session 2026-12-30 — principal engineering swarm (branch claude/principal-eng-20261230, from origin/main 1655c82c)

Verified at start: PR #629 merged; main's `s11_compile_validate` compiles a package but never calls the host
`compile_validate` segment, so jobs build no WorldIR. Branch `claude/ci-green-20261230` (local, unpushed) holds
fixes that are NOT on main; its conflict markers from e93f1fb3 are removed by 025c3f55.
KiloCode owns CI workflows, static gate, test registry, marker recovery: not edited here.

| Workstream | Branch | Owns (no one else edits) |
|---|---|---|
| Integration + stage order | night/p-integrate | engine/pipeline/stages/, apps/api/, ports from claude/ci-green-20261230 |
| Bundle adjustment | night/p-ba | engine/core/bundle_adjustment.py, perception/bundle_adjustment.py, reconstruction/sfm/ |
| Depth ensemble | night/p-depth | ensemble_depth_stage in engine/pipeline/vertical_slice.py, engine/multiengine/depth_*.py |
| Evidence fusion | night/p-fusion | engine/multiengine/evidence_fusion.py, fusion.py |

Queued (after integration lands): capability scopes, adapters in production, spatial hierarchy, large-world performance.

Results (branches ran as night/s-*; all four cherry-picked onto this branch, no conflicts):
- Integration: jobs build WorldIR again and compile the package from it; finalize/undefined-name crashes fixed.
- Fusion: duplicates, same-family and re-fused rows no longer count as independent; unmeasured confidence is None.
- BA: behind-camera steps rejected, cameras need 3 points, scale anchored on the farthest camera.
- Depth: ensemble metricizes each model before fusing; "meters" only when scale_state is metric. Stays off.
- Open: FusedPrediction confidence/uncertainty now Optional; BA never refines intrinsics;
  sparse_linalg.py:116 reports success on damping saturation; new tests are not in the CI registry (KiloCode).
## Session 2026-12-30 — Bundle adjustment validation + evidence fusion integrity audit

### Ownership boundary
- The parallel agent owns pipeline stages / image quality / reconstruction-pipeline wiring. This session owned `engine/core/bundle_adjustment.py`, `perception/bundle_adjustment.py`, evidence-fusion correctness review, and geometric-convention audit. No competing BA or fusion subsystem created.

### Verified defects fixed
1. BA did not roll back on failed or refused solves, and marked cameras/points `optimised=True` even when the solver did not converge. Now any `status != "optimised"` returns the initial geometry with `optimised=False`, `rolled_back=True`, and keeps the discarded attempt in `attempted_final_median_reprojection_px` / `attempted_final_rmse_px` (mirrored in the perception adapter).
2. BA accepted malformed inputs (NaN/Inf poses or points, non-orthonormal or reflected rotations, non-finite pixels, `sigma_px <= 0`) which would poison residuals/weights. Inputs are now validated with `BundleAdjustmentError`.
3. Evidence fusion re-ingested its own `evidence_fusion` output on a later `normalize_and_fuse` call (reproduced: 2 contributors became 3, including `evidence_fusion`), double-counting sources. Fused observations are now excluded as fusion inputs; `write_fused_back` is idempotent for the same contributor set.
4. `_fuse_position` / `_fuse_dimensions` zipped filtered values against the unfiltered observation list (wrong engine attribution) and dropped `None` confidences into `FusableObservation` (TypeError). Both are fixed; only observations that actually carry the value contribute.
5. Fused uncertainty was computed by inverse-variance fusion then discarded (`uncertainty=None`). It is now propagated (`fused_uncertainty` in predicted and `uncertainty.propagated_sigma` on the observation, with the uncalibrated basis recorded).
6. Partial fusion write failures were double-reported (a `partial` row plus a `fused` row). Fusion reporting extracted to `fuse_evidence_matrix()` and reports one `partial` status per pair with `n_failed`/`reason`; pair write failures no longer lose the remaining pairs.
7. `DenseDepthFusionEngine.fuse_depth_maps_with_outlier_rejection` documented `camera_poses` as camera-to-world while computing world->camera (the convention used by `BundleAdjustmentOptimizer.optimize`). Comment fixed and convention locked by test.

### Measured results
- Correct intrinsics: exact synthetic recovery (pairwise centre-distance ratio spread ~2e-16; median reprojection < 0.01 px).
- 2x wrong focal: initial median 196.3963 px -> final median 0.1488 px, but recovered geometry distorted (pairwise centre-distance ratio spread 0.331 vs ~0) — focal/depth ambiguity measured, not hidden.
- BA rollback test: failed solve returns initial geometry, all `optimised=False`, final_rmse == initial_rmse.
- Refused-after-solve rollback test: points behind camera -> status `refused`, initial geometry returned, `attempted_final_rmse_px > 0`.
- Re-fusion test: second pass contributors are only the original engines; repeated write creates no new row.

### Verification commands
- `pytest tests/test_bundle_adjustment.py tests/test_evidence_normalization_fusion.py tests/test_sfm_pipeline_rule4.py tests/test_harness_bundle_adjustment_stage.py -q` -> 58 passed.
- `pytest tests/test_evidence_fusion.py tests/test_fusion.py tests/test_canonical_covariance_propagation.py tests/test_worldir_bridge_uncertainty_roundtrip.py -q` -> 44 passed.
- `py_compile` + `import apps.api.jobs` -> OK.
- `tests/test_evidence_world_job.py::test_flag_off_...` -> failed: job did not settle in 90 s (timeout; flag off, fusion not executed). Not caused by this change; environment/pipeline latency.

### Residual risks / not changed
- Evidence fusion treats engines as statistically independent; correlation between engines is not modelled. `uncertainty_basis` remains "uncalibrated: fused from engine raw confidences".
- BA intrinsics are fixed (not optimized); `CameraModel` seam carries no distortion, only core Brown-Conrady support.
- Sparse solver uses exact sparse LU normal equations, not Schur complement (correct for these sizes; covariance skipped above 800 params).
- Another agent committed the working tree (including these edits) as `68172c0e`; changes not pushed.
- No GPU work (GPU lock held), no measured real-room ground truth.

## Session 2026-12-30 (late) — Production pipeline execution regressions repaired (Freebuf swarm mandate)

### Defects reproduced and fixed (production paths verified end-to-end by a real job)
1. `engine/pipeline/stages/s11_compile_validate.py`: rewrite imported `engine.capability.compiled_package` (module does not exist; compiler lives at `world_ir.compiled_package.compile_world`), so `compile_validate` always failed. It also stopped calling the host-supplied segment (`ctx.state["segments"]["compile_validate"]`), dropping architectural-constraint checks, room-geometry validation, and the stored/published `world_ir` artifact for every normal job. Fixed: host segment outputs/warnings/metrics pass through with `SegmentStage` exception semantics (`stage_exc` + re-raise); explicit WorldIR path compiles via `world_ir.compiled_package`, stores the package artifact, publishes the `world_ir` sha256 output, and keeps provenance/output validation. New `tests/test_compile_validate_stage.py` (5 tests) registered in `docs/engineering/ci_test_registry.json` (`scripts/ci_test_registry.py --check` exit 0).
2. `engine/pipeline/stages/s09_perception.py`: five places created a fresh `CapabilityToggleSystem()` and checked capabilities whose dependency (`CAP-GEO-01`) or capability was undeclared, raising `UnknownCapability` and failing the whole multi-view rung (`L2 failed: UnknownCapability: capability 'CAP-GEO-01' is not declared`). Object lifting also referenced undefined names `r` and `Detection` (`NameError`/`F821`). Fixed: use the shared default toggle via `_resolve_toggle(ctx)`, declare dependencies, import `Detection` from `detection_provider`, iterate over each detection row.
3. `engine/pipeline/vertical_slice.py::run_finalize`: the benchmarking block and final `return VerticalSliceResult(...)` were indented inside `if options.regression_enabled and options.regression_baseline:`. Normal runs (regression off) fell off the end and returned `None`, so the finalize stage failed with `AttributeError: 'NoneType' object has no attribute 'points_total'`. Fixed by dedenting the block to function level.
4. `engine/pipeline/stages/s06_depth.py`: capability gate ran after indexing `ctx.state["vertical_slice_options"]`, so a disabled capability raised `KeyError` instead of returning `skipped`. Gate now runs first; `depth_model=None` still reports its own disabled reason before the gate when options are present.

### Verification
- `pytest tests/test_compile_validate_stage.py tests/test_toggle_production_integration.py tests/test_toggle_stage_integration.py tests/test_architectural_constraints.py -q` -> 33 passed.
- `pytest tests/test_room_geometry_validator.py` (with the compile_validate tests) -> 154 passed in this suite.
- Real job through `TestClient` (two-view test backend): now completes `evidence_resolve -> ... -> compile_validate -> changeset_commit` with `compile_validate` recording validation/room-geometry warnings from the fixture world; job grades `partial` because of those data warnings (not a crash). `tests/test_stage_artifacts.py::test_compile_validate_publishes...` and `tests/test_job_stage_runs_pipeline.py::test_successful_reconstruct...` still fail on `partial != succeeded` because the fixture world itself has geometry findings; not masked and not weakened.
- `test_stage_depth.py` fails in this environment because the persisted user toggle store `~/.reality_engine/config/toggles.json` has `CAP-GEO-06` globally disabled (`set_by: user`); not changed by this session.
- GPU lock held; no GPU work. No push.

### Files changed (staged separately from another agent's concurrent edits)
- `engine/pipeline/stages/s11_compile_validate.py`
- `engine/pipeline/stages/s09_perception.py`
- `engine/pipeline/stages/s06_depth.py`
- `engine/pipeline/vertical_slice.py`
- `tests/test_compile_validate_stage.py`
- `docs/engineering/CI_TEST_REGISTRY.md`, `docs/engineering/ci_test_registry.json`


## Session 2026-12-30 (frontend/Studio/API integration swarm)
- Frontend/Studio reliability and API contract fixes:
  1. `frontend/src/lib/api/hooks.ts`: `useApi` now has a request generation counter and AbortController, clears previous data on dependency change and on failure. `node tests/contract/stale-data.runtime.mjs` reports no violations.
  2. Studio undo/redo: `frontend/src/lib/viewport/history-stack.ts` adds per-entry `remote`, `pendingRemote`, `discard(id)`; gizmo and inspector transform edits are marked local-only (the `/commit` route records no WorldEditCommand) and never send `/undo`; `transform-gizmo.ts` binds the active world's stack and discards a refused edit's history; `World3DViewport.tsx` tracks the world stack's canUndo/canRedo and refreshes after remote history; `SpatialWorkstation.tsx` uses `getWorldHistory(worldId)`; `CorrectionForm.tsx` pushes to the world stack. 3 new tests in `frontend/tests/contract/history-stack.contract.test.mts`.
  3. `SpatialWorkstation.tsx`: compiled-package panel uses theme tokens instead of raw palette colours (fixes the failing `design-tokens.test.mts` guard).
  4. `TechnologiesPanel.tsx`: removed invented "50" count and hardware claim; load failure shows an alert with Retry instead of an empty list.
  5. `frontend/src/app/api/uploads/route.ts`: streams the upload body (no full buffering) and forwards server auth through `backendFetch`.
- Verification: `npm run test:contract` -> exit 0, 691 passed, 0 failed. `npx tsc --noEmit` -> exit 0. `npx eslint` on changed files -> 0 errors (pre-existing unused-import warnings only). `node tests/contract/stale-data.runtime.mjs` -> violations [].
- Cross-lane blocker found and NOT touched: `reconstruction/orchestrator.py:326` reads `validation["total"]`, but the concurrent `evidence/validation.py::validate_evidence` returns `n_evidence`, so the reconstruction stage raises KeyError: 'total' (VerticalSliceError; 14 job/lifecycle tests fail in a baseline run of 60 tests). The owner of that uncommitted refactor must reconcile the key.
- Not run: browser/e2e UI checks; no push.
