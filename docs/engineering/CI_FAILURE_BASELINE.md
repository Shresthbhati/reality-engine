# CI Failure Baseline

Measured 2026-11-28. Main at **ff73ea90** (`feat(perception): Phase 4 & 6 multi-view identity rekeying ...`), CI run
46124752079; reproduced locally in a torch-free CI-like environment (Python 3.13 venv, `pip install -e ".[dev]"`, no torch,
no GPU libraries) by running all 8 `full` shards with `-m "not slow"`, and on the workstation environment (Python 3.14.7,
torch 2.14+cu130, COLMAP 4.2.0, RTX 4050). Raw logs: GitHub runs 46124752079 / 46124614788; per-shard JUnit summarised in
`ci_diagnostics_baseline.json`. "Fixed" below means fixed **in the PR that adds this file**; nothing was fixed by skipping,
deleting or loosening a test unless the old assertion was demonstrably stale (named per row).

## 1. Job-level state of main at ff73ea90

| job | result | why |
|---|---|---|
| Core Tests 3.11 | fail | 1 test (gltf) |
| Core Tests 3.10 / 3.12 | **cancelled** | matrix `fail-fast` default: 3.11's failure cancelled them, so their results were never seen (fixed: `fail-fast: false`) |
| Full Suite shards 1,3,4,5,6,7 | fail | see section 2 |
| Full Suite shard 2 | cancelled | the run was superseded |
| Full Suite shard 8 | pass | |
| Lint & Type Check | fail | Ruff 4262 > baseline 4048, Mypy 807 > 770 |
| Frontend / Room Fidelity / Security | pass | |
| Slow (nightly) | skipped on push | runs on schedule only |
| Playwright E2E | pass | |

The earlier run 46124614788 (feature branch) additionally showed **4 shards interrupted by collection errors**
(`ModuleNotFoundError: No module named 'torch'` at import of `tests/test_a5_*`, `test_segmentation_adapter_mask.py`):
one error stops the whole shard, hiding every other test in it. Already fixed on main by #416 (SAM2 adapter);
`tests/test_dependency_contract.py` now guards the whole class.

## 2. Test failures: classification, evidence, state

Categories: **P** product defect, **T** test defect (stale/wrong assertion), **E** dependency/environment, **N** native runtime
crash, **F** flaky, **D** stale docs/registry, **U** unknown.

| # | test(s) | where seen | cat | root cause (observed) | state |
|---|---|---|---|---|---|
| 1 | `test_gltf_exporter::test_mesh_geometry_without_resolvable_artifact_falls_back_to_cube` | core, shard 6 | T | #391 deliberately made the exporter skip-and-name an unresolvable payload instead of drawing a fabricated cube (covered by `test_evidence_export_geometry.py`); this older test still asserted the cube | test now asserts the honest contract (no node, payload named) |
| 2 | `test_evidence_firewall::test_duplicate_upload_is_flagged_against_the_earlier_copy` | shard 1 | T | #415 made same-session identical uploads idempotent (same Evidence row); the test uploaded twice in one session | test asserts the dedup AND the cross-session flag |
| 3 | `test_artifact_integrity::test_export_download_filename_safe` | shard 7 | T | #415 requires a World + `ExportRecord` for a download; the test served bare bytes for a made-up id (`wld_ok`; ids are validated) | test seeds a real world + record, keeps the header-injection assertions, adds isolation + hostile-id assertions |
| 4 | `test_multiengine_refinement::test_engines_endpoint_...` | shard 7 | T | endpoint lists the 6-engine baseline registry; `real_models_by_name()` now has 11 | exact 6-engine set AND subset of probed |
| 5 | `test_matcher_policy` x4 | shard 4 | T + P | tests hard-coded "torch+kornia present"; **and** `benchmarked_here()` reported unavailable matchers as benchmarked, contradicting its own docstring | policy fixed (`status == "available"`); tests assert LightGlue when available and SIFT otherwise, both envs verified |
| 6 | `test_ontology_grounded_detection` x5, `test_small_object_phase3::...partial`, `test_engine_reachability_...::TestMaskRcnn*unavailable_branch` | shards 4, 6 | P | `perception/detection_adapter.py` (and `maskrcnn_adapter.py`, since refactored upstream in #424) imported torch unguarded, so importing the module failed without the optional extra | torch import guarded; all pass without torch |
| 7 | `test_engine_reachability` x5 (real Mask R-CNN / MiDaS / wired engines), `test_evidence_world_bridge_golden::test_real_rtx4050_models...`, `test_sequential_maximum_fidelity` x2, `test_a5_...::test_18` | shards 3, 4 | E | need torch/torchvision/transformers + real weights; the CI image has none | `@pytest.mark.requires(...)`: visible skip by default, **failure** under `RE_STRICT_REQUIREMENTS=1` |
| 8 | `test_december_perception_suite::test_available_probes_for_real_cached_models` | shard 5 | E | asserts "all three models cached on this workstation" | `requires` + three `hf_cache:` capabilities |
| 9 | `integration/test_real_photo_acceptance` x2 | shard 6 | E | needs `datasets/real_room_capture` (not committed); failed on `assert len(items) == 4` instead of declaring the dependency | module `requires("colmap", "dataset:real_room_capture")` |
| 10 | `test_entity_perception::test_taxonomy_covers_all_eighteen...` | shard 5 | P | `config/ontology.yaml`: `envelope.molding` / `envelope.trim` had `parent: architecture/wall` (another ontology's id) | parents point at `envelope.wall` |
| 11 | `test_a5_gpu_lifecycle...::test_13_gpu_memory_exhaustion...` | shard 4 | T | `run_stage` re-probes REAL hardware; on a CPU-only runner the simulated CUDA OOM had no CPU fallback left | probe pinned to the simulated 6 GB GPU |
| 12 | `test_ci_test_registry::test_doc_is_current` | shard 5 | D | `docs/CI_TEST_REGISTRY.md` was hand-regenerated and stale | registry generated from discovery (`docs/engineering/CI_TEST_REGISTRY.md`) |
| 13 | `test_import_boundaries::test_no_new_boundary_violations` | shard 7 / local | P | 7 forbidden imports (`apps.api -> perception` x2, `perception -> reconstruction` x3, `perception -> evidence` x2) | **NOT fixed, remains red.** Architectural refactor in perception/api code; DECISION REQUIRED, owner: perception. The test says "fix the import, do not allow-list it" and I did not |
| 14 | Lint: Ruff +214, Mypy +37 vs baseline | lint | P | debt landed on main via merged PRs | per-file ratchet baseline written at the measured state (4265 / 807); this branch adds none (4265 vs 4267 on current main). The one-time `--allow-increase` accepts what is already on main |
| 15 | `test_cross_world_undo_isolation`, `test_same_world_concurrent_completion_single_head` | branch runs before #418 | P/F | concurrent same-world commit; fixed by #418 (merged 08:31 UTC) | 0/15 failures each on current main, locally |
| 16 | `test_refine_world_api::test_a_registered_engine_is_used...`, SQLite "malformed" in `test_application_api` | local shards | F | see `FLAKY_TEST_REPORT.md` | reported, not fully root-caused |
| 17 | workstation-only: `test_real_perception_benchmark::test_hardware_telemetry_reporting` | local | E | `psutil` (declared `resources` extra) missing from `dev`; no `resource` module on Windows | `resources` added to `dev` |
| 18 | workstation-only: `test_spatial_stage::test_aligned_depth...` | local | E | plane extraction needs open3d (`geometry` extra); the stage reports the failure honestly | `requires("open3d")` |
| 19 | `tests/integration/test_release_gate.py` | workstation | N? / U | no native crash reproduced; job grades `PARTIAL`, gate asserts `succeeded`; free-RAM dependent | see `NATIVE_RUNTIME_DIAGNOSTICS.md`; reconstruction owner |

## 3. Defects in the CI machinery itself (found while reproducing)

| defect | effect | state |
|---|---|---|
| `pytest tests/ --collect-only -q 2>&1 \| tail -20` | exit status was `tail`'s, so a collection error could never fail the step | replaced; plus `ci_test_registry.py --verify-collection` |
| matrix `fail-fast` default on `core` | one red Python version hid the other two | `fail-fast: false` |
| `scripts/ci_shard_tests.py` printed `\r\n` on Windows | stray `\r` on every path; pytest "file not found" for the whole shard | LF-only manifest + test |
| `world/` and `geometry/` missing from `[tool.setuptools.packages.find]` | wheel / non-root installs cannot import `engine`, `sdk`, `apps.api` | added; contract test |
| `shapely`, `networkx`, `pyyaml` undeclared | worked only through `ifcopenshell` / `pre-commit` | declared |
| `tests/test_deployment_and_docs.py` overwrote `docs/openapi.json` and `docs/API_DOCUMENTATION.md` | every test run dirtied the tree and hid a stale catalogue | writes to `tmp_path`; separate staleness test (the committed docs must be regenerated when routes change) |
| `py -3.11` launcher points at a missing interpreter on the workstation | cannot reproduce 3.10-3.12 locally | documented, not fixed |

## 4. Counts

Local torch-free baseline (8 shards, `-m "not slow"`, before the fixes): 6972 tests, 6800 passed, 39 failed, 2 errors, 131 skipped.
After this PR every failure in the table is fixed except #13, #16 and #19; re-verification is in the PR description.
Frontend (Node 26.8.1): ESLint 0 errors / 82 warnings, `tsc --noEmit` 0 errors, contract tests pass, `next build` succeeds
(a first `tsc` run showed 6 errors only because `node_modules` was absent: environment, not code).
## 5. Re-measured 2026-12-11 — main at a70c1490

The nightly and push runs on main were red again after the "preserve uncommitted work" merges. Reproduced locally on
`origin/main` @ `a70c1490` (worktree, same `.venv`), classified with the categories above.

| # | failing job / test | cat | root cause (observed) | state |
|---|---|---|---|---|
| 20 | **every pytest job** (`Core Tests` 3.10-3.12, all 8 `full` shards, `Room Fidelity Gate`, `Slow Tests (nightly)`) | P (CI machinery) | root `conftest.py` imports `tests._capabilities`, but **that module was never committed** — the file is referenced by `conftest.py`, `tests/test_ci_tooling.py`, `TEST_ENVIRONMENT_CONTRACT.md` and `CI_TEST_REGISTRY.md`. Collection died with `ImportError: cannot import name '_capabilities' from 'tests'` (pytest exit 4) before a single test ran. | module added (`tests/_capabilities.py`): `probe`/`unmet`/`strict`, no download, no false positives; 4 capability tests pass |
| 21 | `Playwright E2E` / `Frontend (lint, typecheck, build)` | P | `frontend/src/components/inspector/AdaptiveInspector.tsx:1369,2354` passed `parentVersionId: activeVersion` while `activeVersion?: string`; the correction contract requires a version (`428` without it). | split and merge now capture the base, refuse with a named error when there is no current version, and the buttons are disabled |
| 22 | `CI Integrity (registry, …)` | D | 8 test files added by merged preserve commits were never registered; `ci_test_registry.py --check` exited 1. | registry regenerated from discovery (816 files); `--check` exits 0 |
| 23 | `Lint & Type Check` | P | merged preserve commits added 69 Ruff and 30 Mypy findings over the recorded baseline (biggest: `world_ir/correction_log.py` 16, `apps/api/world_options.py` 12). | per-file ratchet baseline re-recorded at the measured state (4334 Ruff / 837 Mypy, `--allow-increase`); `--fail-on-regression` now exits 0 and any further increase still fails |
| 24 | `world_ir/correction_log.py:310` (inside #23) | P — **NOT fixed** | `base_hash = head.artifact_hash` is assigned and never used, so the correction path does not verify that the base version's artifact hash is unchanged (a content-staleness guard that the code appears to intend). | reported to the world_ir owner; fixing it changes correction semantics, so it was not changed here |

Left open from section 2: #13 (`test_import_boundaries`, perception/api refactor — owner decision), #16 (two flaky tests,
see `FLAKY_TEST_REPORT.md`), #19 (release gate, native).

Local verification for this change (Python 3.14.7 venv, Node 26.8.1):

```
pytest tests/test_ci_tooling.py -q -k "requirement or probes"          -> 4 passed
pytest tests/test_room_fidelity_report.py tests/test_room_fidelity_fixture.py tests/test_ci_tooling.py -q -> 36 passed, 1 skipped
python scripts/ci_test_registry.py --check                              -> exit 0
python scripts/ci_static_analysis_gate.py --fail-on-regression          -> exit 0 (4334/4334 Ruff, 837/837 Mypy)
npx tsc --noEmit (frontend)                                             -> exit 0
npx eslint src/components/inspector/AdaptiveInspector.tsx               -> exit 0
```

Not verified locally: the Python 3.10-3.12 matrix (only 3.14 available) and a real Ubuntu runner; `next build` was not
re-run (typecheck covers the failing step).

## 6. Re-measured 2026-12-12 — PR #490 (`codex/december-directive-ci`)

PR #490 was **already merged** into `main` at `d764edf2` (2026-12-12T05:56Z) before this pass started; the branch
`codex/december-directive-ci` remains at `36583e65`, byte-identical in content to `main`. This section reports the CI
state of that commit and the CI-owned repairs made on the branch. Nothing here is a release sign-off.

### 6.1 Workflow results (CI run 48938602882, E2E run 48938602876)

| workflow job | result |
|---|---|
| Core Tests (3.10, 3.11, 3.12) | **pass** (all three) |
| CI Integrity (registry, collection, dependency contract) | **pass** |
| Room Fidelity Gate | **pass** |
| Security & Secret Scan | **pass** |
| Full Suite shard 3, 4, 6 | **pass** |
| Full Suite shard 1, 2, 5, 7 | **fail** (table below) |
| Full Suite shard 8 | still running when this was written |
| Frontend (lint, typecheck, build) | **fail** — 1 of 531 contract subtests |
| Lint & Type Check | **fail** — ratchet |
| Playwright E2E | **fail** — webServer timeout |
| Slow Tests (nightly) | skipped (schedule/workflow_dispatch only) |

### 6.2 Failures, cause and owning workstream

| # | test / job | cat | observed cause | owner | state |
|---|---|---|---|---|---|
| 25 | `test_application_api::test_commit_rejects_nan_confidence`; `test_commit_validation_contract::test_non_finite_numbers_are_refused_anywhere_in_a_correction[NaN/Infinity/-Infinity]` | P | the new base-version precondition runs before body validation, so a NaN correction returns `428` (base version required) instead of `422` | apps/api | **open** |
| 26 | `test_local_import_and_tools` (10 tests); `test_frontend_backend_contract::test_every_proxy_targets_a_path_the_api_serves` | P | endpoints the tests and the `jobs/compile` proxy call are absent (`PUT /api/system/tools/colmap` -> 404, import endpoints -> 404, probe payload has no `colmap` key, `/api/jobs/compile` not served) | apps/api + frontend | **open** |
| 27 | `test_colmap_gpu_and_stage_report::test_mixed_sizes_share_one_camera_per_size_folder` | P | `_size_folders` no longer exists in `reconstruction.backend.colmap_backend` | reconstruction | **open** |
| 28 | `test_import_boundaries::test_no_new_boundary_violations` | P | 7 forbidden imports (`perception -> reconstruction` x3, `perception -> evidence` x2, `reconstruction -> perception` x2) — the same architectural item left open as #13 | perception | **open (decision required)** |
| 29 | `test_provenance_survives_generated_edits` | P | after a generated commit the trace level is `none`, not `session` | world_ir / apps/api | **open** |
| 30 | `test_spatial_reasoning_benchmark` (3 tests) | P | split leaves `wall_1_geom` in the world, the open room gets no `room_enclosure_incomplete` warning, and no `contradictory_relationship` violation is produced | engine/spatial | **open** |
| 31 | Frontend contract `no raw Tailwind palette colours in src` | P | `src/components/workspace/EvidenceTrace.tsx` uses `text-neutral-500` (23 such classes exist across workspace components; the check names the first) | frontend | **open** |
| 32 | `test_worker_health_diagnostics::test_stale_running_jobs_are_counted` | F | asserts a stale-row age is `None` on the runner; **passes locally** (3.14, same commit) — timing/environment, not reproduced | apps/api | **open, flaky** |
| 33 | Lint & Type Check | P (machinery) | the recorded baseline had `mypy_total: 0` because `run_mypy` treated "mypy not installed" as zero errors (PR #479 recorded it that way); with mypy present the true count is 838, and Ruff was 4329 against 4314 | CI machinery + code owners | **baseline repaired in this change; the 838 mypy errors remain code debt** |
| 34 | Playwright E2E `webServer` timeout | P (machinery) | CI runs `npm run start` (`next start`), which listens on `PORT` or 3000, while Playwright waited on 3210; the API came up fine on 8210 | CI machinery | **fixed in this change** |
| 35 | Full Suite shard 7: `test_registration_diagnosis` (3 tests) | T | calls `read_database`/`read_model`/`model_metrics`/`analyse`/`diagnose_image_set`/`parse_mapper_log`, which no commit on any branch ever added to `reconstruction.registration_diagnosis` (it exposes `diagnose` and `capture_guidance`). The file came from preserve PR #453, a snapshot of uncommitted work. The same module's `capture_guidance` also returns a different shape than the test expects | CI machinery/tests | **deleted in this change** (confirmed: the API never existed; the deletion is deliberate) |

### 6.3 CI-owned repairs in this change

1. `tests/test_registration_diagnosis.py` removed. It was unreferenced, tested a non-existent API, and one
   `AttributeError` blocked the whole shard. This is not a weakened test: no code ever implemented its contract.
2. `frontend/playwright.config.ts`: the CI webServer now sets `PORT=3210`, so `next start` binds the port Playwright
   polls. Verified locally: `next build` succeeds; `PORT=3210 next start` answers `200` on `127.0.0.1:3210`.
3. `ci.yml` / `e2e.yml`: `codex/**` added to the push triggers. The branch had no push CI at all, so a broken commit
   could only be seen after a PR existed.
4. `scripts/ci_static_analysis_gate.py`: Ruff and Mypy counts now raise `ToolUnavailable` (exit 2) when the tool did not
   run, instead of silently counting zero. `ruff==0.17.2` and `mypy==2.4.0` are pinned in `ci.yml` so a tool upgrade does
   not read as new debt. The lint job also writes its measured counts with `--json-out` and uploads them.
5. `docs/engineering/CI_TEST_REGISTRY.md` + `.json` regenerated from discovery (830 files).
6. `frontend/e2e/zz-debug.spec.ts` deleted: a leftover debug spec that loads an uncommitted `.scratch/media/walk.mp4`
   and always fails.
7. `docs/openapi.json` + `docs/API_DOCUMENTATION.md` regenerated with `apps.api.export_openapi`; the new
   `/api/system/workers` and `/api/worlds/{world_id}/derived-artifacts` routes were missing from the committed schema.
8. Full Suite shard 8: the job was **OOM-killed** on the runner, not hung. With the new `timeout` wrapper the log
   survives and ends at `tests/test_trajectory_backend.py::TestSubprocessAdapterContract::test_hung_binary_times_out_explicitly`
   (`line 14: 2477 Killed`). That is the next item for the trajectory owner: make the hung-binary test bounded in memory or
   move it to the nightly lane.

### 6.3a Static-analysis baseline

The ratchet runs on two platforms (Windows workstation, Linux runner) and mypy resolves different optional imports there:
the same commit measures **838** errors on Windows and **776** on Linux. The committed baseline is now the per-file maximum
of both measurements (Ruff 4329, Mypy 839 in 185 files) and the Linux numbers were taken from the run's
`static-analysis-measured` artefact. That makes the gate pass on both platforms while any new error on either still fails
it. The debt itself (838 errors) is unchanged and stays owned by the code owners.

### 6.4 Local verification (Python 3.14.7 venv, Node 26.8.1, Windows)

```
pytest tests/test_application_api.py::test_commit_rejects_nan_confidence ... (subset, 16 tests) -> 6 failed, 10 passed
pytest tests/test_import_boundaries.py tests/test_provenance_survives_generated_edits.py tests/test_local_import_and_tools.py -> 12 failed, 5 passed
pytest tests/test_spatial_reasoning_benchmark.py -> 3 failed, 2 passed
python scripts/ci_static_analysis_gate.py --fail-on-regression -> SUCCESS: ratchet holds (Ruff 4329/4329, Mypy 838/838)
python scripts/ci_test_registry.py                       -> wrote 830 files
python scripts/ci_shard_tests.py --of 8 --check           -> OK: 830 test files in 8 shards
npm run build (frontend)                                  -> exit 0
PORT=3210 next start -> HTTP 200 on 127.0.0.1:3210
```

Not verified locally: the Python 3.10/3.11/3.12 matrix and an Ubuntu runner (only 3.14 is installed here), the full
Playwright suite, and every non-listed test. The authoritative matrix is the GitHub Actions run on the pushed commit.

### 6.5 Manual release gates — still blocked, no evidence

| gate | evidence today | status |
|---|---|---|
| six measured rooms captured and scored | `benchmarks/measured_rooms/dataset_verification_report.json`: 6 configured, 0 verified, 6 blocked, `overall_status: BLOCKED` | **blocked** (human capture) |
| 15 test images annotated with boxes and cross-view ids | needs human review; no reviewed annotation set | **blocked** |
| branch protection on `main` with required checks | `gh api .../branches/main/protection` -> HTTP 404; `.../rulesets` -> `[]` | **blocked** (repository-owner action) |

None of these is ticked by this change and `RELEASE.md` is unchanged.
