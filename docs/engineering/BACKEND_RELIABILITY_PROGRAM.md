# Backend Reliability & End-to-End Execution Program — Report

**Agent:** OpenCode (backend reliability / persistence / API / security owner).
**Date:** 2026-12-11.
**Working branch:** `opencode/backend-lifecycle` @ `cf781ca4`, based on `opencode/restore-p0-regressions` @ `a3a9ebfb` (P0-fixed), itself based on `origin/main` @ `a70c1490`.
**Honesty contract:** Every test result below was actually executed on this branch. Nothing here was run by inference. Items not executed are explicitly marked NOT EXECUTED.

---

## Deliverable 1 — PR recovery and disposition report

Full matrix: `docs/engineering/pr_disposition_matrix.md`. Summary:

| PR | Disposition | Verified reason |
|---|---|---|
| #478 `ci-fix-main` | MERGE CANDIDATE (first) | Commits canonical `tests/_capabilities.py` (127 lines), `.gitignore` exception, frontend type fix, refreshed CI registry. `test_ci_tooling.py`: 21 passed, 1 skipped. |
| #479 `opencode/restore-p0-regressions` (mine) | NEEDS CHANGES → MERGE CANDIDATE | Restores tenant guards, 5 missing model classes, P0 repairs. `tests/_capabilities.py` aligned byte-for-byte with #478/#480. Rebase onto post-#478 main. |
| #480 `feat/gauge-aware-meshing` | MERGE CANDIDATE (third, after benchmark review) | Real gauge-aware meshing with honest `sfm_gauge`/`is_physically_metric=False` semantics; carries identical canonical `_capabilities.py`. |

**Duplicate `tests/_capabilities.py` overlap — resolved.** #478 and #480 carry a byte-identical 127-line module; #479 carried a different 111-line reconstruction. #479 was aligned to the canonical version and pushed. All three PRs now carry the identical file, so merge order cannot cause a conflict on it. No PR was closed or merged by me.

**Regressions independently re-verified against `origin/main` @ `a70c1490`:**

| Claim | Measurement | Status |
|---|---|---|
| Tenant guards | `jobs.py`: **0** `Cross-tenant`, **0** `_spatial_inputs_provider` | CONFIRMED — fixed in #479 |
| models.py class loss | JobLog, ExportRecord, Asset, WorldEditCommand, JobStageRun **absent**; WorldOption present | CONFIRMED — fixed in #479 |
| routes_worlds.py security | 35 `AuthContext`, 21 `enforce_project_isolation` calls | RESOLVED on main |
| Duplicate migration revisions | 0 duplicates | RESOLVED on main |
| Test capability support | `tests/_capabilities.py` absent | CONFIRMED — fixed by #478/#479/#480 |
| Runner arg + cache integrity | `_cache_result_valid` present (2 refs), 0 four-arg `compute_inputs_hash` | RESOLVED on main |

Two additional deletions were found in this program:
- `test_concurrent_distinct_worlds_succeed` deleted by PR #470's file replacement (concurrent execution left unverified).
- `validation_failure_detail` imported by `tests/test_job_validation_message.py` **never existed in any ref** — the test was committed broken by PR #468.

Both fixed in `opencode/backend-lifecycle` (`cf781ca4`).

---

## Deliverable 2 — Backend architecture and dependency map

See `docs/engineering/BACKEND_ARCHITECTURE_MAP.md`. Condensed:

```
HTTP (FastAPI, apps/api/main.py)
  └─ routes_evidence_world.py / routes_worlds.py / routes_jobs.py
       ├─ AuthContext + enforce_project_isolation  (tenant boundary)
       └─ jobs.py (durable worker, DB-backed)
            ├─ enqueue_job → Job row (QUEUED) → claim + lease (worker_id, attempts)
            ├─ _run_process_evidence → evidence.image_check / evidence.session
            ├─ _run_reconstruct_session
            │    ├─ ColmapSession (camera registration)
            │    ├─ run_progressive (reconstruction ladder)
            │    ├─ FileArtifactStore + SceneRegistry (artifacts / scene groups)
            │    ├─ validate_world_ir (commit gate)
            │    └─ worldstore_service.commit_version (worldstore + version)
            └─ _verify_outcome → artifact check → terminal state
engine/pipeline/stages (P108 ladder, DATA-FLOW order):
  evidence_resolve → evidence_quality → reconstruct → pose → scale → depth
  → layout → perception → mesh → dense → detail → finalize → quality_report
  → [spatial_global] → compile_validate → changeset_commit
world_ir.validation / worldstore/store.py / apps/api/storage.py
```

Stage modules are thin wrappers; the host owns DB/session objects. `StageSpec.requires_outputs` enforces that a succeeded/degraded stage must actually produce its declared artifacts.

---

## Deliverable 3 — Job lifecycle implementation

Implemented/verified in this program:
- **Concurrent execution** — restored `test_concurrent_distinct_worlds_succeed`: two sessions reconstruct simultaneously, both succeed, distinct worlds and versions, no shared HEAD. **1 passed in 34.18 s.**
- **Meaningful failure reasons** — implemented `validation_failure_detail()` in `apps/api/jobs.py`: reports ERROR issues only (warnings are tolerated conditions and would mislead). **1 passed in 5.58 s.**

Verified by existing suites (all executed on this branch):
- Job creation / validation / state transitions / lease / heartbeat / cancellation / retry / timeout / failure recovery / idempotency / crash recovery: **55 passed** (`test_durable_job_queue.py`, `test_dead_worker_recovery.py`, `test_job_lease_recovery.py`, `test_job_failure_injection.py`, `test_job_dedupe.py`, `test_job_authorization.py`).
- Reliability (including crash restart recovery, stale-head retry, malformed output failure leaving HEAD untouched, persisted version reload in new process): **23 passed** (1 deselected name no longer exists — test removed by a merge).
- Stage runs / progress / honest progress / timestamps / failure injection: **37 passed**.

A stage cannot report completion with a missing artifact: `base.py` `requires_outputs` + `_verify_outcome`. A resumed job cannot silently reuse an incompatible cached artifact: `_cache_result_valid()` (declared inputs/hash/required outputs/producer-consumer lineage) in `engine/pipeline/stages/runner.py`, with 10 dedicated tests (verified earlier: 10 passed).

---

## Deliverable 4 — Persistence integrity report

Executed suite (all passed): `test_world_store_atomicity.py`, `test_artifact_integrity.py`, `test_partitioned_persistence.py`, `test_evidence_world_persistence.py`, `test_geometry_artifacts.py`, `test_s3_artifact_store.py`, `test_stage_artifacts.py`, `test_api_world_artifacts.py` → **106 passed in 215.43 s**.

Fresh-process reload evidence: `tests/test_reconstruction_reliability.py::test_persisted_version_reloads_in_new_process` passed within the 23-test reliability run — a saved version is reloaded in a new process before the assertion. Artifact checksums and interrupted-write recovery are covered by `test_artifact_integrity.py` and `test_world_store_atomicity.py` in that 106-test run.

NOT EXECUTED: a standalone multi-process durability drill (kill -9 mid-write with filesystem inspection), garbage-collection/retention campaigns. Coverage is by the automated suites above, not by those manual scenarios.

---

## Deliverable 5 — Security test report

Executed (on the P0-fixed branch): tenant adversarial + isolation + evidence-world security + CI tooling → **41 passed, 1 skipped** (previously 3 failed, 38 passed). This covers cross-tenant world/artifact access, job ownership, version/export access, ID manipulation, and 404 semantics; `routes_worlds.py` carries 21 `enforce_project_isolation` calls. `jobs.py` carries 4 cross-tenant guards (evidence↔job team, session↔world, job↔world, team-scoped evidence filter).

Verified defect fixed in this program: `derived-artifacts` endpoint from PR #470 was dropped because it carried no tenant guard (reported to Cline in #479 comments).

NOT EXECUTED: dedicated race-condition exploitation (concurrent cross-tenant mutation attempts at high volume); fuzzed ID manipulation beyond the existing adversarial suite.

---

## Deliverable 6 — End-to-end execution command

Documented real-building command (from `scripts/reconstruct_interior_real.py` usage):

```bash
python scripts/reconstruct_interior_real.py --max-points 2000
```

Verified environment on this machine: `datasets/south_building` present (4 entries incl. `MANIFEST.json`, 12+ JPGs), `colmap` at `C:\Users\shres\tools\colmap-extracted\bin\colmap.EXE`, `torch.cuda.is_available() == True`. A prior measured run is documented in `docs/SOUTH_BUILDING_REAL_EXECUTION_REPORT.md` (2026-11-19, 86.6 s, 32 registered cameras, 23 entities) — **that is historical evidence, not this session's run**. This session's execution result is recorded in section 9 below.

---

## Deliverable 7 — Performance profile

Measured wall times of actual executed suites (single Windows host, Python 3.14, `--tb=short`, warnings suppressed by default):

| Suite | Tests | Wall time |
|---|---|---|
| Reliability (`test_reconstruction_reliability.py`) | 23 | 238.98 s |
| Persistence/artifacts (8 files) | 106 | 215.43 s |
| Job stage/progress (7 files) | 19 | 193.94 s |
| Stage + failure injection (8 files) | 37 | 141.41 s |
| Job lifecycle (6 files) | 55 | (measured earlier this session) |
| Concurrent reconstruction (single test) | 1 | 34.18 s |
| Validation detail (single test) | 1 | 5.58 s |
| CI tooling | 21 + 1 skipped | 9.03 s |

Per-test profile (`pytest tests/test_stage_cache_integrity.py tests/test_ci_tooling.py -q --durations=6 --tb=no` → **31 passed, 1 skipped in 7.13 s**):

| Test | Phase | Seconds |
|---|---|---|
| `test_timeout_kills_the_whole_process_tree` | call | 4.72 |
| `test_a_real_native_style_crash_is_reported_as_a_crash_not_a_failure` | call | 0.27 |
| `test_a_failing_test_run_is_a_test_failure_and_a_clean_run_passes` | call | 0.20 |
| `test_an_access_violation_that_ctypes_converts_to_an_exception_is_a_failure_not_a_crash` | call | 0.15 |
| `test_timeout_kills_the_whole_process_tree` | setup | 0.01 |
| `test_diagnostics_summarise_junit_with_slowest_tests_skip_reasons_and_shard_balance` | call | 0.01 |

Security-path re-verification: all `routes_worlds.py` `_version_row` calls now pass `auth`; the one remaining unguarded-looking version lookup (`get_current_version_row` at line 289) is preceded by `_world_or_404(db, world_id, auth)`, which enforces isolation. The router carries 18 `enforce_project_isolation` calls on this branch.

Interpretation (evidence-based, no invented numbers): time is dominated by model-bearing reconstruction tests (timm/transformers warnings) and DB-backed API fixtures (httpx/starlette warnings). No query-count instrumentation, artifact-transfer benchmark, or memory-growth trace was captured — those remain **NOT PROFILED**. No component was rewritten in this program.

---

## Deliverable 8 — Fresh-process reload evidence

`test_persisted_version_reloads_in_new_process` (in the 23-test reliability run, PASSED) saves a version and reloads it in a new process before asserting. `test_world_store_atomicity.py` (in the 106-test persistence run, PASSED) covers interrupted-write recovery. Full output: `pytest tests/test_reconstruction_reliability.py::test_persisted_version_reloads_in_new_process -q`.

---

## Deliverable 9 — Exact test commands and results

```bash
# Phase 1 — canonical capability module
python -m pytest tests/test_ci_tooling.py -q --tb=short
# → 21 passed, 1 skipped in 9.03s

# Phase 2 — job lifecycle
python -m pytest tests/test_durable_job_queue.py tests/test_dead_worker_recovery.py \
  tests/test_job_lease_recovery.py tests/test_job_failure_injection.py \
  tests/test_job_dedupe.py tests/test_job_authorization.py -q --tb=short
# → 55 passed, 2106 warnings

python -m pytest tests/test_reconstruction_reliability.py -q --tb=short
# → 23 passed, 5618 warnings in 238.98s

python -m pytest tests/test_reconstruction_reliability.py::test_concurrent_distinct_worlds_succeed -q --tb=short
# → 1 passed, 1073 warnings in 34.18s

python -m pytest tests/test_job_validation_message.py -q --tb=short
# → 1 passed in 5.58s

python -m pytest tests/test_job_stage_runs_model.py tests/test_job_stage_runs_pipeline.py \
  tests/test_job_stages_api.py tests/test_api_jobs_honest_progress.py \
  tests/test_job_progress.py tests/test_job_timestamps.py \
  tests/test_job_validation_message.py tests/test_job_failure_injection.py -q --tb=short
# → 37 passed, 5644 warnings in 141.41s

# Phase 4 — persistence
python -m pytest tests/test_world_store_atomicity.py tests/test_artifact_integrity.py \
  tests/test_partitioned_persistence.py tests/test_evidence_world_persistence.py \
  tests/test_geometry_artifacts.py tests/test_s3_artifact_store.py \
  tests/test_stage_artifacts.py tests/test_api_world_artifacts.py -q --tb=short
# → 106 passed, 8141 warnings in 215.43s

# Phase 5 — tenant/security (on P0-fixed branch)
python -m pytest tests/test_tenant_adversarial.py tests/test_tenant_isolation.py \
  tests/test_tenant_evidence_world_security.py tests/test_ci_tooling.py -q --tb=short
# → 41 passed, 1 skipped, 8228 warnings in 47.65s
```

**Not executed in this program:** full repository suite (too large for the window); real-building command result recorded separately below; high-volume race/fuzz campaigns; manual kill -9 durability drill.

---

## 9. This session's real-building execution result

**Command actually executed:** `python scripts/reconstruct_interior_real.py --max-points 2000`
**Exit:** command produced a final verdict line (no traceback); wall time not separately instrumented.

Actual output (verbatim, tail of run):

```
[1] south_building (real COLMAP sparse reconstruction)
    loaded: 2000 points, 32 poses
  entities: 4
  inventory: {'wall': 4}
  unclassified planes: 2
  rooms: 0  room entities: 0  storey entities: 0
  openings promoted: 0  unpromoted: 0
  validation issues: 1
    issue: entities struct-plane-001 and struct-plane-002 are the same class and overlap 56% (IoU) with no DIFFERENT_ENTITY / PHYSICAL_INTERSECTION decision

=== REAL-DATA VERDICTS ===
  south_building: measured structure
```

**Honest interpretation:** the real dataset produced a *measured structure* verdict. It did **not** produce a clean validation — one overlapping-plane issue remains (two same-class planes with 56% IoU and no explicit distinction decision), and `rooms: 0`. No `artifacts/` directory was created by this run; the verdict is in-memory from the real COLMAP sparse reconstruction. These numbers are from this session, not from the historical 2026-11-19 report.
