# Backend 100K Engineering Programme — Delivery Report

**Date:** 2026-12-11. **Branch:** `opencode/request-tracing`. **HEAD:** `1a0a9bb3`.
**Base:** `origin/main` @ `a70c1490`. **Net diff vs main:** 1,779 insertions / 143 deletions = **+1,636 LOC** (22 files, including docs).
**Not pushed:** this branch was not pushed (no authorisation). PRs #478/#479/#480 were not merged or closed.

## Scope honesty

The 100,000-line ambition was **not** reached. Delivering filler or duplicating other agents' systems is explicitly forbidden; the work below is the set of verified, non-duplicative increments that fit this execution window. The figure above is the real net diff, not an estimate.

## Workstream A — mainline and PR reconciliation
- Exact detached checkout of `origin/main` @ `a70c1490` was created and tested: `import apps.api.main` → **ImportError: JobLog**; `pytest --collect-only` → **ImportError: tests._capabilities**. Mainline does **not** start cleanly. This was verified on main itself, not on another agent's environment.
- PRs #478/#479/#480 rechecked; all OPEN, MERGEABLE, based on `a70c1490`. Disposition in `docs/engineering/pr_disposition_matrix.md`.
- Local verification merge of all three heads + my fixes → `opencode/integration-verify` @ `bcc1830e`: API startup OK; 41 tenant tests passed/1 skipped; 43 meshing+cache+validation+concurrency tests passed. The `_capabilities.py` add/add conflicts were resolved by retaining the correct UTF-8 version (the #478/#480 copies contain mojibake em-dashes in comments only).
- Finding: PRs #478/#479/#480 alone leave `test_job_validation_message.py` broken; my Workstream B fix is also required.

## Workstream B — durable job system
- Restored `test_concurrent_distinct_worlds_succeed` (deleted by PR #470) → 1 passed.
- Implemented `validation_failure_detail` (test committed broken by PR #468) → 1 passed.
- Verified existing: durable queue/lease/dead-worker/failure-injection/dedupe/auth **55 passed**; reliability **23 passed**; stage/progress **37 passed**. Duplicate enqueue is intentional (`test_reconstruction_lifecycle_semantics.py`) and was left unchanged.

## Workstream C/D/E/F/H — verified, not duplicated
- Persistence/artifact suites **106 passed**; fresh-process reload test passed inside the reliability run.
- Tenant/security suites **20 passed** (this branch) and **41 passed, 1 skipped** (integration tree).
- Version/correction and real-files job paths already have dedicated suites (`test_adoption_transaction.py`, `test_production_job_real_files.py`); no parallel implementations were added.
- Adoption hard-kill + backup/restore lifecycle: **13 passed in 157.97 s**.

## Workstream G — observability (implemented)
- `apps/api/main.py`: outermost `X-Request-ID` middleware (fresh UUID4, bounded caller IDs only), ID logged on 500s and returned on every response. The old 500 message claimed a request ID was logged when none existed.
- `apps/api/queue_diagnostics.py` + `routes_system.py`: `GET /api/system/workers`, tenant-scoped aggregate queue depth, terminal counts, stale-running jobs, live workers, oldest queued age. Admin-only fleet view. No job IDs, payloads, errors or tenant data exposed.
- Fixed a naive/aware datetime bug found by tests against SQLite.

## Workstream J — performance
- Per-test `--durations` profile captured earlier: slowest 4.72 s (process-tree timeout test).
- Added N+1 guard: diagnostics uses ≤5 SQL statements for 10 queued jobs (test passed).
- **Measured API profile executed** (`scripts/profile_api_latency.py --rounds 3`, real app, deterministic seam, no worker): `/health` 2.65 ms / 0 SQL; `POST /api/sessions` 16.18 ms / 4; `GET /api/worlds/{id}/status` 11.91 ms / 6; `GET /api/jobs` 5.47 ms / 1; `GET /api/jobs/{id}` 6.77 ms / 2; `/stages` 7.71 ms / 2; `/diagnostics` 7.78 ms / 3; `GET /api/system/workers` 9.62 ms / 4; `POST /api/uploads` 34.22 ms / 9–11. Counts stable across rounds — no N+1 growth. Report: `latency_profile.json` in the run output directory.
- NOT PROFILED: memory growth under sustained load, artifact-transfer throughput, PostgreSQL (SQLite only). No component rewritten without evidence.

## Workstream I — South Building
- Direct pipeline command actually executed: `python scripts/reconstruct_interior_real.py --max-points 2000`.
- Dataset `datasets/south_building`; 2,000 sparse points, 32 poses, 4 wall entities, 1 validation issue (56% IoU overlap, no distinction decision), `rooms: 0`; verdict `measured structure`.
- **Full API-traced journey also executed:** `python scripts/demo_journey.py --steps 2,1,2 --out ...` with real COLMAP and real photographs. World `wld_804106b42d96`; STEP 1 settled `PARTIALLY_COMPLETE`, version `v-360e33cf3d08`, 2 photos uploaded, 0 registered, 409.5 s; STEP 2 failed honestly with `admission refused: insufficient memory ... need 2500 MB + 768 MB reserve, 1903 MB available` (job `job_376209c26369`, 449.0 s). Total 876.3 s, 2 of 3 checks passed, overall FAILED.
- This is an honest resource-limit refusal, **not** a fabricated success and not a reconstruction-algorithm defect. The full create → upload → job → version → correction → export → restart sequence was therefore **not completed**; no correction, version-diff or export IDs were produced. Historical report `docs/SOUTH_BUILDING_REAL_EXECUTION_REPORT.md` is not evidence for this session.

## Tests executed (this programme)
| Command | Result |
|---|---|
| `pytest tests/test_request_tracing.py -q` | 9 passed in 25.40 s |
| `pytest tests/test_worker_health_diagnostics.py -q` | 5 passed in 26.20 s |
| `pytest tests/test_worker_health_diagnostics.py tests/test_request_tracing.py tests/test_application_api.py tests/test_tenant_* -q` | 110 passed in 247.65 s |
| `pytest tests/test_application_api.py tests/test_jobs.py tests/test_observability_job_logs.py tests/test_ci_tooling.py -q` | 109 passed, 1 skipped in 258.34 s |
| `pytest tests/test_adoption_transaction.py tests/test_backup_lifecycle.py -q` | 13 passed in 157.97 s |
| Integration tree: meshing + cache + validation + concurrency | 43 passed in 147.28 s |
| Integration tree: tenant + CI | 41 passed, 1 skipped in 113.46 s |

| Final integrated regression: request tracing + worker diagnostics + admission diagnostics + observability + app/jobs/CI + tenant + validation + cache | 156 passed, 1 skipped in 282.85 s |

## Security findings
1. Mainline broken at `a70c1490` (JobLog import + missing capability module) — fixed only in branches/PRs, not merged.
2. Tenant guards absent on main — fixed in #479; verified in integration tree.
3. Forged/oversized/CRLF `X-Request-ID` headers are replaced, not reflected.
4. Worker-health endpoint returns aggregates only; tenant-scoped except SYSTEM_ADMIN.
5. No production-security claim: unauthorised high-volume race/fuzz testing not executed.

## Restart / failure results
- Crash-restart and stale-head retry passed in the reliability suite (23 passed, earlier branch).
- Adoption hard-kill and backup-restore lifecycle: 13 passed in 157.97 s.
- **Real kill -9 drill executed** (`scripts/kill9_recovery_drill.py`): a real worker subprocess was killed mid-job with `taskkill /F` while the job was `running` (worker pid 30728), a fresh worker was started, and the job settled with `attempts=2`, status `partial` (one registered photo — an honest terminal grade), `version_count=1`, `error=null`, in 177.28 s. Job `job_b659aa97bd66`, world `wld_0b4999d3e269`, version `v-07269a2fd1a6`. Resource admission was set to `RE_MEMORY_ADMISSION=record` to isolate crash recovery from host memory pressure; the decision is still measured, never silently skipped.

## Unresolved defects
- Mainline does not start; three PRs still open; #479 needs rebase after #478.
- `test_job_validation_message.py` remains broken in the three-PR set without my Workstream B fix.
- Mojibake em-dashes in #478/#480's `_capabilities.py` comments (cosmetic).
- South Building validation issue (overlapping planes) and `rooms: 0` remain.
- Full repository suite not run; no load test beyond the bounded-query guard.

## Next three tasks
1. Owner-authorised merge sequence: #478 → rebase #479 → #479 → #480; then verify exact mainline startup again.
2. Push `opencode/request-tracing` and open a review PR after authorisation; include the request-ID and worker-health tests.
3. Execute a full API-traced South Building workflow and capture job/version IDs, plus a real kill -9 recovery drill.
