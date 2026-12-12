# December directive acceptance audit (PR #490)

Date: 2026-12-12. Base: `origin/main` @ `d764edf2` (PR #490 merge commit). Scope: the local-first room reconstruction and versioned
correction workflow in `RELEASE.md`. This is an evidence record, not a plan; owners fix gaps in their own files.

## Verdict

**Not accepted.** PR #490 was already **merged** (2026-12-12 05:56Z) when audited, with red checks. The workflow is mostly wired and
honest, but one stage (second-session adoption) reports invented confidence, the evidence-world export lost the geometry store, and CI is not green.
Nothing here claims six-room validation, annotated-image review, branch protection or a green full CI run: none exists.

## Evidence sources

- PR #490 checks (run 48938602882, E2E run 48938602876): job logs read via `gh api .../actions/jobs/<id>/logs`.
- `main` CI run 48938876864 on `d764edf2`: Lint & Type Check, Frontend and shards 1, 2, 5, 7 failed while the run was still in progress; E2E run 48938876940 concluded failure.
- Branch protection: `gh api .../branches/main/protection` -> 404 "Branch not protected"; `.../rulesets` -> `[]` (2026-12-12).
- Code read at the file and line cited below. Local pytest of the release-gate files did not complete: the machine was saturated by other sessions, so CI logs are the test evidence and local results are **not verified**, except `tests/test_december_acceptance.py` (6 passed, 1 xfailed, 104 s).

## Acceptance matrix

| # | Step | Status | Evidence |
|---|---|---|---|
| 1 | Photo upload, session | Wired | `apps/api` upload routes; `tests/test_provenance_survives_generated_edits.py` seeds via `/api/uploads` (that test fails in CI, see G4) |
| 2 | Staged run reported truthfully | Met by code | `apps/api/jobs.py:84-92` (distinct `failed` / `cancelled` / `done_with_warnings` terminal stages), grading at `jobs.py:1516-1525`; pinned by `test_terminal_stage_vocabulary_keeps_failure_distinct_from_success` |
| 3 | Evidence-backed WorldIR with uncertainty | Partial | Trace breaks across generated commits (G4); geometry validation findings recorded on the world (`jobs.py` room-geometry block) but not shown as proven |
| 4 | Correction creates a new version | Met by code | `routes_worlds.py` commit: 428 without base, 409 when stale; `routes_evidence_world.py` `_require_fresh`; Studio sends `parent_version_id` (`SpatialWorkstation.tsx:325-334`); pinned by two `correction_log` tests |
| 5 | Version diff | Wired | `GET /api/worlds/{id}/diff` (`routes_worlds.py:1147`); not exercised by a passing test in this audit |
| 6 | Review and adopt a second session | Fixed in code, pending CI (2026-12-12) | G1, G2 below; `tests/test_adoption_correctness.py` (14 tests, passing locally) |
| 7 | Export from a named version, units, provenance | Partial | `routes_export.py` records `version_id`, `scale` block and per-element `provenance_state`; `GET /derived-artifacts` flags stale exports (pinned by `test_exports_from_an_older_version_are_flagged_stale`); G3 |
| 8 | Six measured rooms | **Not met** | `RELEASE.md` line 55; no physical data |
| 9 | 15 images annotated | **Not met** | human review pending |
| 10 | Branch protection | **Not met** | API 404, no rulesets |
| 11 | Core CI green, all shards | **Not met** | G5 |

## Findings (gaps) by owner

**G1. FIXED. Adoption confidence was invented.** `apps/api/routes_adoptions.py:276-277` substitutes
`overlap=0.90` and `feature_inlier_ratio=0.88` when the caller sends none, giving C_align about 0.91 and tier HIGH with no registration run. The
candidate world is caller-supplied or an empty `WorldIR` (`:265-272`); nothing builds it from the second session's reconstruction. The
review/adopt step therefore implied a capability that is not implemented. Fix: all three figures are required (422 `evidence missing`), the candidate is the caller's WorldIR or the session's own world at HEAD (422 when neither exists), and the response labels each figure `caller_supplied`; the server has no producer of measured overlap/inlier figures, so none is reported as measured. Pinned by `test_a_missing_registration_figure_is_refused_not_defaulted` and `test_adoption_without_registration_evidence_is_not_reported_high_confidence`.

**G2. FIXED. A stale proposal silently dropped later corrections.** `routes_adoptions.py:406` takes
`parent_version_id` from the proposal, not HEAD, and the commit applies onto that older base. `commit_version` is then called without `expect_parent`
(`worldstore_service.py:241-247`), so it claims the current HEAD and moves it to a version built on the old base. Corrections made between
propose and commit stay in history but vanish from HEAD. Fix: commit returns 409 when the proposal's parent is not HEAD, and passes `expect_parent` so the HEAD move is the existing conditional UPDATE (a `ConcurrentModificationError` becomes 409). Pinned by the V1-proposal / V2-correction / 409 test and the racing-writer tests.

**G3. Evidence-world export lost the geometry store. Owner: backend / export lane.** `routes_evidence_world.py:204` exports with
`FileArtifactStore(d / "export-artifacts")`, an empty directory. The removed code's own comment (Sprint 1C, #380) says this made the exporter
emit placeholder boxes for real geometry. `run_artifact_store` still exists (`evidence_world_stage.py:409`) and
`tests/test_evidence_export_geometry.py` still expects it. Introduced on `main` by #470, not by #490. Also `routes_export.py` `export_world` has no
equivalent of the evidence-world 409 for unscaled geometry (`routes_evidence_world.py:196`); scale is reported only in the JSON response, not refused.

**G4. Evidence trace lost after generated commits. Owner: world-ir / provenance lane.** CI shard 5:
`tests/test_provenance_survives_generated_edits.py:65` fails (`trace_level` `'none'` vs `'session'`). The directive requires evidence on every element.

**G5. CI is red; PR merged anyway. Owners per failure (CI logs, run 48938602882):**
- Test owners, tests not updated for the new mandatory base version (428): `tests/test_application_api.py::test_commit_rejects_nan_confidence`, `tests/test_commit_validation_contract.py` (3 non-finite cases). The route behaviour is intended.
- Backend: `tests/test_worker_health_diagnostics.py::test_stale_running_jobs_are_counted` (`oldest_queued_age_s` is 0.18, expected None).
- Reconstruction: `tests/test_colmap_gpu_and_stage_report.py::test_mixed_sizes...` (`_size_folders` missing), 10 in `tests/test_local_import_and_tools.py` (missing `_uniform_image_size`, `error_excerpt`, local-import routes), 3 in `tests/test_registration_diagnosis.py` (renamed `_read_database`, missing `parse_mapper_log`).
- World-ir: 3 in `tests/test_spatial_reasoning_benchmark.py` (contradiction detection, non-Manhattan enclosure, split/merge geometry round trip).
- Architecture: `tests/test_import_boundaries.py` (reconstruction and perception cross-imports).
- Frontend: raw palette colours in `components/workspace/EvidenceTrace.tsx` fail `design-tokens.test.mts:138` (PR #490 touched this file); `tests/test_frontend_backend_contract.py` (`jobs/compile` proxy has no API route); Lint & Type Check fails on mypy 776 errors vs baseline 0; Playwright E2E times out waiting for the web server (120 s).

**G6. Interior workspace correction only renames. Owner: frontend lane.** `frontend/src/components/workspace/InteriorWorkstation.tsx:57` commits `changes: { name: commitMessage }`, so the routed `/interior/[id]` page can only rename an entity to its commit message; no geometry correction is offered there. The Spatial workstation (`SpatialWorkstation.tsx:322`) is the real correction path.

**G7. Doc hygiene. Owner: this lane (done).** `RELEASE.md` line 39 now records the red CI on `d764edf2`. Branch protection (line 57) stays open: a repository-owner action.

## What this audit did not verify

Real-photo golden loop, restart persistence, external-tool opening of IFC/DXF/PDF/GLB, Playwright flows, and the diff route were not re-run here
(machine contention; CI for the golden-loop files was green in shards 3, 4, 6, but shard 8 was unfinished). Treat RELEASE.md boxes citing them as unchanged.
