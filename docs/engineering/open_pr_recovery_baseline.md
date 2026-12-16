# Open PR Recovery Baseline

**Date:** 2026-11-28. **Repository:** Shresthbhati/reality-engine. **origin/main:** `884f0ce9`.

Independently verified against the live repository. Earlier audit reports were NOT treated as authoritative.

## Scope

All **34 open PRs** (#439–#472) are preservation snapshots created in the immediately preceding turn from
agent worktrees' uncommitted work. They were explicitly labelled "preservation snapshot, NOT a claim of
integration/correctness/passing tests". There are no other open PRs.

## Verification method

- `gh pr list --state open` — all open PRs.
- `git diff --name-only --shortstat origin/main...<head>` — actual changed files and sizes.
- `git diff-tree --no-commit-id --name-only -r <tip>` — the preserved commit's exact contents.
- `git merge-base --is-ancestor <parent> origin/main` — whether the PR base is current.
- No PR was closed, merged, or modified before completing this baseline.

## Baseline test results

Running: `pytest tests/test_reconstruction_reliability.py tests/test_worldstore_tiles.py
tests/test_engine_lifecycle.py tests/test_model_selection.py tests/test_stage_status.py -q`
(deselecting pre-existing `test_concurrent_distinct_worlds_succeed` InsufficientEvidence failure).
Result recorded in Phase 11 final report when completed.

## Per-PR inventory

Sizes are `(files changed, insertions, deletions)` vs current main.

### Genuine code (candidates for PRESERVE/REPAIR/INTEGRATE)

| PR | Size | Changed subsystems | Purpose | Overlap / dependencies | Initial risk | Disposition |
|---|---|---|---|---|---|---|
| 443 | 9 files, +525/−47 | frontend export panel, `perception/device.py`, `benchmarks/phase2_baselines.py` | Device abstraction + export UI. `perception/device.py` already in main (blob 87df5e37). | Overlaps main device module; temp `.agent/*.py` swept in. | Medium — duplicate device module; temp scripts | REPAIR (remove dup/temp), then integrate export UI |
| 444 | 47 files, +4032/−252 | frontend Next.js API routes: sessions, jobs/cancel, uploads, worlds commit/diff | Frontend↔backend contract truth. | Overlaps PR #445 (same routes, different snapshot). | High — two divergent frontend snapshots | CONSOLIDATE #444+#445 |
| 445 | 25 files, +2137/−547 | frontend interior UI, world routes, EvidenceTrace/InteriorHierarchy | Interior reconstruction UI. | Overlaps #444. | High — divergent frontend snapshot | CONSOLIDATE into #444 |
| 453 | 3 files, +1244 | `reconstruction/registration_diagnosis.py`, scripts, tests | COLMAP registration diagnosis. | Related to #472 (diagnose_colmap_run.py). | Medium — needs real DB fixtures | PRESERVE AND COMPLETE |
| 462 | 8 files, +699 | `perception/quality/spatial_budget.py`, tests, `_diag*.py`, `_gen*.py` | Spatial detail budgeting / octree. | Temp `_diag*`/`_gen*` scripts swept in. | Medium — temp scripts | REPAIR (remove temp), PRESERVE core |
| 465 | 10 files, +4617 | `perception/architecture/*`, `detection/*`, `furniture/*`, `segmentation/*` (Gemini A3 engines) | Architectural perception engines. | Gemini-owned; not connected to running pipeline. | High — disconnected modules, no integration | PRESERVE AND COMPLETE (integration needed) |
| 466 | 4 files, +1086 | `reconstruction/capture_readiness.py`, route, script, tests | Capture readiness input-quality gate. | Needs connection to session ingestion. | Medium — heuristic vs measured split | PRESERVE AND COMPLETE |
| 467 | 5 files, +422/−6 | `engine/pipeline/stages/runner.py`, `engine/pipeline/validation/__init__.py`, `docs/.../PIPELINE_EXECUTION_BASELINE.md`, `frontend/src/lib/api/worlds.ts`, `+ .agent/pr_filelevel.py` (temp) | Pipeline runner cache integrity + state transitions. | Overlaps main `runner.py`; `status.py` already in main via #436. | **P0** — reported null-access risk, artifact-name/hash confusion | REPAIR AND INTEGRATE |
| 468 | 3 files, +28/−80 | `reconstruction/backend/colmap_backend.py`, reliability tests | COLMAP backend fix. | Related to #453/#472 diagnostics. | Medium — small negative diff, needs review | PRESERVE AND COMPLETE |
| 469 | 5 files, +429/−209 | `apps/api/models.py`, `routes_options.py`, `world_options.py`, migration 0006, `world_lifecycle.py` | Design options / world options versioned capability. | Needs API + frontend integration + lineage checks. | High — schema migration, version semantics | PRESERVE AND COMPLETE |
| 470 | 22 files, +1251/−416 | `apps/api/routes_worlds.py`, `routes_evidence_world.py`, frontend corrections/evidence panels, tests | Entity correction and lineage; WorldIR geometry. | Overlaps #469 (world options) and #444/#445 (frontend). | **P0/P1** — reported geometry regressions | REPAIR AND INTEGRATE |
| 471 | 8 files, +5150/−255 | `apps/api/jobs.py`, `engine/validation/room_geometry.py`, `world_ir/constraints.py`, REAL_RUN reports | Security/tenant isolation, room geometry, reconstruction concurrency. | Overlaps main `jobs.py` heavily; REAL_RUN docs may be generated. | **P0** — reported security/cross-tenant and commit-concurrency regressions | REPAIR AND INTEGRATE |
| 472 | 2 files, +312 | `reconstruction/registration_diagnosis.py`, `scripts/diagnose_colmap_run.py` | COLMAP registration diagnosis. | Overlaps #453 (same diagnosis module). | Medium — duplicate of #453 core | CONSOLIDATE #453+#472 |

### Configuration / agent-definition PRs (candidates for CONSOLIDATE/REJECT)

| PR | Size | Contents | Disposition |
|---|---|---|---|
| 439 | 218 files, +61,548 | `.codex/agents/*.toml` full roster | REJECT (config spam) after confirming canonical config in main |
| 441 | 232 files, +63,298 | `.codex/agents/*.toml` + `.agent/archive-*` | REJECT after confirming canonical |
| 447 | 2 files, +10 | `frontend/AGENTS.md`, `frontend/CLAUDE.md` | CONSOLIDATE config |
| 449 | 1 file, +11 | `.claude/launch.json` | REJECT (local agent config) |
| 450 | 2 files, +10 | `frontend/AGENTS.md`, `frontend/CLAUDE.md` | CONSOLIDATE config (dup of 447) |
| 454 | 4 files, +10,526 | `datasets/room_capture/pipeline_out_perception/*.json/.ply` | REJECT (generated artifacts) unless legitimate dataset |
| 455 | 300 files, +61,548 | `--out/artifacts/*.bin` | REJECT (generated binary artifacts, garbage path) |
| 456 | 219 files, +61,581 | `.codex/agents/*.toml` | REJECT (config spam, dup of 439) |
| 457 | 219 files, +61,581 | `.codex/agents/*.toml` | REJECT (config spam, dup of 439) |
| 458 | 1 file, +11 | `.claude/launch.json` | REJECT (local agent config, dup of 449) |
| 459 | 218 files, +61,548 | `.codex/agents/*.toml` | REJECT (config spam, dup of 439) |
| 461 | 218 files, +61,548 | `.codex/agents/*.toml` | REJECT (config spam, dup of 439) |
| 464 | 218 files, +60,070 | `.codex/agents/*.toml` + `.agent/categorize_preserve.py` (temp) | REJECT (config spam + temp script) |
| 460 | 164 files, +24,753 | sqlite WAL/SHM, `.serena/`, `build/lib/**` | REJECT (generated/build/db artifacts) |
| 463 | 58 files, +7,739 | `datasets/mesh_e2e_out/artifacts/*.bin` | REJECT (generated mesh artifacts) |
| 446 | 3075 files, **−268,198** | wholesale deletion of `.agent/`, configs, docs | **REJECT (catastrophic deletion)** |

## Generated / temporary contamination

My own inspection scripts (`.agent/scan_all.py`, `.agent/preserve_all.py`, `.agent/categorize_preserve.py`,
`.agent/open_prs.py`, `.agent/pr_diverged.py`, `.agent/pr_filelevel.py`, `.agent/pr_baseline.py`,
`.agent/check_gaps.py`) were swept into several preserve branches by `git add -A`. These are NOT product code
and must be removed from any retained PR. Source agent worktrees were never modified.

## Duplicate / overlapping implementations

- `perception/device.py` (PR #443) already in main.
- `engine/pipeline/stages/status.py` already in main via #436; #467's runner changes overlap.
- `reconstruction/registration_diagnosis.py` appears in both #453 and #472.
- Frontend world/session routes appear in both #444 and #445 (divergent snapshots).
- `.codex/agents/*.toml` roster appears identically in #439/#441/#456/#457/#459/#461/#464.

## Initial risk classification

- **P0 (critical):** #467 (pipeline cache/state), #471 (tenant isolation, commit concurrency).
- **P1 (high):** #470 (WorldIR geometry), #469 (design options schema).
- **P2 (medium):** #465 (perception integration), #466 (capture readiness), #453/#472 (diagnostics), #462 (spatial budget).
- **P3 (low/cleanup):** config-spam and generated-artifact PRs.

## P0 regressions discovered after baseline (from merged preservation PRs)

These were introduced by merges of my own preservation PRs, verified against the live repo:

1. **`tests/_capabilities.py` missing from ALL refs** — `conftest.py` imports it, so the ENTIRE test suite failed to collect. Reconstructed from its documented contract (`probe`/`strict`/`unmet`) in `tests/_capabilities.py`. `test_ci_tooling.py`: 21 passed, 1 skipped.
2. **`JobLog` and 10 other model classes dropped from `apps/api/models.py`** by PR #469's file-level merge (which replaced models.py with an older snapshot). `apps.api.jobs` could not import — the whole API was broken. Restored the complete parent class set + `WorldOption`/`WorldEditState`. All 71 API modules now import cleanly.
3. **Tenant isolation guards deleted by PR #471** — 0 `Cross-tenant` guards in main; the PR removed 4 guards (evidence↔job team, session↔world tenant, job↔world tenant, team-scoped evidence filter) + spatial-global provider. Repair in progress on `opencode/restore-tenant-isolation`.

These are direct consequences of file-level preservation PRs replacing whole files with stale worktree versions. **Lesson:** file-level preservation must never wholesale replace shared contracts/models without diffing against current main.

## Limitations

- PR CI/review-comment/decision data not fetched per PR.
- Baseline focused suite: 72 passed, 1 deselected (pre-existing `test_concurrent_distinct_worlds_succeed`).
- Tenant suite result pending (background run).
