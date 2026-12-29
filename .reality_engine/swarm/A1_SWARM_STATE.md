# A1 Swarm State Snapshot

Date: 2026-12-29
Branch: feat/studio-visual-intelligence
HEAD: bb5a37186b3fcee45345d3ad15cf61acbe53076e

## Swarm launch status (this session)

Launched 6 CPU-only A1 subagents through `spawn_agents` (all returned results):
- A1-S1 CI/Release
- A1-S2 Pipeline/Lifecycle
- A1-S4 WorldIR/Store
- A1-S5 Capability
- A1-S6 API/Security
- A1-S10 Integration Auditor

Subagent runtime limit: `researcher-web` has only `web_search` and `read_url`.
It has NO local shell. So A1-S1, A1-S4, A1-S5, A1-S6, A1-S10 could not run
local checks and correctly refused to fabricate results. A1-S2 found the repo
is public on GitHub and read the real sources at commit `bb5a3718`.

A1 acted as the local execution arm and ran the checks the blocked lanes needed.

## Verified local results (2026-12-29, HEAD bb5a3718)

- `python scripts/ci_test_registry.py --check` -> exit 0
- `python scripts/ci_shard_tests.py --of 8 --check` -> exit 0, 982 test files in 8 shards
- `python -m pytest tests/test_capability_toggle.py tests/test_capability_pipeline_integration.py tests/test_build_spec.py -q` -> 23 passed
- Model inference tests are NOT run; git worktree is clean for those.
- TestClient on `apps.api.main:app`:
  - `GET /api/worlds` -> 200
  - `GET /api/worlds?status=active` -> 200
  - `GET /api/worlds?store=.` -> 400 `unsupported query parameters on /api/worlds: store`
  - `GET /api/worlds?status=active&store=.` -> 400 same detail
  - `GET /api/worlds?bogus=1` -> 400 `unsupported query parameters on /api/worlds: bogus`
- `list_worlds` on line 141 keeps `request: Request`; guard on line 146.

## A1-S2 pipeline analysis (from public repo at bb5a3718)

Canonical path: `apps/api/jobs.py` -> `engine/pipeline/stages/runner.py`
-> `engine/pipeline/progressive.py:run_progressive` -> `engine/pipeline/vertical_slice.py`
(fine stages via `ladder.run_fine_stages`).

Competing/unconnected systems identified:
1. `engine/orchestrator/universal_pipeline.py` still implements a full second
   orchestrator although SDK `reconstruct` now routes to `progressive`.
2. `engine/multiengine/` execution stack (executor, lifecycle, stages, ensemble)
   is not called by any job. BUILD_SPEC P0-02/P0-03 open.
3. `engine/capability/pipeline_integration.py` (stage_toggle_verdict,
   build_skipped_result, capability_metadata) is not wired into production
   stages. BUILD_SPEC P0-01.
4. `engine_groups/*/orchestrator.py` and `engine_contracts`/`port_system`/
   `adapter_system` are not reached from `apps/api/jobs.py`.
5. `spatial_global` stage is off by default behind `RE_SPATIAL_GLOBAL`.
6. Stage artifact exchange: fine stages pass live objects in `ctx.state`, so
   fine-stage `outputs` sha256s are largely empty (BUILD_SPEC B01, class now
   `DurableJobCheckpointStore`).

## GPU lock

- Held: `~/.reality_engine/gpu.lock`, owner shres, created 2026-12-28 18:22.
- No GPU-dependent agent (A1-S3, A1-S7, A1-S8, A1-S9) can run until released.
- No GPU work was started while the lock is held.

## Forbidden file contact this session

- No patch to `apps/api/jobs.py`.
- No patch to `www`.
- No weakening of tests, thresholds or owner-decision rules.

## Uncommitted state

- `engine/multiengine/depth_fusion.py` change is staged (analytical smoke edit,
  not on the production job path).
- Uncommitted edits: none.

## Next move

Wait for GPU lock release, then launch GPU-dependent lanes
(A1-S3, A1-S7, A1-S8, A1-S9). Before that, wire capability toggles into
production stages (A1-S5 + A1-S2 canonical path) is the top CPU candidate.
