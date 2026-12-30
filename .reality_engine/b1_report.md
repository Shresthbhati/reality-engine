# B1 Report — Repository & Production Integration Auditor (Commander B swarm)

**Role:** B1 — Repository and production integration auditor  
**Branch:** feat/studio-visual-intelligence @ 1dec6543  
**GPU lock:** HELD — CPU-only work  
**Date:** 2026-12-29  
**Report file:** .reality_engine/b1_report.md

## 1. Repo truth: what exists vs aspirational

| Area | Exists? | Integrated in production? | Notes |
|---|---|---|---|
| Capability toggle system (engine/capability/toggle.py) | Yes | Partially | Declared + tested (42 tests pass); `stage_toggle_verdict` exists but NOT wired into most production stages (P0-02–P0-04 pending per BUILD_SPEC 28) |
| Pipeline stage ladder s01–s14 | Yes | Yes | s03, s06, s09, s11 toggle-gated; others not toggle-gated |
| WorldIR (world_ir/) | Yes | Yes | schema_v1, world_v1, observation_table, validation, evidence_ledger |
| WorldStore (worldstore/) | Yes | Yes | store, lifecycle, health, artifact_store, serialization |
| Studio (frontend/, apps/api/studio_*) | Yes | Yes | inspection/correction/quality routers registered in main.py |
| Depth ensemble (ensemble.py) | Yes | No | CLI-only, not wired into pipeline (P0-02) |
| Large-world / spatial tiles | Partial | No | world_ir/spatial_tiles.py, worldstore/tiles.py exist; no streaming viewer (P3-01 deferred) |
| Measured rooms (0/6) | No | No | No accuracy claims allowed |
| Physics simulation | No | No | Research only (B8) |

## 2. PR #626 findings — verified against actual code

| # | Claim | Verified? | Detail |
|---|---|---|---|
| 1 | Duplicate Depth.run() definitions | YES — genuine defect | engine/pipeline/stages/s06_depth.py lines 79-87 defined a dead/incomplete `run()` (gate_stage + check_cancel then falls off end returning None) shadowed by the real `run()` at line 88. First definition never executes. |
| 2 | Depth provider admission AFTER inference | NO (already fixed by A2) | run_depth() is called at line 138; "no trusted intrinsics" reported at 145-157 BEFORE the admission gate at 161+. Admission gate only applies when run_depth returns "skipped" for backend reasons. Correct per A2 R1/R2 fix. |
| 3 | Silent exception swallowing in frame refinement | PARTIAL (intentional) | s06_depth.py:185 `except Exception: pass` around refine_frame_from_dense — documented as optional refinement, never loses depth stage. Not a defect. |
| 4 | Integration modules without production consumers | YES — 6 confirmed | admission_audit, lift_integration, plane_integration, persistence_integration, frame_validator, job_pipeline_contract — all imported only by their own test files (grep over *.py excluding tests confirms zero production imports). |
| 5 | Failed CI shards | YES (per CI_FAILURE_BASELINE.md) | Core Tests 3.10-3.12 and Full Suite shards failing on main; Lint & Type Check failing. Not re-run here (full suite too large; CPU-only env). |
| 6 | Failed static analysis | YES (per CI_FAILURE_BASELINE.md) | Ruff 4262 > baseline 4048, Mypy 807 > 770 on main. Per-file ratchet baseline recorded. |
| 7 | Failed test registry checks | YES (per CI_FAILURE_BASELINE.md #22) | 8 test files never registered; ci_test_registry.py --check exited 1 (fixed in a later commit, re-verified exit 0). |

## 3. P0 defects fixed

| Defect | File | Fix |
|---|---|---|
| Dead/duplicate `run()` in Depth stage | engine/pipeline/stages/s06_depth.py:79-87 | Removed the first (shadowed, incomplete) `run()` definition; kept the real one at (now) line ~79. |

No tests weakened, no thresholds changed.

## 4. Test results (actual, run)

- `tests/test_capability_toggle.py` + `tests/test_capability_pipeline_integration.py` + `tests/test_ci_tooling.py`: **42 passed, 1 skipped** (10s)
- `tests/test_stage_depth.py` + toggle tests: **26 passed** (40s) — confirms the s06_depth.py edit did not regress
- Full `pytest tests/`: **timed out at 15 min** (suite too large; CPU-only env; not run to completion). Individual fast suites pass.

## 5. Static analysis (actual, run)

- `ruff 0.16.6` available; `mypy` present. Full ruff/mypy on the tree not run to completion (large tree). Per CI_FAILURE_BASELINE.md, lint is over baseline on main.

## 6. Integration map (verified by grep, excluding tests)

Connected (production consumer exists):
- engine/capability/toggle.py → pipeline_integration.py, toggle_wrapper.py, s03/s06/s09/s11
- engine/multiengine/admission_gate.py → s06_depth.py
- engine/multiengine/evidence_aggregator.py → s09_perception.py
- world_ir/evidence_ledger.py → s06_depth.py, s09_perception.py
- apps/api/pipeline_error_handler.py → runner.py
- apps/api/studio_inspection/correction/quality_summary.py → apps/api/main.py
- world_ir/hierarchy_registration.py → apps/api/multiscale_world.py

Disconnected (test-only imports, zero production consumers):
- engine/multiengine/admission_audit.py
- world_ir/lift_integration.py
- world_ir/plane_integration.py
- worldstore/persistence_integration.py
- world_ir/frame_validator.py (transitive via test-only local_frame_preservation.py)
- apps/api/job_pipeline_contract.py

## 7. Open items for Commander B integration

- Wire P0-02 depth ensemble into pipeline (not CLI-only)
- Wire P0-03 OWLv2/ALIKED/mask2former/oneformer into production adapters
- Wire P0-04 WorldIR capability_toggles metadata + validation
- Resolve 6 disconnected modules (wire into production or mark incomplete)
- B14: GPU lock held — all GPU-class stages unverified on real hardware

## 8. Files changed by B1

- engine/pipeline/stages/s06_depth.py — removed dead duplicate `run()` (P0 defect fix)
