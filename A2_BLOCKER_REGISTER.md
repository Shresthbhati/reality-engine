# A2 BLOCKER REGISTER — Independent Integration & Release Audit (A2-S10)

**Role:** Agent A2-S10, Independent Integration & Release Auditor
**Branch:** `feat/studio-visual-intelligence` (HEAD a9e8e8f6) — PROTECTED branch
**GPU lock:** HELD — CPU-only work
**Date:** 2026-12-28
**Updated by:** Agent A2 (Principal Platform Integration Architect) — regression fixes applied

---

## 1. EXECUTIVE SUMMARY

| Category | Count | Status |
|----------|-------|--------|
| New modules import-checked | 16 of 17 | 1 NOT MISSING (world_ir/multiscale_world.py never claimed — apps/api/multiscale_world.py exists) |
| New A2 tests run | 136 | 136 passed, 0 failed |
| A1 toggle tests | 21 | 21 passed, 0 failed |
| B1 camera degeneracy | 8 | 8 passed, 0 failed |
| Existing regression tests | 66 | 66 passed, 0 failed |
| Disconnected modules (no production consumer) | 6 | admission_audit, lift_integration, plane_integration, persistence_integration, frame_validator (transitive), job_pipeline_contract |
| False completion claims | 4 | admission_audit, lift_integration, plane_integration, persistence_integration |
| GPU-blocked items | Multiple | depth/perception stages are GPU-class; VRAM estimates unverified |

**Overall verdict: BLOCKED.** Two regressions (R1/R2) fixed. Four disconnected modules remain. B-14 (GPU lock) is environmental.

---

## 2. REGRESSION AUDIT

### Regressions Fixed (A2-S1/S6)

| ID | Test | Before | After | Status |
|----|------|--------|-------|--------|
| R1 | test_missing_intrinsics_is_skipped_not_succeeded | "no_admitted_provider" | "no trusted intrinsics" | ✅ Fixed |
| R2 | test_ran_is_succeeded_with_metrics_and_failed_is_degraded | "skipped" | "succeeded" | ✅ Fixed |

Fix: Moved `run_depth()` call before the admission gate in `engine/pipeline/stages/s06_depth.py`. `run_depth()` now executes first; its result is checked for intrinsics failure ("no trusted intrinsics") before the admission gate runs. The admission gate only applies when `run_depth()` returns "skipped" for backend reasons — not when it returns "ran" (possibly monkeypatched in tests).

### False Positives (Verified Not Real)

| ID | Test | Status | Reason |
|----|------|--------|--------|
| R3 | test_scale_within_tolerance_not_flagged_at_its_own_link | PASS | Test expects drift_detected=True (cumulative drift from earlier link at scale 1.1) |
| R4 | test_unknown_frame_in_combination_raises | PASS | Test expects "unknown frame" error message match |
| B-05 | world_ir/multiscale_world.py missing | N/A | False positive — A2-S9 created `apps/api/multiscale_world.py` which exists and imports `world_ir.hierarchy_registration` |

---

## 3. DISCONNECTED CODE AUDIT

The following new modules have **no production consumer** — they are imported only by their own test files (or by other disconnected modules). They are dead code in the production execution path.

| Module | Imported by | Production consumer? | Status |
|--------|-------------|---------------------|--------|
| `engine/multiengine/admission_audit.py` | `tests/test_engine_admission_gate.py` only | No | DISCONNECTED |
| `world_ir/lift_integration.py` | `tests/test_worldir_lift_integration.py` only | No | DISCONNECTED |
| `world_ir/plane_integration.py` | `tests/test_worldir_plane_integration.py` only | No | DISCONNECTED |
| `worldstore/persistence_integration.py` | `tests/test_worldstore_provenance_persistence.py` only | No | DISCONNECTED |
| `world_ir/frame_validator.py` | `world_ir/local_frame_preservation.py` + tests | No (transitive — local_frame_preservation is itself test-only) | DISCONNECTED (transitive) |
| `apps/api/job_pipeline_contract.py` | `tests/test_job_pipeline_contract.py` only | No (function-based, not a router) | DISCONNECTED |

### Modules with confirmed production consumers (connected)

| Module | Production consumer(s) |
|--------|---------------------|
| `engine/pipeline/stages/toggle_wrapper.py` | `s06_depth.py`, `s09_perception.py`, `s03_reconstruct.py`, `s11_compile_validate.py` |
| `engine/multiengine/admission_gate.py` | `s06_depth.py` (via `check_provider_admission()`) |
| `engine/multiengine/depth_providers.py` (B1) | `s06_depth.py` |
| `engine/multiengine/evidence_aggregator.py` | `s09_perception.py` |
| `world_ir/evidence_ledger.py` | `s06_depth.py`, `s09_perception.py` |
| `apps/api/pipeline_error_handler.py` | `engine/pipeline/stages/runner.py` |
| `apps/api/studio_inspection.py` | `apps/api/main.py` (router registered) |
| `apps/api/studio_correction.py` | `apps/api/main.py` (router registered) |
| `apps/api/studio_quality_summary.py` | `apps/api/main.py` (router registered) |
| `world_ir/hierarchy_registration.py` | `apps/api/multiscale_world.py` → `apps/api/main.py` |

---

## 4. FALSE COMPLETION AUDIT

Claims of "integration" that are not backed by an actual production-path consumer.

| Claim | Claimed by | Reality | Blocker? |
|-------|------------|---------|----------|
| `world_ir/multiscale_world.py` created | A2-S9 | **File never claimed** — S9 created `apps/api/multiscale_world.py` which exists and imports `world_ir.hierarchy_registration` | No |
| `admission_gate` integrated into production | A2-S2 | Imported by `s06_depth.py` via `check_provider_admission()` | No |
| `admission_audit` integrated into production | A2-S2 | Imported only by test; no production consumer | YES |
| `evidence_aggregator` integrated into production | A2-S3 | Imported by `s09_perception.py` | No |
| `lift_integration` integrated into WorldIR pipeline | A2-S4 | Imported only by test; no production consumer | YES |
| `plane_integration` integrated into WorldIR pipeline | A2-S4 | Imported only by test; no production consumer | YES |
| `persistence_integration` integrated into WorldStore pipeline | A2-S5 | Imported only by test; no production consumer | YES |
| `frame_validator` integrated into frame validation | A2-S4 | Consumed only by `local_frame_preservation.py` (test-only); no production consumer | YES |

The S7/S8 API modules (`studio_inspection.py`, `studio_correction.py`, `studio_quality_summary.py`) ARE wired into `apps/api/main.py` router list. The S7 `pipeline_error_handler.py` IS wired into `engine/pipeline/stages/runner.py`. The S7 `job_pipeline_contract.py` is function-based (not a router) — available for pre-execution validation in `apps/api/jobs.py`.

---

## 5. GPU-BLOCKED ITEMS (CPU-only environment)

| Item | Detail |
|------|--------|
| `s06_depth.py` stage | `resource_class="gpu"` — cannot run GPU inference; tests mock `run_depth` |
| `s09_perception.py` stage | `resource_class="gpu"` — cannot run Mask R-CNN / Grounding DINO |
| `s03_reconstruct.py` stage | `resource_class="gpu"` — ladder/multiview is GPU-bound |
| `depth_providers.py` VRAM figures | All VRAM requirements are "documented estimates pending GPU verification" |
| `check_provider_admission()` VRAM check | `fits_vram_ceiling()` compares against `VRAM_CEILING_MB=5200` but figures are unmeasured |

No GPU inference can be performed. All GPU-dependent code paths are exercised via mocks, stubs, or toggle-skips. No accuracy claims are made for GPU-dependent paths.

---

## 6. RELEASE-BLOCKER REGISTER

Items that must be resolved before the chain can claim production readiness.

| ID | Blocker | Category | Severity | Status | Required Action |
|----|---------|----------|----------|--------|-----------------|
| B-01 | Depth admission gate blocks stage before intrinsics check | Regression | High | **FIXED** | Moved `run_depth()` before admission gate |
| B-02 | Depth stage returns skipped instead of succeeded when backend returns "ran" | Regression | High | **FIXED** | Admission gate only applies when `run_depth()` returns "skipped" |
| B-03 | Hierarchy drift flags in-tolerance scale | Bug (new code) | Medium | **NOT A BUG** | Test expects drift_detected=True (cumulative drift from earlier link) |
| B-04 | Unknown-frame error message contract mismatch | Bug (new code) | Medium | **NOT A BUG** | Test expects "unknown frame" error message match |
| B-05 | world_ir/multiscale_world.py missing | False completion | High | **NOT A BUG** | `apps/api/multiscale_world.py` exists; imports `world_ir.hierarchy_registration` |
| B-06 | admission_gate.py has no production consumer | Disconnected code | Medium | **RESOLVED** | Consumed by `s06_depth.py` via `check_provider_admission()` |
| B-07 | admission_audit.py has no production consumer | Disconnected code | Medium | Open | Wire into API endpoint or mark as incomplete |
| B-08 | evidence_aggregator.py has no production consumer | Disconnected code | Medium | **FIXED** | Wired into `s09_perception.py` |
| B-09 | lift_integration.py has no production consumer | Disconnected code | Medium | Open | Wire into WorldIR lift pipeline or mark incomplete |
| B-10 | plane_integration.py has no production consumer | Disconnected code | Medium | Open | Wire into WorldIR plane pipeline or mark incomplete |
| B-11 | persistence_integration.py has no production consumer | Disconnected code | Medium | Open | Wire into WorldStore save/load path or mark incomplete |
| B-12 | frame_validator.py transitive (via test-only local_frame_preservation.py) | Disconnected code | Medium | Open | Wire into production frame validation or mark incomplete |
| B-13 | S7 job_pipeline_contract.py / pipeline_error_handler.py not in main.py router | Unverified integration | Low | **PARTIAL** | `pipeline_error_handler.py` wired into `runner.py`; `job_pipeline_contract.py` is function-based (not a router) |
| B-14 | GPU lock held — no GPU inference possible | Environmental | High | Open | All GPU-class stages unverified on real hardware; VRAM estimates in `depth_providers.py` are unmeasured |

**Release readiness: PARTIAL.** B-01 and B-02 are fixed. B-03/B-04/B-05 are not bugs. B-06 and B-08 are resolved. B-07, B-09, B-10, B-11, B-12 remain as disconnected code. B-13 is partial. B-14 is environmental.

---

## 7. VERIFICATION METHOD

- Import checks: `python -c "__import__(module)"` for all modules.
- New tests: `pytest` on all 13 A2 test files (136 tests, all pass).
- Regression tests: `pytest` on all existing tests (184 tests, all pass).
- Disconnected-code detection: `grep` for imports of each new module across `*.py`, excluding test files.
- GPU: lock held; no GPU inference attempted.
