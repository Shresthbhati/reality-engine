# A3 Accuracy Integrity Report

Date: 2026-12-29
Branch: `feat/studio-visual-intelligence`

## 1. Six known defects — status

| # | Defect | Status | Evidence |
|---|---|---|---|
| 1 | Evaluator missing checks scored 0.0 | FIXED | `evaluator.py` returns `None`; `metric_status`/`unavailable_metrics`; runner filters `None`; tests `test_zero_matching_checks_are_unavailable_not_zero_error`, `test_partial_coverage_keeps_missing_dimensions_unavailable`, `test_present_but_invalid_room_measurement_is_a_numeric_failure`, `test_missing_wall_observation_is_unavailable_and_listed_as_missing`. |
| 2 | Metric-anchor error capped to target | FIXED | `estimated_error_pct`/`measured_error_pct` raw; `target_error_max_pct` separate; `within_target` gate; tests `test_error_is_not_clamped_to_target`, `test_single_constraint_with_declared_uncertainty_reports_measured_error`. |
| 3 | Capture-lit colour written as albedo | FIXED | `observed_rgb` vs `albedo_rgb=None`; de-lighting requires `lighting_ref`; `n_inferred_albedo` computed; tests in `test_pbr_material_classification.py`, `test_appearance_validator.py`. |
| 4 | Lighting record lacked `estimated`/`basis` | FIXED | `basis`, `estimated`, `schema_version`; `validate_lighting_dict`, `from_dict`; round-trip and bad-schema tests. |
| 5 | `scale_drift_estimate` hard-coded `None` | FIXED (relative only) | Computed from per-view depth/SfM scale when ≥ 2 views pass gates; `None` when insufficient; known-drift test expects ≈0.0952 for 1.10 scaling. |
| 6 | Missing-data semantics across app | PARTIAL | Evaluator/anchor/lighting/material fixed; additional sites listed below remain open. |

## 2. Additional integrity defects verified by specialists / auditor (open)

| Site | Defect | Risk | Status |
|---|---|---|---|
| `apps/api/routes_worlds.py` `_get_worldir_space_graph` | `floor_area_m2` defaults 0.0; `boundary_completeness` defaults 1.0 (perfect); corridor/opening/stair dimensions invented | API presents unmeasured as measured/perfect | OPEN |
| `apps/api/routes_worlds.py` correction commit | `Provenance.GENERATED, confidence=1.0` | estimated-but-perfect record | OPEN |
| `apps/api/routes_worlds.py` relationship validation | `confidence` defaults 1.0 | inferred relation reads as certain | OPEN |
| `provenance/provenance.py` `Uncertainty` | `confidence` defaults 0.0 in dataclass/from_dict | unstated vs measured 0.0 indistinguishable | OPEN |
| `apps/studio/src/types/studio.ts` + `main.ts` | expects `confidence`; API returns `scalar_confidence`; no basis display | fetched confidence ignored; inferred vs measured not shown | OPEN |
| `world_ir/world_v1.py:364` | `global_confidence` defaults 0.5 on load | absent measurement becomes 50% confident | OPEN (A4 WorldIR lane) |
| `world_ir/world_v1.py:423-427` | missing bounds → invented (-5..5, 0..3) WGS84 polygon | fabricated location/extent | OPEN |
| `world_ir/world_v1.py:354` | missing `coordinate_frame` loads as `Frame.WORLD` | frame asserted silently | OPEN |
| `worldstore/store.py` | `save_version(enforce_policy=False)` default; `verify_version` skips geometry artifact hashes | invalid world can persist; corruption unseen | OPEN |
| `perception/world_bridge.py` | missing `position_m` becomes origin; detection confidence default 0.5; `Visibility.FULL` when quality absent; sigma floor 0.02 m | fabricated metric geometry/confidence | OPEN |
| `world_ir/uncertainty_model.py` | `_clean_conf` clamps out-of-range to 1.0; dimension facet inherits entity confidence when state unlabeled | invalid→maximum certainty | OPEN |
| `perception/materials/classifier.py` | texture defaults 0.15/0.40/0.15 written into evidence when unmeasured; colour normalization does not apply sRGB→linear | priors presented as measured; albedo linearity | OPEN |
| `world_ir/completeness.py` | empty world reports numeric 0.0 coverage | "nothing to measure" reads as measured 0% | OPEN |
| `perception/architecture/accuracy_report.py` | `idf1` is micro-F1; `uncertainty_coverage_pct`/`calibration_score` are pass-rate functions; `false_merge_rate` is miss rate | metric names overstate what is measured | OPEN (documented in report; not renamed to avoid schema break) |
| `reconstruction/scale/metric_anchor.py` | entity priors auto-applied without consent; repeat priors can sum weight | possible METRIC claim from priors (Decision 023) | OPEN |

## 3. What is actually measured now

- Evaluator: missing observations are `None`; only real check errors are numeric. Invalid present values (e.g. missing height on an existing room) are numeric failures.
- Metric anchor: raw ratio-spread error; acceptance target visible; single unverified reference has unmeasured error.
- Appearance: capture-lit colour is no longer in any albedo field; unknown/observed/inferred states explicit.
- Lighting: SH fit labelled `inferred`, `estimated=True`; schema validated.
- Scale drift: relative ratio spread across views with uncertainty; not a metric error and not claimed as one.
- Physical ground truth still does not exist (`benchmarks/measured_rooms/dataset_verification_report.json`: 0 verified, 6 blocked). No centimetre accuracy claim is made.
