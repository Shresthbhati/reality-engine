# A3 Test Results

Date: 2026-12-29
Python: `.venv/Scripts/python.exe`

## Command

```
.venv/Scripts/python.exe -m pytest \
  tests/test_metric_scale_fusion.py tests/test_measured_room_evaluator.py \
  tests/test_pbr_material_classification.py tests/test_material_classification.py \
  tests/test_lighting_estimator.py tests/test_lighting_record.py \
  tests/test_appearance_validator.py tests/test_depth_scale_readiness.py \
  tests/test_quality_report_stage.py tests/test_universal_expansion_e2e.py \
  tests/test_material_segmentation.py tests/test_gltf_unmeasured_material.py \
  tests/test_gltf_appearance_texture.py tests/test_gltf_exporter.py -q
```

Result: **144 passed in 59.56 s, exit 0**.

## Regression tests added

| Defect | Tests |
|---|---|
| Evaluator missing checks | `tests/test_measured_room_evaluator.py`: `test_zero_matching_checks_are_unavailable_not_zero_error`, `test_partial_coverage_keeps_missing_dimensions_unavailable`, `test_present_but_invalid_room_measurement_is_a_numeric_failure`, `test_missing_wall_observation_is_unavailable_and_listed_as_missing` |
| Metric anchor cap/fabrication | `tests/test_metric_scale_fusion.py`: `test_error_is_not_clamped_to_target`, `test_single_constraint_with_declared_uncertainty_reports_measured_error`, `test_invalid_anchors_are_reported_not_dropped`, `test_fused_scale_direction_relative_to_governing_reference` |
| Albedo integrity | `tests/test_pbr_material_classification.py`: `test_delit_albedo_requires_lighting_provenance` plus albedo assertions in assignment/category tests; `tests/test_appearance_validator.py`: `test_n_inferred_albedo_counts_records_without_delighting_provenance` |
| Lighting provenance | `tests/test_lighting_estimator.py`: `test_lighting_serialisation_roundtrip_and_validation`, basis assertions in attach test |
| Scale drift | `tests/test_depth_scale_readiness.py`: `test_relative_scale_drift_detects_known_scaling_between_views`, `test_relative_scale_drift_unavailable_with_fewer_than_two_usable_views` |
| Production validator integration | `tests/test_quality_report_stage.py`: plane and appearance metrics asserted in `test_stage_records_mesh_metrics_with_prefix` |

## Updated tests that encoded the old defective behaviour

- `test_metric_scale_fusion.py::test_single_operator_baseline_anchoring`: `estimated_error_pct <= 1.5` → `is None`, `target_error_max_pct == 1.5`.
- `test_universal_expansion_e2e.py` single-reference anchor: `<= 1.5` → `is None`, target recorded.
- `test_pbr_material_classification.py`: asphalt albedo assertion moved to `observed_rgb` + `albedo_rgb is None`; category-table `extras.unmeasured` expanded.
- `test_quality_report_stage.py`: exact mesh dict compared as subset, plus plane/appearance keys asserted.

## Not run / limitations

- Full test suite not run (smallest check covering changed files run).
- GPU/inference tests not run: GPU lock held (`~/.reality_engine/gpu.lock`, owner `shres`).
- No physical ground-truth accuracy test exists (0 verified measured rooms).
- `ruff` and `ci_test_registry.py --check` results are recorded in `A3_BLOCKER_REGISTER.md` and the final report.
