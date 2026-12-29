# A3 Schema and Contract Report

Date: 2026-12-29
Branch: `feat/studio-visual-intelligence`

## 1. Changed contracts (additive unless noted)

### `RoomBenchmarkMetrics` (`benchmarks/measured_rooms/evaluator.py`)
- **Breaking type change:** architectural error/metric fields `float` → `float | None`; `None` means no matching check existed.
- Added `metric_status: dict[str, str]` (`measured` / `unavailable_no_checks`) and `unavailable_metrics: list[str]`.
- JSON: `null` for unavailable values. Old consumers doing arithmetic must filter `None`.

### `AggregateBenchmarkReport` (`benchmarks/measured_rooms/run_accuracy_benchmark.py`)
- Same `float` → `float | None` change; added `status` (`PASS|FAIL|PARTIAL|BLOCKED|UNAVAILABLE`) and `unavailable_metrics`.
- Aggregation uses only real values; no-imputation; absent electrical class → `None`.

### `MetricFusionDiagnostics` / `ScaleConstraint` (`reconstruction/scale/metric_anchor.py`)
- `estimated_error_pct` is now raw observed error or `None` (was fabricated/clamped float).
- Added (all defaulted, backward-compatible constructors): `measured_error_pct`, `target_error_max_pct`, `within_target`, `error_units`, `error_direction`, `error_low_pct`, `error_high_pct`, `reference_source`, `model_distance_units`, `dropped_invalid_count`, `rejection_reasons`.
- `ScaleConstraint`: added `relative_uncertainty`, `model_distance_units`.
- `to_dict()` keeps all old keys; `estimated_error_pct` can now be `null`.

### `PBRParameters` / `MaterialEvidence` (`perception/materials/classifier.py`)
- `PBRParameters.observed_rgb` (capture-lit), `albedo_rgb: Optional`, `albedo_state` (`unknown`|`estimated_delit`), `lighting_ref`.
- `MaterialEvidence.albedo_rgb`, `lighting_ref` optional; accepted only together.
- `assign_pbr_material` material properties: added `observed_rgb`, `observed_color_state`, `albedo_rgb` (nullable), `albedo_state`, `lighting_ref`, `color_basis`, `material_state`, `asserted`; `extras.unmeasured` expanded.
- `Material.color_rgb` still a 3-tuple (schema constraint): de-lit albedo if known, else observed colour, labelled by `color_basis`.

### `LightingEstimate` (`perception/materials/lighting_estimator.py`)
- Added `basis` (measured/inferred/unknown; default `inferred`).
- `to_dict()` adds `schema_version: "lighting_estimate.v1"`, `basis`, `estimated`.
- Added `validate_lighting_dict()` and `LightingEstimate.from_dict()`.

### `DepthScaleReadinessReport` (`reconstruction/scale/depth_scale_readiness.py`)
- Added `scale_drift_state`, `scale_drift_uncertainty`, `scale_drift_units` (`relative_ratio_spread`), `scale_drift_views`, `per_view_relative_scale`.
- `scale_drift_estimate` now numeric only when ≥ 2 alignable views with usable depth/SfM scale; otherwise `None`.

### `QualityReport` metrics (`engine/pipeline/stages/s12_quality_report.py`)
- Added metric keys: `plane_count`, `plane_unassigned_faces`, `plane_face_coverage`, `plane_units`, `plane_verdict`, `appearance_verdict`, `appearance_n_inferred_albedo`, `appearance_lighting_separated` (and reason keys when NOT_EVALUABLE).

## 2. Semantics used

| Term | Encoding here |
|---|---|
| observed | `observed_rgb`, `observed_color_state="capture_lit"`, `color_state="measured_approximate"` |
| estimated | `albedo_state="estimated_delit"`, lighting `basis="inferred"`, `estimated=True`, material `state="ESTIMATED", asserted=False` |
| inferred | lighting SH fit, `Authorised` associations elsewhere |
| unknown | `None` for albedo, `albedo_state="unknown"`, `basis="unknown"`, `error_direction="unknown"` |
| unavailable | `None` error fields + `unavailable_metrics`, `NOT_EVALUABLE` verdicts, `scale_drift_state="unavailable_insufficient_views"`, `within_target=None` |
| refused | unchanged existing refusal reasons (depth readiness, scale safety, georeferencing); metric anchor now returns `rejection_reasons` |
| invalid | `INVALID_CONSTRAINT:...` reasons; present-but-zero measurement is a numeric failed check, not `None` |

## 3. Compatibility notes

- Existing dict keys were preserved in `to_dict()` outputs; new keys are additive except nullable values for unavailable measurements.
- Consumers updated: `run_accuracy_benchmark.py`, `perception/materials/appearance_validator.py`, `perception/lighting_record.py`, `benchmarks/measured_rooms/evaluator.py`.
- Tests updated where they asserted the old defective values: `test_metric_scale_fusion.py`, `test_universal_expansion_e2e.py`, `test_pbr_material_classification.py`, `test_quality_report_stage.py`.
- WorldIR schemas were not changed (A4 owns uncommitted WorldIR work).
