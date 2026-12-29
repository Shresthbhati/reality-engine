# A3 Implementation Report — Accuracy Integrity and Production Architecture

Date: 2026-12-29
Branch: `feat/studio-visual-intelligence`
Verified HEAD at launch: `0c9ddded`
Working tree: has A4's uncommitted integration work (stages s03/s06/s09/s11, engine/multiengine admission/evidence/worldir modules). A3 did not touch those files. No commits were made.

## 1. Specialists launched

Ten specialists were launched via `spawn_agents` (`researcher-web` runtime: web tools only, no local shell, no file edits). The local commit `0c9ddded` is not pushed, so they read public `main`/branch head and could not run code. A3 acted as local execution owner: reproduced each defect locally, edited code, wrote tests, ran pytest and ruff.

| Agent | Lane | Result |
|---|---|---|
| A3-S1 | Measured-room evaluator | Confirmed `else 0.0` defaults in `benchmarks/measured_rooms/evaluator.py`; mapped consumers (`run_accuracy_benchmark.py`: `np.mean`, `else 1.0` for electrical F1, `max_wall <= 0.02 -> 100%`). |
| A3-S2 | Metric anchor | Confirmed `min(est_err_pct, target)` cap, hard-coded `1.0`, silent invalid-anchor drop, no units/gate fields. |
| A3-S3 | Appearance/albedo | Confirmed capture-lit colour written into `albedo_rgb`, `Material.color_rgb`, `pbr_material.albedo_rgb`; `n_inferred_albedo=0` hard-coded. |
| A3-S4 | Lighting | Confirmed `LightingEstimate.to_dict()` lacks basis/estimated provenance and schema validation. |
| A3-S5 | Scale drift | Confirmed `scale_drift_estimate` hard-coded `None`; no per-view scale computed; frame chain has drift/uncertainty pattern. |
| A3-S6 | Missing-data semantics | Found additional sites (world_bridge defaults, confidence clamps, world_v1 loads) — recorded in `A3_ACCURACY_INTEGRITY_REPORT.md`, not all changed in this pass. |
| A3-S7 | WorldIR | Static findings against `main` (`global_confidence` default 0.5, bounds fallback, frame default, WorldStore default `enforce_policy=False`) — recorded as open, not edited (A4 owns WorldIR uncommitted work). |
| A3-S8 | Production validators | Mapped capability→stage; most B1 modules have no production caller; plane_detection and appearance_validator were uncalled. |
| A3-S9 | API/Studio | Found `routes_worlds.py` fabricated space-graph defaults, `confidence=1.0` on generated material, Studio reads wrong confidence field — recorded as open. |
| A3-S10 | Independent auditor | Acceptance checklist and rejection list; confirmed no threshold weakening or empty-input pass is acceptable. |

## 2. Changes made (local, verified)

### A3-S1 — Evaluator missing checks (files: `benchmarks/measured_rooms/evaluator.py`, `benchmarks/measured_rooms/run_accuracy_benchmark.py`)
- Missing wall/height/area/opening/topology/F1/IDF1/rate/calibration checks now produce `None` instead of `0.0`.
- `RoomBenchmarkMetrics` adds `metric_status` (`measured` / `unavailable_no_checks`) and `unavailable_metrics`.
- Runner aggregates only real values (`_mean`, `_max`), emits `None` when no room measured a metric, adds `status` and `unavailable_metrics`; absent electrical class is `None`, not `1.0`; markdown shows `N/A — UNAVAILABLE` and `UNAVAILABLE` status; `overall_meets_tolerances` requires no unavailable metric.

### A3-S2 — Metric anchor error (file: `reconstruction/scale/metric_anchor.py`)
- Removed `min(est_err_pct, target_error_max_pct)`: `estimated_error_pct` / `measured_error_pct` now carry the raw observed spread.
- `target_error_max_pct` is recorded separately; `within_target` gates the claim.
- Removed fabricated `1.0`, `10.0`, `15.0`, `100.0` error constants: a single reference with no declared `relative_uncertainty` reports `None` (unmeasured) and `within_target=None`.
- Added `error_units`, `error_direction`, `error_low_pct`, `error_high_pct`, `reference_source`, `model_distance_units`, `dropped_invalid_count`, `rejection_reasons`.
- `ScaleConstraint` adds `relative_uncertainty`, `model_distance_units`; invalid constraints are reported, not silently dropped.

### A3-S3 — Albedo integrity (files: `perception/materials/classifier.py`, `perception/materials/appearance_validator.py`)
- `PBRParameters` and `MaterialEvidence` separate `observed_rgb` (capture-lit) from `albedo_rgb`.
- `albedo_rgb` stays `None` unless `evidence.albedo_rgb` and `evidence.lighting_ref` are both supplied; `albedo_state` is `unknown` or `estimated_delit`.
- `assign_pbr_material` writes `observed_rgb`, `observed_color_state="capture_lit"`, `albedo_rgb=None`, `albedo_state`, `lighting_ref`, `color_basis`. `Material.color_rgb` carries albedo when known; otherwise observed colour, explicitly labelled `observed_capture_lit_not_albedo` (schema requires a 3-tuple).
- `extras.unmeasured` now lists `metallicFactor`, `roughnessFactor`, `normal_scale`, `ior`, `transmission`.
- `appearance_validator.validate_appearances/validate_report` accept `pbr_materials`; `n_inferred_albedo` is computed from records with an albedo lacking de-lighting provenance; notes say when not evaluated.

### A3-S4 — Lighting provenance (files: `perception/materials/lighting_estimator.py`, `perception/lighting_record.py`)
- `LightingEstimate` gains `basis` (`measured`/`inferred`/`unknown`; SH fits set `inferred`).
- `to_dict()` emits `schema_version`, `basis`, `estimated`; adds `validate_lighting_dict()` and `LightingEstimate.from_dict()`.
- `estimate_and_attach_world_lighting` and `perception/lighting_record.build_lighting_record` validate before storing.

### A3-S5 — Scale drift (file: `reconstruction/scale/depth_scale_readiness.py`)
- Per-view relative scale = median(depth sample / camera-frame z) over co-observed SfM points (depth quantity only).
- With ≥ 2 alignable views that pass all gates, computes `scale_drift_estimate = (max-min)/median`, `scale_drift_uncertainty`, `scale_drift_state="estimated_relative"`, `scale_drift_views`, `per_view_relative_scale`. Otherwise `None` with `unavailable_insufficient_views`.
- Units are labelled `relative_ratio_spread`; never a metric claim. Depth sampling now picks the nearest valid pixel within tolerance instead of the first in scan order.

### A3-S8 — Production validator integration (file: `engine/pipeline/stages/s12_quality_report.py`)
- `quality_report` (production stage in the default profile) now runs `reconstruction.plane_detection.fit_planes_on_mesh` on the reconstructed mesh (reported in `sfm_gauge` units) and `perception.materials.appearance_validator.validate_appearances` over world materials and `lighting_record` (`n_inferred_albedo`, lighting separation).
- Absent inputs are `NOT_EVALUABLE`, never a pass. Failure is caught and recorded, not turned into a pass.
- Full capability→stage matrix is in `A3_PRODUCTION_INTEGRATION_MATRIX.md`.

## 3. Verification (local, this session)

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
Result: **144 passed, exit 0** (59.56 s).

Existing tests that encoded defective behaviour were updated to assert the honest contract (not weakened):
- single-reference metric anchor now asserts `estimated_error_pct is None` (was `<= 1.5`);
- asphalt/category-table material tests assert `albedo_rgb is None` and expanded unmeasured list;
- quality_report exact-dict assertion checks mesh keys plus plane/appearance metrics.

## 4. Coordination and preservation

- A4's uncommitted files (`s03`, `s06`, `s09`, `s11`, `engine/multiengine/admission_*`, `world_ir/evidence_ledger.py`, etc.) were not edited.
- GPU lock `~/.reality_engine/gpu.lock` (owner `shres`, empty file) was not touched or bypassed.
- No commits were made.

## 5. Remaining defects (not fixed in this pass; see `A3_BLOCKER_REGISTER.md`)

1. `routes_worlds.py` space-graph fabricated defaults and `confidence=1.0` for generated material.
2. Studio `EntityConfidenceResponse` reads `confidence` while API returns `scalar_confidence`.
3. `world_ir/world_v1.py` missing `global_confidence` loads as 0.5; bounds fallback polygon; frame default `WORLD`.
4. WorldStore `save_version` defaults `enforce_policy=False`.
5. `perception/world_bridge.py` origin fallback for missing camera position; confidence 0.5; visibility FULL when quality absent.
6. B1 capabilities still without production consumers: `registration_diagnostics`, `depth_scale_readiness`, `depth_fusion` completeness, `association_validator`, `scale_safety`, `water_validator`, `frame_chain`, `metric_anchor` (no production caller; A4 engine integration pending).
