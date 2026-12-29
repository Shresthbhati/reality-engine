# A3 Production Integration Matrix

Date: 2026-12-29
Canonical path: `apps/api/jobs.py` → `engine/pipeline/stages/runner.py` → `engine/pipeline/progressive.py:run_progressive` → `engine/pipeline/vertical_slice.py` (fine stages via `ladder.run_fine_stages`).
Default profile: `evidence_resolve, evidence_quality, reconstruct, pose, scale, depth, layout, perception, mesh, dense, detail, finalize, quality_report, compile_validate, changeset_commit`.

A capability counts as integrated only when a production stage calls it on the job path and the result is stored/reported.

| Capability | Module | Production consumer | Status |
|---|---|---|---|
| Architectural plane detection | `reconstruction/plane_detection.py` | `engine/pipeline/stages/s12_quality_report.py::plane_metrics` (added by A3) | **INTEGRATED (CPU)** — runs on the production mesh, reports `plane_count`, face coverage, `plane_units="sfm_gauge"`; NOT_EVALUABLE when below min-inlier gate. |
| Appearance / albedo validation | `perception/materials/appearance_validator.py` | `s12_quality_report.py::appearance_metrics` (added by A3) | **INTEGRATED (CPU)** — validates world materials + `lighting_record`; reports `n_inferred_albedo`, lighting separation. |
| Provider admission (depth) | `engine/multiengine/depth_providers.py` | `s06_depth.py` (A4 uncommitted work) | INTEGRATED BY A4 (uncommitted, not verified by A3). |
| Evidence ledger | `world_ir/evidence_ledger.py` | `s06_depth.py`, `s09_perception.py` (A4 uncommitted) | INTEGRATED BY A4 (uncommitted). |
| Capability toggles | `engine/capability/pipeline_integration.py` + `toggle_wrapper.py` | `s03`, `s06`, `s09`, `s11` (A4 uncommitted) | INTEGRATED BY A4 (uncommitted). |
| Registration diagnostics | `reconstruction/registration_diagnostics.py` | none found | **NOT INTEGRATED** — `reconstruction.diagnostics.analyze` runs in finalize; B1 module has no production caller. |
| Depth scale readiness | `reconstruction/scale/depth_scale_readiness.py` | none found | **NOT INTEGRATED** — fixed and tested; needs a depth-stage consumer after depth maps exist. |
| Depth fusion completeness | `engine/multiengine/depth_fusion.py` | `engine/multiengine/spatial_stage.py` (non-default path) | **NOT ON DEFAULT PATH**. |
| Association validator | `perception/instances/association_validator.py` | none found (production uses `association.py`) | **NOT INTEGRATED**. |
| Lifting scale safety | `reconstruction/lifting/scale_safety.py` | none found (`lifting.py` has its own metric-depth guard) | **NOT INTEGRATED**. |
| Metric scale fusion | `reconstruction/scale/metric_anchor.py` | no production caller found; `vertical_slice.run_scale` uses `anchor_metric_scale` | **NOT INTEGRATED** — fixed and tested as library. |
| Water validator | `perception/water.py` / validators | opt-in `RE_WATER_SEGMENTER` path only | **NOT A GATE**. |
| Frame chain | `reconstruction/multiscale/frame_chain.py` | none; production uses `reconstruction/frame.py` | **NOT INTEGRATED**. |
| Physical ground-truth validation | `benchmarks/measured_rooms/` | benchmark tooling only | **BY DESIGN NOT IN PRODUCTION**; 0 verified physical rooms. |

## Stage contract summary (A3 scope)

| Stage | Input | Output | Consumer | Units / frame | Provenance / uncertainty | Failure behaviour | Test |
|---|---|---|---|---|---|---|---|
| `s12 quality_report` | ladder world mesh bytes, world materials, `lighting_record` | `metrics`: `mesh_*`, `plane_*`, `appearance_*` | job result / quality cards | plane volumes in `sfm_gauge`; no metric claim | plane provenance ESTIMATED; appearance verdict PASS/FAIL/NOT_EVALUABLE | detector/validator exception → NOT_EVALUABLE metric; stage never raises for these | `tests/test_quality_report_stage.py` |
| `s05 scale` (A4 owns) | `pose` | scaled + framed pose, `ScaleOutcome`, `FrameOutcome` | depth/perception/world | `scale_state` needed in metrics (still missing from `metrics`) | `meters_per_unit` only when anchored | degraded when relative | existing tests |
| `s06 depth` (A4 owns) | pose, options | `DepthOutcome.metric_maps` | fine chain / world | `unit`, `quantity` on DepthMap | provider admission + ledger (A4) | skipped `no_admitted_provider` | A4 tests |

## Gaps that block a clean end-to-end claim

1. Fine stages still publish largely empty `outputs` hashes (B1 B01).
2. `plane_detection` in `s12` runs after `quality_report`'s mesh load; real reconstruction has 24 disconnected components, so plane fitting may return few planes below MIN_INLIER_FACES depending on density (tested as NOT_EVALUABLE, not fabricated).
3. Depth readiness needs depth maps, which are produced in `s06`; a production caller should live in `s06`/`s07`. Not added to avoid conflicting with A4's uncommitted `s06_depth.py`.
