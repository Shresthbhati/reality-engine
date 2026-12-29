# A2 Integration Matrix — Reality Engine Platform Integration

**Role:** Agent A2, Principal Platform Integration Architect
**Branch:** `feat/studio-visual-intelligence` (HEAD a9e8e8f6)

## 1. Capability-to-Stage Integration Matrix

| Capability (CAP-*) | Domain | Stage | Integration Point | Toggle Source | Admission Gate | Evidence Ledger | Status |
|---|---|---|---|---|---|---|---|
| CAP-GEO-01 | Geometry | s03_reconstruct | `gate_stage()` at top of `run()` | `engine/capability/toggle.py` | N/A | Yes | ✅ Wired |
| CAP-GEO-06 | Depth | s06_depth | `gate_stage()` + `check_provider_admission()` | `engine/capability/toggle.py` | `engine/multiengine/depth_providers.py` | Yes | ✅ Wired |
| CAP-OBJ-01 | Objects | s09_perception | `gate_stage()` at top of `run()` | `engine/capability/toggle.py` | N/A | Yes | ✅ Wired |
| CAP-OBJ-03 | Semantics | s11_compile_validate | `gate_stage()` at top of `run()` | `engine/capability/toggle.py` | N/A | No | ✅ Wired |

## 2. Module-to-Module Integration Map

| Module | Imports | Imported By | Production Consumer | Integration Status |
|--------|---------|-------------|---------------------|-------------------|
| `engine/capability/toggle.py` | `engine.core.errors` | `pipeline_integration.py`, `toggle_wrapper.py`, `s03/s06/s09/s11` | All 4 pipeline stages | ✅ Connected |
| `engine/capability/pipeline_integration.py` | `toggle.py`, `base.py` | `toggle_wrapper.py` | `toggle_wrapper.py` | ✅ Connected |
| `engine/pipeline/stages/toggle_wrapper.py` | `pipeline_integration.py`, `toggle.py` | `s03_reconstruct.py`, `s06_depth.py`, `s09_perception.py`, `s11_compile_validate.py` | All 4 pipeline stages | ✅ Connected |
| `engine/multiengine/admission_gate.py` | `contract.py`, `master_registry.py`, `depth_providers.py` | `s06_depth.py`, `test_engine_admission_gate.py` | `s06_depth.py` | ✅ Connected |
| `engine/multiengine/admission_audit.py` | `master_registry.py`, `hub_models.py`, `depth_providers.py`, `provider_admission.py` | `test_engine_admission_gate.py` | None (API-ready) | 🔶 Available, not wired |
| `engine/multiengine/evidence_aggregator.py` | `evidence_ledger.py` | `s09_perception.py`, `test_evidence_ledger.py` | `s09_perception.py` | ✅ Connected |
| `world_ir/evidence_ledger.py` | `schema_v1.py` | `s06_depth.py`, `s09_perception.py`, `evidence_aggregator.py`, tests | `s06_depth.py`, `s09_perception.py` | ✅ Connected |
| `world_ir/plane_integration.py` | `plane_detection.py`, `schema_v1.py`, `world_v1.py` | `test_worldir_plane_integration.py` | None (API-ready) | 🔶 Available, not wired |
| `world_ir/lift_integration.py` | `lifting/scale_safety.py`, `lift_harness.py`, `schema_v1.py`, `world_v1.py` | `test_worldir_lift_integration.py` | None (API-ready) | 🔶 Available, not wired |
| `world_ir/frame_validator.py` | None | `local_frame_preservation.py`, tests | None (transitive via LFP) | 🔶 Available, not wired |
| `worldstore/persistence_integration.py` | `store.py`, `lifecycle.py`, `health.py`, `artifact_store.py`, `serialization.py`, `world_v1.py`, `validation.py`, `measured_rooms/validate_ground_truth.py` | `test_worldstore_provenance_persistence.py` | None (API-ready) | 🔶 Available, not wired |
| `apps/api/job_pipeline_contract.py` | `model_registry.py`, `toggle.py`, `pipeline_integration.py` | `test_job_pipeline_contract.py` | None (API-ready) | 🔶 Available, not wired |
| `apps/api/pipeline_error_handler.py` | `stages/base.py` | `test_job_pipeline_contract.py`, `runner.py` | `runner.py` | ✅ Connected |
| `apps/api/studio_inspection.py` | `world_ir/world_v1.py`, `world_ir/geometry_quality.py`, `world_ir/uncertainty_model.py`, `worldstore/store.py` | `apps/api/main.py` | Studio API | ✅ Connected |
| `apps/api/studio_correction.py` | `world_ir/world_v1.py`, `worldstore/store.py` | `apps/api/main.py` | Studio API | ✅ Connected |
| `apps/api/studio_quality_summary.py` | `world_ir/geometry_quality.py` | `apps/api/main.py` | Studio API | ✅ Connected |
| `world_ir/hierarchy_registration.py` | `reconstruction/multiengine/alignment.py`, `schema_v1.py`, `world_v1.py` | `apps/api/multiscale_world.py`, tests | Studio API | ✅ Connected |
| `world_ir/local_frame_preservation.py` | `world_ir/frame_validator.py` | `tests/test_local_frame_preservation.py` | None (API-ready) | 🔶 Available, not wired |

Legend: ✅ Connected = imported by production code; 🔶 Available = module exists with tests but no production consumer yet

## 3. Toggle-to-Stage Wiring

| Stage | Capability | Dependencies | Toggle Source | Default State |
|-------|-----------|-------------|---------------|---------------|
| s03_reconstruct | CAP-GEO-01 | (none) | `engine/capability/toggle.py` via `toggle_wrapper.py` | Enabled |
| s06_depth | CAP-GEO-06 | CAP-GEO-01 | `engine/capability/toggle.py` via `toggle_wrapper.py` | Enabled |
| s09_perception | CAP-OBJ-01 | CAP-GEO-01 | `engine/capability/toggle.py` via `toggle_wrapper.py` | Enabled |
| s11_compile_validate | CAP-OBJ-03 | CAP-OBJ-01 | `engine/capability/toggle.py` via `toggle_wrapper.py` | Enabled |

## 4. Evidence Flow

```
Photo Evidence → s03_reconstruct (camera poses) → s06_depth (depth maps) → s09_perception (objects) → s11_compile_validate (WorldIR)
                                    ↓                              ↓                    ↓
                          EvidenceLedger.record_contribution()   EvidenceLedger.record_contribution()
                                    ↓                              ↓
                          EvidenceAggregator.aggregate_all()   (aggregation in perception)
                                    ↓
                          ctx.state["evidence_aggregation"] (JSON-serialisable)
```

## 5. WorldIR Integration Points

| WorldIR Component | Producer | Integration |
|-------------------|----------|-------------|
| Entity (WALL, FLOOR, CEILING, etc.) | `plane_integration.py` | `promote_planes_to_worldir()` — available, not yet called from pipeline |
| Entity (3D objects) | `lift_integration.py` | `promote_lift_to_worldir()` — available, not yet called from pipeline |
| Geometry (PLANE) | `plane_integration.py` | Provenance=ESTIMATED, SfM gauge units, confidence=None |
| Lighting Record | `lighting_estimator.py` (B1) | `set_relighting()` — user-editable, separate from captured/estimated |
| Observation Table | `observation_table.py` | `ObservationTable.from_observations()` — persisted via `persist_observation_table()` |

## 6. API Integration Points

| Endpoint | Module | Method | Status |
|----------|--------|--------|--------|
| GET /api/studio/worlds/{id}/inspection | `studio_inspection.py` | GET | ✅ Registered |
| POST /api/studio/worlds/{id}/corrections | `studio_correction.py` | POST | ✅ Registered |
| GET /api/studio/worlds/{id}/corrections | `studio_correction.py` | GET | ✅ Registered |
| GET /api/studio/worlds/{id}/quality-summary | `studio_quality_summary.py` | GET | ✅ Registered |
| GET /api/worlds/{id}/hierarchy | `multiscale_world.py` | GET | ✅ Registered |
| GET /api/worlds/{id}/drift | `multiscale_world.py` | GET | ✅ Registered |
| POST /api/jobs | `jobs.py` | POST | Existing (job_pipeline_contract.py available for pre-execution validation) |

## 7. Configuration-to-Code Mapping

| Configuration | File | Default |
|--------------|------|---------|
| Capability toggles | `~/.reality_engine/config/toggles.json` | All CAP-* defaults enabled |
| Engine admission | `engine/multiengine/master_registry.py` + `hub_models.py` | Per-model licence/commercial status |
| Depth model | `VerticalSliceOptions.depth_model` | `"DPT_Hybrid"` (subject to admission gate) |
| Depth model provider | `engine/multiengine/depth_providers.py` | `DEPTH_PROVIDERS` dict |
| Toggle sources | global → project → world → job → entity | Most specific wins |
