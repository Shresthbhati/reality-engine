# A2 Production Path Map — Reality Engine Platform Integration

**Role:** Agent A2, Principal Platform Integration Architect
**Branch:** `feat/studio-visual-intelligence` (HEAD a9e8e8f6)

## 1. Canonical Production Execution Path

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  APPS LAYER                                                                 │
│  apps/api/jobs.py          Job creation, lifecycle, status                  │
│  apps/api/main.py          FastAPI app, router registration                 │
│  apps/api/studio_*         Studio inspection, correction, quality           │
│  apps/api/multiscale_world Multi-scale hierarchy endpoints                  │
└─────────────────────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  PIPELINE LAYER                                                             │
│  engine/pipeline/stages/runner.py     Stage runner with error handling      │
│  engine/pipeline/stages/base.py     Stage contract (StageSpec, StageResult) │
│  engine/pipeline/progressive.py     Progressive refinement (5 levels)       │
└─────────────────────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STAGE LADDER (s01 → s14)                                                   │
│                                                                             │
│  s01_evidence       Ingest photo evidence                                   │
│  s02_camera         Camera intrinsics (COLMAP)                              │
│  s03_reconstruct    SfM reconstruction ───┐ CAP-GEO-01 toggle-gated       │
│  s04_pose           Camera poses                        │                   │
│  s05_scale          Scale anchoring                 │                   │
│  s06_depth          Depth estimation  ───┐ CAP-GEO-06 toggle-gated         │
│  s07_layout         Layout estimation          │ admission gate            │
│  s08_mesh           Mesh generation            │ evidence ledger           │
│  s09_perception     Object perception  ───┐ CAP-OBJ-01 toggle-gated       │
│  s10_classification Object classification      │ evidence aggregation      │
│  s11_compile_validate World compilation + validation CAP-OBJ-03 toggle-gated│
│  s12_quality_report Quality report generation           │                   │
│  s13_spatial_global Multi-scale registration ───┘                   │
│  s14_export         Export (glTF, IFC, etc.)                    │
└─────────────────────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  WORLD LAYER                                                                │
│  world_ir/schema_v1.py     EntityType, Geometry, Material, Provenance       │
│  world_ir/world_v1.py      WorldIR world model                              │
│  world_ir/observation_table.py  Observation table                          │
│  world_ir/evidence_ledger.py    Per-engine evidence recording               │
│  world_ir/validation.py     WorldIR validation                              │
│  world_ir/schema_v1.py     Coordinate frames (WGS84, SfM gauge, ENU)        │
└─────────────────────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  PERSISTENCE LAYER                                                          │
│  worldstore/store.py     WorldStore (content-addressed, versioned)          │
│  worldstore/lifecycle.py Lifecycle management                               │
│  worldstore/health.py    Health checks                                      │
│  worldstore/persistence_integration.py  Provenance-aware save/load          │
└─────────────────────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  EXPORT LAYER                                                               │
│  exporters/gltf/         glTF export (PBR materials)                        │
│  exporters/ifc_bridge.py   IFC export (Pset_RealityEngine)                  │
│  exporters/floorplan/      Floorplan export                                 │
│  ... (other formats)                                                      │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 2. Stage-by-Stage Capability Mapping

| Stage | Name | Capability | Toggle | Provider | Evidence | Provenance |
|-------|------|-----------|--------|----------|----------|------------|
| s01 | Evidence ingest | None | N/A | N/A | EvidenceLedger | OBSERVED |
| s02 | Camera | CAP-GEO-01 (camera) | Toggle | COLMAP backend | EvidenceLedger | RECONSTRUCTED |
| s03 | Reconstruct | CAP-GEO-01 | Toggle | SfM backend | EvidenceLedger | RECONSTRUCTED |
| s04 | Pose | None | N/A | SfM backend | EvidenceLedger | RECONSTRUCTED |
| s05 | Scale | CAP-GEO-07 (metric depth) | Toggle | Scale anchors | EvidenceLedger | ESTIMATED |
| s06 | Depth | CAP-GEO-06 | Toggle | Depth providers | EvidenceLedger | RECONSTRUCTED |
| s07 | Layout | None | N/A | N/A | EvidenceLedger | ESTIMATED |
| s08 | Mesh | None | N/A | Open3D TSDF | EvidenceLedger | RECONSTRUCTED |
| s09 | Perception | CAP-OBJ-01 | Toggle | Detection/segmentation providers | EvidenceLedger + Aggregator | RECONSTRUCTED |
| s10 | Classification | CAP-OBJ-03 | Toggle | Classification providers | EvidenceLedger | ESTIMATED |
| s11 | Compile+Validate | CAP-OBJ-03 | Toggle | N/A | EvidenceLedger | RECONSTRUCTED |
| s12 | Quality report | None | N/A | Geometry quality | EvidenceLedger | ESTIMATED |
| s13 | Spatial global | CAP-PHY-03 (roads/infrastructure) | Toggle | OSM/city compiler | EvidenceLedger | ESTIMATED |
| s14 | Export | None | N/A | Exporters | N/A | GENERATED |

## 3. Toggle-to-Stage Resolution Chain

```
User toggle (global/project/world/job/entity)
        │
        ▼
CapabilityToggleSystem.effective_state()
        │
        ├─ enabled=True  → stage.run() executes
        │
        └─ enabled=False → build_skipped_result()
                             ├─ reason="disabled"
                             ├─ reason="dependency_disabled: <dep_id>"
                             └─ StageResult(status="skipped", outputs={})
                                     → RunManifest.grade() ignores skipped
                                     → Job grade unaffected
```

## 4. Evidence Flow Through Pipeline

```
Photo → s01 (EvidenceLedger.record_contribution: OBSERVED)
  → s02 (Camera intrinsics: RECONSTRUCTED)
  → s03 (SfM reconstruction: RECONSTRUCTED)
  → s06 (Depth maps: RECONSTRUCTED, per view)
  → s09 (Object detections: RECONSTRUCTED, per entity)
  → s11 (WorldIR entities: RECONSTRUCTED/ESTIMATED)
  → EvidenceAggregator.aggregate_all() → per-entity aggregated evidence
    → conflicting providers → Provenance=CONFLICT, value=None
    → agreeing providers → best provenance, value from highest-ranked
```

## 5. WorldIR Entity Provenance Chain

```
Photo pixel → s01 evidence item (OBSERVED)
  → s02 camera pose (RECONSTRUCTED)
  → s03 sparse point (RECONSTRUCTED)
  → s06 depth map (RECONSTRUCTED, per view)
  → s09 object detection (RECONSTRUCTED, per entity)
  → s11 WorldIR entity (RECONSTRUCTED/ESTIMATED)
    → Provenance=ESTIMATED for inferred properties
    → Provenance=OBSERVED for directly measured properties
    → Confidence=None when unmeasured (never fabricated)
```

## 6. Toggle Override Chain

```
Global toggle (all worlds)
  → Project toggle (one project folder)
    → World toggle (one WorldIR version)
      → Job toggle (one reconstruction job)
        → Entity toggle (one entity, where justified)
```

Most specific toggle wins. A capability enabled globally but disabled at job level is disabled for that job. A disabled dependency forces all dependents into `skipped` with `dependency_disabled: <id>`.
