# Swarm File-Ownership & Dependency Map

Generated per Swarm Integration Rule: each swarm has explicit file ownership, interface dependencies, and independent test scope. Foundational modules are owned by exactly one swarm at a time.

## Existing Owner Boundaries (DO NOT DUPLICATE)

| Owner | Domains | Directories |
|-------|---------|-------------|
| Claude | WorldIR canonicalization, interior compiler, semantic architecture | `world_ir/`, `engine/compiler/` |
| FreeBuff | Reconstruction, perception, real-world geometry extraction | `reconstruction/`, `perception/` |
| Antigravity | Reality Studio, frontend spatial interaction, UI | `frontend/`, `apps/studio/` |
| Cline | Frontend/API contracts | `apps/api/routes_*`, `frontend/src/lib/api/` |
| OpenCode | Backend reliability, security, persistence, concurrency | `apps/api/jobs.py`, `apps/api/worker.py`, `engine/core/jobs.py` |

## Swarm Assignments

### Swarm 1 — Geospatial Intelligence and Coordinate Correctness

**Lead:** Swarm-1-Lead  
**Primary file ownership:**
- `engine/core/units.py`
- `engine/core/rotations.py`
- `engine/core/rigid_transform.py`
- `reconstruction/calibration/camera.py`
- `reconstruction/calibration/transforms.py`
- `world_ir/geo.py`
- `world_ir/coordinates.py`
- `geo/`
- `reconstruction/scale/georeferencing.py`
- `reconstruction/scale/metric_anchor.py`
- `reconstruction/scale/base.py`
- `reconstruction/scale/depth_scale_readiness.py`
- `reconstruction/scale/depth_scale.py`
- `reconstruction/scale/teaser_solver.py`

**Interface dependencies (read-only, no modification without coordination):**
- `world_ir/world_v1.py` (Claude — coordinate_frame metadata)
- `world_ir/schema_v1.py` (Claude — schema types)
- `evidence/session.py` (KiloCode/Swarm 2 — EvidenceItem)
- `reconstruction/backend/interface.py` (FreeBuff — ReconstructionResult)

**Independent test scope:** `tests/test_*coord*`, `tests/test_*geo*`, `tests/test_*scale*`, `tests/test_*crs*`, `tests/test_*transform*`, `tests/test_*datum*`

**Deliverable:** Coordinate-system architecture report + round-trip transformation tests + explicit transformation contracts

---

### Swarm 2 — Evidence Provenance and Data Lineage

**Lead:** Swarm-2-Lead  
**Primary file ownership:**
- `evidence/` (entire directory — all 29 .py files)
- `world_ir/provenance_graph.py`
- `world_ir/evidence_ledger.py`
- `world_ir/corrections.py`
- `world_ir/correction_log.py`
- `engine/multiengine/provenance_validator.py`
- `engine/multiengine/evidence_fusion.py`
- `engine/multiengine/evidence_aggregator.py`

**Interface dependencies (read-only):**
- `world_ir/world_v1.py` (Claude — WorldIR entity/provenance fields)
- `reconstruction/backend/interface.py` (FreeBuff — ReconstructionResult)
- `apps/api/evidence_world_stage.py` (OpenCode/Cline — API glue)

**Independent test scope:** `tests/test_*evidence*`, `tests/test_*provenance*`, `tests/test_*lineage*`, `tests/test_*provenance_firewall*`

**Deliverable:** Implementation proving reconstructed entity → source evidence traceability

---

### Swarm 3 — Performance and Computational Efficiency

**Lead:** Swarm-3-Lead  
**Primary file ownership:**
- `engine/multiengine/` (all files — pipeline orchestration)
- `engine/pipeline/` (all files — stage execution)
- `engine/core/bundle_adjustment.py`
- `engine/core/camera_pose_graph.py`
- `benchmarks/` (entire directory — performance baselines)

**Interface dependencies (read-only):**
- `reconstruction/backend/interface.py` (FreeBuff — ReconstructionResult)
- `evidence/session.py` (Swarm 2 — EvidenceItem)
- `world_ir/world_v1.py` (Claude — WorldIR)

**Independent test scope:** `tests/test_*bench*`, `tests/test_*perf*`, `tests/test_*profile*`, `tests/test_*performance*`, `benchmarks/*`

**Deliverable:** Before/after benchmarks, profiling results, measurable improvements

---

### Swarm 4 — Test Architecture and Scientific Reproducibility

**Lead:** Swarm-4-Lead  
**Primary file ownership:**
- `tests/` (entire directory — all test files)
- `scripts/ci_test_registry.py`
- `scripts/ci_shard_tests.py`
- `.pre-commit-config.yaml`
- `pyproject.toml` (test configuration sections only)

**Interface dependencies (read-only):**
- All production source directories (read test targets only)

**Independent test scope:** All `tests/` — this IS the swarm's domain

**Deliverable:** Test architecture hierarchy, property-based tests, numerical tolerance tests, deterministic fixtures, flaky test detection

---

### Swarm 5 — 3D Asset and Interoperability Infrastructure

**Lead:** Swarm-5-Lead  
**Primary file ownership:**
- `exporters/` (entire directory — all format exporters)
- `world_ir/compiled_package.py`
- `engine/compiler/world_compiler.py`
- `engine/compiler/geometry_compiler.py`
- `engine/compiler/building_envelope.py`

**Interface dependencies (read-only):**
- `world_ir/world_v1.py` (Claude — WorldIR serialization)
- `world_ir/schema_v1.py` (Claude — schema)
- `reconstruction/meshing/` (FreeBuff — mesh output)
- `perception/` (FreeBuff — perception output)

**Independent test scope:** `tests/test_*gltf*`, `tests/test_*usd*`, `tests/test_*ifc*`, `tests/test_*obj*`, `tests/test_*ply*`, `tests/test_*export*`, `tests/test_*import*`, `tests/test_*interop*`

**Deliverable:** Format capability matrix, round-trip tests, import/export validation

---

### Swarm 6 — Observability and Operational Intelligence

**Lead:** Swarm-6-Lead  
**Primary file ownership:**
- `apps/api/observability_service.py`
- `engine/core/logging.py`
- `engine/core/config.py`
- `engine/core/device.py`
- `engine/core/resource_governor.py`
- `engine/core/gpu_lock.py`
- `apps/api/pipeline_error_handler.py`
- `apps/api/stage_checkpoints.py`

**Interface dependencies (read-only):**
- `apps/api/jobs.py` (OpenCode — job lifecycle)
- `apps/api/worker.py` (OpenCode — worker)
- `engine/pipeline/` (Swarm 3 — stage execution)

**Independent test scope:** `tests/test_*log*`, `tests/test_*observ*`, `tests/test_*metric*`, `tests/test_*health*`, `tests/test_*trace*`

**Deliverable:** Structured logging, metrics, correlation IDs, health checks, failure diagnostics

---

### Swarm 7 — Deployment, Packaging and Infrastructure Portability

**Lead:** Swarm-7-Lead  
**Primary file ownership:**
- `Dockerfile`
- `Dockerfile.frontend`
- `docker-compose.yml`
- `.dockerignore`
- `desktop/` (entire directory)
- `apps/api/alembic.ini`
- `apps/api/requirements.txt`
- `desktop/python-requirements.in`
- `desktop/python-requirements.lock`
- `pyproject.toml` (packaging sections only)

**Interface dependencies (read-only):**
- `apps/api/main.py` (OpenCode — API entry point)
- `frontend/package.json` (Antigravity — frontend build)
- `frontend/next.config.ts` (Antigravity — Next.js config)

**Independent test scope:** `tests/test_*docker*`, `tests/test_*deploy*`, `tests/test_*install*`, `tests/test_*clean*`, `tests/test_*cpu-only*`, `tests/test_*gpu*`

**Deliverable:** Clean installation verification, Docker images, deployment on clean environments, CPU/GPU verification

---

### Swarm 8 — Spatial Query and Indexing Infrastructure

**Lead:** Swarm-8-Lead  
**Primary file ownership:**
- `world_ir/spatial_index.py`
- `world_ir/spatial_tiles.py`
- `engine/scene_graph/spatial_index.py`
- `engine/scene_graph/spatial_tiling.py`
- `engine/scene_graph/spatial_common.py`
- `engine/scene_graph/graph.py`
- `engine/scene_graph/query.py`

**Interface dependencies (read-only):**
- `world_ir/world_v1.py` (Claude — WorldIR geometry)
- `world_ir/entity.py` (Claude — Entity)
- `reconstruction/` (FreeBuff — point cloud output)

**Independent test scope:** `tests/test_*spatial*`, `tests/test_*index*`, `tests/test_*query*`, `tests/test_*rtree*`, `tests/test_*kd*`, `tests/test_*octree*`, `tests/test_*bbox*`, `tests/test_*nearest*`

**Deliverable:** Spatial query infrastructure with benchmark evidence

---

## Swarm Integration Rule Compliance

- Each swarm has exactly one lead agent
- Each swarm has independent file ownership (no overlapping primary ownership)
- Interface dependencies are read-only; modifications require coordination via the owning team
- Each swarm has an independent test suite
- Cross-swarm discoveries are recorded as findings, not implemented directly
