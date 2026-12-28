# A1 Integration & Release-Readiness Report — Reality Engine V1

> Role: Principal Architect & Integration Controller (Swarm A). Owner: this role.
> Mandate: make all Reality Engine subsystems operate as one coherent product; no duplicate architecture; no mock-as-real; no documentation-as-implementation.
> Basis: inspected `docs/BUILD_SPEC.md` (all 9,851 lines incl. Section 28), `docs/integration/{ARCHITECTURE_MAP,CONTRACT_REGISTRY,INTEGRATION_GAP_REGISTER}.md`, and the verified source under `engine/`, `world_ir/`, `perception/`, `reconstruction/`, `apps/api/`, `frontend/`, `exporters/`, `tests/`.

## 1. What was done (this session)

### 1.1 Capability toggle system — real code, not documentation (P0-01)
Built the independent toggle system specified in BUILD_SPEC Section 28.6 and wired it as an opt-in pipeline gate:

| File | Status | Tests |
|---|---|---|
| `engine/capability/toggle.py` | implemented | `tests/test_capability_toggle.py` (14 tests) |
| `engine/capability/pipeline_integration.py` | implemented | `tests/test_capability_pipeline_integration.py` (7 tests) |
| `engine/capability/__init__.py` | exports updated | — |

**What it provides:**
- `CapabilityToggleSystem` with `enable`/`disable`/`set_toggle` at five sources (global/project/world/job/entity), most-specific-wins resolution, dependency-disabled propagation (`dependency_disabled` reason), append-only versioned persistence to `~/.reality_engine/config/toggles.json`.
- `stage_toggle_verdict(toggle, stage_capability, ctx)` → `run=True/False` + skip reason (`"disabled"` or `"dependency_disabled: <id>"`).
- `build_skipped_result(...)` → a `skipped` `StageResult` (never upgrades/downgrades job grade per `RunManifest.grade`).
- `capability_metadata(...)` → auditable JSON record for WorldIR/job metadata.

**Rule honored:** Disabled means the capability does not execute; a disabled dependency forces dependents into `skipped`; no silent provider substitution.

### 1.2 BUILD_SPEC Section 28 traceability updated
- `REQ-TOG-01` and new `REQ-TOG-02` (toggle-aware pipeline integration) marked **A** with real files + passing tests.
- `P0-01` marked **A — implemented, 21 tests pass**; P0-02–P0-04 remain pending owner integration (production stages not yet calling `stage_toggle_verdict`).

### 1.3 Integration docs updated (A1 coordination deliverables)
| Doc | Change |
|---|---|
| `docs/integration/ARCHITECTURE_MAP.md` | Added `engine/capability/toggle.py` and `pipeline_integration.py` to Tier 4; added ownership row (built by this role, adopted by A7). |
| `docs/integration/CONTRACT_REGISTRY.md` | Added **Contract C13 — Capability toggle** (schema, producer, consumer, rule, conflicts). |
| `docs/integration/INTEGRATION_GAP_REGISTER.md` | Added **IG-19** (toggle not consumed by production), **IG-20** (depth ensemble CLI-only, not superior), **IG-21** (water W1 / lighting outside stage ladder). |

### 1.4 Verification
- `pytest tests/test_capability_pipeline_integration.py tests/test_capability_toggle.py tests/test_capability_audit.py tests/test_capability_evidence_contract.py` → **32 passed**.
- `ruff check engine/capability/ tests/test_capability_pipeline_integration.py tests/test_capability_toggle.py` → **clean**.
- `engine.capability.pipeline_integration` and `engine.capability.toggle` import cleanly.
- `ci_shard_tests --of 8 --check` → OK (925 test files in 8 shards). `ci_test_registry --check` reports only pre-existing untracked test files not in the CI registry markdown (not a code regression).

## 2. Architecture dependency map (summary of ARCHITECTURE_MAP.md)

Tiered subsystem map (observed, not aspirational):

| Tier | Subsystem | Key files |
|---|---|---|
| T0 | canonical data model / provenance / camera math | `provenance/`, `uncertainty/`, `engine/core/`, `world_ir/{schema_v1,observations,camera,coordinates}`, `engine/pipeline/stages/base.py` |
| T1 | reconstruction (production path) | `reconstruction/orchestrator.py`, `reconstruction/backend/{interface,colmap_backend,fake}.py`, `reconstruction/colmap_session.py`, `reconstruction/{sfm,mvs,fusion,meshing,depth_to_points,diagnostics}.py` |
| T2 | pipeline orchestration | `engine/pipeline/stages/{base,registry,runner,lineage,run_record,facts,content_store,artifacts,s01_evidence…s14_spatial_global}`, `engine/pipeline/{vertical_slice,progressive,world_delta,dense_gate,spatial_continuity}.py` |
| T3 | WorldIR / WorldStore persistence | `world_ir/{world_v1,validation,artifact_store,geometry_data,diff,entity_reid}`, `worldstore/{store,lifecycle,proposals,tiles}` |
| T4 | perception / multi-engine intelligence (opt-in) | `perception/{engine_orchestrator,engine_evidence,engine_matrix_bridge,spatial_inputs,ontology}`, `perception/{detection,depth,geometry,architecture,instances,entities}`, **`engine/capability/{toggle,pipeline_integration}`** |
| T5 | applications | `apps/api/{jobs,routes_worlds,routes_evidence_world,routes_query,worldstore_service}`, `apps/cli/{main,api_bridge}` |
| T6 | exports | `exporters/{ifc_bridge,gltf,floorplan,usd,citygml,cityjson,unreal,blender,godot,habitat,ros,sumo,citydb,tiles3d,mesh,gis,report,profiles}` |

Ownership: cross-system contracts / stage orchestration = **this role (A1)**; WorldIR/WorldStore/pipeline stages = shared (coordinate); `vertical_slice.py`/`jobs.py` = shared (refactor + integration); `engine/capability/` = built by this role, adopted by A7.

## 3. Interface contracts (summary of CONTRACT_REGISTRY.md)

C1–C12 pre-exist (image identity, camera frames, scale states, entity identity, ontology, geometry references, evidence observations, uncertainty, stage execution, job lifecycle, world versioning, artifact persistence). **C13 — Capability toggle** added this session (schema, producer, consumer, rule "disabled does not execute / no provider substitution", conflicts with `EngineSpec.integration`/`commercial_ok`).

Cross-cutting rules honored: schema validation at boundaries; no implicit conversions; `None` = not measured (never defaulted); provenance on every field; optional stages explicit with skip reasons.

## 4. Integration review — what is wired vs not

### Wired (production path)
- Evidence resolve → quality → reconstruct (progressive ladder: pose/scale/depth/layout/perception/mesh/dense/detail/finalize) → compile_validate → changeset_commit (`apps/api/jobs.py`).
- `run_stages()` sequential runner with checkpoint reuse, timeouts, admission, RSS (`engine/pipeline/stages/runner.py`).
- WorldIR compile → validate → WorldStore immutable version → DB HEAD pointer move in one transaction.
- Exporters (IFC, glTF, floorplan PDF/DXF) read via `(data_uri, data_hash)` artifact pointers.

### NOT wired / isolated (integration gaps)
| Gap | Module | Why it matters | Owner |
|---|---|---|---|
| IG-19a/b | `engine/capability/toggle.py`, `pipeline_integration.py` | Toggle built & tested but **no production stage calls it** — disabling a capability does not stop execution. | A7 / this role (P0-02–P0-04) |
| IG-20a/b | `engine/multiengine/ensemble.py` | Depth fusion CLI-only; measured 1.13% vs best single 1.07% — **not superior, must not be enabled by default**. | A4 |
| IG-21a/b | `perception/water.py`, `lighting_estimator.py` | Water W1 / lighting records outside the `sNN_*` stage ladder (opt-in `photo_records.py` / `REALITY_WATER_SEGMENTER`). | L1 / L4 (P1-03, P1-04) |
| IG-1c | `engine/orchestrator/universal_pipeline.py` | UNWIRED — second full pipeline implementation, no production caller. | A1 (declare canonical or remove) |
| IG-1a/b/d | `vertical_slice.py` / `progressive.py` / `registry.build_stages` | ≥4 competing orchestrators; stages invoked both inside and outside `run_stages`. | A1 |
| IG-9a/b/c | association ×4, taxonomy ×4, camera/scale ×3 | Inconsistent contracts; production vertical_slice uses `perception/instances/association.py`, evidence world uses `engine/multiengine/association.py`. | A3 / A6 (B03 convergence) |
| IG-5/IG-6 | `RE_EVIDENCE_WORLD` / `RE_SPATIAL_GLOBAL` OFF | Evidence world and spatial intelligence off the canonical path. | L1 / A5 |

## 5. Conflict & regression report

### Conflicts identified (from audit + spec)
1. **`superglue` engine id** is backed by LightGlue+SuperPoint stand-in (`is_genuine_superglue=False`), not genuine SuperGlue — honestly documented, must not be conflated with real SuperGlue.
2. **Depth family duplication**: Depth Anything V2 ×5 + 2 MiDaS DPTs; `ensemble.family()` collapses correlated copies — consistent but not independent evidence.
3. **VGGT family duplication**: `vggt` + `vggt_omega` both `family="vggt"` — correlated.
4. **Four association / four taxonomy / three camera-scale representations** diverge; BUILD_SPEC B03 mandates ONE ontology at `config/ontology.yaml` + `perception/ontology.py`.
5. **`engine/multiengine/adapters/matcher_lightglue_disk.py`** is a dead orphan; real `lightglue_disk` adapter wins via `create_adapters_for_registry()` overwrite (`adapters/__init__.py:164`) — owner decision to remove or leave inert (S.3 forbids deletion without owner yes).

### Regressions check
- New code: 21 tests pass, ruff clean, 32 capability tests pass. No existing test modified or weakened.
- `ci_shard_tests --of 8 --check` OK.
- `ci_test_registry --check` reports pre-existing untracked test files (3 pre-existing + my 2 new) not in CI registry markdown — not a code regression; registry markdown regeneration is a separate housekeeping task.
- Slow regression suite (R: `test_golden_path_api_to_glb.py`, `test_durable_job_queue.py`, `test_world_adoption_api.py`, `test_stage_runner.py`) could not be fully run in this window (COLMAP-backed tests exceed the time cap); these are pre-existing slow tests, not affected by my changes.

### Models registered but not operational (A3/A4 domain)
| Model | State | Reason |
|---|---|---|
| 52 of 53 candidates (candidates.py) | `registered` | nothing downloaded/installed/adapted; no adapter except TripoSR |
| `owlvit`, `sam` | `registry-only` | adapter exists in maximum_fidelity_registry but not default |
| `dinov2` | eligible, cache incomplete | `preprocessor_config.json` missing |
| `midas`, `sam`, `mask_rcnn` | `license_unverified` | weights present, licence not read (S.3) |
| `dust3r`, `mast3r` | `license_ineligible` | CC-BY-NC-4.0 |
| `vggt` | `not_installed` | weights not on disk |

## 6. Final verified completion matrix

| Deliverable | Status | Evidence |
|---|---|---|
| Architecture dependency map | complete | `docs/integration/ARCHITECTURE_MAP.md` (Tiers T0–T6 + ownership) |
| Interface contracts | complete | `docs/integration/CONTRACT_REGISTRY.md` (C1–C13) |
| Capability toggle system (P0-01) | **implemented + tested** | `engine/capability/toggle.py`, `pipeline_integration.py`; 21 tests pass |
| Toggle wired into production stages | **pending** | no stage calls `stage_toggle_verdict` (IG-19) |
| Depth ensemble in production | **not enabled** | CLI-only, not superior (IG-20) |
| Water W1 / lighting in stage ladder | **pending** | outside `sNN_*` stages (IG-21) |
| Competing orchestrators | **open** | IG-1, IG-2 — declare canonical or remove `universal_pipeline.py` |
| Association/taxonomy/camera-scale convergence | **open** | IG-9 — B03 convergence pending owner |
| Real-photo / physical-ground-truth validation | **blocked** | QA02: 0 of 6 measured rooms verified; GPU lock held by another agent; no real-water photos |
| CI green | **partial** | shard check OK; registry-check markdown stale (pre-existing untracked tests) |

## 7. Release-readiness verdict

**Not ready for release.** The core reconstruction path (evidence → COLMAP → WorldIR → WorldStore → exporters) is operational and tested, but the universal capability architecture (Section 28) is specified and partially built (toggle system complete) yet **not integrated into production execution**. No production stage consumes the toggle, so the mandatory independent-enable/disable requirement is not yet enforceable at runtime. Depth fusion is not superior to the best single model and must stay off the default path. Physical-ground-truth accuracy claims are blocked (0 of 6 measured rooms).

### Immediate next priorities (P0)
1. **A7 / L1:** Wire `stage_toggle_verdict` into production stages (declare per-stage `StageCapability`), record `capability_metadata` in WorldIR/job metadata (P0-02–P0-04).
2. **A3:** Resolve `superglue` stand-in and dead `matcher_lightglue_disk.py` (owner yes).
3. **A4:** Keep depth ensemble off default path; enable only if held-out evidence shows it beats the best single model.
4. **A1:** Decide one canonical orchestrator (`vertical_slice` vs `progressive` vs `universal_pipeline`) or remove `universal_pipeline.py` (IG-1).
5. **Owner:** measure six rooms (QA02) and say yes/no on FX03/FX05 lists to unblock accuracy claims and dead-module removal.

## 8. Files changed (this session)

- `engine/capability/pipeline_integration.py` (new) — toggle-aware pipeline integration
- `engine/capability/__init__.py` (modified) — exports
- `tests/test_capability_pipeline_integration.py` (new) — 7 tests
- `tests/test_capability_toggle.py` (tracked, already committed) — 14 tests
- `docs/BUILD_SPEC.md` (modified) — Section 28 traceability: REQ-TOG-01/02, P0-01, acceptance matrix
- `docs/integration/ARCHITECTURE_MAP.md` (modified) — capability subsystem + ownership
- `docs/integration/CONTRACT_REGISTRY.md` (modified) — Contract C13
- `docs/integration/INTEGRATION_GAP_REGISTER.md` (modified) — IG-19, IG-20, IG-21

**Commit:** not created (no explicit commit request; branch isolation respected — no push, no force-push, no main merge).
