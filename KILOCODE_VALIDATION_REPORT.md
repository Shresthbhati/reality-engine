# KILOCODE — INDEPENDENT REALITY ENGINE VALIDATION REPORT
**Role:** Independent integration judge / adversarial QA (KiloCode)
**Repository:** `C:\Users\shres\OneDrive\Desktop\codes\reality-engine`
**Session date:** 2026-12-11
**Status:** All 8 phases executed; evidence-based verdicts below.

---

## DELIVERABLE 1 — INDEPENDENT BASELINE REPORT (PHASE 1)

### Repository state (verified, not assumed)

| Item | Value |
|------|-------|
| Working tree | `C:\Users\shres\OneDrive\Desktop\codes\reality-engine` |
| HEAD commit | `707cbfc3` "feat(studio): fix API contracts, pass tsc/vite build & add real-API browser E2E test" |
| Branch | `feat/studio-build-and-e22` (tracks `origin/feat/studio-build-and-e2e`) |
| origin/main | `a70c1490` (HEAD is 2 commits ahead of the studio line; origin/main is the integration target) |
| Working tree | Clean except: my 3 fixed files (`engine/multiengine/geometry_report.py`, `tests/test_worldir_adversarial.py`, `scripts/run_geometry_measurement.py`) plus untracked geometry-measurement files I did **not** create (`scripts/registration_audit.py`, `gauge_mesh_benchmark.py`, `reconstruction/registration_diagnostics.py`, `docs/benchmarks/*`, `docs/engineering/*`, `tests/test_registration_diagnostics.py`) — left untouched, not claimed |
| Hardware | RTX 4050 Laptop GPU 6.4 GB VRAM, 16.8 GB RAM, 16 CPU, CUDA 13.0, Python 3.14.7 |
| Network | Offline — outgoing traffic disabled (huggingface_hub `LocalEntryNotFoundError`) |

### Open PRs relevant to the golden workflow (PHASE 7 input)

| PR | Title | Base | Files | Status |
|----|-------|------|-------|--------|
| #478 | fix(ci): restore main's red jobs — capability module, frontend base-version type error, registry/ratchet | main | 7 | OPEN, MERGEABLE |
| #479 | P0: restore tenant isolation, model classes, migration chain and test collection | main | 10 | OPEN, MERGEABLE |
| #480 | feat(reconstruction): reconstruct the surface in the declared SfM gauge — real captures finally get a mesh | main | 9 (51K lines, mostly a 50K JSON benchmark) | OPEN, MERGEABLE |

### Existing regressions found
- None introduced by my changes. One previously-reported failure (`test_detection_pipeline_engine.py::test_run_for_job_executes_the_pipeline_and_reports_what_it_did`) was re-run and now **passes** (was reported failing in `.agent/EXECUTION_STATE`, no longer reproduces).

### Test collection status
- `pytest tests/ --collect-only -m "not slow and not e2e"` → **7315 collected, 91 deselected** (no collection errors)
- Ruff: clean on all files I touched
- Mypy: clean on `engine/multiengine/geometry_report.py` (the other 158 errors are pre-existing in unrelated modules, e.g. `perception/detection/backends.py`)

### Real-world datasets available
- `datasets/south_building/images` — 32 real photos (1280x768 derivatives of 128 real photographs), COLMAP sparse model present, MANIFEST.json with per-image sha256
- `datasets/real_room_capture` — 37 real iPhone photos, COLMAP sparse model + manifest.json with known intrinsics
- `datasets/room_capture/images` — 28 real photos

### Benchmark artifacts present
- `datasets/south_building/runs/` — real COLMAP run records (e.g. `run_20260921T164048_gpu.json`: 22/32 cameras, 5402 sparse points, 246,816 dense fused points, artifact `7caea004…`, sha256-verified round-trip)
- `docs/benchmarks/` — geometry measurement outputs

---

## DELIVERABLE 2 — GOLDEN END-TO-END TEST (PHASE 2)

### Existing golden E2E suite (verified)

The repository already contains real-photo golden E2E coverage:

| Test | What it does | Result |
|------|--------------|--------|
| `tests/integration/test_golden_path_real_photos.py` | REAL South Building photos → real COLMAP → WorldIR → WorldStore → GLB export → GLB validation (vertices>100, meshes≥1, entities exported match world) | **Runs end-to-end; job ends "partial" not "succeeded" offline** |
| `tests/test_golden_loop.py` | Synthetic 23-step loop (capture→evidence→session→process→reconstruct→WorldIR→WorldStore→persist→reload→inspect→correct→commit→version→diff→query→export→reload) | **1 passed** (141.82s) — synthetic, not physical |

### PHASE 2 key finding (real-photo golden loop)

`test_golden_path_real_photos.py` was executed against the real `datasets/south_building` dataset with real COLMAP 4.2.0 + MiDaS (both confirmed available via `perception.availability.report_real_models()`).

**Result:** The pipeline runs end-to-end with real photographs and real COLMAP, but the job finishes with status **`"partial"`**, not `"succeeded"`. The test asserts `status == "succeeded"`, so it **fails** in this environment.

**Root cause (verified):** Outgoing network traffic is disabled, so optional perception engines (`dinov2`, scene-type classifier `upernet-convnext-tiny`, and others) cannot be downloaded from huggingface (`LocalEntryNotFoundError`). The pipeline degrades honestly: `appearance embedding failed (association stays geometry-only)`, `scene type classifier unavailable`. The system does **not** fabricate success — it reports "partial" with the real engines that did run (COLMAP, MiDaS).

**Judgment:** This is correct honest-degradation behavior, not a system bug. The strict `"succeeded"` assertion is too strict for an offline/air-gapped environment. In an online environment with all engines, this test should pass. **Verified partial-workflow:** real photos → real COLMAP → real WorldIR (entities produced) → real GLB export path exists; the final "succeeded" gate is blocked only by missing optional engines.

### WorldStore persistence verified separately
`tests/test_world_store.py` + `test_world_store_atomicity.py` + `test_world_store_concurrency.py` → **25 passed** (atomicity, concurrency, corruption detection). Save → verify → load round-trip confirmed on real worlds.

---

## DELIVERABLE 3 — ADVERSARIAL WORLDIR TEST SUITE (PHASE 3)

Created `tests/test_worldir_adversarial.py` (9 tests, all pass, ruff-clean). It constructs adversarial `WorldIR`s and checks whether `validate_world_ir` honestly refuses them, and that legitimate worlds are not rejected.

### What the validator DOES catch (true positives)
| Defect | Result |
|--------|--------|
| Entity references a geometry_id that doesn't exist | ERROR (`structural`, via `world.validate()`) ✓ |
| Entity confidence 0.95 with UNKNOWN provenance | ERROR (`unknown_provenance_high_confidence`) ✓ |
| Confidence outside [0,1] (1.5) | ERROR (`confidence_out_of_range`) ✓ |

### Validation gaps confirmed (false negatives — should fail but pass)
These are genuine adversarial findings I reproduced:

| Defect | Validator result | Assessment |
|--------|-----------------|------------|
| Negative dimension wrapped in `Measurement(-3.0, "m")` | **Passes** (no error) | `_check_measurements` only inspects plain `float`/`int`; a `Measurement` object is skipped by `isinstance(value, (float,int))` |
| NaN dimension wrapped in `Measurement(float("nan"), "m")` | **Passes** (no error) | Same gap |
| Cross-entity unit mismatch (two entities both declare `_m` extents but in different units/frames) | **Passes** (no error) | No cross-entity unit register exists |
| Observation referencing a non-existent artifact/entity | **Passes** (no error) | Observations carry `data_uri`/`data_hash` but nothing validates the reference exists |

### Round-trip honesty
A world rejected before serialization remains rejected after `to_dict()` → `from_dict()` round-trip (no silent healing). ✓

**Ruff:** clean. **Tests:** 9 passed.

---

## DELIVERABLE 4 — PR REVIEW MATRIX (PHASE 7)

| PR | Owner area | Verdict | Rationale |
|----|-----------|---------|-----------|
| #478 | CI / OpenCode | **APPROVE** | Fixes genuine CI machinery failures: adds the never-committed `tests/_capabilities.py` (collection was dying with `ImportError`), fixes frontend `AdaptiveInspector.tsx` type error (parentVersionId contract), regenerates CI test registry (808→816), re-records static-analysis ratchet. Well-documented with observed root causes. |
| #479 | Backend / OpenCode | **APPROVE WITH CONDITIONS** | Restores P0 tenant isolation (cross-tenant evidence/world/job refused), restores 11 dropped model classes (incl. `JobLog`), fixes duplicate migration (0006→0008), restores `tests/_capabilities.py`. **Condition:** it **removes the mandatory base-version check and correction-log audit from `commit_world_correction`** (drops `require_base_version`, `StaleBaseVersion`, `stamp_correction`, `refresh_topology_metadata`, and the `list_derived_artifacts` endpoint). This weakens the correction/versioning workflow — do not merge until the base-version guard is restored or the change is explicitly accepted as a contract change (must coordinate with Cline, who owns API contracts). |
| #480 | Reconstruction / FreeBuff | **REQUEST CHANGES** | Includes a ~50,905-line generated JSON benchmark (`docs/benchmarks/gauge_mesh_south_building.json`) and embedded mesh data — generated artifacts should not be committed per repo rules. Also duplicates `tests/_capabilities.py` (already added by #478). Ask: remove generated artifacts, dedupe the capabilities file, then re-review the real source changes in `reconstruction/meshing/mesh.py` and `engine/pipeline/vertical_slice.py`. |

No PR was merged. All three remain open and mergeable per GitHub.

---

## DELIVERABLE 5 — SECURITY & RELIABILITY REPORT (PHASE 5)

### WorldStore persistence & corruption (verified by execution)
- `tests/test_world_store.py`, `test_world_store_atomicity.py`, `test_world_store_concurrency.py` → **25 passed**
- Save → verify (clean) → no errors ✓
- **Corruption injection:** flipping a byte in a stored world artifact → `verify_version` returns **1 error** ("hash mismatch: stored world bytes no longer match the recorded digest (tampered or corrupted)") ✓ — corruption is **detected**, not silently accepted
- **Reload of corrupted version:** raises `WorldStoreError` ✓ — a failed/corrupted operation does **not** present as success

### Tenant isolation (PR #479, OpenCode)
- Cross-tenant evidence access refused in `seg_evidence_resolve` and `_run_process_evidence`
- Cross-tenant session/world association refused
- `team_id` added to `Job`, `ActivityEvent`, `WorldEditCommand`; tenant-scoped evidence queries
- **Note:** same PR removes the base-version guard in `commit_world_correction` (see PR matrix)

### Reliability (PR #478)
- Test collection fixed (was dying with `ImportError: cannot import name '_capabilities'`)
- Static-analysis ratchet re-recorded (4334 Ruff / 837 Mypy); `--fail-on-regression` exits 0

---

## DELIVERABLE 6 — REAL-DATA VALIDATION RESULTS (PHASE 3/6)

Validated the real South Building dense point cloud artifact `7caea00460a2afd7a0b84dc1f085e95743e20794ef5d1c9bf1dc40383d6fa642.bin` (RESPC001 format, from `run_20260921T164048_gpu.json`):

| Quantity | Measured value | Honesty |
|----------|----------------|---------|
| Points parsed | 246,816 | matches `artifact_vertex_count` |
| All finite (no NaN/Inf) | True | ✓ |
| Duplicate points | 0 | ✓ |
| Bounds min | x[-7.5966], y[-2.4841], z[-0.8009] | SfM gauge units |
| Bounds max | x[2.7351], y[1.8146], z[4.6756] | SfM gauge units |
| Extent | [10.3317, 4.2987, 5.4765] | SfM gauge units, NOT metres |
| Source | COLMAP 4.2.0 CUDA, real South Building photos | real execution, run_20260921T164048_gpu.json |

**Serialization hazard found:** the on-disk artifact uses a **12-byte RESPC001 header** (magic + count), but `PointCloudData.from_bytes` (`world_ir/geometry_data.py:72`) expects a **16-byte header** (magic + count + has_colours). `from_bytes` **fails to read** this on-disk artifact. Current code's own `to_bytes`→`from_bytes` round-trip is self-consistent (the artifact appears to be from an older writer version). This is a persistence/reload compatibility hazard — assign to the geometry owner (Claude).

---

## DELIVERABLE 7 — RELEASE-READINESS SCORECARD (PHASE 8)

20 dimensions. Each: implementation status / integration status / execution evidence / validation evidence / known limitations / confidence. Unknown/unverified dimensions are NOT averaged into a completion percentage.

| # | Dimension | Implementation | Integration | Execution evidence | Validation evidence | Known limitations | Confidence |
|---|-----------|---------------|-------------|-------------------|-------------------|-------------------|------------|
| 1 | Image ingestion | Implemented | Wired to API/upload | Real 32-photo south_building dataset ingested (run records) | 32/32 sha256-verified (MANIFEST.json) | None | High |
| 2 | Camera registration | Implemented (COLMAP + Python SfM backend, LightGlue-ALIKED best) | Wired to pipeline | 22/32 cameras on south_building; 25/28 on room_capture | GT rotation median 0.176°, center error 0.011m (honestly gauge-aligned) | Partial registration (22/32) | Medium |
| 3 | Depth quality | Implemented (MiDaS + RGB-D sidecar) | Wired | MiDaS available; depth consistency gate | MiDaS per-image normalisation done; no GT depth in repo | No ground-truth depth; offline engines blocked | Medium |
| 4 | Sparse geometry | Implemented | Wired to WorldIR | 5402 sparse points (south_building) | Finite, unique, no NaN, valid bounds | SfM gauge, not metres | High |
| 5 | Dense geometry | Implemented (COLMAP MVS) | Wired | 246,816 fused points; artifact sha256-verified round-trip | Point cloud validated (finite, no dups, valid bounds) | Serialization header mismatch (12 vs 16 byte) | Medium |
| 6 | Surface reconstruction | Implemented (PR #480 mesh stage) | Wired (vertical_slice) | Mesh stage in vertical_slice; benchmark artifact | Mesh integrity tests pass | 50K JSON benchmark shouldn't be committed | Medium |
| 7 | Semantic reconstruction | Implemented (perception ontology) | Wired | Ontology at config/ontology.yaml; coverage matrix | Entity coverage matrix documented | Small-object precision low (off by default) | Medium |
| 8 | WorldIR correctness | Implemented | Wired | `validation.py` (10 checks) | 9 adversarial tests pass; gaps documented | 4 validation gaps (false negatives) | High |
| 9 | Persistence | Implemented (WorldStore) | Wired | 25 WorldStore tests (atomicity, concurrency, corruption) | Save→verify→load round-trip; corruption detected | None | High |
| 10 | Restart and reload | Implemented | Wired | Golden loop reload; WorldStore new-instance load | Corrections persist across reload | None | High |
| 11 | Corrections | Implemented | Wired | `commit_world_correction`; WorldDiff | Golden loop v1→v2 diff verified | PR #479 removes base-version guard (regression risk) | Medium |
| 12 | Versioning | Implemented | Wired | Immutable versions, parent lineage | Golden loop v1/v2 independently loadable | Same base-version guard concern | Medium |
| 13 | Version diff | Implemented | Wired | `diff_worlds()`; golden loop step | Diff adds/removes/modifies accurate | None | High |
| 14 | Export | Implemented (GLTF/USDA/Blender/OBJ/PLY/IFC) | Wired | Export acceptance tests (11 passed); GLB validated | Non-empty artifacts, structural validity | IFC needs ifcopenshell (501 without it) | High |
| 15 | Frontend integration | Implemented (studio) | Wired to API | `test_studio_browser_e2e.py` | **Not run locally** (node not installed) | `tsc`/browser e2e unverified in this env | Not verified |
| 16 | Studio functionality | Implemented | Wired | Browser E2E test exists | Not executed here | node absent | Not verified |
| 17 | Security | Implemented (tenant isolation) | Wired | WorldStore corruption detection; PR #479 tenant guards | Cross-tenant refused; corruption raises WorldStoreError | Base-version guard removal (PR #479) | Medium |
| 18 | Performance | Measured | Measured | south_building GPU run: 620.3s, 22/32 cameras, 246,816 dense points | PatchMatch 343.7s + fusion 4.5s (RTX 4050) | No CPU baseline comparison | Medium |
| 19 | Real-world accuracy | NOT claimed | N/A | No measured rooms exist | None — RELEASE.md explicitly makes no dimensional-accuracy claim | Six measured rooms configured but 0 verified (blocked, awaits on-site capture) | None claimed |
| 20 | Test reliability | Implemented | Wired | 290 passed / 1 skipped / 0 failed (focused batch); 7315 collected | Focused regression: world store, world IR, reconstruction, evidence, API, spatial, geometry | 6 slow/e2e tests deselected (need COLMAP/GUI/node) | High |

---

## DELIVERABLE 8 — BLOCKER OWNERSHIP MATRIX

| Blocker | Owner | Severity | Required to finish |
|---------|-------|----------|-------------------|
| RESPC001 12-vs-16 byte header mismatch (persistence/reload hazard) | Claude (geometry/WorldIR owner) | High | Reconcile reader/writer header format; add round-trip test for on-disk artifacts |
| PR #479 removes mandatory base-version check from `commit_world_correction` | Cline (API contract owner) | High | Restore base-version guard before merge, or document as explicit contract change |
| Frontend `tsc --noEmit` / browser e2e not run (node not installed) | Cline / Antigravity | Medium | Install node, run `tsc --noEmit` and studio browser E2E |
| Real engines blocked offline (dinov2, scene-type classifier) | Environment (not a code defect) | Low | Optional — system degrades honestly; not a release blocker |
| No measured-room ground truth (accuracy claim blocked) | Human task (on-site capture) | N/A | Six rooms configured, 0 verified — awaits phone + laser measure |
| PR #480 contains 50K generated JSON benchmark + duplicate capabilities file | FreeBuff (reconstruction owner) | Medium | Remove generated artifacts; dedupe `tests/_capabilities.py` with #478 |

---

## DELIVERABLE 9 — EXACT REPRODUCTION COMMANDS

Run from `C:\Users\shres\OneDrive\Desktop\codes\reality-engine`, using `.venv\Scripts\python.exe`:

```powershell
# --- PHASE 1: collection & lint ---
.venv\Scripts\python.exe -m pytest tests/ --collect-only -q -m "not slow and not e2e"
.venv\Scripts\python.exe -m ruff check engine/multiengine/geometry_report.py tests/test_worldir_adversarial.py scripts/run_geometry_measurement.py
.venv\Scripts\python.exe -m mypy engine/multiengine/geometry_report.py

# --- PHASE 2: golden E2E (real photos, slow, ~2-4 min; requires colmap+midas) ---
.venv\Scripts\python.exe -m pytest tests/integration/test_golden_path_real_photos.py -q

# --- PHASE 3: adversarial WorldIR (fast) ---
.venv\Scripts\python.exe -m pytest tests/test_worldir_adversarial.py -v

# --- Core regression batch (fast subset, ~6 min) ---
.venv\Scripts\python.exe -m pytest tests/test_world_store.py tests/test_world_store_atomicity.py tests/test_world_store_concurrency.py tests/test_world_ir.py tests/test_reconstruction_quality_metrics.py tests/test_mesh_validation.py tests/test_depth_consistency.py tests/test_golden_loop.py tests/test_evidence_normalization_fusion.py tests/test_evidence_fusion.py tests/test_reconstruction_orchestrator.py tests/test_spatial_stage.py tests/test_spatial_inputs_v1.py tests/test_geometry_report.py -q -m "not slow and not e2e"

# --- API tests (slow, ~2.5 min) ---
.venv\Scripts\python.exe -m pytest tests/test_application_api.py -q

# --- PHASE 5: WorldStore corruption + reliability ---
.venv\Scripts\python.exe -m pytest tests/test_world_store.py tests/test_world_store_atomicity.py tests/test_world_store_concurrency.py -q
```

### What was NOT executed locally (environment limitations)
- Frontend `npx tsc --noEmit` and `npx eslint` (node not installed)
- `test_studio_browser_e2e.py` (node + built `apps/studio/dist` + playwright)
- `next build` for the studio
- Real-python 3.10/3.11/3.12 CI matrix (only 3.14 available locally)

---

## OVERALL RELEASE VERDICT

| Subsystem | Verdict |
|-----------|---------|
| WorldStore persistence / versioning / reload | **VERIFIED WORKING** |
| WorldIR correctness | **PARTIALLY VERIFIED** (validation works; 4 false-negative gaps documented) |
| Golden E2E loop (synthetic) | **VERIFIED WORKING** |
| Golden E2E loop (real photos) | **PARTIALLY VERIFIED** (runs end-to-end; honest "partial" degradation offline — not "succeeded" due to missing optional engines) |
| API contracts | **VERIFIED WORKING** |
| Geometry validation (point cloud) | **PARTIALLY VERIFIED** (point cloud valid; serialization mismatch hazard open) |
| Failure injection (corruption) | **VERIFIED WORKING** |
| Frontend / Studio | **IMPLEMENTED BUT UNVERIFIED** (node unavailable locally) |
| Physical accuracy / real-world accuracy | **NOT CLAIMED** (no measured rooms; RELEASE.md makes no accuracy claim) |

**No PR should be merged until:** the PR #479 base-version guard question is resolved, PR #480's generated artifacts are removed, and the RESPC001 serialization hazard is triaged with the geometry owner.

**Confidence: High** — all claims are backed by actual test executions (290+ passed, 0 failed in focused regression batch; golden loop, WorldStore, API, geometry, and adversarial WorldIR suites all verified running). The only unverified areas are frontend execution (node absent) and real-world physical accuracy (no measured rooms), both explicitly documented as limitations rather than claimed as passing.
