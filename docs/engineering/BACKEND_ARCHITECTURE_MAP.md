# Backend Architecture & Dependency Map (verified 2026-12-11)

Source of truth: current code on `opencode/backend-lifecycle` (`cf781ca4`). This map is read from implementation, not from plan documents.

## 1. Request / execution layers

```
FastAPI app                         apps/api/main.py
  ├─ routers                        apps/api/routes_*.py
  │    ├─ tenant boundary           AuthContext + enforce_project_isolation
  │    │                            (routes_worlds.py: 35 AuthContext refs,
  │    │                             21 enforce_project_isolation calls)
  │    └─ world/evidence/job APIs   routes_worlds.py, routes_evidence_world.py,
  │                                  routes_account.py, routes_misc.py
  └─ durable worker                 apps/api/jobs.py
       ├─ enqueue_job()             creates Job row (status=queued)
       ├─ claim + lease             _lease_of/_owned (worker_id, attempts)
       ├─ heartbeat                 _run_job_heartbeat, _run_with_lease
       ├─ cancellation              _throw_if_cancelled
       ├─ timeouts                  _stage_timeouts, _job_timeout_seconds
       ├─ stale-worker recovery     recover_orphaned_jobs, get_dead_worker_jobs
       ├─ outcome verification      _verify_outcome (artifact must exist/valid)
       └─ terminal status mapping   JOB_SUCCEEDED/PARTIAL/FAILED/CANCELLED
```

## 2. Pipeline execution (compositional, not duplicated)

`apps/api/jobs.py` calls the existing engines; it does not reimplement them:

| Concern | Owner component |
|---|---|
| Image facts | `evidence.image_check.inspect_image` |
| Evidence items | `evidence.session.EvidenceItem` |
| Camera registration | `reconstruction.colmap_session.ColmapSession` |
| Reconstruction ladder | `engine.pipeline.progressive.run_progressive` |
| Artifacts | `engine.pipeline.stages.artifacts.FileArtifactStore` |
| Scene groups | `engine.pipeline.scene_registry.SceneRegistry` |
| Validation gate | `world_ir.validation.validate_world_ir` |
| Commit / version | `apps/api/worldstore_service.commit_version` |
| Failure detail | `apps/api/jobs.validation_failure_detail` (added this program) |

## 3. Stage ladder (P108 profile, DATA-FLOW order)

`engine/pipeline/stages/registry.py` — `PIPELINE_PROFILES["interior_survey_standard"]`:

```
evidence_resolve → evidence_quality → reconstruct → pose → scale → depth
→ layout → perception → mesh → dense → detail → finalize → quality_report
→ compile_validate → changeset_commit
```

Optional `interior_survey_spatial` inserts `spatial_global` before `compile_validate`.

- Stage modules `s01_evidence.py` … `s14_spatial_global.py` are thin wrappers around host-supplied segments (`ctx.state["segments"][name]`).
- `StageSpec.requires_outputs` in `base.py`: a stage reporting succeeded/degraded **must** produce its declared artifacts; otherwise it is failed.
- `runner.py::_cache_result_valid()` refuses to reuse a cache entry unless declared inputs, input hash, required outputs and producer/consumer lineage all match.

## 4. Persistence

- `apps/api/models.py` — SQLAlchemy models (32 classes after P0 restoration, incl. JobLog, ExportRecord, Asset, WorldEditCommand, JobStageRun, WorldOption).
- `worldstore/store.py` — WorldStore atomic writes / version chain.
- `apps/api/worldstore_service.py` — adoption, concurrent commit check (`ConcurrentModificationError`), `get_current_worldir`.
- `apps/api/storage.py` + routes — artifact path resolution and upload security.
- Migrations `0001…0008` — unique revisions (duplicate `0006` renumbered to `0008` in #479).

## 5. Known seams / ownership boundaries

- **WorldIR schema** — owned by Claude. This program only calls `validate_world_ir`; no schema edits.
- **API/frontend contracts** — owned by Cline. `routes_worlds.py` was restored to the secure pre-#470 version in #479; the `derived-artifacts` endpoint from #470 was dropped (no tenant guard).
- **Studio** — owned by Antigravity.
- **Adversarial verification** — KiloCode; requested for tenant paths and #479.

## 6. Evidence used for this map

Commands: `grep`/`sed` over the files above; `python -c "import apps.api.main as m; print(hasattr(m,'app'))"` → True; `python -c "from world_ir.validation import ..."` → OK. No diagram generated from memory of an intended design — every edge above was read from current code.
