# Subagent Assignment Register — A1 Command

Branch: `feat/studio-visual-intelligence`
HEAD: `bb5a37186b3fcee45345d3ad15cf61acbe53076e`
Date: 2026-12-28

## A1 — Commander
- **Mission**: Own platform contracts, coordinate delegates, verify integration, freeze unsafe changes, report final state.
- **Owned files/dirs**:
  - `docs/BUILD_SPEC.md`
  - `docs/integration/INTEGRATION_GAP_REGISTER.md`
  - `docs/integration/reachability_report.md`
  - `apps/api/routes_worlds.py`
  - `.reality_engine/swarm/`
  - Final integration report.
- **Interfaces consumed**: WorldIR, WorldStore, API routes, capability toggles.
- **Interfaces produced**: Swarm plan, integration register, final report, one concrete production fix.
- **Dependencies**: delegates' deliverables.
- **Tests required**: Build-spec contract tests, API contract tests, integration spot checks.
- **Expected deliverables**: One concrete live integration fix committed; delegation plan; final state.
- **Current status**: Wave 0 grounded; live crash fixed and committed; import-ordering cleanup committed; **delegation plan written; web-researcher launch limited this session**.
- **Blockers**: Cannot launch full swarm from this environment; GPU lock held.

## A1-S1 — CI, Testing and Release Infrastructure
- **Mission**: Make deterministic test execution dependable; verify release gate behavior against real constraints; report failing thresholds with provenance rather than weakening them.
- **Owned files/dirs**:
  - `pyproject.toml`
  - `tests/`
  - CI configuration if present.
- **Interfaces consumed**: pytest, test registry JSON, test-shard manifests, release-gate scripts.
- **Interfaces produced**: Cleaned test run, release matrix, honest threshold report.
- **Dependencies**: None from other delegates for the immediate lane; uses B1 datasets only as inputs when testing.
- **Tests required**: Full test registry run, release-gate run, deterministic re-run.
- **Expected deliverables**: Reproducible CI run, findings on failing tests and why, recommendation list, no weakened gates.
- **Current status**: **Launched (web researcher)**; did not get local shell to run CI/pytest.
- **Blockers**: Local execution unavailable to launched web researcher.

## A1-S2 — Pipeline and Job Lifecycle
- **Mission**: Trace canonical execution lifecycle: ingestion → preprocessing → reconstruction orchestration → stage execution → artifacts → retries → cancellation → failure reporting; identify duplicate orchestrators and decide canonical path.
- **Owned files/dirs**:
  - `apps/api/jobs.py` and related job runner code
  - pipeline/orchestrator code
  - stage execution plumbing
- **Interfaces consumed**: Engine providers, WorldIR, WorldStore, capability toggles.
- **Interfaces produced**: Execution map, canonical-orchestrator decision, gaps log.
- **Dependencies**: S3 for provider reality; B1 for stage semantics if changed.
- **Tests required**: Synthetic job runs, restart/recovery spot checks.
- **Expected deliverables**: One coherent execution path rationale, list of competing systems and their consumers, gaps where implementation is present but not connected.
- **Current status**: **Not launched this session**; cannot be started from this environment.
- **Blockers**: Launch environment limitation; GPU lock held for its dependent parts.

## A1-S3 — Engine Registry and Provider Integration
- **Mission**: Audit each registered engine: real implementation, available dependency, weights, license, initialization, execution, output validation, canonical representation, availability honesty.
- **Owned files/dirs**:
  - engine registry code
  - provider contracts
- **Interfaces consumed**: Provider interface contracts, capability system.
- **Interfaces produced**: Provider reality matrix, availability honesty report, no fake providers.
- **Dependencies**: Access to weights/dependencies where required by reality test.
- **Tests required**: Initialization and execution tests for candidates, availability reporting tests.
- **Expected deliverables**: Registry audit, truthful availability matrix, blockers where provider cannot execute.
- **Current status**: **Not launched this session**; GPU-dependent, GPU lock held.
- **Blockers**: GPU lock and hardware.

## A1-S4 — WorldIR, WorldStore and Persistence
- **Mission**: Audit canonical spatial contract, serialization, validation, provenance, versioning, persistence, migration, correction, restart recovery.
- **Owned files/dirs**:
  - `world_ir/`
  - `worldstore/`
  - canonical serialization path
- **Interfaces consumed**: API routes, pipeline outputs, B1 evidence contracts.
- **Interfaces produced**: Contract coherence report, serialization round-trip notes, persistence/recovery findings.
- **Dependencies**: B1 for schema changes; A1-S2 for execution output connections.
- **Tests required**: Round-trip tests, restart persistence tests.
- **Expected deliverables**: One canonical representation confirmation or migration plan, persistence honesty report.
- **Current status**: **Not launched this session**; cannot be started from this environment.
- **Blockers**: Launch environment limitation.

## A1-S5 — Capability System and Production Adoption
- **Mission**: Audit existing capability toggle implementation; wire honest production adoption where appropriate without rewriting working implementation unnecessarily; ensure disabled capability prevents execution and enabled capability does not fake success; skipped stages must have honest status, reasons, provenance, observability.
- **Owned files/dirs**:
  - `engine/capability/`
  - consumers of `stage_toggle_verdict` / `build_skipped_result` / `capability_metadata`
- **Interfaces consumed**: Stage execution, pipeline, WorldIR, observability.
- **Interfaces produced**: Capability consumption map, production adoption patches where justified, skipped-stage honesty report.
- **Dependencies**: A1-S2 for stage execution path.
- **Tests required**: Capability suite re-run, production adoption tests, skipped-stage observability tests.
- **Expected deliverables**: Truthful capability matrix, discrete production adoptions if justified, no fake success.
- **Current status**: **Launched (web researcher)**; did not get local shell to run tests.
- **Blockers**: Local execution unavailable to launched web researcher; production wiring pending.

## A1-S6 — API, Security and Data Isolation
- **Mission**: Audit upload validation, MIME/signature checks, archive extraction, path traversal, resource exhaustion, authentication, authorization, project/world isolation, job ownership, artifact access, quotas, logging of sensitive data, adversarial inputs.
- **Owned files/dirs**:
  - API routes
  - upload/storage handlers
  - auth/tenancy code
- **Interfaces consumed**: DB, storage, auth context, jobs.
- **Interfaces produced**: Security findings register, isolation tests, adversarial test notes.
- **Dependencies**: A1-S4 for WorldIR canonical persistence.
- **Tests required**: Security and isolation tests; adversarial tests.
- **Expected deliverables**: Security findings register, isolation tests, adversarial test notes.
- **Current status**: **Launched (web researcher)**; did not get local shell to run repro against live server.
- **Blockers**: Local execution unavailable to launched web researcher; live crash traceback not captured in repo.

## A1-S7 — Reality Studio and User Workflows
- **Mission**: Audit Studio usability: viewing, selection, inspection, measurement, editing, history, corrections, comparison, export; ensure UI matches persisted WorldIR; corrections become canonical versioned data.
- **Owned files/dirs**:
  - Studio frontend/backend as applicable
  - world viewing/edit routes
- **Interfaces consumed**: WorldIR, WorldStore, API, capability toggles.
- **Interfaces produced**: Studio capability audit, persistence/editing honesty report.
- **Dependencies**: A1-S4 for canonical persistence.
- **Tests required**: Studio flow tests where available; browser tests if environment allows.
- **Expected deliverables**: Honest Studio capability report; corrections path verified where implemented.
- **Current status**: Not started.
- **Blockers**: Environment limits for browser tests.

## A1-S8 — Spatial Hierarchy and World Management
- **Mission**: Investigate multi-scale world model for objects through countries; define relationships, containment, adjacency, coordinate transforms, local vs global frames, incremental growth; coordinate with B1.
- **Owned files/dirs**:
  - world model / hierarchy design
  - spatial relationship contracts
- **Interfaces consumed**: WorldIR, WorldStore, B1 registration science.
- **Interfaces produced**: Multi-scale world architecture plan, relationship definitions, incremental growth approach.
- **Dependencies**: B1 for reconstruction/registration science; A1-S4 for canonical representation.
- **Tests required**: Conceptual and, where possible, integration tests against B1 datasets.
- **Expected deliverables**: Multi-scale plan that does not invent incompatible representation.
- **Current status**: Not started.
- **Blockers**: Must coordinate with B1; no independent redesign.

## A1-S9 — Export and Interoperability
- **Mission**: Own GLB/IFC/DXF/point-cloud/mesh/metadata export pathways; verify round-trip integrity where applicable.
- **Owned files/dirs**:
  - export code
  - export artifact handling
- **Interfaces consumed**: WorldIR, WorldStore, canonical geometry/metadata.
- **Interfaces produced**: Export pathway audit, round-trip notes, canonical export decision.
- **Dependencies**: A1-S4 for canonical world representation.
- **Tests required**: Round-trip tests where datasets exist.
- **Expected deliverables**: Export capability matrix, round-trip integrity notes, export honesty report.
- **Current status**: Not started.
- **Blockers**: Dataset availability for round-trip testing.

## A1-S10 — Independent Integration and Regression Auditor
- **Mission**: Review other delegates' work, detect conflicts, validate claims, independently test integrated functionality; maintain shared interface register with B1.
- **Owned files/dirs**:
  - integration register
  - shared interface register
  - independent test reports
- **Interfaces consumed**: All delegate deliverables.
- **Interfaces produced**: Conflict detection, validation notes, integrated test results.
- **Dependencies**: All delegates.
- **Tests required**: Independent re-runs of claimed integrations.
- **Expected deliverables**: Independent audit report, conflict list, final integration report.
- **Current status**: **Launched (web researcher)**; did not get local shell to run independent local tests.
- **Blockers**: Local execution unavailable to launched web researcher.


- **Current status**: **Launched (web researcher)**; did not get local shell to run independent local tests.
- **Blockers**: Local execution unavailable to launched web researcher.

## Cross-cutting rules for all delegates
- Isolated branch or worktree where possible.
- No direct pushes to main.
- No weakening tests or thresholds.
- No unsafe edits to owner-decision rules without approval.
- No mass formatting of unrelated files.
- Every delegate reports: files changed, interfaces changed, tests added, tests run, exact pass/fail, tests not run, GPU use, real photos use, ground-truth use, remaining limitations, commit SHA.
- A1 reviews before accepting.
