# B1 Model Admission Gate — Reality Engine Reconstruction

Commander: B1 (Principal Reconstruction Scientist & Swarm Commander)
Role: B1 model-admission authority (part of Swarm Commander duties)
Branch: `feat/studio-visual-intelligence` (A1's branch — protected)

## Purpose
A formal, repeatable gate that decides whether a candidate model/engine may enter the **production reconstruction path**. Replaces informal registry entries with explicit, evidenced decisions. No model enters production merely because an adapter exists.

## The gate (all stages must pass)

A candidate is evaluated in order. Failing any stage = not admitted (stage = `EXPERIMENTAL`, `BLOCKED`, or `REJECTED`). A model may be admitted for one domain while remaining excluded from another.

### Stage 1 — Scientific capability
Does the model address a real gap in the accuracy ledger (Section 13 of BUILD_SPEC)?
- Required: identified domain, capability, and the baseline it is expected to improve
- Not admitted: "interesting but no measured baseline to beat"

### Stage 2 — Relevance
Is the capability on the production critical path (geometry, depth, scale, semantics, association, architecture, materials, lighting)?
- Not admitted: visualization-only, demo-grade, or out-of-scope (e.g. Nerfstudio/gsplat are visualization, NOT source of truth for BIM — already decided)

### Stage 3 — License & commercial use
- Weight licence and code licence must be read and recorded
- **Non-commercial (CC-BY-NC, etc.) → `license_ineligible` for commercial production path**; admitted only under `REALITY_DEV_MODE=1`, never a default (BUILD_SPEC S.3)
- `license_unverified` → weights present but licence not read; agents must not change licence gates
- `commercial_ok=false` → excluded from default path

### Stage 4 — Code & weight availability
- Code available under an acceptable licence
- Weights available (downloaded, checksummed) OR a documented, terms-gated download procedure
- `not_installed` → not admitted until weights are on disk and verified

### Stage 5 — Hardware feasibility
- Must fit the VRAM ceiling: **5.2 GB hard usable on the 6 GB RTX 4050 Laptop GPU**
- Documented GPU memory peak, runtime, input resolution constraints
- Must initialize and execute on supported inputs

### Stage 6 — Execution contract
- Implements the engine/provider contract (`engine/multiengine/contract.py`: EngineSpec, EngineAdapter, EngineRun)
- Returns the declared output schema
- Initializes correctly, executes, validates outputs, preserves provenance, records confidence + uncertainty
- Fails transparently (no silent fallback, no fake outputs, no hardcoded availability)

### Stage 7 — Benchmark evidence (the admission test)
Must beat a strong baseline on held-out data, measured across:
- accuracy, completeness, robustness, calibration, runtime, memory, GPU requirements, failure rates, sensitivity to image quality, generalization across scenes
- At minimum: textured interiors, textureless interiors, repetitive architecture, small rooms, large rooms, multi-floor, outdoor, mixed indoor/outdoor, reflective surfaces, glass, low-light
- **An ensemble must beat its strongest single constituent; otherwise the single model is retained as baseline**

### Stage 8 — Integration & WorldIR conformance
- Consumed by the intended downstream stage
- Produces canonical WorldIR evidence with provenance, uncertainty, versioning
- Conforms to A1's canonical integration contracts (no second WorldIR, no parallel registry)
- Has tests + benchmark artifacts

## Admission states

| State | Meaning | Production path? |
|---|---|---|
| DISCOVERED | candidate identified | No |
| SOURCE VERIFIED | code/licence read | No |
| LICENCE VERIFIED | weight licence confirmed | No (commercial only if commercial_ok) |
| CHECKPOINT VERIFIED | weights on disk + checksummed | No |
| INSTALLED | imports + initializes | No |
| LOAD VERIFIED | loads on target hardware | No |
| INFERENCE VERIFIED | runs on supported input | No |
| OUTPUT VALIDATED | schema + uncertainty validated | No |
| ADAPTER INTEGRATED | contract adapter written | No |
| BENCHMARKED | beats baseline on held-out data | No |
| **PRODUCTION APPROVED** | all stages pass + A1 integration review | **Yes** |
| BLOCKED | external blocker (GT, licence, GPU) | No |
| REJECTED | failed a stage | No |

## Current register (from B1_OWNERSHIP_REGISTER.md)

| Model | State | Blocker |
|---|---|---|
| COLMAP SfM | PRODUCTION APPROVED | none (production default) |
| Open3D (Poisson / cleaning) | PRODUCTION APPROVED | none |
| SIFT | PRODUCTION APPROVED | none |
| LightGlue+ALIKED | PRODUCTION APPROVED (Apache-2.0) | none |
| Depth Anything V2 | BENCHMARKED (relative only) | relative scale, not metric |
| MiDaS DPT | BENCHMARKED (relative only) | relative scale, drifts ~2x |
| Depth Pro | registered | licence_unverified |
| ZoeDepth / Metric3D / Marigold | registered | not verified as superior |
| SAM 2 | DISCOVERED | top opportunity; weights/GPU needed |
| DINOv2 | registered | color-stat fallback bug; not for association |
| DUSt3R / MASt3R | BLOCKED | CC-BY-NC-4.0 (non-commercial) |
| VGGT | registered | not_installed (weights not on disk) |
| OpenMVS | REJECTED | AGPL-3.0 |
| PCL | superseded by Open3D | — |
| Nerfstudio / gsplat | visualization only | NOT source of truth for BIM |

## Decision rule (verbatim from mission)

> An ensemble must earn its existence: it must beat a strong baseline on held-out data. If the strongest single model wins, retain it as the baseline. Do not retain a complex ensemble merely because it combines more models.

> Do not allow an attractive research paper to bypass the admission gate. Restricted or non-commercial models must not be silently placed in a commercial production path.

## Who decides
B1 (Swarm Commander) admits or rejects, recording the stage and evidence. A1 (Integration Controller) reviews integration contracts before a model is wired into production. No silent provider substitution.

## Files
- `docs/engineering/B1_OWNERSHIP_REGISTER.md` — sub-role assignments + gap status
- `docs/engineering/OPEN_SOURCE_TECHNOLOGY_REGISTRY.md` — existing tech registry (commercial_use=None for all six datasets — treat as research/internal until terms read)
- `engine/multiengine/contract.py` — EngineSpec/EngineAdapter/EngineRun
- `engine/multiengine/master_registry.py` — status hierarchy (listed→installed→probed→loads→runs→adapter→adapter_verified→wired_production)
- `docs/BUILD_SPEC.md` Section 28 (A1's capability extraction matrix — protected)
