# A3 Blocker Register

Date: 2026-12-29
Branch: `feat/studio-visual-intelligence`

## Hard blockers

| ID | Blocker | Evidence | Effect | Safe next action |
|---|---|---|---|---|
| BLK-1 | GPU lock held | `~/.reality_engine/gpu.lock` exists, owner `shres`, empty (0 bytes), created 2026-12-28 18:22. No process holds it visibly; treated as held. | Neural depth, SAM2, DINOv2, neural reconstruction, GPU benchmarks cannot run. | Wait for owner release; do not delete/bypass. CPU work completed. |
| BLK-2 | Physical ground truth absent | `benchmarks/measured_rooms/dataset_verification_report.json`: 6 configured, 0 verified, 6 blocked, `overall_status: BLOCKED`. | No metric/centimetre accuracy claim possible. | Capture first measured room per `B2_GROUND_TRUTH_PROTOCOL.md`. |
| BLK-3 | Subagents have no local shell | `researcher-web` runtime returns only web tools; `0c9ddded` is not pushed (public `main` only). | Specialists could not reproduce or edit locally; A3 did local edit/test. | Use local tooling for future specialist execution. |

## Integrity defects still open (reproducible)

| ID | Site | Defect | Repro / test to add |
|---|---|---|---|
| INT-1 | `apps/api/routes_worlds.py::_get_worldir_space_graph` | room `floor_area_m2` defaults 0.0; `boundary_completeness` defaults 1.0; corridor/opening/stair defaults invented. | GET `/api/worlds/{id}/space-graph` on a world with a bare room entity. |
| INT-2 | `apps/api/routes_worlds.py` correction commit | `Provenance.GENERATED, confidence=1.0`. | Commit a material correction; inspect stored material confidence. |
| INT-3 | `apps/api/routes_worlds.py` relationship validation | missing `confidence` defaults to 1.0. | Create relationship without confidence; inspect record. |
| INT-4 | `apps/studio/src/types/studio.ts` + `main.ts` | Studio reads `confidence`, API returns `scalar_confidence`; basis not shown. | Inspect entity confidence panel in Studio. |
| INT-5 | `provenance/provenance.py` `Uncertainty` | `confidence` defaults 0.0. | Construct `Uncertainty()`; `confidence == 0.0`. |
| INT-6 | `world_ir/world_v1.py` | missing `global_confidence` loads as 0.5; missing bounds returns invented polygon; missing frame defaults `WORLD`. | `WorldIR.from_dict({})` checks. |
| INT-7 | `worldstore/store.py` | `save_version(enforce_policy=False)` default; `verify_version` skips geometry artifact hashes. | Save invalid world without policy; corrupt geometry blob and verify. |
| INT-8 | `perception/world_bridge.py` | missing `position_m` → origin; detection confidence 0.5; `Visibility.FULL` when quality absent; sigma floor 0.02 m. | Build observation from detection with no pose/quality. |
| INT-9 | `world_ir/uncertainty_model.py` | `_clean_conf` clamps >1 to 1.0; unlabeled dimensions inherit entity confidence. | Call with confidence 1.7 and unlabeled dimension dict. |
| INT-10 | `perception/materials/classifier.py` | texture defaults written into evidence record; sRGB→linear not applied to observed colour; priors auto-fusion in metric anchor without consent. | Inspect `classify_material` evidence dict without texture; check `MetricScaleFusionEngine` with entity priors only. |
| INT-11 | `world_ir/completeness.py` | empty world reports numeric 0.0 coverage. | `assess_world_completeness(WorldIR())`. |

## Capability integration gaps (no production caller)

`registration_diagnostics`, `depth_scale_readiness`, `depth_fusion` (default path), `association_validator`, `scale_safety`, `metric_anchor`, `water_validator`, `frame_chain`.

Reason: production equivalents exist in `reconstruction/diagnostics.py`, `reconstruction/scale/depth_scale.py`, `perception/instances/association.py`, `reconstruction/frame.py`; wiring the B1 modules requires coordinated edits to stages owned by A4 in the current uncommitted tree.

## Explicit non-actions

- No GPU lock removal or bypass.
- No commits (not authorized).
- No A4 uncommitted file overwritten.
- No threshold, tolerance or owner-decision rule weakened.
