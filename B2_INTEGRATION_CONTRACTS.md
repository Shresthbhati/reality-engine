# B2 Integration Contracts (B2 ↔ A2)

Date: 2026-12-29
Branch: feat/studio-visual-intelligence

B2 owns scientific and geometric correctness. A2 owns platform contracts. This
document states the interfaces B2 depends on and the facts B2 produces, for
A2 to accept or adjust. Do not independently redefine WorldIR, job contracts
or persistence schemas.

## 1. Canonical path (agreed from existing docs)

`apps/api/jobs.py` → `engine/pipeline/stages/runner.py` →
`engine/pipeline/progressive.py:run_progressive` → `engine/pipeline/vertical_slice.py`
(fine stages via `ladder.run_fine_stages`).

Every scientific improvement B2 makes must name the production stage that
consumes it. B2 does not add a parallel pipeline that no job calls.

## 2. Stage input/output contracts B2 relies on

| Capability | Input contract | Output contract | Units / frame | Consumer stage (to confirm with A2) |
|---|---|---|---|---|
| Camera/registration diagnostics | COLMAP text model (`cameras.txt`, `images.txt`, `points3D.txt`) + optional `database.db` | per-photo status/residual/covisibility, degeneracy report | model units; px residual | diagnostics stage; read-only |
| Depth-scale readiness | `depth_maps`, `cameras`, `sfm_points`, `poses`, optional measured baseline | per-view alignable/refused + reasons | depth unit per view (`relative`/`meters`), inverse_depth vs depth | pre-lifting gate |
| Metric anchor validation | `ScaleReference` / anchors + reconstructed 3D points | `ScaleAlignmentResult` with `scale_state`, `units`, `is_physically_metric` | METRES only if physically anchored | metric-export gate |
| Depth fusion | depth maps + cameras + poses + sparse points | TSDF mesh + per-view / per-component provenance | `SFM_GAUGE`; `scale_state=relative` | fusion stage (wiring: A2) |
| Plane detection | fused mesh vertices + faces | plane fits, orientation labels, room dims | `sfm_gauge`; `Provenance.ESTIMATED`; `confidence=None` | architectural structure stage (candidate) |
| Semantic lifting | depth map + camera + sparse SfM points + declared scale_state | `LiftReport` with liftable/refused per view | refuses undeclared scale | lifting stage |
| Identity/association | `Observation`s, `AssociationDecision`s, optional appearance/cameras | verdicts, risks, uncertainty, `IdentityRecord` | gauge; confidence `None` if unmeasured | `perception/multi_engine_stage.py` (fusion facts) |
| Frame chain | tree of `Sim3` links between hierarchy frames | cumulative transform + uncertainty + drift | anchored vs relative; drift only on anchored | multi-scale registration (not yet wired) |
| Georeferencing | camera poses + GNSS records (>=3 pairs) | ENU frame transform + diagnostics | WGS84→ECEF→ENU, metres via RANSAC success | georef stage (conditional) |
| Appearance/water validators | WorldIR entity/material/water records | validation report with violation counts | observed != albedo; unknown preserved | evidence validation |

## 3. WorldIR evidence and provenance

- Every B2-produced spatial fact carries `Provenance` (OBSERVED /
  RECONSTRUCTED / ESTIMATED / INFERRED / GENERATED / UNKNOWN / CONFLICT) and
  `confidence = None` when unmeasured.
- `length_units` / `scale_state` must be explicit (`sfm_gauge` / `relative` /
  `METRIC`). Contradictory combinations raise (already enforced in
  `depth_scale_alignment.ScaleAlignmentResult.validate_scale_contract`).
- A B2 change must not turn `sfm_gauge` into metres or drop provenance.

## 4. Uncertainty representation

- `Sigma_m` per observation feeds association gates.
- Per-measurement uncertainty where available (`uncertainty_m`).
- Lifting, planes, readiness, association report `None` when unmeasured.
- No default confidence; no invented precision.

## 5. Failure and refusal semantics

- Underconstrained geometry is refused with a reason string, not produced.
- Unavailable providers raise (`DetectorUnavailable` / `ProviderUnavailable`);
  no fallback that fakes output.
- A failed metric anchor yields `scale_state=relative` / `INVALID` / no metric.
- A refused stage result is a refusal, not success.

## 6. Open contract points for A2

1. Where fused perception hypotheses become canonical evidence: currently
   `perception/multi_engine_stage.py` writes them to job `facts` only; the
   persisted path is `perception/engine_matrix_bridge.py`. A2 to define the
   bridge contract.
2. Which production stage consumes `plane_detection` / `frame_chain` /
   `depth_fusion` mesh results. These are candidate capabilities not yet
   adopted into a job stage.
3. Calibrator supply to `fuse_multi_engine_detections` in the production
   stage (currently none → uncalibrated, correct but not calibrated).
4. Stage artifact exchange for fine stages (`ctx.state` live objects leave
   fine-stage `outputs` hashes mostly empty) — A2 to confirm the exchange
   contract.
