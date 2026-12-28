# Agent 3 — Metric Ground Truth & Accuracy Lab: Accuracy-Claim Audit

Date: 2026-12-28. Base: `main` @ `21ccd2b4` (merge commit of PR #619). Branch: `agent3/metric-ground-truth`.
Canonical interpreter: `C:/Users/shres/OneDrive/Desktop/codes/reality-engine/.venv/Scripts/python.exe`.

Status vocabulary: **Verified** (real measured reference), **Implemented but not verified**, **Experimental**, **Blocked**, **Not started**. No synthetic or algorithm-relative number below is a physical accuracy claim.

---

## 1. Accuracy-claim inventory (Phase 1)

| Report / number | Reference source | Class | Sample size | Train/val/test split | What it does **not** prove |
|---|---|---|---|---|---|
| `benchmarks/measured_rooms/accuracy_benchmark_report.json`: `mean_wall_error_m=0.0035`, `max_wall_error_m=0.0077`, `ceiling_height_error_m=0.0006`, `room_area_error_pct=0.01`, `mean_electrical_f1=1.0` (`physical_count=0`, `synthetic_count=6`, each room `data_type: synthetic`) | Synthetic room fixtures | **Synthetic benchmark performance** | 6 synthetic rooms | 4 dev / 2 labelled holdout | Physical accuracy. The file itself states 0 physical rooms. |
| `benchmarks/ensemble/matching/south_building.json`: `lightglue_disk` inlier ratio 0.9917, residual 0.240 px, rot/trans 0.787°/0.687°, 100% <5°/10° (24 pairs) | COLMAP 4.2.0 camera poses derived from SIFT | **Agreement with another algorithm** | 24 pairs of one outdoor building | No split (all pairs evaluated) | Surveyed pose accuracy; performance on indoors or other sites. |
| `benchmarks/agent3/matching_fusion_report.json`: `commercial_most_inliers` 0.480°/0.539°, beats all-pooled on 19/24 | Same COLMAP/SIFT poses; cached immutable hypotheses | **Relative consistency / fusion comparison** | 24 pairs | No split | Fusion superiority in general or physical truth. |
| `benchmarks/ensemble/south_building_depth.json`: best single 1.07%, weighted 1.13%, region 1.10% (fusion does not beat best single) | Held-out COLMAP sparse points (multi-view geometry) | **Relative consistency** | 32 photos, 10 models, 5 splits | Fit vs held-out points (5 splits) | Metric depth accuracy in metres against measured distances. |
| `benchmarks/results/pose_benchmark_south_building.json` | COLMAP/SIFT reference | **Agreement with another algorithm** | South Building photos | None | Surveyed camera trajectory accuracy. |
| `docs/IMPLEMENTATION_LEDGER.md`: real-inference sanity runs (match counts, wall seconds, peak VRAM) | No geometric or physical reference | **Pipeline sanity / visual quality** | Selected real photos | None | Dimensional or geometric accuracy. |
| `benchmarks/hub_models/evidence.json` | No geometric reference | **Model confidence / raw output** | 34 pinned models | None | Output quality or physical truth. |

**Integrity findings (observed, not inferred).**
1. `benchmarks/measured_rooms/dataset_verification_report.json`: `total_rooms_configured: 6`, `total_verified: 0`, `total_blocked: 6`, `overall_status: BLOCKED`. No physical measured room exists.
2. `benchmarks/measured_rooms/evaluator.py` lines 102–115 default missing wall, ceiling, area and opening errors to `0.0` (`np.mean(...) if wall_errors else 0.0`). A room with zero matching checks would be reported as zero error rather than `None`/`BLOCKED`. Flagged for the owner of that file; not silently edited in this workstream.
3. `docs/BENCHMARK_INTEGRITY_REPORT.md` documents earlier remediation of synthetic-ground-truth reading and hardcoded `part_association_accuracy=1.0` in `universal_benchmark.py`; preserved.

---

## 2. Measured-reference schema v2 (Phase 2)

`benchmarks/measured_rooms/measured_reference.schema.v2.json` and `benchmarks/measured_rooms/measured_reference.py` (Verified by contract tests; **no physical dataset exists yet**).

Every `Measurement` requires: `id`, `property`, `entity_id`, `value`, `unit` (SI, enforced per property), `uncertainty > 0`, `method`, `instrument`, `timestamp_utc`, `reference_frame`, `provenance_class` (`measured` | `estimated` | `synthetic`), optional 2-replicate pair checked against `2*sqrt(2)*uncertainty`. `provenance_class == "measured"` additionally requires `method` in `{laser, tape, survey}` and a named instrument. A non-synthetic reference requires a capture/consent block; a `synthetic: true` reference may only contain synthetic measurements. Also supports `photos` (sha256 + timestamp + camera_id), `control_points` (xyz_m, uncertainty_m, CRS, source), `camera_calibration` (fx, fy, cx, cy, uncertainty_px, source), `known_camera_poses` (row-major 4x4 with SO(3) validation), `split` (`dev`/`validation`/`test`/`blind_holdout`) and content-hash `version` via `dataset_version()`.

`measured_dimensions` and `dimension_items()` feed only `provenance_class == "measured"` items to `benchmarks.metrics.geometry.dimension_errors`, so synthetic or estimated values cannot silently enter physical accuracy scoring.

---

## 3. Evaluation tooling (Phase 3–4)

Existing `benchmarks/metrics/geometry.py` (reused, not duplicated) already covers point-to-point/Chamfer, F-score at thresholds, exact point-to-surface mesh accuracy/completeness, area-weighted surface sampling, Umeyama Sim(3), camera registration ATE/RPE, structural and opening completeness, and measured-only `dimension_errors`.

New in this workstream:
- `benchmarks/measured_rooms/metrics_lab.py`: `error_distribution` (MAE, RMSE, median, P95, signed bias, min/max; `None` when empty), `semantic_scores` (per-class P/R/F1/IoU, macro F1, duplicate/missed/identity-consistency rates), `normal_consistency`, `uncertainty_calibration` (coverage at 1σ/2σ, standardized residuals; BLOCKED for non-measured truth), `fusion_comparison` (every member, strongest single, fused, per-item absolute-error Pearson correlations; preserves negative results), `evaluate_measured_reference`.
- `benchmarks/measured_rooms/run_accuracy_lab.py`: reproducible CLI; refuses synthetic references unless `--allow-synthetic-smoke`; `--smoke-compute` labels output `data_type: synthetic_smoke_test`, `physical_accuracy_claim: false`.
- `benchmarks/measured_rooms/validate_dataset.py`: CLI dataset validator (schema, SI units, uncertainties, replicate agreement, SO(3) poses, photo checksums, split leakage, content-hash version, presence of measured truth).
- `benchmarks/measured_rooms/CAPTURE_CHECKLIST.md`: practical consent/instrument/measurement/camera/control-point/split protocol; explicitly states no physical room has been captured.

---

## 4. Reproducible commands and observed results

```
python -m pytest tests/test_measured_reference_lab.py tests/test_benchmark_geometry_metrics.py tests/test_benchmark_integrity.py -q
-> 42 passed

python -m benchmarks.measured_rooms.validate_dataset benchmarks/measured_rooms
-> {"status": "BLOCKED", "n_references": 0,
    "reason": "no *.reference.json measured-reference files found"}  (exit 1)

python -m benchmarks.measured_rooms.run_accuracy_lab \
  --reference <temp>/smoke.reference.json --predictions <temp>/smoke.pred.json \
  --report benchmarks/measured_rooms/synthetic_smoke_report.json \
  --allow-synthetic-smoke --smoke-compute
-> {"status": "SYNTHETIC_SMOKE", "data_type": "synthetic_smoke_test",
    "physical_accuracy_claim": false,
    "raw_synthetic_deviation_m": {"n": 2, "mae_m": 0.0095, "rmse_m": 0.01012, "bias_m": 0.0035}}
```
The synthetic smoke report verifies metric mechanics only. The v1 `benchmarks/measured_rooms/` directory is honestly `BLOCKED` because no v2 measured reference exists.

---

## 5. Metrics that cannot yet be claimed (Verified Blocked)

- Dimensional accuracy in metres (wall length, ceiling height, opening size, fixture position) against physical truth.
- Surface Chamfer/F-score or point-to-plane error against a surveyed room mesh.
- Absolute camera pose / ATE / RPE against surveyed camera positions.
- Uncertainty calibration (1σ/2σ coverage, ECE) against measured error.
- Fusion superiority measured against physical truth; current fusion evidence is COLMAP/SIFT-relative only.
- Cross-session alignment accuracy on independently captured measured rooms.

---

## 6. Remaining blockers and owner decisions

1. **No physical measured dataset.** On-site capture with a smartphone and laser/tape meter per `CAPTURE_CHECKLIST.md` is a human task; without it, accuracy remains `BLOCKED`.
2. **`evaluator.py` zero-default defect** (Phase 1 finding 2): owner of `benchmarks/measured_rooms/evaluator.py` should replace `0.0` defaults with `None`/`BLOCKED` so missing checks cannot look like perfect accuracy.
3. **Blind holdout policy**: `dataset_verification_report.json` notes Room 05 was publicly exposed; demote to dev and keep Room 06 plus an uncommitted capture as strict blind holdouts.
4. **Refuse oracle selectors**: matching/fusion selection policies must use only prediction-internal evidence (e.g. RANSAC inliers), never ground-truth errors; this is enforced by protocol, not yet by a production selector.
