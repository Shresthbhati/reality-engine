# Accuracy Ledger — Reality Engine

**Owner:** Agent B1 (Principal Reconstruction Accuracy Scientist)
**Last updated:** 2026-12-28
**Status:** FOUNDATION — framework defined, no real-room evidence yet

## 1. Error Budget Philosophy

The error budget is not a single number. It is a set of per-capability budgets that must each be met for the product to be trusted. A world can be geometrically excellent but semantically wrong, or semantically correct but geometrically useless. We track them separately.

**Three principles:**
1. No number is trusted until measured against physical ground truth or an independent reference.
2. Synthetic evidence is labelled `synthetic` and never presented as real-world accuracy.
3. A budget met on synthetic scenes does not transfer to real scenes.

## 2. Accuracy Ledgers

### 2A. Camera Pose Ledger

| Metric | Definition | Unit | Target | Current | Evidence | Status |
|---|---|---|---|---|---|---|
| Rotation error vs reference | Median angular error after gauge alignment | degrees | < 0.5° | 0.209° (COLMAP vs South Building reference) | S5-24, two-view geometry tests | IMPL-UNVERIFIED (COLMAP-only, no ground truth) |
| Translation error vs reference | Median translation error after gauge alignment | ratio | < 5% | not measured | — | MISSING |
| Registration coverage | Fraction of input images with registered cameras | fraction | > 0.85 | 22/32 (South Building, COLMAP) | S5-24 | IMPL-UNVERIFIED |
| Reprojection error | Median reprojection residual | px | < 0.5 px | not measured independently | — | MISSING |
| Scale consistency | Same scene, different runs: scale ratio | ratio | < 2% | 0.987 (one adoption run, ICP) | S5-13 | IMPL-UNVERIFIED (one data point) |

### 2B. Depth Ledger

| Metric | Definition | Unit | Target | Current | Evidence | Status |
|---|---|---|---|---|---|---|
| Silog error (scale-invariant) | Scale-and-shift-invariant log error vs reference depth | — | < 10% | not measured | — | MISSING |
| Best single model error | Per-photo depth error, best of 10 models, held-out points | % | < 1.5% | 1.07% (South Building, 32 photos, 5 splits) | L3 Log | IMPL-UNVERIFIED (no ground truth depth) |
| Fusion vs best single | Does ensemble beat the best single model? | — | yes | no (1.13% vs 1.07%) | L3 Log | OBSERVED — fusion does not help on this dataset |

### 2C. Geometry Ledger (walls, floors, ceilings, openings)

| Metric | Definition | Unit | Target | Current | Evidence | Status |
|---|---|---|---|---|---|---|
| Wall length error | |m difference vs measured | cm | < 1.5 cm | 0.35 cm (synthetic rooms only) | MEASURED_ROOMS_ACCURACY_BENCHMARK | IMPL-UNVERIFIED (synthetic only) |
| Wall length max error | Worst wall | cm | < 3.0 cm | 0.77 cm (synthetic) | same | IMPL-UNVERIFIED (synthetic only) |
| Ceiling height error | |m difference vs measured | cm | < 1.0 cm | 0.06 cm (synthetic) | same | IMPL-UNVERIFIED (synthetic only) |
| Room floor area error | |area difference vs measured | % | < 0.5% | 0.01% (synthetic) | same | IMPL-UNVERIFIED (synthetic only) |
| Opening dimension error | Width/height vs measured | cm | < 2.0 cm | 0.19 cm (synthetic) | same | IMPL-UNVERIFIED (synthetic only) |
| Opening position offset | Center vs measured | cm | < 3.0 cm | 0.00 cm (synthetic) | same | IMPL-UNVERIFIED (synthetic only) |
| Topology correctness | Room adjacency, containment graph matches measured | violations | 0 | not measured on real | — | MISSING |

### 2D. Semantic Perception Ledger (detection, segmentation, identity)

| Metric | Definition | Unit | Target | Current | Evidence | Status |
|---|---|---|---|---|---|---|
| Detection precision | TP / (TP + FP) per class | fraction | > 0.90 | not measured on real | — | MISSING |
| Detection recall | TP / (TP + FN) per class | fraction | > 0.85 | not measured on real | — | MISSING |
| Instance segmentation IoU | Per-instance mask overlap vs measured | IoU | > 0.80 | not measured on real | — | MISSING |
| Class confusion matrix | Per-class confusion vs measured | — | — | not measured | — | MISSING |
| Object completeness | Fraction of real objects detected | fraction | > 0.90 | not measured | — | MISSING |
| Cross-view ID precision | Same object keeps same ID across views | fraction | > 0.95 | not measured | — | MISSING |
| ID switch rate | Object changes ID across views | rate | < 5% | not measured | — | MISSING |
| False merge rate | Two objects merged into one | rate | < 0.5% | 0% (synthetic) | MEASURED_ROOMS_ACCURACY_BENCHMARK | IMPL-UNVERIFIED (synthetic only) |
| Duplicate detection rate | One object split into two | rate | < 1.0% | 0% (synthetic) | same | IMPL-UNVERIFIED (synthetic only) |

### 2E. Surface & Appearance Ledger (materials, textures, lighting)

| Metric | Definition | Unit | Target | Current | Evidence | Status |
|---|---|---|---|---|---|---|
| Texture completeness | Fraction of visible surfaces with texture | fraction | > 0.90 | not measured | — | MISSING |
| Reprojection consistency | Texture reprojection error vs source photo | px | < 2 px | not measured | — | MISSING |
| Material classification accuracy | Per-surface material class vs measured | fraction | > 0.80 | not measured | — | MISSING |
| Seam quality | Visible seams per surface | count | 0 | not measured | — | MISSING |
| Albedo accuracy | Color vs measured | ΔE | < 5 | not measured | — | MISSING |

### 2F. Completeness Ledger

| Metric | Definition | Unit | Target | Current | Evidence | Status |
|---|---|---|---|---|---|---|
| Room coverage | Fraction of floor area covered by geometry | fraction | > 0.95 | not measured | — | MISSING |
| Surface coverage | Fraction of visible surface area reconstructed | fraction | > 0.90 | not measured | — | MISSING |
| Object coverage | Fraction of objects present in output | fraction | > 0.90 | not measured | — | MISSING |

## 3. Geometry vs Semantic Separation

**Critical rule:** A reconstruction can be geometrically accurate but semantically wrong, or vice versa. We never report a single "accuracy" number.

**Geometry errors** (measured by 2A, 2B, 2C, 2F):
- Wrong camera pose
- Wrong scale
- Missing points
- Misplaced wall
- Wrong room dimensions
- Incomplete surface

**Semantic errors** (measured by 2D, 2E):
- Wrong object class
- Missing object
- False object
- Wrong material
- Wrong identity across views
- Merged objects

**Mixed errors** (need both):
- A wall that exists but is classified as a window
- A chair that is geometrically present but labelled as a table

## 4. Current State Summary

| Ledger | Real-photo evidence | Synthetic evidence | Physical ground truth |
|---|---|---|---|
| Camera pose | COLMAP vs South Building reference (0.209° median) | — | No surveyed ground truth |
| Depth | Best single 1.07% on South Building (no ground truth depth) | — | No depth ground truth |
| Geometry | — | 6 synthetic rooms pass tolerances | No measured rooms |
| Semantic | — | Synthetic room metrics pass | No annotated real images |
| Surface | — | — | No measurements |
| Completeness | — | — | No measurements |

**Bottom line:** No accuracy claim is trustworthy yet. Every number above is either synthetic, reference-scored (not ground truth), or missing. The measured-room dataset (S5-07) is MISSING — no photos, no ground truth, no consent records.

## 5. What Blocks Each Ledger

| Ledger | Blocker | Owner decision needed? |
|---|---|---|
| Camera pose | No surveyed ground truth; COLMAP is the only reference | No — COLMAP reference is acceptable as interim |
| Depth | No depth ground truth; South Building has no depth measurements | No — SILog vs SfM points is a valid proxy |
| Geometry | No measured rooms (S5-07 MISSING) | Yes — owner must supply or authorize measured rooms |
| Semantic | No annotated real images; no object ground truth | Yes — owner must supply or authorize annotation |
| Surface | No material/lighting ground truth | Yes |
| Completeness | No coverage ground truth | Yes |

## 6. Measurement Protocols (defined, not yet executed)

See `benchmarks/measured_rooms/PROTOCOL.md` (E207) for the physical capture protocol. Not yet executed — no room has been captured.

## 7. Rules

1. **No synthetic number presented as real.** Every report must label `data_type: synthetic` or `data_type: real`.
2. **No accuracy claim without ground truth.** Reference-scored (COLMAP) is interim, not final.
3. **Geometry and semantics reported separately.** Never a single accuracy number.
4. **Every number has a source.** If it cannot be traced to a measurement, it is not reported.
5. **Holdout rooms are never used for tuning.** Room 05 and 06 in the synthetic suite are holdouts.

## 8. Next Steps (B1)

1. **Immediate:** Define the error budget per capability (this document).
2. **Blocker:** S5-07 — measured-room dataset is MISSING. No accuracy claim is possible until at least one room has physical measurements.
3. **Blocker:** No annotated real images for semantic metrics.
4. **Once ground truth exists:** Run each ledger against it. Report real numbers.
5. **Then:** Define pass/fail gates per ledger for the release checklist.
