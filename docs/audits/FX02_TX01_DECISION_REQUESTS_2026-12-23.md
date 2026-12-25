# FX02 matcher policy and TX01 follow-up scope — decisions requested

Date: 2026-12-23. Author: FreeBuff. Owner of FX02 and TX01 per `docs/BUILD_SPEC.md` §9.3.
No code, threshold or test was changed to produce this note. Both worktrees are as they were.

---

## 1. FX02 — matcher policy for the grouping path

### 1.1 What is already measured (the card's step 4)

The card says: run `tests/test_scene_identity.py` with ALIKED and with SIFT, report the highest
false-pair inlier count for each, and stop if either is above `uncertain_inliers = 8`.

First measurement (synthetic rendered room, 20 views of room A, 6 of room B, rebuilt harness):

| matcher | same-room max inliers | false-pair max inliers | false pairs above 8 |
|---|---|---|---|
| SIFT | 80 (A-A), 29 (B-B) | 8 | 0 |
| ALIKED + LightGlue | 37, 27 | **35** | 38 |

So the card's stop rule fired for ALIKED. Thresholds were **not** changed.

### 1.2 Second measurement (new fixture, run 2026-12-23)

The earlier harness was scratch and has been deleted, so I rebuilt a fresh two-room set:
two different procedural wall textures with the same statistics, 20 views of room A and 6 of
room B, 480×360 px, each view a jittered perspective window of the texture, mild blur and noise.
**Synthetic, not real photographs.** 325 pairs. Command:
`python <temp>/measure.py` with the FX02 worktree on `sys.path`, matcher obtained through
`reconstruction.matching.get_matcher`.

| matcher | true pairs | false pairs | true inliers min/med/max | false inliers min/med/max | false ≥ 8 | false ≥ 12 | cost, 325 pairs |
|---|---|---|---|---|---|---|---|
| sift | 205 | 120 | 0 / 35 / 136 | 0 / 0 / **9** | 11 | 0 | 2.62 s (CPU) |
| aliked | 205 | 120 | 0 / 28 / 96 | 0 / 7 / **13** | 12 | 2 | 37.4 s (GPU, RTX 4050) |

Verified-link gate as coded (`inliers ≥ 12` and `inlier_ratio ≥ 0.2`):

| matcher | true links kept | false links kept (would merge two rooms) |
|---|---|---|
| sift | 193 / 205 | **0** |
| aliked | 162 / 205 | **2** |

Inlier ratio alone does not separate the classes: ALIKED false-pair ratio reaches 0.875 while
the true-pair median is 0.958. So "gate on ratio instead" is not a fix.

Two facts follow, and they matter more than the exact 35:

1. The absolute false-pair ceiling is fixture-dependent (35 on one synthetic room, 13 on another,
   8–9 for SIFT). Reporting a single number as a calibration is not honest.
2. The property that actually matters — can a false pair become a *verified link* — is clean for
   SIFT (0 false links) and not clean for ALIKED (2 false links, both above the measured SIFT
   ceiling). With `"auto" = aliked first`, the scene gate can join two different scenes, which is
   the exact failure FX02 exists to prevent.

### 1.3 Why the 8 is not a matcher-neutral number

Recorded real-photograph evidence already in the repo (`docs/status.yaml`, capability S5-24,
`datasets/south_building`, 32 real images, 61 pairs): LightGlue+ALIKED median 385 inliers per
pair, SIFT median 17. Inlier *counts* therefore differ by more than an order of magnitude between
the two matchers on real photos. `uncertain_inliers = 8` and `min_inliers = 12` were calibrated
for SIFT (see the comment block on `GroupingThresholds`). Applying them to ALIKED flags nearly
every accidental pair, and the two-room test above shows that some survive the verified gate.

### 1.4 Options

**A. Keep ALIKED first, recalibrate `GroupingThresholds` per matcher.**
Needs: a threshold change inside FX02 (the card forbids this), plus a per-matcher calibration on
real photographs (the repo has 32 real images, one scene; the two-room false-pair test needs real
look-alike scenes that do not exist here). Evidence would have to be re-collected. Not
recommended for this card.

**B. SIFT for grouping, ALIKED+LightGlue for reconstruction and verification. (Recommended)**
Change is one call site: `apps/api/jobs.py:584` passes `matcher_name="auto"`; use the calibrated
matcher for the grouping decision, keep `"auto"` (ALIKED first, SIFT fallback) available for
pair verification/benchmarks where the count scale is reported and not thresholded.
Evidence: 0 false links, 193/205 true links, 2.6 s for 325 pairs, no downloaded weights in
the grouping path (so the CI unpickling failure cannot switch the check off at all).
Cost: grouping no longer uses the stronger detector; on real, low-texture photos SIFT links fewer
pairs — but the false-merge risk is the thing this gate must not have.

**C. Report the numbers and leave `"auto" = aliked first` as committed.**
Not recommended: two false verified links on the two-room set means the check can silently
declare two scenes to be one.

### 1.5 What I need

An explicit decision on A, B or C. B needs a one-line change in the scene-gate block of
`jobs.py` (allowed file) plus a test in `tests/test_scene_identity.py`; no threshold change.
A or C keeps the worktree as it is.

Also disclosed: `test_make_pair_verifier_creates_lightglue_verifier_when_available` used random
noise, in which ALIKED finds no keypoints. It now uses a deterministic structured pattern;
its assertions are unchanged.

---

## 2. TX01 — request for explicit follow-up scope

### 2.1 State

`build/TX01` at `bd0d24dd`, clean, not merged (`integration/product` is still `6b80be7e`).
The atlas output is byte-identical to the pre-card baseline (sha256
`175b4c6b8013248936474bdf447ce13dac3528fef7ca1cc47ddd75b8651837f3`) and the card's own tests
pass (23 passed in 196.64 s at that commit).

The done condition — the same 2 cm wall in under 3 s — is **not met**. Best measured wall time
was 6.23 s on a loaded machine, with 3.05 s CPU; the least-loaded earlier window gave 4.05 s.
Peak working set stayed at 147–161 MB.

### 2.2 Where the remaining cost is

Unprofiled phase CPU, minimum of 3 runs, 4 × 2.5 m wall, 20 photos, `texel_m=0.02`,
`max_texels=256` (200×125 atlas, 25 000 texels, 317 911 samples):

| phase | CPU s | in card scope? |
|---|---|---|
| `_fit_gains` | 1.672 | no |
| `_observe_surface` (incl. `_bilinear` 0.449) | 0.266 | no |
| `_finish_surface` | 0.953 | yes (already vectorised) |
| `measure_surface_appearance` total | 2.219 | — |

cProfile of the whole benchmark (9.335 s wall): `_fit_gains` 2.438 s tottime, `argsort` 0.944 s,
`reduce` 0.69 s, `_bilinear` 0.449 s, `_observe_surface` 0.265 s tottime / 1.084 s cumulative.

So even a free `_finish_surface` leaves about 1.27 s CPU (57 %) in code the card does not name.

### 2.3 Scope requested

In `perception/materials/surface_appearance.py` only:

1. `_fit_gains` (line ~304): the `np.unique` over the concatenated `(surface, texel)` key and the
   per-iteration `np.bincount` calls dominate. Reuse the grouping already computed for the blend
   and hold the arrays in `float32`.
2. `_observe_surface` / `_bilinear` (lines ~254–304): replace the 2-D fancy-index gather with a
   flattened `img[base + x]` gather.

Both are the same file as the card, but outside `_finish_surface`, so I will not touch them
without this scope. Expected: removes most of the 1.27 s CPU; whether that alone reaches 3 s wall
on this machine is not known before it is measured. I will re-run the card tests, regression line
R, the benchmark and the atlas sha256 check, and report if the target is still missed.

If the scope is refused, state that the card stays blocked on its performance done condition and
that the code change itself is complete and byte-identical.
