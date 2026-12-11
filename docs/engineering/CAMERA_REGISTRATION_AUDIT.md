# Camera registration audit — South Building, 32 photographs (program phase 2)

Reproduced on this machine, not copied from an earlier report. Every number below comes from one artifact:

* `docs/benchmarks/registration_audit_south_building_default.json` — produced by
  `scripts/registration_audit.py` against the production backend (`ColmapReconstructionBackend`, COLMAP 4.2.0 CUDA,
  affine-shape SIFT on, guided matching off, exhaustive matching).
* `docs/benchmarks/registration_diagnostics_south_building_reference.json` — the same diagnostics run on the
  committed reference model (`datasets/south_building/sparse`), for comparison.

Reproduce with:

```
python scripts/registration_audit.py --images datasets/south_building/images \
    --reference datasets/south_building/sparse --workspace C:/tmp/re_reg/ws_default \
    --colmap <path>/colmap.exe --out docs/benchmarks/registration_audit_south_building_default.json
python scripts/registration_audit.py ... --workspace C:/tmp/re_reg/ws_default --reuse   # analysis only, no COLMAP
```

## 1. What the production run actually did

| fact | value |
|---|---|
| photographs offered | 32 |
| registered | **25** (0.781) |
| triangulated points | 5,343 |
| median / p90 reprojection residual over the placed cameras | 0.193 px (median) |
| mapper mode | one model, no sub-model split (`sparse/0` only) |
| mapper attempts | seed 0: 21 cams / 5,263 pts; seed 1: 21 / 5,263; **seed 2 (relaxed gates): 25 / 5,343** |
| wall clock | 74.9 s extract+match, 55.3 s mapper, 130.6 s total |
| cameras classified `registered` (strong) | 22 |
| cameras classified `registered_weak` | 3 |
| cameras with thin evidence | 0 |
| weakly bridged covisibility groups | 1 |

The run reproduces the baseline in `real_photo_production_south_building_32_dense.json` (25/32). The point count is
smaller (5,343 vs 5,463) because this audit ran the mapper deterministically in a fresh session; the two runs are not
the same random seed history. The registration count is the same.

## 2. The three "outlier cameras" are one covisibility group, not three accidents

`reconstruction.registration_diagnostics` finds exactly one bridged group:

```
P1180177, P1180181, P1180173   internal_max_shared 64   to_rest_max_shared 6
```

| camera | triangulated points | median residual | status | strongest partner (shared points) |
|---|---|---|---|---|
| P1180173 | 77 | 0.95 px | weak | P1180177 (64) |
| P1180177 | 73 | 1.31 px | weak | P1180173 (64) |
| P1180181 | 60 | 1.08 px | weak | P1180177 (55) |

They are internally consistent (0.9–1.3 px) and tied to the other 22 cameras by at most **6** shared points. Placed
against the reference model:

| camera | rotation error vs reference | camera-centre error (reference units, after Sim(3) scale fit) |
|---|---|---|
| P1180173 | 100.9 deg | 4.94 |
| P1180177 | 78.5 deg | 3.06 |
| P1180181 | 60.0 deg | 2.73 |

The other 22 cameras measured 0.126 deg median rotation error, 0.0049 median centre error. So the group of three is
**not a residual problem** — a reprojection check cannot see it — it is a *bridge* problem: they were solved as a
separate fragment and rigidly attached to the main model by too few correspondences.

This is why `reconstruction.registration_diagnostics` reports covisibility as a first-class measure instead of
trusting residual error.

## 3. Why the seven photographs were not placed

| photograph | verified pairs | partners with >=15 inliers among PLACED cameras | strongest verified partners (inliers) |
|---|---|---|---|
| P1180157 | 31 | 4 | P1180336 (280)\*, P1180340 (234)\*, P1180161 (69)\*, P1180153 (31) |
| P1180161 | 31 | 5 | P1180340 (638)\*, P1180344 (525)\*, P1180165 (306)\*, P1180157 (69)\*, P1180173 (28) |
| P1180165 | 31 | 6 | P1180344 (2279)\*, P1180169 (512)\*, P1180161 (306)\*, P1180173 (125), P1180340 (108)\* |
| P1180169 | 31 | 6 | P1180165 (512)\*, P1180344 (374)\*, P1180173 (230), P1180177 (42), P1180181 (21) |
| P1180336 | 31 | 4 | P1180157 (280)\*, P1180340 (54)\*, P1180153 (39), P1180149 (20) |
| P1180340 | 31 | 5 | P1180161 (638)\*, P1180157 (234)\*, P1180344 (160)\*, P1180165 (108)\*, P1180336 (54)\* |
| P1180344 | 31 | 5 | P1180165 (2279)\*, P1180161 (525)\*, P1180169 (374)\*, P1180340 (160)\*, P1180173 (91) |

`*` = that partner is ALSO unregistered. The pattern is a chain: the seven photographs match **each other** very
strongly (up to 2,279 verified inliers) and match the placed model only through the same three weak cameras
(P1180173, P1180177, P1180181) plus a few low-inlier links.

Measured conclusion: registration of these seven did not fail for lack of features or for wrong intrinsics — every one
of them has 31 verified pairs and thousands of inliers to its neighbours. It failed because the region they cover is
attached to the rest of the capture by **one fragile bridge** (the three weak cameras), and the mapper builds one
model at a time: when the bridge is too weak, it solves the main model and leaves the rest unplaced instead of
attaching a second fragment through a bridge it cannot verify.

This is a coverage problem in the capture and an attachment problem in the pipeline, not a matching problem. Two
honest follow-ups (not done here):

1. a **leftover-registration pass**: run `image_registrator` on the unplaced images against the finished model, then
   `point_triangulator` with `--clear_points 0`, accept only if poses survive a verification gate. The session path
   already has this machinery for incremental runs; a fresh run never reaches it.
2. **on-site guidance**: the capture has a physical gap; no algorithm invents the missing overlap. The existing
   `capture_quality` guidance stage is the place to say so before the capture.

## 4. The committed reference model, measured the same way

`registration_diagnostics_south_building_reference.json`:

| fact | value |
|---|---|
| registered | 32 / 32 (1.0) |
| sparse points | 49,608 |
| median reprojection residual | 0.433 px |
| median observations per camera | 11,450 |
| weak cameras | 0 |
| bridged groups | 0 |

So the reference solution reaches full registration with the same photographs: the seven failures are not impossible
photographs, they are photographs the production matcher/mapper configuration does not attach.

Caveat, stated because it matters: the reference is a COLMAP model of the same images, not a survey. Pose agreement
between the two (0.126 deg median over the 22 good cameras) measures how consistently two solutions describe the same
scene. It is NOT metric accuracy and it is not independent ground truth.

## 5. What was added

* `reconstruction/registration_diagnostics.py` — per-photograph diagnostics from a COLMAP text model: registered or
  not, triangulated support, recomputed reprojection residual (with per-camera-model projection, refusing to guess
  for an unsupported model), strongest covisibility partner, covisibility groups, classification, and, when a COLMAP
  `database.db` is given, verified two-view match counts. No ground truth needed.
* `scripts/registration_diagnostics.py` — CLI for any finished model.
* `scripts/registration_audit.py` — reproducible end-to-end audit: runs the production backend in a persistent
  session, keeps `database.db` + the sparse model, writes one JSON report (`--reuse` re-analyses a stored run).
* `tests/test_registration_diagnostics.py` — 7 tests on synthetic models with hand-checkable geometry (0 px for a
  consistent model, 0.5 px for a known 0.001-unit shift, a point behind the camera, an unsupported camera model, an
  unplaced photograph, and the bridged-group case where every residual is perfect).

## 6. Limits of this audit

* One dataset, one camera, one machine. Nothing here says how these thresholds behave on a different building.
* The reprojection residual uses each photograph's own pose, so it is internally consistent by construction: it can
  detect a bad pose only when the pose does not fit its own observations. Covisibility covers the rest; metric
  accuracy would need survey data that does not exist for this capture.
* The identification of the three weak cameras as "the bridge" is measured (6 shared points vs 55–64 inside the
  group) but the *cause* of the weak bridge — occlusion, viewpoint jump, or repeated facade texture — is not yet
  separated. That needs per-pair inlier geometry analysis, which is the next step.
