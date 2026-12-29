# B2 Ground Truth Protocol

Date: 2026-12-29
Branch: feat/studio-visual-intelligence

## 1. Truth classes (must stay separate)

1. **Physical ground truth** — surveyed or measured by instrument. Only
   `provenance_class == "measured"` with method in {laser, tape, survey} and a
   named instrument counts. A physical accuracy claim is allowed only for this
   class.
2. **Reference (algorithmic)** — COLMAP/SIFT poses, Kinect depth. Agreement
   only, not truth.
3. **Synthetic** — scripted fixtures. Tests the code path, never physical
   accuracy.
4. **Relative consistency** — held-out points without independent measurement.

## 2. Current state (verified)

- `benchmarks/measured_rooms/dataset_verification_report.json`: 6 rooms
  configured, 0 verified, 6 blocked, `overall_status: BLOCKED`.
- v2 schema (`measured_reference.schema.v2.json`) requires per-measurement
  value, SI unit, `uncertainty > 0`, method, instrument, timestamp, frame,
  `provenance_class`; split in {dev, validation, test, blind_holdout} with no
  cross-split leakage; `blind_holdout` cannot be synthetic.
- `CAPTURE_CHECKLIST.md` status: "Not started — no physical measured room has
  been captured."
- No centimetre accuracy claim may be made until a room is captured and
  verified.

## 3. Measurement protocol for a physical room

1. Capture: 40–80 photos per room covering all walls, floor and ceiling
   corners; log camera intrinsics and capture method.
2. Measure with a laser distance meter (two operators / two reads where
   possible), recording both sets:
   - every wall length, ceiling height at two points,
   - every opening width and height,
   - every electrical fixture position (socket/switch),
   - at least one camera baseline (two distinct camera centres).
3. Record each measurement in the v2 schema: value, unit, uncertainty > 0,
   method (laser/tape/survey), instrument, timestamp, reference frame,
   provenance_class="measured".
4. Split rooms: rooms 1–4 dev, rooms 5–6 blind holdout (never inspected during
   tuning). A room appears in exactly one split; `validate_dataset.py` rejects
   leakage.
5. Validation: run `validate_ground_truth.validate()` and the v2 schema check;
   a room with missing required measures is BLOCKED, not scored.
6. Scoring: only once a room is verified (status verified, not BLOCKED). Report
   wall/height/area/opening errors in metres with uncertainty; report
   Chamfer/F-score and ATE/RPE only where reference geometry exists.

## 4. Held-out evaluation design

- Depth ensemble: fit on fit-points, score on held-out points, mean of 5
  splits (already implemented; 32 South Building photos).
- Matching: fix the protocol (pairs, thresholds, RNG seed, fresh hypothesis
  store) before scoring (already done for 24 pairs; no split yet).
- Synthetic rooms: 4 dev / 2 holdout, but holdout Room 05 was publicly
  exposed per the audit and should be demoted.
- Physical rooms: blind holdout rooms 5–6 once captured.

## 5. Prohibitions

- No fabricated measurements, coordinates, scale factors or accuracy numbers.
- No synthetic result presented as physical accuracy.
- No default-to-zero error when a check has no data
  (see `evaluator.py` defect in `B2_BENCHMARK_RESULTS.md` §5.1).
- Gauge units are never converted to metres without a validated anchor.
- Reference agreement is never called accuracy.
