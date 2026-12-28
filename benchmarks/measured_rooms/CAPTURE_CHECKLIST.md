# Measured-room capture checklist (v2 reference protocol)

**Status: Not started — no physical measured room has been captured.** Six rooms are configured
under `benchmarks/measured_rooms/` with `dataset_verification_report.json` recording
`total_verified: 0`, `total_blocked: 6`, `overall_status: BLOCKED`. This checklist is the
operational procedure to unblock measured accuracy evaluation; it does not assert that any
measurement exists.

## 1. Consent and privacy
- Written occupier consent on file, referenced by `capture.consent_reference` (stored outside the repo).
- No people, screens, documents or personal items in frame.
- Retention: delete photos and measurement files within 7 days on occupier request.

## 2. Instrument and calibration
- Laser distance meter (preferred; ±1–2 mm) or steel tape; record `instrument` and `method` on every measurement.
- Verify the instrument against a known reference distance before the session; record the check.
- Do not estimate, round or copy a dimension from a floor plan into `provenance_class: "measured"`.
- Camera intrinsics from EXIF focal length + sensor size when available; otherwise mark calibration `estimated` with its uncertainty, never `measured`.

## 3. Measurement checklist (two replicates each)
For every item record: `id`, `property`, `entity_id`, `value`, `unit` (SI: `m` or `m2`),
`uncertainty` (> 0), `method`, `instrument`, `timestamp_utc`, `reference_frame`,
`provenance_class: "measured"`, and `replicates: [v1, v2]`.

- [ ] Every wall length (floor level, corner to corner).
- [ ] Ceiling height at two opposite corners.
- [ ] Floor length, width and area (derived: mark `provenance_class: "estimated"` unless directly measured).
- [ ] Every door and window: width, height, sill height.
- [ ] Every socket and switch: height above floor, horizontal offset from nearest corner.
- [ ] At least 4 survey control points (corners or fixed markers): `xyz_m` in a stated room coordinate frame, with `crs`, `source`, `uncertainty_m > 0`, `timestamp_utc`.
- [ ] Any known camera pose: 4x4 camera-to-world matrix with SO(3) rotation, `uncertainty_m > 0` and source.

Two replicates must agree within `2*sqrt(2)*uncertainty`; `validate_dataset.py` rejects larger
disagreement rather than averaging it away.

## 4. Camera capture protocol
- One ordinary phone, default camera app, native resolution (>= 12 MP), no digital zoom.
- 40–80 photos per room: perimeter facing centre, then centre facing each wall and corner, floor to ceiling.
- Keep a steady exposure; include at least 20% overlap between adjacent views.
- Store each photo with `path`, lowercase 64-hex `sha256`, `timestamp_utc`, `camera_id` in the reference JSON.
- Capture two rooms a second time on a different day as independent-session alignment tests.

## 5. Reference coordinate frame and dataset versioning
- Declare one `coordinate_frame` per room (e.g. `world:room-01/local_meters`), origin at a
  physically marked corner, +Z up, metres.
- One `*.reference.json` per room following `measured_reference.schema.v2.json`, plus `photos/`.
- Set `version` to the content hash produced by `measured_reference.dataset_version(data)`;
  any edit changes the version. Keep historical versions immutable.
- `synthetic: true` datasets may only contain `provenance_class: "synthetic"` measurements and
  are never scored as physical accuracy.

## 6. Split rules
- `dev`: rooms 1–4 (algorithm and parameter development).
- `validation`: calibration and threshold selection; never used to report final accuracy.
- `test`: final scoring, opened only once per model version.
- `blind_holdout`: ground truth withheld from anyone changing reconstruction code; cannot be synthetic.
- A room may appear in exactly one split; `validate_dataset.py` rejects leakage.

## 7. Validation command
```
python -m benchmarks.measured_rooms.validate_dataset benchmarks/measured_rooms/v2 --report benchmarks/measured_rooms/validation_report.json
```
Exit 0 only when the schema, units, uncertainties, replicate agreement, photo checksums, split
separation and at least one measured physical dimension all pass. Otherwise status is `BLOCKED`
with explicit reasons.
