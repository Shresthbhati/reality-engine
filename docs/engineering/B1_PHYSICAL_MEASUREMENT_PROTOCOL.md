# B1 Physical Measurement Protocol — Reality Engine Reconstruction

Commander: B1 (Principal Reconstruction Scientist & Swarm Commander)
Role: B1-S10 — Ground Truth, Benchmarking & Calibration
Branch: `feat/studio-visual-intelligence` (A1's branch — protected)
Status: PROPOSED — requires on-site physical capture; nothing is fabricated

## Purpose
Establish independent physical ground truth so reconstruction claims can be validated as **metric accuracy**, not merely agreement with another reconstruction method (COLMAP-on-COLMAP, SfM-on-SfM, model-to-model agreement).

## Why this is blocked today
`docs/engineering/MEASURED_ROOMS_DATASET_VERIFICATION.md`: 6 measured-room benchmark directories configured, **0 physical photos**, **0 rooms verified**. `datasets/real_room/` does not exist and must be supplied by the user — it is not fabricated, not downloaded, not synthesized.

A room-fidelity fixture (`fidelity_room`, synthetic, 5.0x4.0x2.6 m) exists for synthetic testing only and backs NO physical-accuracy claim.

## What the user must supply (one real room)

For a chosen real room, provide ALL of the following. Omitting any item leaves that dimension unverifiable.

### 1. The photo set
All frames actually used in testing (or a fresh capture of the same room), original files, with overlap between neighbouring shots. A video is acceptable if frame-extraction settings are stated. Store as `datasets/real_room/images/*`. Keep photos out of git (folder is git-ignored).

### 2. Tape-measured room dimensions (independent, in metres)
- Room length (floor-level wall-to-wall), noting where measured
- Room width (floor-level wall-to-wall), noting where measured
- Room height (floor to ceiling); if the ceiling has steps or a false ceiling, the height of each layer
- One **camera-to-camera baseline**: tape-measured distance between the positions of two named photos (the two image files). This is the ONLY way the world becomes METRIC (BUILD_SPEC Decision 023). Without it, every cm figure is `model_units`.

### 3. Door and window sizes
For each: width, height, sill height, and which wall it is on.

### 4. Optional but recommended
- Dominant colour of each wall, the floor, the ceiling (a phone photo of a colour card is better than a guess)
- Rough size of larger furniture pieces
- Any known reference objects of certified dimensions

## Ground truth schema
Store as `datasets/real_room/ground_truth.json` in the `room_fidelity_ground_truth/1` schema (all lengths metres, Z up):

| key | meaning |
|---|---|
| `schema`, `fixture`, `source` | `"real"` for a real room; `"synthetic"` only for the committed fixture |
| `units`, `up_axis`, `scale_basis` | provenance of the numbers |
| `room` | id, length_m, width_m, height_m, floor_z, ceiling_z, area_m2, min/max (plan x,y) |
| `walls[]` | id, side, start/end (plan x,y), length_m, height_m, color_rgb |
| `floor`, `ceiling` | color_rgb |
| `openings[]` | kind (door\|window), wall, width_m, height_m, sill_m, center (x,y,z) |
| `furniture[]` | ref, min/max (x,y,z), size_m, color_rgb |
| `camera_baseline[]` | image_a, image_b, distance_m, method |

## Measurement method & uncertainty

| Item | Method | Uncertainty to record |
|---|---|---|
| Room length/width/height | steel tape, floor-level, two independent reads | ±mm, note where measured |
| Door/window width/height/sill | steel tape | ±mm |
| Camera-to-camera baseline | steel tape between tripod/camera positions | ±mm, name the two images |
| Camera intrinsics | EXIF + calibrated intrinsics from the pipeline | reprojection residual px |

Record the measurement uncertainty alongside every value. The evaluator must be independent of the reconstruction operator where possible.

## Evaluated metrics (against physical GT)

### Geometry
- Absolute dimensional error (room length/width/height, door/window)
- Relative dimensional error (as fraction of room diagonal)
- Scale error (metres per model unit vs measured baseline)
- Point-to-surface distance, Chamfer distance, F-score (where a reference scan exists)
- Surface normal error, mesh quality

### Camera
- Reprojection error (self-consistency, not accuracy)
- Pose translation / rotation error (agreement vs a second reconstruction only — NOT metres)

### Semantics
- Precision, recall, F1, 2D IoU, 3D IoU, instance consistency, classification calibration

### Topology
- Boundary consistency, connectivity, opening alignment, room adjacency

### Uncertainty
- Calibration error, coverage of confidence intervals, error vs predicted uncertainty

## Reporting rule
Never report one overall accuracy number without explaining its components and evidence basis. Separate:
- Unit success (synthetic integration)
- Real-photo success (pipeline ran on real images)
- Physical-ground-truth success (validated against tape-measured dimensions)

Until `datasets/real_room/` exists with a complete ground_truth.json, every metric from a real-photo run is `not available` for physical accuracy.

## Acceptance gate
A physical-ground-truth benchmark passes only when:
1. All supplied measurements have recorded uncertainty,
2. The reconstruction's scale basis is a measured camera baseline (not a prior),
3. Dimensional error is reported per dimension with units,
4. No claim is labelled "physical accuracy" unless validated against item 1–3.
