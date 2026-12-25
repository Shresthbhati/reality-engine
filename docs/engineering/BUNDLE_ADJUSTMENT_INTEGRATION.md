# Bundle adjustment integration contract

Status: canonical implementation lives in `engine/core/bundle_adjustment.py` (S5-25). This document is the
seam contract for `perception`, `reconstruction`, and the pipeline stage. It is not a plan: it says what the
one implementation accepts, returns, and refuses, and who adapts at which boundary.

## One implementation, three seams

| Layer | Module | Role |
|---|---|---|
| Canonical | `engine.core.bundle_adjustment` | the only BA solver (`build_bundle_problem`, `run_bundle_adjustment`) |
| Perception adapter | `perception.bundle_adjustment` | converts perception types to core types and back (same result fields) |
| Reconstruction adapter | `reconstruction.sfm.core_pipeline.BundleAdjustmentOptimizer` | converts COLMAP-style cameras/points/observations, used by `reconstruction.backend.python_backend` |

No second solver may be introduced. `engine.core` is the only layer both sides may import; the adapters
must never import each other.

## Inputs

`run_bundle_adjustment(cameras, points, observations, *, gauge_camera_id=None, loss="cauchy", f_scale=1.0,
max_nfev=100, inlier_px=4.0, min_parallax_deg=0.5, cov_max_params=800)`

- `cameras: Mapping[str, CoreCameraParams]` -- `camera_id`, `PinholeIntrinsics`, `R` (3x3 world->camera), `t` (3,).
- `points: Mapping[str, CorePoint3D]` -- `point_id`, world position (3,).
- `observations: Sequence[CoreCameraObservation]` -- `camera_id`, `point_id`, pixel `u`, `v`, `sigma_px`.

### Camera model and intrinsics
`PinholeIntrinsics(fx, fy, cx, cy, width, height, k1, k2, p1, p2, k3)` is the full Brown-Conrady model, field for
field the `world_ir.camera.CameraIntrinsics` shape (adapters convert by attribute; `engine.core` never imports
`world_ir`). Width/height are the resolution the intrinsics are scaled for -- applying them at another
resolution is the caller's programming error. Non-finite values, non-positive focal lengths or dimensions raise
`BundleAdjustmentError` at construction.

### Coordinate frame and scale state
Camera pose is **world->camera**: `x_cam = R @ X_world + t`, centre `C = -R^T t`. The gauge camera's world
frame defines the coordinate system; its pose is fixed and is reported (never assumed). Scale is fixed by an
anchor baseline (gauge centre to nearest optimisable centre) held with a tight prior and then an exact
post-hoc similarity normalisation. The resulting unit is whatever the initial geometry carried: **model units,
never metres unless the input was metric**. BA does not change the world's `scale_state` and makes no metric
or survey-accuracy claim.

## Outlier handling
Residuals are pixels divided by `sigma_px`; the robust loss (Cauchy default, `f_scale`) applies in those
normalised units. `inlier_px` is the stated threshold used to count inliers/outliers in the outcome. Points
with fewer than two observing cameras or near-zero parallax (`min_parallax_deg`) are excluded as unobservable
and listed; observations whose point starts behind a camera are excluded and counted; a refined point behind
any kept observing camera refuses the whole result.

## Output validation (`BundleAdjustmentOutcome`)
`status` is one of `optimised | failed | refused | unavailable`. Always present: per-camera and per-point
estimates (with covariance or `None`), per-observation final reprojection error, initial vs final median/RMSE
in pixels, inlier/outlier counts at `inlier_px`, gauge record, components, unobservable cameras/points,
cheirality counts, parallax exclusions, `cov_status`, and `refusal_reasons`. Only the largest connected
component is optimised; everything else is returned at initial values and named unobservable.

Consumers must treat `status != "optimised"` as **no refinement**: keep the initial geometry and record the
reason. They must never read improved numbers out of a refused outcome.

## Failure behavior
Refusal (never a silent best effort) when: no cameras/points/observations; coincident camera centres (scale
and translation unobservable); gauge camera unknown; non-finite inputs; a refined point behind a kept camera.
Adapters map refusals to their own contract: `python_backend` records `bundle_adjustment` status and keeps the
pre-BA geometry (the COLMAP path is untouched).

## Coordination
The agent channel between OpenCode, FreeBuff and Claude is manual: this contract is written by OpenCode from
the code, and any change to the core types or the refusal semantics must be agreed with the reconstruction
owner before it lands.
