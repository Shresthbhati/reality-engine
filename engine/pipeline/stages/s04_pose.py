"""P107 stage `pose`: backend run + WorldArbiter selection, via ``vertical_slice.run_pose``.

Inputs in ``ctx.state``: ``evidence_items`` (sequence of EvidenceItem) and ``vertical_slice_options``
(VerticalSliceOptions). Output: ``ctx.state["pose"]`` (PoseOutcome). A refused/failed reconstruction raises
VerticalSliceError, which the runner records as ``failed``; a partial registration is reported ``degraded``.
Camera intrinsics are validated via :func:`engine.multiengine.camera_calibration.validate_camera_intrinsics`
and pose consistency via :func:`engine.multiengine.camera_pose_consistency.validate_camera_poses`; warnings
from either are recorded but never fail the stage.
"""
from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timezone

from engine.pipeline.stages.base import StageContext, StageResult, StageSpec


def _no_lap(name: str) -> None:
    return None


def committed_intrinsics(session, size: tuple[int, int]):
    """(fx, fy, cx, cy) from a world's committed sparse model, only when every camera in it agrees (1%), is a pinhole-like
    (non-fisheye) model and has the images' real size. Else None. Lives here so apps.api need not import reconstruction."""
    if session is None:
        return None
    manifest = session.committed_manifest()
    if not manifest or not manifest.get("model_dir"):
        return None
    from reconstruction.colmap_intrinsics import agreed_intrinsics, read_colmap_cameras

    return agreed_intrinsics(read_colmap_cameras(session.current / str(manifest["model_dir"])), size)


def adopt_solved_intrinsics(ctx: StageContext, pose) -> dict | None:
    """No trusted or earlier intrinsics (EXIF stripped, first job of a world): use the focal length COLMAP just
    estimated for THIS run, so depth and perception stop skipping for want of a camera model.

    Only when every camera agrees, is pinhole-like and has the images' real size (reconstruction.colmap_intrinsics).
    Trust is ``estimated`` (COLMAP is not pinned to it, distortion is ignored). Returns the record, else None."""
    opts = ctx.state["vertical_slice_options"]
    session = getattr(pose.backend, "session", None)
    if opts.intrinsics is not None or session is None:
        return None
    from reconstruction.colmap_intrinsics import median_intrinsics, read_colmap_cameras

    found = median_intrinsics(read_colmap_cameras(session.staging / "sparse" / "0"), tuple(opts.image_size))
    if found is None:
        return None
    est, spread = found
    ctx.state["vertical_slice_options"] = dataclasses.replace(
        opts, intrinsics=tuple(float(v) for v in est), intrinsics_trust="estimated")
    return {"fx": est[0], "fy": est[1], "cx": est[2], "cy": est[3], "focal_spread": round(spread, 4),
            "source": "colmap_estimated_this_run", "trust": "estimated"}


class Pose:
    spec = StageSpec(name="pose", version="1", resource_class="gpu", required=True)

    def run(self, ctx: StageContext) -> StageResult:
        from engine.pipeline.vertical_slice import run_pose

        ctx.check_cancel()  # before COLMAP / registration
        started = datetime.now(timezone.utc)
        lap = ctx.state.get("lap", _no_lap)   # the ladder driver supplies the per-stage timing hook (stage_timings_s)
        pose = run_pose(ctx.state["evidence_items"], ctx.state["vertical_slice_options"], lap=lap, lap_validation=lap)
        ctx.check_cancel()  # abandoned during the backend run: do not publish the pose or adopt intrinsics
        ctx.state["pose"] = pose
        result = pose.result
        adopted = adopt_solved_intrinsics(ctx, pose)
        warnings = []
        if adopted is not None:
            warnings.append("no trusted intrinsics: using the focal length COLMAP estimated for this run "
                            f"(fx={adopted['fx']:.1f}px, trust=estimated)")
        if result.registration_status != "success":
            warnings.append(f"registration_status={result.registration_status!r}: {len(result.camera_poses)}/"
                            f"{len(pose.evidence_items)} cameras registered")

        # Camera calibration validation (A1): validate intrinsics after COLMAP reconstruction
        from engine.multiengine.camera_calibration import validate_camera_intrinsics
        opts = ctx.state["vertical_slice_options"]  # after adoption
        k, size = getattr(opts, "intrinsics", None), getattr(opts, "image_size", None)
        try:
            # no intrinsics at all is not "invalid intrinsics": nothing to validate
            cal = validate_camera_intrinsics(dict(zip(("fx", "fy", "cx", "cy", "width", "height"),
                                                      (*k, *size)))) if k and size else None
            if cal and cal.issues:
                for issue in cal.issues:
                    warnings.append(f"calibration: {issue}")
        except ValueError as exc:
            warnings.append(f"calibration: invalid camera intrinsics ({exc})")

        # Camera pose consistency validation (A1): validate poses from the reconstruction result
        from engine.multiengine.camera_pose_consistency import validate_camera_poses
        try:
            cal_res = validate_camera_poses(result.camera_poses)  # reads .evidence_id/.position/.rotation
            if cal_res.issues:
                for issue in cal_res.issues:
                    warnings.append(f"pose: {issue}")
            if cal_res.consistency_score < 1.0:
                warnings.append(f"pose consistency score {cal_res.consistency_score:.3f} < 1.0")
        except ValueError as exc:
            warnings.append(f"pose consistency: {exc}")

        return StageResult(
            name=self.spec.name, status="degraded" if warnings else "succeeded", inputs_hash="",
            outputs={"intrinsics_adopted": json.dumps(adopted, sort_keys=True)} if adopted else {},
            metrics={"cameras_registered": float(len(result.camera_poses)),
                     "cameras_input": float(len(pose.evidence_items)), "points": float(len(result.points))},
            warnings=warnings, error=None, started_at=started, ended_at=datetime.now(timezone.utc),
            peak_rss_mb=None,
        )