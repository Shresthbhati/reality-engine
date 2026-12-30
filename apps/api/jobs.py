"""Durable job execution for the application API.

Jobs are database-backed and processed by a worker loop. Handlers invoke
the existing Reality Engine computational services — no computation is
duplicated here. Progress is reported only where the backend actually
measures it (stage names, never invented percentages).
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import inspect
import logging
import os
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.models import (
    ActivityEvent,
    Evidence,
    EvidenceDecision,
    Job,
    JobLog,
    Session,
    World,
    new_id,
    utcnow,
)
from engine.hardware import model_gate
from engine.pipeline import world_delta
from engine.pipeline.dense_gate import dense_auto_enabled
from engine.pipeline.open_vocab_furniture import (
    attach_curved_features,
    attach_furniture_fits,
    combined_furniture_detector,
    unload_open_vocab_furniture,
)
from engine.pipeline.progressive import (
    EvidenceInput,
    InsufficientEvidence,
    run_progressive,
)
from engine.pipeline.single_image_furniture import (
    maskrcnn_furniture_detector,
    unload_furniture_model,
)
from engine.pipeline.single_image_layout import make_layout_analyzer
from evidence.image_check import ImageFacts, inspect_image
from evidence.session import EvidenceItem, EvidenceKind
from reconstruction.colmap_session import ColmapSession
from reconstruction.proc import (
    discard_job,
    get_dead_worker_jobs,
    is_worker_alive,  # used by queue_diagnostics (apps.api must not import reconstruction there)
    recover_orphaned_jobs,
    register_worker,
    set_current_job,
    terminate_job_procs,
    unregister_worker,
)

log = logging.getLogger("reality.api.jobs")

WORKER_ID = f"worker-{os.environ.get('REALITY_WORKER_NAME', uuid.uuid4().hex[:8])}"

INGEST_EVIDENCE = "INGEST_EVIDENCE"
PROCESS_EVIDENCE = "PROCESS_EVIDENCE"
RECONSTRUCT_SESSION = "RECONSTRUCT_SESSION"
REGISTER_SESSIONS = "REGISTER_SESSIONS"
COMPILE_WORLD = "COMPILE_WORLD"
RUN_ANALYSIS = "RUN_ANALYSIS"
GENERATE_REPORT = "GENERATE_REPORT"
EXPORT_ARTIFACT = "EXPORT_ARTIFACT"

# Canonical job lifecycle: queued -> running -> {succeeded | partial |
# failed | cancelled}. SUCCEEDED is gated (output exists, validates,
# persists, provenance present) -- a timeout, crash, or degraded run
# can never become SUCCEEDED. PARTIAL means a version was adopted but
# the run was degraded (partial registration, skipped evidence, failed
# optional stages); the degradation reasons ride on the payload.
JOB_QUEUED = "queued"
JOB_RUNNING = "running"
JOB_PARTIAL = "partial"
JOB_SUCCEEDED = "succeeded"
JOB_FAILED = "failed"
JOB_CANCELLED = "cancelled"

TERMINAL_STATES = frozenset({JOB_PARTIAL, JOB_SUCCEEDED, JOB_FAILED, JOB_CANCELLED})
TERMINAL_STAGE: dict[str, str] = {
    JOB_SUCCEEDED: "done",                 # the documented vocabulary (STUDIO_CONSUMER_UX_PLAN B-01): done | done_with_warnings
    JOB_PARTIAL: "done_with_warnings",     # | failed | cancelled; a settled job never reports a non-terminal stage
    JOB_FAILED: "failed",
    JOB_CANCELLED: "cancelled",
}


class _JobCancelled(RuntimeError):
    """Operator requested cancellation; the job stops at a stage boundary
    instead of running to completion."""


async def _throw_if_cancelled(db: AsyncSession, job: Job) -> None:
    """Stage-boundary cancellation point. Refreshes only the flag so no
    uncommitted handler state is disturbed.

    Cancellation windows and their invariants:
      before claim (queued) ......... CANCELLED immediately, never runs
      after claim, before work ...... CANCELLED at the next boundary
      during reconstruction ......... CANCELLED at the pre-commit boundary
      during WorldStore write ....... no check inside the write; surfaces
                                      at the post-commit check below
      during DB mirror .............. same: post-commit check
      after HEAD adoption ........... version STANDS (durable work is not
                                      un-written); job grades CANCELLED
                                      with adopted_before_cancel recorded
    Core invariant: once a version is adopted, cancellation cannot erase
    or roll it back -- it only changes how the job itself is graded.
    """
    await db.refresh(job, attribute_names=["cancel_requested"])
    if job.cancel_requested:
        raise _JobCancelled(f"job {job.id} cancelled by operator")


def validation_failure_detail(report) -> str:
    """Concise, actionable reason a world commit was blocked by validation.

    Only ERROR issues are reported: warnings describe conditions that were
    tolerated, so including them would mislead an operator into believing a
    warning caused the block. This is the diagnostic surfaced to the job
    status when validation refuses a commit.
    """
    from world_ir.validation import ValidationSeverity

    errors = [i for i in report.issues if i.severity is ValidationSeverity.ERROR]
    if not errors:
        return "world validation: blocked with no error detail"
    head = f"world validation blocked by {len(errors)} error(s):"
    return " ".join([head, *(f"{i.code}: {i.message}" for i in errors)])


def _assert_reconstruction_traced(world) -> None:
    """Fail persistence when a RECONSTRUCTED entity lacks its build
    trace. Procedural/generated entities are out of scope (they trace
    to their generator, not a capture)."""
    from provenance import Provenance as _Provenance

    untraced = sorted(
        eid for eid, entity in world.entities.items()
        if entity.provenance is _Provenance.RECONSTRUCTED
        and not isinstance((entity.custom_properties or {}).get("reconstruction"), dict)
    )
    if untraced:
        raise RuntimeError(
            f"reconstruction produced {len(untraced)} untraced entity(ies) "
            f"(e.g. {untraced[0]}); refusing to persist without provenance"
        )


#: Diagnostic finding types that mean the reconstruction itself is untrustworthy (see _stage_facts_degraded).
_INTEGRITY_FINDINGS = frozenset({"WEAKLY_BRIDGED_GROUP", "NON_FINITE_GEOMETRY", "DANGLING_OBSERVATION", "UNKNOWN_CAMERA"})


def _stage_facts_degraded(stage_facts: dict) -> list[str]:
    """Optional-stage outcomes that are neither clean runs nor honest
    config-skips: evidence of degradation for PARTIAL grading."""
    degraded = []
    for stage in ("depth", "perception", "mesh", "dense_mvs"):
        facts = stage_facts.get(stage)
        if isinstance(facts, dict):
            status = facts.get("status")
            # "disabled" (stage not attempted) and a dense candidate judged "rejected"/"equivalent" are honest
            # decisions about an optional stage, not damage -- grading them degraded made every normal run "partial"
            if status is not None and status not in ("ran", "skipped", "disabled", "rejected", "equivalent"):
                degraded.append(f"{stage} stage status {status!r}")
    # Diagnostics never fail a build, but a build whose diagnostics are missing is not a clean result, and neither is
    # one carrying a finding that says the model itself cannot be trusted. Only INTEGRITY findings degrade the job:
    # a camera group whose placement is unverified (it was measured 104-129 deg wrong on real data), non-finite
    # numbers, and dangling or unknown camera references. A thinly supported single camera is reported but does not
    # change the grade -- that has always graded as before, and unregistered photographs already make a run partial.
    # None = single-image fallback (no multi-view model to analyse), which is partial by construction anyway.
    diag = stage_facts.get("reconstruction_diagnostics")
    if isinstance(diag, dict):
        if "error" in diag:
            degraded.append(f"reconstruction diagnostics unavailable ({diag['error']})")
        else:
            integrity = [d["type"] for d in diag.get("diagnostics", [])
                         if d.get("severity") == "error" and d.get("type") in _INTEGRITY_FINDINGS]
            if integrity:
                degraded.append(f"{len(integrity)} reconstruction integrity finding(s) (e.g. {integrity[0]})")
    return degraded


async def _head_report(db: AsyncSession, world: World) -> dict:
    """Report of the world's current version ({} when none): carries the
    evidence ids the current model was built from, so a refinement can tell
    which images are new."""
    if not world.current_version_id:
        return {}
    from apps.api import worldstore_service

    return await worldstore_service.nearest_report(db, world.current_version_id)


def _record_registration(evidence_rows, job_id: str, registered: set, adopted: bool) -> None:
    """Per-photo registration history on the Evidence row: attempts, current state
    (registered | waiting), whether it EVER registered, and the last attempts."""
    for ev in evidence_rows:
        meta = dict(ev.metadata_json or {})
        reg = dict(meta.get("registration") or {})
        hist = list(reg.get("history") or [])
        is_reg = ev.id in registered
        hist.append({"job": job_id, "registered": is_reg, "adopted": adopted})
        reg.update(
            attempts=int(reg.get("attempts", 0)) + 1,
            state="registered" if is_reg else "waiting",
            ever_registered=bool(reg.get("ever_registered")) or is_reg,
            history=hist[-20:],
        )
        meta["registration"] = reg
        ev.metadata_json = meta


async def _contributing_session_ids(db: AsyncSession, world_id: str, trigger_session_id: str) -> list[str]:
    res = await db.execute(select(Session.id).where(Session.world_id == world_id))
    ids = sorted(set(res.scalars().all()) | {trigger_session_id})
    return ids


def _stamp_reconstruction_provenance(world, *, session_id: str, backend: str | None,
                                     options, images_ingested: int,
                                     extra: dict | None = None) -> None:
    """Stamp every reconstructed entity with its build provenance
    (session, backend, pipeline configuration). setdefault: never
    overwrite an existing stamp, so retries stay idempotent. Stored in
    custom_properties -- the schema's designated extension slot -- so it
    survives WorldIR serialization, WorldStore persistence, and reload."""
    stamp = {
        "session_id": session_id,
        "backend": backend,
        "seed": getattr(options, "seed", None),
        "depth_model": getattr(options, "depth_model", None),
        "perception_model": getattr(options, "perception_model", None),
        "mesh_enabled": getattr(options, "mesh_enabled", None),
        "detail_enabled": getattr(options, "detail_enabled", None),
        "images_ingested": images_ingested,
        **(extra or {}),
    }
    for entity in world.entities.values():
        props = getattr(entity, "custom_properties", None)
        if isinstance(props, dict):
            props.setdefault("reconstruction", dict(stamp))

# Evidence kind mapping for EvidenceItem conversion
mapping = {
    "PHOTO": "PHOTO",
    "VIDEO": "VIDEO",
    "POINT_CLOUD": "POINT_CLOUD",
    "GNSS": "GNSS",
    "IMU": "IMU",
    "SENSOR_LOG": "SENSOR_LOG",
    "DATASET": "DATASET",
}



def _carry_entity_identity(world_ir, prog, cand_snap, delta, conflicts, head_report, artifact_store):
    """Entities that ARE the same physical surface as in the previous version keep their previous id, so a
    diff reports MODIFIED instead of REMOVED + ADDED. Identity comes only from measured spatial continuity
    (one-to-one preserved/refined, same type); splits/merges/ambiguities keep their own ids and record
    lineage. Applied to a copy and re-validated: if anything is off the candidate is used unchanged.
    Returns (world, snapshot, info) with the relation/conflict references remapped to the carried ids."""
    import copy

    from world_ir.entity_reid import carry_identity
    from world_ir.validation import validate_world_ir

    rels = ((delta.get("entities") or {}).get("relations")) or []
    prev_entities = head_report.get("entities") or []
    if not rels or not prev_entities:
        return world_ir, cand_snap, None
    try:
        trial = copy.deepcopy(world_ir)
        prev_map = {e["id"]: e.get("name") for e in prev_entities if isinstance(e, dict) and "id" in e}
        out = carry_identity(prev_map or {e["id"] for e in prev_entities}, rels, trial)
        if not (out["carried"] or out["lineage"]) or not validate_world_ir(trial).is_valid():
            return world_ir, cand_snap, {"carried": 0, "lineage": [], "note": "no identity carried"}
    except Exception as exc:  # noqa: BLE001 -- identity is an enhancement; the candidate stands as it is
        return world_ir, cand_snap, {"carried": 0, "lineage": [], "error": f"{type(exc).__name__}: {exc}"[:200]}
    carried = out["carried"]
    for r in rels:
        r["cand"] = [carried.get(c, c) for c in r.get("cand", [])]
    for c in conflicts:
        for h in c.get("hypotheses") or []:
            if h.get("entity") in carried:
                h["entity"] = carried[h["entity"]]
    snap = world_delta.snapshot(
        registered_ids=prog.registered_ids, input_ids=prog.input_ids, level=prog.level,
        model_state=prog.model_state, points=len(prog.points), camera_poses=prog.camera_poses,
        world=trial, artifact_store=artifact_store)
    return trial, snap, {"carried": len(carried), "ids": carried, "lineage": out["lineage"]}

def _dense_quality_options() -> dict:
    """Dense cost tier for the product path. The dense cloud is a display layer (room structure is found on the sparse
    model), so the default is the fast tier: 800 px, 4 source views, photometric only. Measured on 18 living-room
    photos (RTX 4050): full defaults 485 s / 61k points; 960px+geometric 168 s / 14k; this tier 53 s / 7.6k.
    ``REALITY_DENSE_QUALITY=full`` keeps COLMAP's own defaults (full resolution, up to 20 sources, geometric)."""
    if os.environ.get("REALITY_DENSE_QUALITY", "").strip().lower() == "full":
        return {}
    return {"dense_max_image_size": 800, "dense_num_src_images": 4, "dense_geom_consistency": False}


def _colmap_estimated_intrinsics(session: ColmapSession | None, size: tuple[int, int]):
    """(fx, fy, cx, cy) from the world's committed sparse model, only when every camera in it agrees (1%), is a
    pinhole-like (non-fisheye) model and has the images' real size. Else None. (The first job of a world has no
    committed model; the pose stage then adopts the model it just solved: engine/pipeline/stages/s04_pose.py.)"""
    from engine.pipeline.stages.s04_pose import committed_intrinsics

    return committed_intrinsics(session, size)


def _evidence_intrinsics(record: dict | None, session: ColmapSession | None) -> dict:
    """The intrinsics record the evidence stage may use. ``record`` was built BEFORE the solve, so a first job on photographs without
    EXIF has none even though COLMAP has just estimated them. Fall back to the committed model, then to the run's staging model; both
    only when every camera agrees (``agreed_intrinsics`` / ``median_intrinsics``). Trust stays ``estimated``; nothing is invented."""
    rec = dict(record or {})
    size = rec.get("image_size")
    if rec.get("intrinsics") or not size or session is None:
        return rec
    est, source = None, "colmap_estimated_this_run"
    try:
        est = _colmap_estimated_intrinsics(session, tuple(size))
        if est is None:
            from engine.multiengine.api_facade import median_intrinsics, read_colmap_cameras

            found = median_intrinsics(read_colmap_cameras(session.staging / "sparse" / "0"), tuple(size))
            est = None if found is None else found[0]
    except Exception:  # noqa: BLE001 -- an unreadable model means no intrinsics, which the stage then reports
        est = None
    if est is None:
        return rec
    rec["intrinsics"] = {"fx": est[0], "fy": est[1], "cx": est[2], "cy": est[3], "source": source, "trust": "estimated",
                         "caveat": "estimated by COLMAP in this job (distortion ignored)"}
    return rec


def _evidence_observations(session: ColmapSession | None, poses, idmap: dict) -> tuple[dict, dict]:
    """``({source path: {xy, xyz}}, facts)``: each registered image's own keypoint observations, re-expressed in the job's frame by a
    similarity recovered (and residual-checked) from the camera centres. ``({}, facts-with-reason)`` when the model is unreadable or
    the frames cannot be reconciled; the lift stage then falls back to its occlusion-unaware reference and says so."""
    from engine.multiengine.api_facade import observations_in_job_frame, read_model

    if session is None:
        return {}, {"status": "refused", "reason": "no COLMAP session"}
    model = {}
    for rel in ("staging", "current"):  # the run's own model first (it is what the cameras came from)
        model = read_model(Path(getattr(session, rel)) / "sparse" / "0")
        if model:
            break
    if not model:
        return {}, {"status": "refused", "reason": "COLMAP model unreadable (or pycolmap unavailable)"}
    by_stem = observations_in_job_frame(model, {p[0]: p[1] for p in poses})
    obs, facts = by_stem
    return {str(idmap[k]): v for k, v in obs.items() if k in idmap}, facts


def _declared_focal_px(declared: dict, size: tuple[int, int]) -> float | None:
    """Focal length in pixels from an operator declaration ({focal_length_35mm} | {hfov_deg} | {focal_px}), else None."""
    import math

    if declared.get("focal_length_35mm"):
        return float(declared["focal_length_35mm"]) * math.hypot(*size) / 43.267
    if declared.get("hfov_deg"):
        return (size[0] / 2.0) / math.tan(math.radians(float(declared["hfov_deg"])) / 2.0)
    if declared.get("focal_px"):
        return float(declared["focal_px"])
    return None


def _intrinsics_options(facts_list, colmap_session: ColmapSession | None = None,
                        declared: dict | None = None) -> tuple[dict, dict]:
    """Pipeline-option kwargs (image_size, intrinsics) built ONLY from real sources, plus an honest record.

    image_size: the decoded size of the geometry-eligible photographs (the most common size).
    intrinsics, in priority order, never invented:
      0. the camera the OPERATOR declared for this world (POST /api/worlds/{id}/camera) -- for photographs whose
         EXIF was stripped (messaging apps, exports). Needs every photograph to share one size;
      1. EXIF 35mm-equivalent focal length -> fx=fy=f35*diag_px/43.267, principal point assumed at the centre
         (needs every photograph to agree on size and focal);
      2. the intrinsics COLMAP estimated for this world's previous sparse model;
      3. otherwise left unset -- depth/perception/meshing keep skipping with their explicit reason.
    Both are trust "estimated" (centre principal point / earlier solve), so COLMAP is not pinned to them."""
    from collections import Counter

    eligible = [f for f in facts_list if f.geometry_eligible and f.width > 0 and f.height > 0]
    if not eligible:
        return {}, {"image_size": None, "intrinsics": None,
                    "note": "no decoded photographs: image size and intrinsics unset"}
    sizes = Counter((f.width, f.height) for f in eligible)
    size = sizes.most_common(1)[0][0]
    record: dict = {"image_size": list(size), "intrinsics": None}
    if len(sizes) > 1:
        record["mixed_image_sizes"] = {f"{w}x{h}": n for (w, h), n in sizes.items()}
    kwargs: dict = {"image_size": size}
    if len(sizes) == 1:
        focals = {f.exif.get("focal_length_35mm") for f in eligible}
        f35 = next(iter(focals)) if len(focals) == 1 else None
        found = None
        dfpx = _declared_focal_px(declared, size) if declared else None
        if dfpx:
            found = ((dfpx, dfpx, size[0] / 2.0, size[1] / 2.0), "operator_declared_camera",
                     "declared by the operator (EXIF absent or overridden); principal point assumed at image centre")
        elif f35 and f35 > 0:
            fpx = f35 * (size[0] ** 2 + size[1] ** 2) ** 0.5 / 43.267
            found = ((fpx, fpx, size[0] / 2.0, size[1] / 2.0), "exif_focal_length_35mm",
                     "principal point assumed at image centre")
        else:
            est = _colmap_estimated_intrinsics(colmap_session, size)
            if est is not None:
                found = (est, "colmap_estimated_previous_sparse_model", "estimated by COLMAP for this world's earlier solve")
        if found is not None:
            kwargs["intrinsics"] = tuple(float(v) for v in found[0])
            kwargs["intrinsics_trust"] = "estimated"
            record["intrinsics"] = {"fx": found[0][0], "fy": found[0][1], "cx": found[0][2], "cy": found[0][3],
                                    "source": found[1], "trust": "estimated", "caveat": found[2]}
    if record["intrinsics"] is None:
        record["note"] = "no EXIF focal length or earlier COLMAP intrinsics: intrinsics unset, dependent stages skip"
    return kwargs, record


def _dense_cpu_options(payload) -> dict:
    """VerticalSliceOptions kwargs from the opt-in CPU plane-sweep request on a job payload ({} = current behaviour)."""
    cfg = (payload or {}).get("dense_cpu") if isinstance(payload, dict) else None
    if not isinstance(cfg, dict) or not cfg.get("enabled"):
        return {}
    return {"plane_sweep_enabled": True,
            **{f"plane_sweep_{k}": int(cfg[k]) for k in ("max_views", "stride", "planes") if cfg.get(k) is not None}}


def enqueue_job(
    db: AsyncSession,
    job_type: str,
    entity_type: str,
    entity_id: str,
    payload: dict | None = None,
    priority: int = 0,
    team_id: str | None = None,
) -> Job:
    job = Job(
        id=f"job_{uuid.uuid4().hex[:12]}",
        team_id=team_id,
        type=job_type,
        entity_type=entity_type,
        entity_id=entity_id,
        payload=payload or {},
        priority=priority,
    )
    # Pre-execution validation via job_pipeline_contract (recorded, never blocks enqueue).
    try:
        from apps.api.job_pipeline_contract import validate_job_for_pipeline

        from engine.pipeline.stages import (
            s01_evidence, s02_quality, s03_reconstruct, s04_pose, s05_scale,
            s06_depth, s07_dense, s08_mesh, s09_perception, s10_detail,
            s10_finalize, s10_layout, s11_compile_validate, s12_quality_report,
            s13_changeset, s14_spatial_global,
        )
        _stage_modules = [s01_evidence, s02_quality, s03_reconstruct, s04_pose,
                          s05_scale, s06_depth, s07_dense, s08_mesh,
                          s09_perception, s10_detail, s10_finalize, s10_layout,
                          s11_compile_validate, s12_quality_report, s13_changeset,
                          s14_spatial_global]
        _specs = []
        for mod in _stage_modules:
            for attr_name in dir(mod):
                attr = getattr(mod, attr_name, None)
                if isinstance(attr, type) and hasattr(attr, 'spec'):
                    _specs.append(attr.spec)
                    break
        _report = validate_job_for_pipeline(
            job_type=job_type,
            job_id=job.id,
            evidence_inputs=[],
            stages=_specs,
        )
        job.payload = {**(job.payload or {}), "_pipeline_validation": _report.to_dict()}
    except Exception:  # noqa: BLE001 -- validation must never block enqueue
        pass
    db.add(job)
    db.add(
        JobLog(
            id=new_id("log"),
            job_id=job.id,
            stage="queued",
            level="INFO",
            message=f"Job {job.id} queued ({job_type} on {entity_type}:{entity_id})",
            context_json={"priority": priority, "team_id": team_id},
        )
    )
    return job


from engine.pipeline.facade import (  # noqa: E402
    capture_readiness,  # noqa: E402  (module re-exported by the facade: apps.api must not import reconstruction)
)
from reconstruction.scene_identity import capture_quality  # noqa: E402


def _layout_shell(prog) -> dict | None:
    """{"chosen": photo name} when the room shell came from one photograph's learned layout (see progressive.py)."""
    boot = (prog.stage_facts or {}).get("bootstrap") or {}
    if not (boot.get("layout") or {}).get("used"):
        return None
    fusion = (boot.get("layout") or {}).get("fusion") or {}
    for a in prog.attempts:
        if a.get("level") == 0 and a.get("outcome") == "succeeded" and "best-supported" in str(a.get("detail")):
            import re

            m = re.search(r"\(([^)]+)\)", a["detail"])
            return {"chosen": m.group(1) if m else "one photo", "photos_used": fusion.get("photos_used", 1), "refused": fusion.get("refused") or {}}
    return {"chosen": "one photo", "photos_used": fusion.get("photos_used", 1), "refused": fusion.get("refused") or {}}


def _structure_points(world_ir) -> list:
    """The room-defining corners for the viewer; a failure here must never fail the job."""
    try:
        from reconstruction.structure_points import structure_points
        return structure_points(world_ir)
    except Exception as exc:  # noqa: BLE001
        log.warning("structure_points failed: %s: %s", type(exc).__name__, exc)
        return []


def _drop_exact_duplicates(resolved):
    """Byte-identical photos add no geometry and make COLMAP match a picture with its own copy (zero baseline),
    which degrades registration. Keep the first of each checksum; report the rest."""
    seen, kept, dropped = {}, [], []
    for ev, path in resolved:
        first = seen.get(ev.checksum) if ev.checksum else None
        if first is None:
            if ev.checksum:
                seen[ev.checksum] = ev.id
            kept.append((ev, path))
        else:
            dropped.append({"evidence_id": ev.id, "reason": f"byte-identical duplicate of {first}"})
    return kept, dropped


def _file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


async def _run_process_evidence(db: AsyncSession, job: Job) -> str:
    """Verify + register an evidence artifact. Real work only: artifact
    resolution and checksum verification, recorded honestly in metadata.
    Returns the terminal outcome for process_next_job's grading."""
    await _throw_if_cancelled(db, job)
    evidence = await db.get(Evidence, job.entity_id)
    if evidence is None:
        raise RuntimeError(f"Evidence {job.entity_id} not found")
    if job.team_id is not None and evidence.team_id is not None and job.team_id != evidence.team_id:
        raise RuntimeError(
            f"Cross-tenant evidence access refused: job team {job.team_id!r} != evidence team {evidence.team_id!r}"
        )
    job.stage = "verifying_artifact"
    evidence.processing_state = "processing"
    await db.commit()

    from apps.api.storage import resolve_artifact

    if not evidence.artifact_uri:
        raise RuntimeError("Evidence has no stored artifact")
    path = resolve_artifact(evidence.artifact_uri)
    if path is None:
        raise RuntimeError(f"Artifact missing from store: {evidence.artifact_uri}")

    digest = await asyncio.to_thread(_file_sha256, path)
    if evidence.checksum and digest != evidence.checksum:
        raise RuntimeError("Checksum mismatch between evidence record and stored artifact")

    job.stage = "registering"
    metadata = dict(evidence.metadata_json or {})
    metadata["verified"] = True
    metadata["verified_at"] = datetime.now(timezone.utc).isoformat()
    evidence.metadata_json = metadata
    evidence.processing_state = "processed"
    evidence.processed_at = utcnow()
    await db.commit()
    return "succeeded"


def _may_be_same_place(group, primary, grouping) -> bool:
    """True if a link between the groups falls short of proof but beats every wrong pair measured (at most
    ``uncertain_inliers``, SCENE_IDENTITY.md). Such photographs are left to COLMAP's own verification."""
    limits = grouping.thresholds
    return any(e["inliers"] > limits.uncertain_inliers and e["inlier_ratio"] >= limits.min_inlier_ratio
               and ((e["a"] in group.members and e["b"] in primary.members)
                    or (e["b"] in group.members and e["a"] in primary.members)) for e in grouping.uncertain_links)


def _scene_gate(world_id: str, eval_inputs, sessions_of: dict) -> dict:
    """Group this world's photographs by verified correspondence (reconstruction.scene_identity).

    Returns the grouping facts plus ``excluded`` {evidence_id: reason} for photographs of OTHER verified scene
    groups. The world keeps its established group (stable id) when it is still present, else the largest. Images
    with no verified link are NOT excluded here -- COLMAP's own verification decides them. If the gate itself
    cannot run (no OpenCV, unreadable image) that is recorded as ``state: unavailable`` and nothing is excluded.
    """
    from apps.api import worldstore_service
    from reconstruction.scene_identity import SceneRegistry, group_images, make_pair_verifier

    verifier = None
    try:
        ids = [ei.item.id for ei in eval_inputs if ei.facts.geometry_eligible]
        paths = {ei.item.id: ei.path for ei in eval_inputs}
        verifier = make_pair_verifier(paths, matcher_name="sift")  # FX02: needs no weights
        grouping = group_images(ids, verifier, declared_sessions=sessions_of)
        registry = SceneRegistry(worldstore_service.worldstore_root() / "scene-groups")
        groups = registry.record_grouping(world_id, grouping)
        last = registry.load(world_id).get("last_valid")
        primary = next((g for g in groups if last and g.group_id == last["group_id"]), groups[0] if groups else None)
        excluded = {m: (f"belongs to a different scene group ({g.group_id}); no verified correspondence links it "
                        f"to this world's scene ({primary.group_id})")
                    for g in groups if g is not primary and not _may_be_same_place(g, primary, grouping)
                    for m in g.members}
        return {"state": "ok", "primary_group_id": primary.group_id if primary else None,
                "groups": [{"group_id": g.group_id, "members": g.members} for g in groups],
                "unlinked": grouping.unlinked, "uncertain_links": grouping.uncertain_links,
                "declared_conflicts": grouping.declared_conflicts, "verified_pairs": grouping.verified_pairs,
                "matcher_name": getattr(verifier, "matcher_name", None),
                "excluded": excluded}
    except Exception as exc:  # noqa: BLE001 -- the gate is advisory infrastructure; its failure is recorded, not hidden
        log.warning("scene gate unavailable for world %s: %s", world_id, exc)
        return {"state": "unavailable", "error": f"{type(exc).__name__}: {exc}", "excluded": {},
                "matcher_name": getattr(verifier, "matcher_name", None)}
    finally:
        # COLMAP starts next and needs the VRAM: drop the verifier and release the allocator cache on success AND
        # failure, whatever ran on the GPU before this stage.
        verifier = None
        _release_gpu_after_stage()


def _release_gpu_after_stage() -> None:
    """gc + empty the CUDA allocator cache (engine.core.device.release_vram); never raises."""
    try:
        from engine.core.device import release_vram
        release_vram()
    except Exception:  # noqa: BLE001 -- best-effort hygiene must not change a stage outcome
        log.warning("release_vram failed", exc_info=True)


def _release_job_models() -> None:
    """After a job, succeeded or not: unload every model it left loaded and collect. The API process outlives the job, and
    the next job's admission needs that memory. Never raises."""
    from engine.hardware.admission import release_resources
    from engine.hardware.model_pool import JOB_UNLOADERS, default_pool

    for unload in (unload_furniture_model, unload_open_vocab_furniture, *JOB_UNLOADERS,
                   default_pool().clear, release_resources):
        try:
            unload()
        except Exception:  # noqa: BLE001 -- best-effort hygiene must not change a job outcome
            log.warning("releasing models after a job failed", exc_info=True)


def _commit_scene_result(world_id: str, scene_info: dict, n_input: int, registered_ids, n_points: int,
                         version_id: str) -> None:
    """Record the adopted reconstruction as the world's last valid one (stable identity across restarts)."""
    from apps.api import worldstore_service
    from reconstruction.scene_identity import SceneRegistry, diagnose_counts

    diag = diagnose_counts(n_input, registered_ids, n_points)
    SceneRegistry(worldstore_service.worldstore_root() / "scene-groups").commit_reconstruction(
        world_id, scene_info["primary_group_id"], diag, version_id, list(registered_ids))


class DurableJobCheckpointStore:
    """Persist stage rows (``job_stage_runs``) and resume succeeded stages from durable checkpoints."""

    def __init__(self, store, abandoned: threading.Event, restore_reconstruct=None) -> None:
        self._store, self._abandoned, self._restore = store, abandoned, restore_reconstruct

    def lookup(self, job_id: str, name: str, inputs_hash: str):
        if self._abandoned.is_set():
            return None
        # Coarse in-memory host segments communicate through closure state (resolved, eval_inputs, items, world_ir);
        # they must not be skipped without serialized artifact restoration. Only `reconstruct` has one (B01).
        if name in {"evidence_resolve", "evidence_quality", "compile_validate", "changeset_commit"}:
            return None
        try:
            hit = self._store.lookup(job_id, name, inputs_hash)
            if name == "reconstruct":  # reusable even when degraded (the status, and so the grade, carries over)
                return hit if hit is not None and self._restore is not None and self._restore(hit) else None
            if hit is not None and hit.status == "succeeded":
                return hit
            return None
        except Exception:
            log.warning("job %s: could not lookup stage %s", job_id, name, exc_info=True)
            return None

    def record(self, job_id: str, result) -> None:
        if self._abandoned.is_set():
            return
        try:
            self._store.record(job_id, result)
        except Exception:  # noqa: BLE001 - logged below; stage telemetry must not change the job outcome
            log.warning("job %s: could not record stage %s", job_id, result.name, exc_info=True)


# Backwards compatibility alias for _RecordOnlyStore
_RecordOnlyStore = DurableJobCheckpointStore


def _make_abandoned_aw(
    loop: asyncio.AbstractEventLoop,
    abandoned: threading.Event,
    aw_lock: threading.Lock,
    inflight_futures: set,
    get_stage_cancelled: Callable[[], threading.Event | None] = lambda: None,
):
    """Build a thread-safe `aw(coro)` bridge from the stage worker thread to `loop`.

    Holding `aw_lock` across the abandonment check and `run_coroutine_threadsafe` submission
    plus re-checking on `loop` before awaiting `coro` closes the race where abandonment occurs
    between the check and scheduling onto `loop`.
    """

    def _is_abandoned() -> bool:
        if abandoned.is_set():
            return True
        ev = get_stage_cancelled()
        return ev is not None and ev.is_set()

    def _close_if_unstarted(coro) -> None:
        try:
            if inspect.getcoroutinestate(coro) == inspect.CORO_CREATED:
                coro.close()
        except Exception:  # noqa: BLE001 -- best-effort cleanup for unawaited coroutine
            pass

    def aw(coro):
        """Await a coroutine on the job's event loop from the stage worker thread."""

        async def _run_guarded():
            if _is_abandoned():
                _close_if_unstarted(coro)
                raise RuntimeError("job handler abandoned; stage thread stopped")
            return await coro

        with aw_lock:
            if _is_abandoned():
                _close_if_unstarted(coro)
                raise RuntimeError("job handler abandoned; stage thread stopped")
            try:
                fut = asyncio.run_coroutine_threadsafe(_run_guarded(), loop)
            except BaseException:
                _close_if_unstarted(coro)
                raise
            inflight_futures.add(fut)
        try:
            return fut.result()
        finally:
            with aw_lock:
                inflight_futures.discard(fut)
            _close_if_unstarted(coro)

    return aw


async def _run_reconstruct_session(db: AsyncSession, job: Job) -> str:
    """Wrapper that owns the world's persistent COLMAP session lifecycle: whatever happens
    inside, an exception leaves the COMMITTED COLMAP state untouched (staging is discarded),
    so a failed or rejected run can never poison the next incremental registration."""
    holder: dict = {
        "abandoned": threading.Event(),
        "aw_lock": threading.Lock(),
        "inflight_futures": set(),
    }
    try:
        return await _run_reconstruct_session_inner(db, job, holder)
    except BaseException:
        # a timed-out/cancelled handler leaves its stage thread running; stop it touching the session again
        with holder["aw_lock"]:
            holder["abandoned"].set()
            pending = list(holder["inflight_futures"])
        if pending:
            loop = asyncio.get_running_loop()
            wrapped = [asyncio.wrap_future(f, loop=loop) for f in pending]
            try:
                await asyncio.wait_for(
                    asyncio.gather(*wrapped, return_exceptions=True),
                    timeout=5.0,
                )
            except BaseException:  # noqa: BLE001 -- best-effort drain; never mask the original exception
                pass
        session = holder.get("session")
        # a saved reconstruct needs its COLMAP working copy on retry; it is never authoritative and begin() drops stale ones
        if session is not None and not holder.get("keep_staging"):
            session.discard()
        raise


async def _run_reconstruct_session_inner(db: AsyncSession, job: Job, holder: dict) -> str:
    """Run the real capture-to-WorldIR vertical slice for a session's
    photo evidence, then commit the result as a new WorldStore version.

    Heavy dependencies (COLMAP etc.) are optional; unavailability, too
    little evidence, or a pipeline stage refusing are explicit, honest
    job failures -- never a silent pass or a fabricated world. Returns
    "succeeded" or "partial" for process_next_job's grading; a version
    is only adopted on those paths, never on failure or cancellation.
    """
    from apps.api import reconstruct_resume, worldstore_service
    from apps.api.storage import resolve_artifact
    from engine.pipeline.stages.registry import SegmentReport

    loop = asyncio.get_running_loop()
    abandoned = holder.setdefault("abandoned", threading.Event())
    aw_lock = holder.setdefault("aw_lock", threading.Lock())
    inflight_futures = holder.setdefault("inflight_futures", set())
    aw = _make_abandoned_aw(
        loop,
        abandoned,
        aw_lock,
        inflight_futures,
        get_stage_cancelled=lambda: holder.get("stage_cancelled"),
    )

    def aw_commit_job_fields(
        *,
        stage: str | None = None,
        heartbeat: bool = False,
        payload: dict | None = None,
        admission: dict | None = None,
    ) -> None:
        async def _apply_and_commit():
            if stage is not None:
                job.stage = stage
            if heartbeat:
                job.heartbeat_at = utcnow()
            if payload is not None:
                job.payload = payload
            if admission is not None:
                job.payload = {**(job.payload or {}), "admission": admission}
            await db.commit()

        aw(_apply_and_commit())

    def _inline(fn, *args):
        # was `await asyncio.to_thread(fn, *args)`; the segments already run inside the stage worker thread
        return fn(*args)

    # state shared by the stage segments below and the grading tail
    FileArtifactStore = None
    VerticalSliceOptions = None
    artifact_store = None
    baselines = None
    basis_from_note = None
    cameras_bytes = None
    changes = None
    colmap_commit_fault = None
    decision = None
    dimension_state_for_basis = None
    eval_inputs = None
    evidence_records = None
    finished_early = False
    head_report = None
    included = None
    intrinsics_record = None
    items = None
    n_skipped_resolve = None
    options = None
    others = None
    points_bytes = None
    prev_corrections = None
    prev_decisions = None
    prior_ids = None
    prog = None
    resolved = None
    readiness_pre = None
    run_inputs = None
    scale_ref_notes = None
    scene_excluded = None
    scene_info = None
    session = None
    skipped_evidence = None
    test_backend = None
    validation = None
    version_row = None
    world = None
    world_ir = None

    def seg_evidence_resolve(ctx) -> SegmentReport:
        nonlocal FileArtifactStore, VerticalSliceOptions, head_report, n_skipped_resolve, prev_corrections, prev_decisions, prior_ids, resolved, session, skipped_evidence, test_backend, world
        session = aw(db.get(Session, job.entity_id))
        if session is None:
            raise RuntimeError(f"Session {job.entity_id} not found")
        if not session.world_id:
            raise RuntimeError(
                "Session is not attached to a World; attach it before reconstructing "
                "(a compiled version has nowhere to be committed otherwise)."
            )
        world = aw(db.get(World, session.world_id))
        if world is None:
            raise RuntimeError(f"World {session.world_id} not found")
        if world.team_id is not None and session.team_id is not None and world.team_id != session.team_id:
            raise RuntimeError(
                f"Cross-tenant session/world association refused: session {session.id} belongs to "
                f"{session.team_id!r}, world {world.id} belongs to {world.team_id!r}"
            )
        if job.team_id is not None and world.team_id is not None and job.team_id != world.team_id:
            raise RuntimeError(
                f"Cross-tenant job execution refused: job {job.id} belongs to {job.team_id!r}, "
                f"world {world.id} belongs to {world.team_id!r}"
            )

        aw_commit_job_fields(stage="checking_reconstruction_backend", heartbeat=True)

        # Licence Gate (BUILD_SPEC rule 3 & RE-SEC-000001):
        # Refuse to run any model with a non-commercial or undeclared licence in the pipeline path.
        models_to_check = []
        params = getattr(job, "payload", None) or getattr(job, "parameters", None)
        if isinstance(params, dict):
            raw_models = params.get("models")
            if isinstance(raw_models, (list, tuple)):
                models_to_check.extend(raw_models)
            elif isinstance(raw_models, str):
                models_to_check.append(raw_models)
            model_override = params.get("model") or params.get("depth_model") or params.get("detector_model")
            if model_override and isinstance(model_override, str):
                models_to_check.append(model_override)
        if models_to_check:
            from engine.pipeline.facade import assert_production_licences_for
            assert_production_licences_for(models_to_check)
        try:
            from engine.pipeline.vertical_slice import (
                VerticalSliceOptions,
            )
            from world_ir.artifact_store import FileArtifactStore
        except Exception as exc:  # pragma: no cover - depends on optional deps
            raise RuntimeError(f"Reconstruction backend unavailable: {exc}") from exc

        # Deterministic-backend seam for offline verification (same
        # "module:Class" contract apps.cli uses): when set, the injected
        # backend drives vertical_slice and the heavyweight learned stages
        # are disabled, since they need real pixels, model weights, and GPU
        # -- none of which a synthetic backend provides.
        test_backend = None
        backend_spec = os.environ.get("REALITY_TEST_BACKEND", "").strip()
        if backend_spec:
            if os.environ.get("REALITY_ENV") != "test":
                raise RuntimeError(
                    "REALITY_TEST_BACKEND is set outside REALITY_ENV=test; "
                    "refusing to run a test backend"
                )
            import importlib

            module_name, _, class_name = backend_spec.partition(":")
            if not module_name or not class_name:
                raise RuntimeError(
                    f"REALITY_TEST_BACKEND must be 'module:Class', got {backend_spec!r}"
                )
            try:
                test_backend = getattr(importlib.import_module(module_name), class_name)()
            except Exception as exc:
                raise RuntimeError(
                    f"Reconstruction failed: test backend {backend_spec!r} unavailable: {exc}"
                ) from exc

        aw_commit_job_fields(stage="resolving_evidence", heartbeat=True)
        # Progressive refinement: the model is built from ALL photo evidence of
        # every session attached to this world (compile(A+B) IS the definition
        # of V2), never just the newest session's batch.
        ev_query = (
            select(Evidence)
            .join(Session, Evidence.session_id == Session.id)
            .where(or_(Session.world_id == world.id, Session.id == session.id), Evidence.type == "photo")
            # Evidence Quality Firewall: an operator-REJECTED photo is not reconstruction input
            .where(Evidence.id.not_in(select(EvidenceDecision.evidence_id).where(EvidenceDecision.decision == "rejected")))
        )
        if world.team_id is not None:
            ev_query = ev_query.where(or_(Evidence.team_id == world.team_id, Evidence.team_id.is_(None)))
        result = aw(db.execute(ev_query.order_by(Evidence.created_at.asc(), Evidence.id.asc())))
        evidence_rows = list(result.scalars().all())
        for ev in evidence_rows:
            if world.team_id is not None and ev.team_id is not None and ev.team_id != world.team_id:
                raise RuntimeError(f"Cross-tenant evidence {ev.id} refused for world {world.id}")
        head_report = aw(_head_report(db, world))
        # F6 / T-4.2: user-verified corrections and decisions from the current version are replayed onto the rebuilt world below.
        # A failure to read the previous version only means no carry-over, never a lost reconstruction.
        prev_corrections = []
        prev_decisions = []
        try:
            from apps.api.worldstore_service import get_current_worldir as _get_head_world
            _prev_world = aw(_get_head_world(db, world.id))
            if _prev_world and _prev_world.metadata:
                prev_corrections = list((_prev_world.metadata.get("user_corrections") or []) or [])
                prev_decisions = list((_prev_world.metadata.get("user_decisions") or []) or [])
        except Exception:  # noqa: BLE001 -- enrichment only
            prev_corrections = []
            prev_decisions = []
        prior_ids = list((head_report.get("evidence") or {}).get("all_ids") or [])
        resolved = []
        skipped_evidence = []
        for ev in evidence_rows:
            if not ev.artifact_uri:
                skipped_evidence.append({"evidence_id": ev.id, "reason": "no stored artifact"})
                continue
            path = resolve_artifact(ev.artifact_uri)
            if path is None:
                skipped_evidence.append({
                    "evidence_id": ev.id,
                    "reason": f"artifact_uri {ev.artifact_uri!r} not resolvable in content store",
                })
                continue
            resolved.append((ev, path))
        resolved, dupes = _drop_exact_duplicates(resolved)
        skipped_evidence.extend(dupes)
        if not resolved:
            raise InsufficientEvidence(
                "World has 0 usable photo evidence item(s) with stored artifacts; "
                "at least 1 is required."
            )
        n_skipped_resolve = len(skipped_evidence)
        return SegmentReport(warnings=([f"{n_skipped_resolve} skipped evidence item(s)"] if skipped_evidence else []))

    def seg_evidence_quality(ctx) -> SegmentReport:
        nonlocal eval_inputs, items, readiness_pre, run_inputs, scene_excluded, scene_info
        # Validate + classify every image BEFORE any expensive stage: bytes that
        # are not images must never reach COLMAP (measured: 3 garbage "photos"
        # wedged the pipeline for >90 s), and non-photographic material is kept
        # out of observed geometry.
        aw_commit_job_fields(stage="analyzing_evidence", heartbeat=True)
        if test_backend is not None:
            # The offline deterministic-backend seam never reads pixels (its
            # placeholder "photos" are the point of the seam), so there is nothing
            # to decode. Say so on the record rather than pretending it was checked.
            facts_list = [
                ImageFacts(
                    ok=True, evidence_class="photograph_unverified",
                    class_basis="REALITY_TEST_BACKEND seam: pixels not inspected",
                )
                for _ in resolved
            ]
        else:
            facts_list = _inline(
                lambda: [inspect_image(p, (ev.metadata_json or {}).get("declared_evidence_class"))
                         for ev, p in resolved]
            )
        eval_inputs = []
        for (ev, path), facts in zip(resolved, facts_list):
            meta = dict(ev.metadata_json or {})
            meta["image_facts"] = facts.to_dict()
            ev.metadata_json = meta
            eval_inputs.append(EvidenceInput(
                item=EvidenceItem(id=ev.id, kind=EvidenceKind.PHOTO,
                                  source_uri=path.resolve().as_uri(), sha256=ev.checksum),
                facts=facts, name=ev.name, path=path,
            ))
        items = [ei.item for ei in eval_inputs if ei.facts.geometry_eligible]
        aw(db.commit())

        # Scene identity gate: only photographs linked by VERIFIED correspondences may share one reconstruction.
        # Other verified groups (a different place) stay out of this world and are reported, never merged.
        scene_info = None
        if test_backend is None and len(items) >= 2:
            sessions_of = {}
            for ev, _ in resolved:
                sessions_of.setdefault(ev.session_id or "none", []).append(ev.id)
            scene_info = _inline(_scene_gate, world.id, eval_inputs, sessions_of)
        scene_excluded = (scene_info or {}).get("excluded") or {}
        run_inputs = [ei for ei in eval_inputs if ei.item.id not in scene_excluded]
        for eid, why in scene_excluded.items():
            skipped_evidence.append({"evidence_id": eid, "reason": why})
        # Capture readiness (CPU only, bounded): are these photographs overlapped enough to share one frame? Advisory; it never
        # changes which photographs run. RE_CAPTURE_READINESS=0 opts out. See reconstruction/capture_readiness.py.
        if test_backend is None and run_inputs and os.environ.get("RE_CAPTURE_READINESS") != "0":
            from world_ir.artifact_store import FileArtifactStore as _FAS

            readiness_pre = _inline(capture_readiness.for_job, [(ei.item.id, ei.path, ei.name) for ei in run_inputs],
                                    _FAS(worldstore_service.worldstore_root() / "pipeline-artifacts"))
        return SegmentReport(warnings=(
            [f"{len(skipped_evidence) - n_skipped_resolve} evidence item(s) excluded by scene identity"]
            if len(skipped_evidence) > n_skipped_resolve else []))

    def reconstruct_mark() -> str:
        """Everything the reconstruction is built from; a saved one is reused only while this is unchanged."""
        return reconstruct_resume.fingerprint(
            evidence=[(ei.item.id, ei.item.sha256, ei.facts.evidence_class, ei.facts.geometry_eligible) for ei in run_inputs],
            prior=prior_ids, head=world.current_version_id,
            scale=worldstore_service.list_scale_references(world.id),
            camera=worldstore_service.get_camera_declaration(world.id),
            options=[_dense_quality_options(), _dense_cpu_options(job.payload), dense_auto_enabled(),
                     (job.payload or {}).get("quality_profile")],
            backend=type(test_backend).__name__,
            env={k: v for k, v in os.environ.items() if k.startswith(("REALITY_", "RE_"))
                 # which process is running, not what it builds: a retry may land on another worker
                 and k not in ("REALITY_WORKER_NAME", "RE_PORT", "RE_STAGE", "RE_MARKER")})

    def restore_reconstruct(hit) -> bool:
        nonlocal artifact_store, baselines, basis_from_note, dimension_state_for_basis, intrinsics_record, options, prog, scale_ref_notes, world_ir
        from engine.pipeline.stages.ladder import Ladder
        from reconstruction.scale import basis_from_note, dimension_state_for_basis

        artifact_store = FileArtifactStore(worldstore_service.worldstore_root() / "pipeline-artifacts")
        colmap = (None if test_backend is not None
                  else ColmapSession(worldstore_service.worldstore_root() / "colmap-sessions" / world.id))
        state = reconstruct_resume.load(
            hit.outputs.get(reconstruct_resume.OUTPUT), reconstruct_mark(), colmap, artifact_store)
        if state is None:
            return False
        prog, intrinsics_record, baselines, scale_ref_notes = (
            state[k] for k in ("prog", "intrinsics_record", "baselines", "scale_ref_notes"))
        options = dataclasses.replace(state["options"], artifact_store=artifact_store, colmap_session=colmap)
        world_ir = prog.world
        if colmap is not None:
            holder["session"] = colmap
        holder["keep_staging"] = True
        ctx.state["ladder"] = Ladder(prog=prog, fine=state["fine"])
        ctx.state["artifact_store"] = artifact_store
        return True

    def seg_reconstruct(ctx) -> SegmentReport:
        nonlocal artifact_store, baselines, basis_from_note, dimension_state_for_basis, intrinsics_record, options, prog, scale_ref_notes, world_ir
        mark = reconstruct_mark()
        # user-facing stage: what the engine is actually about to do
        aw_commit_job_fields(
            stage=("building_rough_model" if len(items) <= 1 else "refining" if prior_ids else "reconstructing"),
            heartbeat=True,
        )
        artifact_store = FileArtifactStore(worldstore_service.worldstore_root() / "pipeline-artifacts")
        # Operator-measured distances between two of this world's photographs (POST /api/worlds/{id}/scale):
        # the ONLY source of metric scale. Without one the world stays RELATIVE -- meters are never assumed.
        from reconstruction.scale import (
            ScaleAnchoringError,
            ScaleReference,
            basis_from_note,
            consolidate_references,
            dimension_state_for_basis,
        )

        baselines = []
        for r in worldstore_service.list_scale_references(world.id):
            try:
                baselines.append(ScaleReference(r["evidence_id_a"], r["evidence_id_b"], float(r["distance_m"]),
                                                r.get("method", "manual_measurement"),
                                                r.get("model_distance"), r.get("unit_check_sep")))
            except (KeyError, ValueError, TypeError, ScaleAnchoringError):
                continue            # a malformed stored reference is skipped, never guessed at
        # trust order: camera baselines > known lengths (median, spread-gated) > accepted typical-size prior
        baselines, scale_ref_notes = consolidate_references(baselines)
        intrinsics_record = None
        if test_backend is not None:
            options = VerticalSliceOptions(
                artifact_store=artifact_store,
                measured_baselines=tuple(baselines),
                reconstruction_backend=test_backend,
                depth_model=None,
                perception_model=None,
                mesh_enabled=False,
                detail_enabled=False,
                scene_gate=False,
            )
        else:
            # One persistent COLMAP workspace per world: new photographs are REGISTERED into the
            # previous sparse model (image_registrator) instead of re-solving the whole scene.
            # Its state advances only when this run's version is adopted (commit below).
            colmap_session = ColmapSession(worldstore_service.worldstore_root() / "colmap-sessions" / world.id)
            holder["session"] = colmap_session
            intr_kwargs, intrinsics_record = _intrinsics_options(
                [ei.facts for ei in run_inputs], colmap_session, worldstore_service.get_camera_declaration(world.id))
            # the most accurate model per stage that this PC is allowed to run AND has downloaded
            stack = model_gate.select_stack()
            options = VerticalSliceOptions(
                artifact_store=artifact_store, colmap_session=colmap_session,
                # scene objects from open-vocabulary detection (sofa, TV stand, rug, plants ...); REALITY_OPEN_VOCAB=0
                # keeps the COCO Mask R-CNN stage (the same opt-out as the single-image furniture detector below)
                perception_model=("maskrcnn" if os.environ.get("REALITY_OPEN_VOCAB") == "0"
                                  or stack["detection"]["model"] == "maskrcnn_resnet50_fpn" else "grounded"),
                depth_model={"depth_anything_v2": "depth_anything_v2_small", "midas_small": "MiDaS_small"}.get(
                    stack["depth"]["model"], "DPT_Hybrid"),
                # B04 whole -> part observations; loads Grounding DINO, so opt-in
                perception_hierarchy=os.environ.get("REALITY_PERCEPTION_HIERARCHY") == "1",
                # a second detector is another model load: dev mode only
                perception_second_opinion=model_gate.dev_mode() and stack["second_opinion"]["model"] is not None,
                **intr_kwargs,
                measured_baselines=tuple(baselines),
                # Level 3 is part of the normal path: dense MVS is attempted only when the measured sparse model justifies
                # it (engine.pipeline.dense_gate), and the result is kept only if it is judged better than the sparse
                # world (engine.pipeline.dense_judge). REALITY_DENSE_AUTO=0 opts out.
                dense_auto=dense_auto_enabled(),
                # both COLMAP candidates are judged as worlds against the current HEAD, not by camera count
                head_snapshot=world_delta.snapshot_from_report(head_report),
                head_conflicts=head_report.get("conflicts"),
                # the HEAD's canonical rotation: an incremental candidate (same raw COLMAP frame) reuses it
                head_frame=head_report.get("frame"),
                # a RELATIVE head's working unit, kept while this solve is in the same frame (reconstruction.scene_scale)
                head_unit_k=(((head_report.get("stages") or {}).get("scale")) or {}).get("provisional_unit_base_k"),
                **_dense_quality_options(),
                **_dense_cpu_options(job.payload))
        # The ladder: multi-view reconstruction when the evidence supports it,
        # the strongest lower level otherwise (never an empty world).
        # the deterministic test seam must not load real models; production leaves test_backend None
        layout_analyzer, unload_layout_models = (None, lambda: None) if test_backend is not None else make_layout_analyzer()
        # P108: the multi-view rung runs the fine stages (pose ... finalize) in-process; their results are reported to the
        # manifest after this stage. A failure inside any of them raises out of the rung, so the ladder still falls back.
        from engine.pipeline import (
            vertical_slice as _vs,  # resolved at call time: the module attribute is the test seam
        )
        from engine.pipeline.stages.ladder import Ladder
        fine: dict = {}
        try:
            prog = _inline(
                lambda: run_progressive(
                    run_inputs, vs_options=options, prior_ids=prior_ids, artifact_store=artifact_store,
                    # the single-photo ladder has a MiDaS adapter only
                    depth_model=("MiDaS_small" if test_backend is None
                                 and stack["single_image_depth"]["model"] == "midas_small" else "DPT_Hybrid"),
                    furniture_detector=(maskrcnn_furniture_detector if os.environ.get("REALITY_OPEN_VOCAB") == "0"
                                        else combined_furniture_detector),
                    layout_analyzer=layout_analyzer,
                    vertical_slice_fn=lambda evidence, vs_opts: _vs.vertical_slice(evidence, vs_opts,
                        stage_sink=fine,
                        stage_admission=ctx.state.get("stage_admission"),
                        stage_cancel=should_cancel),
                )
            )
        finally:
            unload_layout_models()
        ctx.state["ladder"] = Ladder(prog=prog, fine=fine)
        ctx.state["artifact_store"] = artifact_store        # quality_report resolves the mesh bytes through it
        world_ir = prog.world
        if test_backend is None:
            world_ir.metadata["model_selection"] = stack  # which models were chosen; stage facts record what actually ran
        unload_furniture_model()  # idle API must not keep the detector resident between jobs
        unload_open_vocab_furniture()
        outputs = reconstruct_resume.save(mark, holder.get("session"), {
            "prog": prog, "fine": fine, "intrinsics_record": intrinsics_record, "baselines": baselines,
            "scale_ref_notes": scale_ref_notes,
            "options": dataclasses.replace(options, artifact_store=None, colmap_session=None, reconstruction_backend=None)})
        holder["keep_staging"] = bool(outputs)
        return SegmentReport(warnings=[*prog.degraded, *_stage_facts_degraded(prog.stage_facts)], outputs=outputs)

    def seg_compile_validate(ctx) -> SegmentReport:
        nonlocal evidence_records, validation
        # Evidence classification survives into provenance: which images fed
        # geometry (and their class) versus which were kept as context only.
        evidence_records = [
            {"evidence_id": ei.item.id, "name": ei.name, "sha256": ei.item.sha256,
             "evidence_class": ei.facts.evidence_class, "class_basis": ei.facts.class_basis,
             "used_for_geometry": ei.facts.geometry_eligible and ei.item.id not in scene_excluded,
             "scene_excluded": scene_excluded.get(ei.item.id),
             "registered": ei.item.id in set(prog.registered_ids)}
            for ei in eval_inputs
        ]
        world_ir.metadata["evidence"] = {"used": evidence_records, "excluded": prog.excluded}
        if prog.scale_state == "metric" and isinstance(world_ir.metadata.get("scale"), dict):
            # D1 reads these: HOW the metres were obtained, and the state every dimension inherits
            # (an accepted typical-size prior is ESTIMATED, never MEASURED).
            _basis = basis_from_note(world_ir.metadata["scale"].get("note"))
            world_ir.metadata["scale"]["scale_basis"] = _basis
            world_ir.metadata["scale"]["dimension_state"] = dimension_state_for_basis(_basis)
        world_ir.metadata["progressive"] = {
            "level": prog.level, "level_name": prog.level_name, "model_state": prog.model_state,
            "attempts": prog.attempts,
        }

        # ---- F6 / T-4.2: replay user-verified corrections & decisions (they outrank every automatic result and survive a rebuild) ----
        if prev_corrections or prev_decisions:
            try:
                from world_ir.corrections import carry_corrections, carry_decisions
                if prev_corrections:
                    carry_corrections(world_ir, prev_corrections)
                if prev_decisions:
                    carry_decisions(world_ir, prev_decisions)
            except Exception as exc:  # noqa: BLE001 -- the rebuilt world stands; the failure is visible
                world_ir.metadata["correction_carry"] = {"error": f"{type(exc).__name__}: {exc}"}

        # ---- GM04: a furniture shape for objects whose points fit one (never fails the job; it records why not) ----
        attach_furniture_fits(world_ir, artifact_store=artifact_store)
        # ---- GM05: curved shapes and arched heads from the points nothing else claims (never fails the job) ----
        attach_curved_features(world_ir, prog.points, artifact_store=artifact_store)

        # ---- M2 + TX06: measured colour and photo texture for room surfaces and fitted furniture, from the posed photos ----
        # Runs before persistence so the version the UI reads already carries the appearance reference. A failure is
        # recorded on the world and never loses an otherwise valid reconstruction.
        _depth = getattr(prog.vs_result, "metric_depth_by_id", {})     # no multi-view result -> no depth
        _views, _views_error = [], None                                # built once, for both uses
        try:
            from perception.materials.room_surfaces import views_from_photos

            _items_by_id = {it.id: it for it in items}
            _views, _intr_sources, _skipped = views_from_photos(prog.camera_poses, _items_by_id, _depth)
        except Exception as exc:  # noqa: BLE001 -- recorded by both steps below
            _views_error = exc
        try:
            from perception.materials.room_surfaces import measure_world_appearance

            # the compiler measures it itself when handed CompileOptions.appearance_views: do not repeat the work
            if not (world_ir.metadata.get("surface_appearance") or {}).get("available"):
                if _views_error:
                    raise _views_error
                measure_world_appearance(world_ir, _views, artifact_store=artifact_store,
                                         intrinsics_sources=_intr_sources, skipped=_skipped)
        except Exception as exc:  # noqa: BLE001 -- appearance is an enrichment, not a precondition for the world
            world_ir.metadata["surface_appearance"] = {"available": False,
                                                       "reason": f"{type(exc).__name__}: {exc}"}
        try:
            from engine.pipeline.photo_appearance import attach_mesh_appearance

            if _views_error:
                raise _views_error
            attach_mesh_appearance(world_ir, _views, artifact_store=artifact_store)
            if errors := (world_ir.metadata.get("furniture_appearance") or {}).get("errors"):
                log.warning("job %s: furniture appearance failed for some objects: %s", job.id, errors)
        except Exception as exc:  # noqa: BLE001 -- same: never fails the job
            log.warning("job %s: furniture appearance failed: %s: %s", job.id, type(exc).__name__, exc)
            world_ir.metadata["furniture_appearance"] = {"available": False,
                                                         "reason": f"{type(exc).__name__}: {exc}"}
        _depth.clear()                                  # per-photo maps are large: release them with the measurement
        _views = _views_error = None

        # ---- L10: captured appearance and sun direction, read from the original photo bytes ----
        from engine.pipeline.photo_records import ENV_WATER_SEGMENTER, record_lighting, record_water

        photo_paths = {ei.item.id: ei.path for ei in run_inputs if ei.facts.geometry_eligible}
        record_lighting(world_ir, photo_paths)

        # ---- B15: on / inside / attached_to from entity boxes (metric worlds with a canonical frame only) ----
        from engine.pipeline.relations_record import record_relations

        record_relations(world_ir, metric=prog.scale_state == "metric", up_known=bool(world_ir.metadata.get("frame")))

        # ---- L8: water, opt-in (loads a model, under the GPU lock) ----
        if water_model := os.environ.get(ENV_WATER_SEGMENTER):
            observations, _ = _evidence_observations(holder.get("session"), _registered_camera_poses(prog), photo_paths)
            metric = prog.scale_state == "metric"
            # "up" is known only when a canonical frame was estimated from this reconstruction
            up = (world_ir.metadata.get("compiled_from") or {}).get("up") if world_ir.metadata.get("frame") else None
            record_water(world_ir, photo_paths, observations, model_key=water_model, up=up,
                         units="m" if metric else "sfm_units", metric_status="metric" if metric else "relative")


        # Provenance + determinism record: stamp every reconstructed entity
        # with the session, backend, and pipeline configuration it was built
        # from, before anything is validated or persisted.
        _stamp_reconstruction_provenance(
            world_ir,
            session_id=session.id,
            backend=prog.stage_facts.get("backend"),
            options=options,
            images_ingested=len(items),
            extra={"level": prog.level, "model_state": prog.model_state,
                   "source_evidence_ids": list(prog.input_ids),
                   # the model that ran: the single-photo ladder does not use options.depth_model
                   **({"depth_model": ran} if (ran := (prog.stage_facts.get("depth") or {}).get("model")) else {})},
        )

        # Validation gate: an invalid WorldIR is never persisted or adopted.
        # The previous HEAD stays intact, so a failed refinement cannot
        # destroy valid earlier results.
        from world_ir.validation import validate_world_ir

        validation = validate_world_ir(world_ir)
        if not validation.is_valid():
            detail = "; ".join(validation.messages()[:5])
            raise RuntimeError(f"reconstructed WorldIR failed validation: {detail}")

        # Provenance hard gate: a reconstructed entity without its build
        # trace must never be persisted. The stamp above runs first, so a
        # missing trace here means stamping itself failed -- persisting
        # would create permanently untraceable state. Fail instead; HEAD
        # stays intact.
        _assert_reconstruction_traced(world_ir)
        # P111: architectural constraints are data, not exceptions -- an error degrades the stage, never fails it.
        from world_ir.constraints import (
            check_architectural_constraints,
            violations_to_segment_fields,
        )
        c_warnings, c_metrics = violations_to_segment_fields(check_architectural_constraints(world_ir))
        # Room geometry coherence (duplicate walls, open loops, opening hosting, attachments, camera conflicts, topology).
        # Findings and per-check "unknown"s are recorded on the world (metadata.room_geometry_validation) BEFORE the world is
        # stored below; a decided hard-invariant violation degrades the stage like the constraints above. Nothing is auto-fixed.
        from engine.validation.room_geometry import validate_for_stage
        g_warnings, g_metrics = validate_for_stage(world_ir, prog.camera_poses)
        c_warnings, c_metrics = [*c_warnings, *g_warnings], {**c_metrics, **g_metrics}
        # the validated world is STORED (content-addressed) and its hash published: an output reference always points at a real artifact
        import json as _json

        from engine.pipeline.stages.content_store import store_bytes

        world_sha, _ = store_bytes(_json.dumps(world_ir.to_dict(), sort_keys=True, default=str).encode("utf-8"))
        ctx.state["world_ir"] = world_ir  # the stage compiles the runtime package from this validated world
        return SegmentReport(warnings=[*[f"validation warning: {w}" for w in validation.warnings], *c_warnings],
                             metrics=c_metrics, outputs={"world_ir": world_sha})

    def seg_changeset_commit(ctx) -> SegmentReport:
        nonlocal cameras_bytes, changes, colmap_commit_fault, decision, finished_early, included, others, points_bytes, version_row, world_ir
        # World-level acceptance. A valid candidate is not automatically a BETTER
        # one: compare it with the current HEAD on frame-independent, measured
        # invariants (which photos stay registered, how the registered cameras
        # moved, structure counts) before it may replace the world's knowledge.
        if validation is None:  # compile_validate was skipped (capability toggled off): nothing validated, nothing to adopt
            raise RuntimeError("compile_validate did not run: an unvalidated WorldIR is never committed")
        cand_snap = world_delta.snapshot(
            registered_ids=prog.registered_ids, input_ids=prog.input_ids, level=prog.level,
            model_state=prog.model_state, points=len(prog.points), camera_poses=prog.camera_poses,
            world=world_ir, artifact_store=artifact_store,
        )
        delta = world_delta.compute_delta(world_delta.snapshot_from_report(head_report), cand_snap)
        # Explicit conflicts: prior ones are carried forward (never dropped silently), new
        # ones open when a previously registered photo lands somewhere materially different.
        conflicts = world_delta.reconcile_conflicts(head_report.get("conflicts"), delta, f"job:{job.id}")
        decision = world_delta.decide(delta, conflicts)
        adopt = decision["verdict"] != world_delta.REJECT
        changes = world_delta.describe_changes(delta, structure=adopt, conflicts=conflicts)
        identity_info = None
        if adopt:
            world_ir, cand_snap, identity_info = _carry_entity_identity(
                world_ir, prog, cand_snap, delta, conflicts, head_report, artifact_store)
            world_ir.metadata["conflicts"] = conflicts
            # say plainly HOW the model was produced -- taken from what the backend recorded, not assumed
            colmap_info = prog.stage_facts.get("colmap_session") or {}
            if colmap_info.get("mode") == "incremental":
                g = len(delta["evidence"]["gained"])
                changes.insert(0, f"Extended the existing reconstruction incrementally: {g} photo"
                                  f"{'' if g == 1 else 's'} registered into it, established camera poses kept.")
            elif colmap_info.get("mode") == "full" and colmap_info.get("prior_images"):
                changes.insert(0, f"Rebuilt the reconstruction from scratch ({colmap_info.get('reason')}).")
            prev_scale = ((head_report.get("stages") or {}).get("scale")) or {}
            if prog.scale_state != prev_scale.get("state") or prog.meters_per_unit != prev_scale.get("meters_per_unit"):
                if prog.scale_state == "metric" and prog.meters_per_unit:
                    refs_used = [b.describe() for b in baselines]
                    changes.insert(0, f"Scale changed from {prev_scale.get('state') or 'unknown'} to metric: "
                                      f"{prog.meters_per_unit:.6g} m per model unit, anchored by "
                                      f"{'; '.join(refs_used) or 'a measured reference'}. The same world, now in meters.")
            if baselines and prog.scale_state != "metric":
                changes.append("A measured scale reference was supplied but could not be applied ("
                               f"{prog.stage_facts.get('scale_error_note') or 'its photographs are not registered'}); "
                               "the world stays relative -- no scale was assumed.")
            arb = colmap_info.get("arbitration")
            if arb:  # both candidates were judged as worlds: say which won and on what measured fact
                changes.insert(1, f"Chose the {arb['choice']} reconstruction over the {'full' if arb['choice'] == 'incremental' else 'incremental'} "
                                  f"candidate: {arb['why']}.")
        prev_scale0 = ((head_report.get("stages") or {}).get("scale")) or {}
        unchanged = (adopt and world.current_version_id is not None
                     and world_delta.is_unchanged(world_delta.snapshot_from_report(head_report), cand_snap, delta)
                     and prog.scale_state == prev_scale0.get("state")
                     and prog.meters_per_unit == prev_scale0.get("meters_per_unit"))
        if unchanged:
            # Nothing new to say about this world (typically: the job was killed right after adopting its version and
            # ran again). No version is minted; the adopted one stands. The COLMAP base catches up only when this run
            # kept HEAD's coordinate frame -- a re-solved frame must never become the base of later incremental runs.
            colmap_info = prog.stage_facts.get("colmap_session") or {}
            if holder.get("session") is not None:
                try:
                    if colmap_info and colmap_info.get("frame") == "preserved":
                        holder["session"].commit()
                    else:
                        holder["session"].discard()
                except Exception:  # noqa: BLE001 -- derived state; the next run rebuilds it
                    log.warning("job %s: COLMAP state not advanced on an unchanged run", job.id)
            _record_registration(
                [ev for (ev, _), ei in zip(resolved, eval_inputs) if ei.facts.geometry_eligible],
                job.id, set(prog.registered_ids), True,
            )
            session.world_id = world.id
            session.status = "complete"
            session.processing_completed_at = utcnow()
            for other in (aw(db.execute(select(Session).where(
                    Session.id.in_({ev.session_id for ev, _ in resolved if ev.session_id} - {session.id}),
                    Session.status == "processing")))).scalars().all():
                other.status = "complete"
                other.processing_completed_at = utcnow()
            aw_commit_job_fields(
                payload={
                    "world_id": world.id, "version_id": world.current_version_id, "adopted": False, "unchanged": True,
                    "validated": True, "outcome": "succeeded", "verdict": decision["verdict"],
                    "changes": ["No change: this evidence is already fully reflected in the current version."],
                    "level": prog.level, "level_name": prog.level_name, "model_state": prog.model_state,
                    "registration_status": prog.registration_status, "skipped_evidence": skipped_evidence,
                    "scene_identity": scene_info,
                },
            )
            finished_early = True  # payload and sessions are already final; the tail is skipped
            return SegmentReport()
        # Every geometry-eligible photo records THIS attempt, adopted or not: a photo
        # that could not be placed is "waiting", never discarded, and is retried on
        # the next rebuild (a later photo may be the missing bridge).
        _record_registration(
            [ev for (ev, _), ei in zip(resolved, eval_inputs) if ei.facts.geometry_eligible],
            job.id, set(prog.registered_ids), adopt,
        )
        if not adopt:
            # the rejected candidate must not become the base of the next incremental registration
            if holder.get("session") is not None:
                holder["session"].discard()
            session.world_id = world.id
            session.status = "complete"
            session.processing_completed_at = utcnow()
            included = {ev.session_id for ev, _ in resolved if ev.session_id} - {session.id}
            if included:
                others = aw(db.execute(
                    select(Session).where(Session.id.in_(included), Session.status == "processing")
                ))
                for other in others.scalars().all():
                    other.status = "complete"
                    other.processing_completed_at = utcnow()
            aw_commit_job_fields(
                payload={
                    "world_id": world.id, "version_id": None, "adopted": False, "validated": True,
                    "outcome": "partial", "verdict": decision["verdict"], "reasons": decision["reasons"],
                    "uncertainties": decision["uncertainties"], "changes": changes, "delta": delta,
                    "kept_version_id": world.current_version_id, "level": prog.level,
                    "level_name": prog.level_name, "model_state": prog.model_state,
                    "registration_status": prog.registration_status, "skipped_evidence": skipped_evidence,
                    "scene_identity": scene_info,
                },
            )
            finished_early = True
            return SegmentReport(warnings=[f"candidate not adopted ({decision['verdict']}); the kept version stands"])

        aw_commit_job_fields(stage="committing_version", heartbeat=True)
        # Evidence-to-world stage (on unless RE_EVIDENCE_WORLD=0): real engines -> Evidence Matrix -> canonical entities. It records
        # its facts under stages.evidence_world and NEVER changes the job's grade; only an operator cancel stops the job.
        ew_facts = None
        from apps.api import evidence_world_stage as _evw

        if _evw.enabled():
            try:
                def _evw_cancelled() -> bool:
                    aw(db.refresh(job, attribute_names=["cancel_requested"]))
                    return bool(job.cancel_requested)

                ew_intr = _evidence_intrinsics(intrinsics_record, holder.get("session"))
                ew_poses = _registered_camera_poses(prog)
                ew_idmap = {ei.item.id: ei.path for ei in (run_inputs or [])}
                ew_cams = _evw.cameras_from_poses(ew_poses, ew_idmap, ew_intr.get("intrinsics"), ew_intr.get("image_size"))
                ew_obs, ew_obs_facts = _evidence_observations(holder.get("session"), ew_poses, ew_idmap)
                ew_facts = _evw.run_for_job(
                    team_id=world.team_id, world_id=world.id, job_id=job.id,  # keyed like the API authorizes: through the world
                    sources=[ei.path for ei in (run_inputs or [])], should_cancel=_evw_cancelled, cameras=ew_cams,
                    points3d=[(float(p[0]), float(p[1]), float(p[2])) for p in prog.points],  # sparse SfM points: fallback anchor
                    observations=ew_obs)  # each image's own keypoint observations: the occlusion-free depth anchor
                # what the stage was handed: a drop between "registered" and "usable" is visible here, never silent
                ew_facts["camera_inputs"] = {
                    "registered_poses": len(ew_poses), "evidence_files": len(ew_idmap), "pose_ids_matched_to_files": sum(p[0] in ew_idmap for p in ew_poses),
                    "cameras_built": len(ew_cams), "intrinsics_source": (ew_intr.get("intrinsics") or {}).get("source"),
                    "image_size": ew_intr.get("image_size"), "sparse_points": len(prog.points), "pose_id_sample": [p[0] for p in ew_poses[:2]],
                    "file_id_sample": list(ew_idmap)[:2], "observations": ew_obs_facts}
            except Exception as exc:  # noqa: BLE001 -- the stage is additive: nothing it does may fail the job
                log.warning("job %s: evidence-world stage failed: %s", job.id, exc, exc_info=True)
                ew_facts = {"status": "failed", "error": f"{type(exc).__name__}: {exc}", "run_id": job.id}
            holder["evidence_world"] = ew_facts
            if ew_facts["status"] == "cancelled":
                raise _JobCancelled(f"job {job.id} cancelled by operator")
        readiness = None
        if readiness_pre is not None:
            _sess = holder.get("session")
            _model = next((Path(getattr(_sess, rel)) / "sparse" / "0" for rel in ("staging", "current")
                           if _sess is not None and (Path(getattr(_sess, rel)) / "sparse" / "0" / "images.txt").is_file()), None)
            readiness = _inline(capture_readiness.for_job_after, readiness_pre, list(prog.registered_ids), _model, None,
                                artifact_store)
        report = {
            "status": "SUCCESS" if (prog.level >= 2 and prog.registration_status == "success") else "PARTIAL_SUCCESS",
            "session_id": session.id,
            "images_ingested": len(items),
            "camera_model": intrinsics_record,
            "scene_identity": scene_info,
            # payload for the UI: status ready | needs_more_photos | blocked | unknown, reason, user_message, per-image
            # diagnosis, frame.shared_frame / frame.unregistered_ids (unregistered photographs are independent hypotheses),
            # artifact hash. None when the check is disabled or the test backend is used.
            "capture_readiness": readiness,
            "capture_quality": capture_quality(
                len(items), prog.registered_ids, len(prog.points),
                n_duplicates_dropped=sum(1 for s in skipped_evidence if "duplicate" in s.get("reason", "")),
                structure=cand_snap["entity_types"], attempts=prog.attempts,
                layout_shell=_layout_shell(prog), input_ids=[it.id for it in items],
                reasons_by_id=prog.contribution.reasons_by_id()),
            "structure_points": _structure_points(world_ir),
            "level": prog.level,
            "level_name": prog.level_name,
            "model_state": prog.model_state,
            "attempts": prog.attempts,
            "guidance": prog.guidance,
            "structure": {"entity_types": cand_snap["entity_types"], "provenance": cand_snap["provenance"]},
            "cameras": cand_snap["cameras"],
            "entities": cand_snap["entities"],
            "frame": (world_ir.metadata or {}).get("frame"),
            "conflicts": conflicts,
            "identity": identity_info,
            "delta": delta,
            # what changed in the WORLD (added / extended / refined / preserved / represented differently /
            # not reproduced, per region), derived from the geometric relations; raw counts stay in "delta"
            "physical": world_delta.physical_changes(delta, conflicts),
            "verdict": decision,
            "changes": changes,
            "evidence": {
                "all_ids": [ei.item.id for ei in eval_inputs],
                "input_ids": prog.input_ids,
                "registered_ids": prog.registered_ids,
                "records": evidence_records,
                "excluded": prog.excluded,
                "contribution": prog.contribution.to_dict(),
                "quality": prog.quality,
            },
            "stages": {
                "reconstruction": {
                    "backend": prog.stage_facts.get("backend"),
                    "cameras_registered": len(prog.registered_ids),
                    "cameras_input": len(prog.input_ids),
                    "registration_status": prog.registration_status,
                    "points": len(prog.points),
                    "colmap_session": prog.stage_facts.get("colmap_session"),
                    # per-camera support and structured findings; None for the single-image fallback (no multi-view result)
                    "diagnostics": prog.stage_facts.get("reconstruction_diagnostics"),
                    "bundle_adjustment": prog.stage_facts.get("bundle_adjustment"),
                    # what the bounded correction loop would do (recommendation only; nothing was applied to this version)
                    "correction_plan": prog.stage_facts.get("correction_plan"),
                },
                **({"capture_readiness": capture_readiness.stage_entry(readiness)} if readiness else {}),
                "scale": {"state": prog.scale_state, "meters_per_unit": prog.meters_per_unit,
                          "references": [{"evidence_id_a": b.evidence_id_a, "evidence_id_b": b.evidence_id_b,
                                          "distance_m": b.distance_m, "method": b.method} for b in baselines],
                          "note": prog.stage_facts.get("scale_error_note"),
                          "scale_basis": (world_ir.metadata.get("scale") or {}).get("scale_basis"),
                          "dimension_state": (world_ir.metadata.get("scale") or {}).get("dimension_state"),
                          "calibration": (world_ir.metadata.get("scale") or {}).get("calibration"),
                          "provisional_unit_k": (world_ir.metadata.get("scale") or {}).get("provisional_unit_k"),
                          "provisional_unit_base_k": (world_ir.metadata.get("scale") or {}).get("provisional_unit_base_k"),
                          "dropped": scale_ref_notes},
                "depth": prog.stage_facts.get("depth"),
                "perception": prog.stage_facts.get("perception"),
                "mesh": prog.stage_facts.get("mesh"),
                # Plan F3 / F2 facts: surfaced so the status endpoint can say whether they ran or why not
                "plane_sweep": prog.stage_facts.get("plane_sweep"),
                # the dense decision, on the record whether or not dense ran: what was measured (gate), what happened (mvs)
                "dense_gate": prog.stage_facts.get("dense_gate"),
                "dense_mvs": prog.stage_facts.get("dense_mvs"),
                "dense_structure": prog.stage_facts.get("dense_structure"),
                "timings_s": prog.stage_facts.get("timings_s"),
                **({"evidence_world": ew_facts} if ew_facts is not None else {}),
                "device_depth_scale": prog.stage_facts.get("device_depth_scale"),
                "compile": {
                    "entities": prog.counts.get("entities", len(world_ir.entities)),
                    "measurements": prog.counts.get("measurements", 0),
                    "relationships": prog.counts.get("relationships", 0),
                },
            },
        }

        points_bytes = _inline(_render_points_ply, prog.points)
        cameras_bytes = _inline(
            _render_cameras_json, _registered_camera_poses(prog), prog.scale_state, options.image_size
        )

        base_head = world.current_version_id
        try:
            store = worldstore_service.get_store()
            version_row = aw(worldstore_service.commit_version(
                db,
                world_id=world.id,
                world=world_ir,
                parent=base_head,
                source_session_ids=aw(_contributing_session_ids(db, world.id, session.id)),
                points=points_bytes,
                cameras=cameras_bytes,
                report=report,
                expect_parent=base_head,
            ))
        except worldstore_service.ConcurrentModificationError as exc:
            # Retryable: the next attempt reloads HEAD and either dedups
            # (identical content) or chains onto the new HEAD.
            raise RuntimeError(f"reconstruction superseded: {exc}") from exc

        # Read-back verification: the adopted version must load with clean
        # hashes before anything is called a success. A version that cannot
        # be read back is not a persisted result, however healthy the
        # pipeline looked a moment ago.
        verify_failures = _inline(store.verify_version, version_row.id)
        if verify_failures:
            reasons = "; ".join(f["reason"] for f in verify_failures)
            raise RuntimeError(
                f"adopted version '{version_row.id}' failed read-back verification: {reasons}"
            )

        if holder.get("evidence_world") and not (abandoned.is_set() or ctx.cancelled):  # tie this run's evidence world to the version committed beside it (frame / scale are then shared)
            try:
                recorded = _evw.record_committed_version(world.team_id, world.id, job.id, version_row.id)
                # the one supported path into the canonical world: a PENDING proposal the user reviews; nothing is committed here
                if recorded and (ew_facts.get("world_ir") or {}).get("status") == "persisted":
                    filed = _inline(_evw.propose_to_head, store, version_row.id, list(version_row.source_session_ids or []),
                                    _evw.evidence_root(world.team_id, world.id, job.id), job.id)
                    ew_facts["proposal"] = {"proposal_id": filed["proposal"].proposal_id, "status": filed["proposal"].status,
                                            "added_entities": filed["added_entities"]}
            except Exception as exc:  # noqa: BLE001 -- additive: the evidence world stays on disk and can be proposed through the API
                log.warning("job %s: could not propose the evidence run to the committed version: %s", job.id, exc)
                ew_facts["proposal"] = {"status": "not_filed", "reason": f"{type(exc).__name__}: {exc}"}

        # The version is adopted AND reads back cleanly: only now does this run's COLMAP state become
        # the base for the next incremental registration. A failure to persist it is not a job
        # failure (the next run simply falls back to a full reconstruction).
        if scene_info and scene_info.get("state") == "ok" and scene_info.get("primary_group_id") and not (abandoned.is_set() or ctx.cancelled):
            try:
                _inline(
                    _commit_scene_result, world.id, scene_info,
                    sum(1 for ei in run_inputs if ei.facts.geometry_eligible), prog.registered_ids,
                    len(prog.points), version_row.id)
            except Exception as exc:  # noqa: BLE001 -- identity bookkeeping must not undo an adopted, verified version
                log.warning("job %s: scene registry commit failed: %s", job.id, exc)
        colmap_commit_fault = None
        if holder.get("session") is not None:
            try:
                # Only when the adopted version was actually BUILT from this COLMAP run (the vertical slice
                # reported it). A single-view fallback must not persist a COLMAP model it never used.
                if prog.stage_facts.get("colmap_session"):
                    holder["session"].commit()
                else:
                    holder["session"].discard()
            except Exception as exc:  # noqa: BLE001 -- ANY fault after adoption: the version is already durable
                # Letting it propagate would fail the job and the retry would adopt a DUPLICATE version from the same
                # evidence. The adopted version stands; COLMAP's base is simply one version behind and the next run
                # catches up (full rebuild). Recorded as a degradation, never hidden.
                log.warning("job %s: COLMAP state commit failed after adoption: %s", job.id, exc)
                colmap_commit_fault = f"{type(exc).__name__}: {exc}"
                try:
                    holder["session"].discard()
                except Exception:  # noqa: BLE001
                    pass
        return SegmentReport(
            warnings=([f"COLMAP state not persisted ({colmap_commit_fault})"] if colmap_commit_fault else [])
            + [f"changed with uncertainty: {u}" for u in decision["uncertainties"]])

    # ---- P106/P108: the stages run through the stage runner (ladder + fine stages: engine.pipeline.stages.ladder) ----
    # run_stages is synchronous, so it runs in ONE worker thread; the segments reach the async session via aw()
    # (a coroutine scheduled back on this loop) and DbCheckpointStore is only ever called from that thread.
    from apps.api.db import get_sessionmaker
    from apps.api.stage_checkpoints import DbCheckpointStore
    from engine.hardware.admission import StageAdmission, build_workload_needs, fine_stage_needs
    from engine.pipeline.stages.base import StageContext
    from engine.pipeline.stages.registry import (
        PIPELINE_VERSION,
        PROFILE_NAME,
        SPATIAL_PROFILE_NAME,
        build_stages,
    )
    from engine.pipeline.stages.runner import StageCancelled, run_stages

    pipeline_profile = (
        SPATIAL_PROFILE_NAME
        if os.environ.get("RE_SPATIAL_GLOBAL", "").strip().lower() in {"1", "true", "yes", "on"}
        else PROFILE_NAME
    )
    stages = build_stages(pipeline_profile)
    specs = [stage.spec for stage in stages]
    from apps.api import spatial_global_stage as _spatial_global
    ctx = StageContext(
        job_id=job.id, workdir=Path(tempfile.gettempdir()), artifacts={}, params={"session_id": job.entity_id},
        state={
            "segments": {
                "evidence_resolve": seg_evidence_resolve, "evidence_quality": seg_evidence_quality,
                "reconstruct": seg_reconstruct, "compile_validate": seg_compile_validate,
                "changeset_commit": seg_changeset_commit,
            },
            "job_obj": job,
            "spatial_inputs_provider": lambda: _spatial_global.inputs_for_job(job),
            "spatial_store_opener": lambda: _spatial_global.open_store(
                os.environ.get("WORLDSTORE_ROOT", "./data/worldstore"), world.team_id, world.id
            ),
        },
    )
    holder["stage_cancelled"] = ctx.cancel
    ended = [0]

    cancel_before = {"evidence_resolve", "evidence_quality", "reconstruct", "compile_validate"}

    def should_cancel() -> bool:
        # The same boundaries as the former inline _throw_if_cancelled calls: before resolve, before quality,
        # before reconstruction and before compile. There was never a check between validation and the commit (a
        # cancel landing there is graded by the post-commit check in the tail), and none between reconstruction and
        # compile: the fine stages after `reconstruct` only report what the ladder already did.
        if specs[ended[0]].name not in cancel_before:
            return False
        aw(db.refresh(job, attribute_names=["cancel_requested"]))
        return bool(job.cancel_requested)

    quality_profile = (job.payload or {}).get("quality_profile") if isinstance(job.payload, dict) else None
    init_needs, init_basis = build_workload_needs(photo_count=None, quality_profile=quality_profile)
    admission = StageAdmission.from_env(needs=init_needs, basis_by_stage=init_basis)

    def _vram_scope(source: str | None) -> str:
        return "whole_device" if source in ("torch", "nvidia-smi") else "unavailable"

    def _on_defer(stage_name: str, problems: list[str], waited_s: float, snap) -> None:
        if admission is None:
            return
        need = admission.needs.get(stage_name)
        aw_commit_job_fields(
            stage=f"deferred_memory:{stage_name}",
            heartbeat=True,
            admission={
                "state": "deferred",
                "stage": stage_name,
                "reason": "; ".join(problems),
                "waited_s": round(waited_s, 1),
                "need_ram_mb": need.ram_mb if need else None,
                "need_vram_mb": need.vram_mb if need else None,
                "avail_ram_mb": round(snap.avail_ram_mb, 1) if snap.avail_ram_mb is not None else None,
                "free_vram_mb": round(snap.free_vram_mb, 1) if snap.free_vram_mb is not None else None,
                "vram_source": snap.vram_source,
                "vram_scope": _vram_scope(snap.vram_source),
                "basis": admission.basis_by_stage.get(stage_name),
            },
        )

    def _on_admit(adm) -> None:
        if admission is None:
            return
        snap = adm.snapshot
        need = admission.needs.get(adm.stage)
        if adm.decision == "fail":
            state = "refused"
        elif adm.waited_s > 0 or (job.payload or {}).get("admission", {}).get("state") == "deferred":
            state = "admitted"
        else:
            return
        aw_commit_job_fields(
            heartbeat=True,
            admission={
                "state": state,
                "stage": adm.stage,
                "reason": adm.reason,
                "waited_s": round(adm.waited_s, 1),
                "need_ram_mb": need.ram_mb if need else None,
                "need_vram_mb": need.vram_mb if need else None,
                "avail_ram_mb": round(snap.avail_ram_mb, 1) if snap and snap.avail_ram_mb is not None else None,
                "free_vram_mb": round(snap.free_vram_mb, 1) if snap and snap.free_vram_mb is not None else None,
                "vram_source": snap.vram_source if snap else "unknown",
                "vram_scope": _vram_scope(snap.vram_source if snap else None),
                "basis": admission.basis_by_stage.get(adm.stage),
            },
        )

    def _on_stage_end(r) -> None:
        ended.__setitem__(0, ended[0] + 1)
        if admission is not None and r.name == "evidence_resolve" and resolved is not None:
            updated_needs, updated_basis = build_workload_needs(
                photo_count=len(resolved),
                quality_profile=quality_profile,
            )
            admission.needs = updated_needs
            admission.basis_by_stage = updated_basis

    def drive():
        admission = StageAdmission.from_env()  # memory-aware admission + per-stage RSS (RE_MEMORY_ADMISSION=off|record|enforce)
        # The rung's fine stages run INSIDE `reconstruct`, so they are admitted
        # there over their own measured needs (fine_stage_needs); the top-level
        # report stages of the same names do no work. One policy, two need maps.
        ctx.state["stage_admission"] = admission.for_needs(fine_stage_needs()) if admission is not None else None
        return run_stages(
            stages, ctx,
            checkpoints=DurableJobCheckpointStore(
                DbCheckpointStore(get_sessionmaker(), job.team_id, loop=loop,
                                  versions={s.name: s.version for s in specs}),
                abandoned, restore_reconstruct),
            should_cancel=should_cancel, on_end=_on_stage_end,
            on_defer=_on_defer, on_admit=_on_admit,
            pipeline_profile=pipeline_profile, pipeline_version=PIPELINE_VERSION,
            stage_timeouts=_stage_timeouts(),
            admission=admission,  # memory-aware admission + per-stage RSS (RE_MEMORY_ADMISSION=off|record|enforce)
        )

    try:
        manifest = await asyncio.to_thread(drive)
    except StageCancelled:
        raise _JobCancelled(f"job {job.id} cancelled by operator") from None
    required = {s.name: s.required for s in specs}
    fatal = [r for r in manifest.stages if r.status == "failed" and required.get(r.name, True)]
    if fatal:
        # the ORIGINAL exception (type, message, failure_kind, retryable) drives process_next_job's grading
        raise ctx.state.get("stage_exc") or RuntimeError(fatal[0].error or f"required stage {fatal[0].name!r} failed")
    # A failed OPTIONAL stage never aborts an adopted, verified reconstruction: the rung can
    # continue without a fine stage refused by memory admission, and a failed spatial/global
    # pass is documented to grade the job PARTIAL, never FAILED. manifest.grade() is the one
    # grading rule; the failure reasons are kept below.
    if finished_early:  # unchanged / not-adopted: the segment already wrote the payload and sessions
        return manifest.grade(specs)

    # Late cancellation: the flag may have landed while the version was
    # being committed. The adopted version stands (durable work is never
    # un-written), but the job grades CANCELLED -- never SUCCEEDED --
    # with the adopted version recorded for recovery instead of hidden.
    await db.refresh(job, attribute_names=["cancel_requested"])
    cancelled_late = bool(job.cancel_requested)

    # Outcome grading: SUCCEEDED only when the run is clean end to end
    # (successful registration, nothing skipped, no degraded optional
    # stages, no validation warnings). Anything less honest is PARTIAL:
    # a real adopted version with the degradation reasons on record.
    # Failed validation or missing output never reach here (raised above),
    # and a timeout can never become either (it raises before grading).
    # A rough (level <= 1) model is partial by construction: it can never
    # grade as a clean success.
    degraded = list(prog.degraded)
    if skipped_evidence:
        degraded.append(f"{len(skipped_evidence)} skipped evidence item(s)")
    degraded.extend(_stage_facts_degraded(prog.stage_facts))
    degraded.extend(f"optional stage {r.name} failed: {r.error or 'no error recorded'}" for r in manifest.stages
                    if r.status == "failed" and not required.get(r.name, True))
    if colmap_commit_fault:
        degraded.append(f"COLMAP state not persisted ({colmap_commit_fault}); the next run rebuilds from the evidence")
    degraded.extend(f"changed with uncertainty: {u}" for u in decision["uncertainties"])
    for warning in (getattr(validation, "warnings", None) or []):
        degraded.append(f"validation warning: {warning}")
    # A stage that degraded itself (estimated focal length, skipped room layout, ...) makes the job PARTIAL below, so its
    # reason has to be on the record too; a warning already quoted above is not repeated.
    for record in manifest.stages:
        if record.status == "degraded":
            for warning in record.warnings:
                if not any(warning in reason for reason in degraded):
                    degraded.append(f"{record.name} stage: {warning}")
    # manifest.grade() is the one grading rule; `degraded` only supplies the reasons recorded on the payload
    outcome = manifest.grade(specs)

    # Resource admission is part of the outcome's audit trail. Refusals already
    # failed the job above; degradations grade PARTIAL; record-mode notes are
    # kept for diagnostics. The measured reason is carried verbatim -- it is
    # never rewritten into a success claim.
    resource_admission = {
        name: {k: v for k, v in entry.items() if v is not None}
        for name, entry in (ctx.state.get("admission") or {}).items()
        if entry.get("decision") != "admit"
    }

    # The completed reconstruction is a real product event: link it into
    # the application model (session complete + attached world), carry
    # the measured result on the job payload (never invented numbers),
    # and surface it in notifications/activity so world surfaces see it.
    session.world_id = world.id
    session.status = "complete"
    session.processing_completed_at = utcnow()
    # Every other session whose evidence went into this rebuild (a coalesced
    # upload rides on this job) is finished too -- and ONLY those: a session
    # created while this job ran was not part of the union.
    included = {ev.session_id for ev, _ in resolved if ev.session_id} - {session.id}
    if included:
        others = await db.execute(
            select(Session).where(Session.id.in_(included), Session.status == "processing")
        )
        for other in others.scalars().all():
            other.status = "complete"
            other.processing_completed_at = utcnow()
    # RE-MLOPS-000001: what produced this result (commit, seeds, stage + artifact hashes, model checkpoint hashes). Hashing a
    # first-seen checkpoint can take seconds, so it runs off the loop; a failure here is recorded, never allowed to sink the job.
    try:
        from engine.pipeline.stages.run_record import build_run_record
        from engine.pipeline.vertical_slice import VerticalSliceOptions

        run_record = await asyncio.to_thread(build_run_record, manifest, seeds={"pipeline": VerticalSliceOptions().seed})
    except Exception as exc:  # noqa: BLE001
        run_record = {"error": repr(exc)}
    job.payload = {
        "world_id": world.id,
        "version_id": version_row.id,
        "run_record": run_record,
        "registration_status": prog.registration_status,
        "level": prog.level,
        "level_name": prog.level_name,
        "model_state": prog.model_state,
        "outcome": outcome,
        "degraded": degraded,
        "resource_admission": resource_admission,
        "validated": True,
        "adopted": True,
        "verdict": decision["verdict"],
        "changes": changes,
        "points": len(prog.points),
        "points_bytes": len(points_bytes),
        "cameras_registered": len(prog.registered_ids),
        "cameras_bytes": len(cameras_bytes),
        "skipped_evidence": skipped_evidence,
        "scene_identity": scene_info,
        # GET /api/worlds/{id}/compiled-package serves this; only an ADOPTED run records it
        "compiled_package_artifact_uri": ctx.state.get("compiled_package_artifact_uri"),
        **({"evidence_world": holder["evidence_world"]} if holder.get("evidence_world") else {}),
        # the /observations route reads this top-level key
        **({"observations_artifact_uri": uri} if (uri := (prog.stage_facts.get("perception") or {}).get("observations_artifact_uri")) else {}),
        **_spatial_global.facts_for_report(ctx.state.get("spatial_facts")),
    }
    await db.commit()
    _notify_world_version(db, job, world, version_row.id)
    await db.commit()
    if cancelled_late:
        # The operator cancelled while persistence was in flight. The
        # adopted version stands (durable side effects are not rolled
        # back), but the job must not report success it did not observe:
        # CANCELLED with the adopted version identifier for recovery.
        job.payload = {
            **job.payload,
            "outcome": "cancelled",
            "adopted_before_cancel": version_row.id,
        }
        await db.commit()
        return "cancelled"
    return outcome


def _render_points_ply(points) -> bytes:
    """Same binary PLY writer engine.pipeline.artifacts.write_points_ply
    uses, targeting an in-memory buffer instead of a file path -- the
    job commits bytes straight into content-addressed storage rather
    than round-tripping through a temp file on disk."""
    import struct

    n = len(points)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "end_header\n"
    ).encode("ascii")
    body = bytearray()
    for p in points:
        body += struct.pack("<3f", float(p[0]), float(p[1]), float(p[2]))
    return header + bytes(body)


def _registered_camera_poses(prog) -> list:
    """Camera poses of photographs that were actually REGISTERED. A level-0 fusion lays unrelated single-view
    hypotheses side by side purely for display ('relative placement between photographs is UNKNOWN'); serving those
    as cameras told the Studio COLMAP had placed photographs it never registered."""
    registered = set(prog.registered_ids)
    return [p for p in prog.camera_poses if p[0] in registered]


def _uniform_image_size(evidence_rows) -> tuple[int, int] | None:
    """The shared (width, height) of every photo in ``evidence_rows``, or None.

    Honesty rule: a single unknown size, one different size, or an empty
    set means we cannot record one -- never a guess. Sizes come from
    ``metadata_json["image_facts"]`` (measured by evidence.image_check).
    """
    sizes: list[tuple] = []
    for ev in evidence_rows or []:
        meta = getattr(ev, "metadata_json", None) or {}
        facts = meta.get("image_facts") or {}
        w = facts.get("width")
        h = facts.get("height")
        if isinstance(w, bool) or isinstance(h, bool):
            return None
        if not isinstance(w, (int, float)) or not isinstance(h, (int, float)) or w <= 0 or h <= 0:
            return None
        sizes.append((w, h))
    if not sizes:
        return None
    first = sizes[0]
    if any(s != first for s in sizes[1:]):
        return None
    return (int(first[0]), int(first[1]))


def _render_cameras_json(camera_poses, scale_state: str, image_size) -> bytes:
    """Same JSON shape engine.pipeline.artifacts.write_cameras_json
    writes -- kept in sync with that module, in-memory."""
    import json as _json

    payload = {
        "frame": "world (meters, +Y up after frame canonicalization)",
        "scale_state": scale_state,
        "rotation_convention": "camera-to-world quaternion (w, x, y, z)",
        "image_size": list(image_size) if image_size else None,
        "cameras": [
            {"evidence_id": eid, "position_m": list(pos), "rotation_wxyz": list(rot)}
            for eid, pos, rot in camera_poses
        ],
    }
    return _json.dumps(payload, indent=2).encode("utf-8")


def _notify_world_version(db, job, world_row, version_id) -> None:
    """A completed reconstruction is a real product event: surface it in
    notifications and activity so the UI's world surfaces see it."""
    from apps.api.models import Notification

    db.add(Notification(
        id=f"ntf_{uuid.uuid4().hex[:12]}",
        type="world.version_created",
        title="World reconstructed",
        body=f"Version {version_id} created for world {world_row.name}",
        entity_type="world",
        entity_id=world_row.id,
    ))
    db.add(ActivityEvent(
        id=new_id("act"),
        type="world.version_created",
        entity_type="world",
        entity_id=world_row.id,
        summary=f"World '{world_row.name}' version {version_id} created",
    ))


_HANDLERS = {
    PROCESS_EVIDENCE: _run_process_evidence,
    RECONSTRUCT_SESSION: _run_reconstruct_session,
}


def _stale_after_seconds() -> float:
    try:
        return max(0.5, float(os.environ.get("JOB_STALE_AFTER_SECONDS", "300")))
    except ValueError:
        return 300.0


def _heartbeat_interval_seconds() -> float:
    try:
        return max(0.2, float(os.environ.get("JOB_HEARTBEAT_INTERVAL_SECONDS", "5.0")))
    except ValueError:
        return 5.0


def _stage_timeouts() -> dict[str, float]:
    """Per-stage deadlines from ``RE_STAGE_TIMEOUTS_S`` (``name=seconds,name=seconds``). Unset = no per-stage deadline (the job-level
    timeout still applies). A malformed entry is skipped and logged, never fatal."""
    out: dict[str, float] = {}
    for part in (os.environ.get("RE_STAGE_TIMEOUTS_S") or "").split(","):
        name, _, secs = part.strip().partition("=")
        try:
            if name and float(secs) > 0:
                out[name.strip()] = float(secs)
        except ValueError:
            log.warning("ignoring malformed RE_STAGE_TIMEOUTS_S entry %r", part)
    return out


def _job_timeout_seconds() -> float:
    try:
        return max(1.0, float(os.environ.get("JOB_TIMEOUT_SECONDS", "1800")))
    except ValueError:
        return 1800.0


class LeaseLost(RuntimeError):
    """This worker no longer owns the job: it was reaped as stale and requeued (possibly claimed by another worker).
    Whatever this worker still holds in memory is stale, so it must not write any state for the job."""


class JobOutcomeError(RuntimeError):
    """A handler finished but its result cannot be graded as success (unknown outcome, or a required output that the
    outcome promises is not there). Deterministic, so never retried."""

    retryable = False

    def __init__(self, message: str, failure_kind: str = "persistence"):
        super().__init__(message)
        self.failure_kind = failure_kind


_ALLOWED_OUTCOMES = frozenset({"succeeded", "partial", "cancelled"})


def _lease_of(job: Job) -> tuple[str | None, int]:
    """The fencing token of a claimed job: which worker, on which attempt. Both change on every re-claim."""
    return job.worker_id, job.attempts


def _owned(job_id: str, lease: tuple[str | None, int]):
    """WHERE-clause terms that hold only while ``lease`` is still the job's current lease."""
    return (Job.id == job_id, Job.status == JOB_RUNNING, Job.worker_id == lease[0], Job.attempts == lease[1])


async def _run_job_heartbeat(job_id: str, interval_seconds: float = 5.0, lease: tuple[str | None, int] | None = None,
                             lost: asyncio.Event | None = None) -> None:
    """Periodic background task that updates heartbeat_at in the database while a handler runs, preventing false-positive
    staleness reap of long jobs. With a ``lease`` the pulse only counts while this worker still owns the job: a pulse
    that matches no row means the lease was lost (reaped and requeued, maybe re-claimed), so ``lost`` is set and the
    heartbeat stops -- a zombie worker must never keep another worker's job looking alive."""
    from apps.api.db import get_sessionmaker
    from reconstruction.proc import worker_heartbeat

    maker = get_sessionmaker()
    while True:
        try:
            await asyncio.sleep(interval_seconds)
            async with maker() as hb_db:
                where = _owned(job_id, lease) if lease is not None else (Job.id == job_id, Job.status == JOB_RUNNING)
                res = await hb_db.execute(update(Job).where(*where).values(heartbeat_at=utcnow()))
                await hb_db.commit()
                if lease is not None and res.rowcount == 0:
                    log.warning("job %s: lease %s lost (no longer running under this worker/attempt)", job_id, lease)
                    if lost is not None:
                        lost.set()
                    return
                worker_heartbeat(job_id)
        except asyncio.CancelledError:
            break
        except Exception:
            log.debug("Heartbeat pulse skipped/failed for job %s", job_id)


async def _run_with_lease(coro, lost: asyncio.Event, timeout: float):
    """Run a handler coroutine under a timeout AND the lease: if the lease is lost the handler is cancelled (its work
    is superseded) and ``LeaseLost`` is raised; if the timeout elapses ``TimeoutError`` is raised."""
    task = asyncio.ensure_future(coro)
    waiter = asyncio.ensure_future(lost.wait())
    try:
        done, _ = await asyncio.wait({task, waiter}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        if task in done:
            return task.result()
        task.cancel()
        try:
            await task
        except BaseException:  # noqa: BLE001 -- the cancelled handler's own unwinding is not the story here
            pass
        if lost.is_set():
            raise LeaseLost("lease lost while the handler was running")
        raise TimeoutError
    except asyncio.CancelledError:
        # The worker itself is being cancelled (shutdown): the handler must not live on as an orphan task still writing state.
        task.cancel()
        try:
            await task
        except BaseException:  # noqa: BLE001 -- its unwinding is not the story; the cancellation is
            pass
        raise
    finally:
        waiter.cancel()


async def _verify_outcome(db: AsyncSession, job: Job, outcome) -> str:
    """Grade a handler's result. Success is a claim about persisted state, so it is checked, never assumed: the outcome
    must be one the contract defines, and a reconstruction that claims a version must point at one that exists in the
    database and verifies in the WorldStore (no dangling pointer, no corrupt bytes)."""
    if outcome not in _ALLOWED_OUTCOMES:
        raise JobOutcomeError(f"handler returned an unrecognised outcome {outcome!r}; refusing to grade it as success",
                              "invalid_outcome")
    if job.type == RECONSTRUCT_SESSION and outcome in ("succeeded", "partial"):
        version_id = (job.payload or {}).get("version_id")
        if not version_id:
            if outcome == "succeeded":
                raise JobOutcomeError("reconstruction reported success but recorded no world version")
            return outcome
        from apps.api import worldstore_service as ws_svc
        from apps.api.models import WorldVersion

        if await db.get(WorldVersion, version_id) is None:
            raise JobOutcomeError(f"reconstruction reported version {version_id} but no such version row exists")
        try:
            failures = ws_svc.get_store().verify_version(version_id)
        except Exception as exc:  # the store cannot vouch for the version: not a success
            raise JobOutcomeError(f"version {version_id} cannot be verified in the WorldStore: {exc}") from exc
        if failures:
            raise JobOutcomeError(f"version {version_id} failed WorldStore verification: {failures[0]['reason']}")
    return outcome


def _withdrawn_payload(payload: dict | None, status: str) -> dict | None:
    """``payload`` with any handler success claim replaced by the real outcome, or None when there was no such claim.

    A handler writes ``payload["outcome"]`` (and ``validated``/``adopted``) when its own work completed; grading, a dead worker or
    a shutdown can still turn the job into failed / cancelled / queued. The payload must never keep saying "succeeded" for a job
    whose status is not success, so the claim is replaced by the real outcome and the handler's original claim kept under
    ``outcome_claimed_by_handler`` for the audit trail."""
    claimed = (payload or {}).get("outcome")
    if status in (JOB_SUCCEEDED, JOB_PARTIAL) or claimed not in ("succeeded", "partial"):
        return None
    out = {**payload, "outcome_claimed_by_handler": claimed, "outcome": status if status in TERMINAL_STAGE else "retrying"}
    if status != JOB_CANCELLED:  # a cancelled-after-adoption job keeps ``adopted``; anything else did not deliver a result
        out["validated"] = False
    return out


def _withdraw_success_claim(job: Job) -> None:
    fixed = _withdrawn_payload(job.payload, job.status)
    if fixed is not None:
        job.payload = fixed


async def _release_interrupted(seen: tuple) -> None:
    """Hand a job back after this worker was cancelled mid-handler (see ``process_next_job``)."""
    from apps.api.db import get_sessionmaker

    async with get_sessionmaker()() as fresh:
        await _cas_recover(fresh, seen, "shutdown")


async def _finalize_fenced(db: AsyncSession, job: Job, lease: tuple[str | None, int]) -> bool:
    """Write the job's final (or retry) state ONLY while ``lease`` still owns the row, in one compare-and-swap UPDATE.
    Returns False -- after rolling back everything pending, so no stray log or notification is written -- when the lease
    was lost: another worker owns the job now and its state must stand. The ORM object is detached first so its
    pending changes are not flushed unconditionally by autoflush."""
    values = {c: getattr(job, c) for c in ("status", "stage", "progress", "error", "completed_at", "payload")}
    if job.status == JOB_QUEUED:
        values["worker_id"] = None                       # a retry releases the lease
    subject = (job.type, job.entity_type, job.entity_id, job.status)
    db.expunge(job)
    res = await db.execute(update(Job).where(*_owned(job.id, lease)).values(**values).execution_options(synchronize_session=False))
    if res.rowcount == 0:
        await db.rollback()
        now = (await db.execute(select(Job.status, Job.worker_id, Job.attempts).where(Job.id == job.id))).first()
        log.warning("job %s: final write refused: lease %s, row now %s", job.id, lease, tuple(now) if now else None)
        return False
    await _settle_session(db, *subject)                  # same transaction: the session never outlives the job's verdict
    await db.commit()
    return True


async def _settle_session(db: AsyncSession, job_type: str, entity_type: str | None, entity_id: str | None, job_status: str) -> None:
    """A reconstruction that stopped without a result must not leave its session ``processing`` (a permanent spinner for
    work no longer happening). failed -> ``failed``; cancelled -> ``created`` (photos kept, re-runnable). A retry
    (queued), a success (the handler already set ``complete``) and any session that has since moved on are left alone."""
    if job_type != RECONSTRUCT_SESSION or entity_type != "session" or not entity_id:
        return
    target = {JOB_FAILED: "failed", JOB_CANCELLED: "created"}.get(job_status)
    if target is not None:
        await db.execute(update(Session).where(Session.id == entity_id, Session.status == "processing").values(status=target)
                         .execution_options(synchronize_session=False))


async def reap_stale_jobs(db: AsyncSession) -> int:
    """Recover jobs stranded in 'running' by a crashed worker or restart.

    A claimed job heartbeats at claim time and periodically while running.
    A job still marked 'running' past the staleness horizon belongs to a
    dead or crashed worker process and is requeued for pickup (or failed
    if max_attempts reached), ensuring zero lost jobs on worker crash/restart.
    """
    from datetime import timedelta

    cutoff = utcnow() - timedelta(seconds=_stale_after_seconds())
    stale = [tuple(r) for r in (await db.execute(
        select(Job.id, Job.worker_id, Job.attempts, Job.max_attempts, Job.type, Job.entity_type, Job.entity_id)
        .where(Job.status == JOB_RUNNING, Job.heartbeat_at < cutoff))).all()]
    reaped = 0
    for seen in stale:
        if await _cas_recover(db, seen, "stale", Job.heartbeat_at < cutoff):
            reaped += 1
    if reaped:
        log.warning("reaped %d stale running job(s)", reaped)

    # Also check for dead workers
    dead_jobs = get_dead_worker_jobs()
    if dead_jobs:
        log.warning("Found %d dead worker jobs, recovering...", len(dead_jobs))
        for dead_id in dead_jobs:
            row = (await db.execute(select(Job.id, Job.worker_id, Job.attempts, Job.max_attempts, Job.type, Job.entity_type,
                                           Job.entity_id, Job.heartbeat_at)
                                    .where(Job.id == dead_id, Job.status == JOB_RUNNING))).first()
            if row is not None:
                beat = row[7]  # a heartbeat after this read means the worker is alive after all: leave the job alone
                unchanged = Job.heartbeat_at == beat if beat is not None else Job.heartbeat_at.is_(None)
                if await _cas_recover(db, tuple(row[:7]), "dead_worker", unchanged):
                    reaped += 1
            # Process cleanup is independent of who won the row: the dead worker's children are orphans either way.
            await recover_orphaned_jobs(db, dead_id)
            # A dead worker cannot release its memory claims: recover them with the job,
            # or every later admission in this process would keep paying for them.
            from engine.hardware.reservations import global_reservation_book

            released = global_reservation_book().release_owner(f"{dead_id}:")
            if released:
                log.warning("Released %d stale resource reservation(s) for recovered job %s", released, dead_id)
    return reaped


async def _cas_recover(db: AsyncSession, seen: tuple, why: str, *extra_where) -> bool:
    """Requeue (or fail, once attempts are exhausted) a job observed running, in ONE compare-and-swap UPDATE that only
    lands while the row is still exactly what was observed: same id, still running, same worker, same attempt (plus any
    ``extra_where``, e.g. 'heartbeat still stale'). A worker that completes, heartbeats, or loses and re-claims the job
    between the caller's SELECT and this UPDATE matches no row, so nothing is requeued under it and nothing is written.
    The audit log row is added in the same transaction only when the swap succeeded; a lost race rolls back, untouched."""
    seen_id, seen_worker, seen_attempts, max_attempts, job_type, entity_type, entity_id = seen  # as observed
    if seen_attempts >= max_attempts:
        values = {"status": JOB_FAILED, "stage": TERMINAL_STAGE[JOB_FAILED], "completed_at": utcnow(),
                  "error": (f"Worker shut down mid-job after {seen_attempts} attempt(s)" if why == "shutdown"
                            else f"Worker died or job timed out after {seen_attempts} attempt(s)")}
        entry = ("failed", "ERROR", values["error"])
    else:
        values = {"status": JOB_QUEUED, "stage": None, "worker_id": None}
        entry = ("recovered", "WARNING",
                 f"Worker shut down mid-job (attempt {seen_attempts}/{max_attempts}); requeued" if why == "shutdown"
                 else f"Recovered stale job from crashed worker (attempt {seen_attempts}/{max_attempts}); requeued")
    cur_payload = (await db.execute(select(Job.payload).where(Job.id == seen_id))).scalar_one_or_none()
    fixed = _withdrawn_payload(cur_payload, values["status"])
    if fixed is not None:  # a dead worker's success claim must not outlive the requeue/failure that voids it
        values["payload"] = fixed
    elif values["status"] == JOB_QUEUED:
        values["payload"] = {**(cur_payload or {}), "recovered_from": why, "recovered_attempts": seen_attempts}
    res = await db.execute(
        update(Job).where(Job.id == seen_id, Job.status == JOB_RUNNING, Job.worker_id == seen_worker,
                          Job.attempts == seen_attempts, *extra_where)
        .values(**values).execution_options(synchronize_session=False))
    if res.rowcount == 0:
        await db.rollback()
        return False
    db.add(JobLog(id=new_id("log"), job_id=seen_id, stage=entry[0], level=entry[1], message=entry[2],
                  context_json={"attempts": seen_attempts, "reaped": True, "why": why}))
    await _settle_session(db, job_type, entity_type, entity_id, values["status"])
    await db.commit()
    return True


async def claim_next_job(db: AsyncSession, worker_id: str | None = None) -> Job | None:
    """Atomically claim the highest-priority queued job for a worker.

    Uses an atomic compare-and-swap update so multiple concurrent workers
    competing for jobs never claim the same job. Returns the claimed Job
    with status=JOB_RUNNING, or None if no queued job is available or if
    a race was lost to another worker.
    """
    effective_worker_id = worker_id or WORKER_ID
    stmt = (
        select(Job.id)
        .where(Job.status == JOB_QUEUED)
        .order_by(Job.priority.desc(), Job.created_at.asc())
        .limit(1)
    )
    if db.bind and getattr(db.bind.dialect, "name", "") == "postgresql":
        stmt = stmt.with_for_update(skip_locked=True)
    result = await db.execute(stmt)
    cand_id = result.scalar_one_or_none()
    if cand_id is None:
        return None

    now = utcnow()
    claim_res = await db.execute(
        update(Job)
        .where(Job.id == cand_id, Job.status == JOB_QUEUED)
        .values(
            status=JOB_RUNNING,
            worker_id=effective_worker_id,
            attempts=Job.attempts + 1,
            started_at=now,
            heartbeat_at=now,
            progress=0.0,
        )
    )
    if claim_res.rowcount == 0:
        # Another worker claimed it concurrently
        await db.commit()
        return None

    db.add(
        JobLog(
            id=new_id("log"),
            job_id=cand_id,
            stage="started",
            level="INFO",
            message=f"Job claimed and started on worker {effective_worker_id}",
            context_json={"worker_id": effective_worker_id},
        )
    )
    await db.commit()
    job = await db.get(Job, cand_id)
    return job


async def _reset_session_for_finalization(db: AsyncSession, job: Job) -> None:
    """Discard any uncommitted ORM mutations left by an aborted/timed-out handler and
    reload `job` from the database before grading and finalizing."""
    await db.rollback()
    db.expire_all()
    if job in db:
        await db.refresh(job)


async def process_next_job(db: AsyncSession, worker_id: str | None = None) -> Job | None:
    """Claim and run one queued job. Returns the job, or None if queue empty."""
    job = await claim_next_job(db, worker_id=worker_id)
    if job is None:
        return None


    # Register this worker for crash detection
    register_worker(job.id)

    handler = _HANDLERS.get(job.type)
    # Bind subprocess ownership to this job for the handler's duration
    # (propagates into worker threads, so synchronous backends inherit
    # it transparently). Cleared in the finally below.
    set_current_job(job.id)

    # Active heartbeat pulsing while handler runs. The pulse is fenced by the lease (worker + attempt): if this worker is
    # reaped and the job re-claimed, the pulse finds no matching row, trips ``lost`` and stops.
    job_id, lease, lease_lost, abandoned = job.id, _lease_of(job), asyncio.Event(), False
    seen = (job.id, job.worker_id, job.attempts, job.max_attempts, job.type, job.entity_type, job.entity_id)
    heartbeat_task = asyncio.create_task(
        _run_job_heartbeat(job.id, interval_seconds=_heartbeat_interval_seconds(), lease=lease, lost=lease_lost)
    )

    try:
        if handler is None:
            raise RuntimeError(f"No handler for job type {job.type}")
        # Bound every handler: a wedged backend (or lost dependency)
        # must fail this job, never stall the whole queue behind it. A
        # timeout is always a failure -- it can never grade as success.
        # The timeout path tree-kills owned processes first, so a timed
        # out job leaves no live child behind.
        try:
            outcome = await _run_with_lease(handler(db, job), lease_lost, _job_timeout_seconds())
        except TimeoutError as exc:
            terminate_job_procs(job.id)
            await _reset_session_for_finalization(db, job)
            if job.cancel_requested:
                # Timeout and cancel raced: the operator's explicit
                # cancel wins over the timeout failure.
                raise _JobCancelled(
                    f"job {job.id} cancelled by operator (timed out simultaneously)"
                ) from exc
            raise RuntimeError(
                f"job handler timed out after {_job_timeout_seconds():.0f}s"
            ) from exc
        outcome = await _verify_outcome(db, job, outcome)  # success is checked against persisted state, never assumed
        # From here to the fenced write the job row must not be flushed by autoflush: the queries below (the completion
        # notification loads the evidence) would otherwise write the new status UNCONDITIONALLY inside the transaction,
        # and the compare-and-swap (WHERE status = 'running') would then find nothing to swap.
        with db.no_autoflush:
            if outcome == "partial":
                job.status = JOB_PARTIAL
            elif outcome == "cancelled":
                job.status = JOB_CANCELLED
                job.error = (
                    f"cancelled by operator after version "
                    f"{(job.payload or {}).get('version_id')} was adopted; "
                    "version stands, see payload"
                )
            else:
                job.status = JOB_SUCCEEDED
            job.completed_at = utcnow()
            db.add(
                JobLog(
                    id=new_id("log"),
                    job_id=job.id,
                    stage=job.stage or "completed",
                    level="INFO",
                    message=f"Job finished with status {job.status}",
                    context_json={"progress": job.progress, "status": job.status},
                )
            )
            await _emit_completion(db, job)
    except asyncio.CancelledError:
        # The worker itself is being shut down (API stop / restart) while the handler ran. The row is still ``running`` under
        # this lease and nothing graded it, so it must neither stay ``running`` with a heartbeat that keeps it looking alive nor
        # ever read as succeeded: stop the pulse, kill owned children, and hand the job back (requeued, or failed once its
        # attempts are used up) in one fenced write on a fresh session; then let the cancellation propagate.
        heartbeat_task.cancel()
        terminate_job_procs(job_id)
        try:
            await asyncio.shield(_release_interrupted(seen))
        except BaseException:  # noqa: BLE001 -- the reaper recovers it from the stale heartbeat if this write cannot land
            log.warning("job %s: could not hand the job back on shutdown; the reaper will recover it", job_id, exc_info=True)
        try:
            await db.rollback()
            db.expire_all()
        except BaseException:  # noqa: BLE001
            pass
        set_current_job(None)
        unregister_worker(job_id)
        discard_job(job_id)
        raise
    except LeaseLost as exc:
        # Superseded: the job was requeued (and maybe re-claimed). Its state now belongs to the current lease holder, so
        # this worker writes nothing -- not a status, not a log -- and only cleans up what it owns locally.
        log.warning("job %s: %s; abandoning this attempt without writing state", job_id, exc)
        terminate_job_procs(job_id)
        await db.rollback()
        db.expire_all()
        abandoned = True
    except _JobCancelled as exc:
        log.warning("job %s cancelled: %s", job.id, exc)
        terminate_job_procs(job.id)
        await _reset_session_for_finalization(db, job)
        job.status = JOB_CANCELLED
        job.error = f"cancelled by operator: {exc}"
        job.completed_at = utcnow()
        db.add(
            JobLog(
                id=new_id("log"),
                job_id=job.id,
                stage="cancelled",
                level="WARNING",
                message=f"Job cancelled: {job.error}",
                context_json={"cancel_requested": True},
            )
        )
    except Exception as exc:
        log.exception("job %s failed", job.id)

        terminate_job_procs(job.id)
        try:
            await _reset_session_for_finalization(db, job)
        except Exception:
            log.warning("job %s: could not reset session before failure grading", job.id, exc_info=True)
        # Log full traceback internally; store safe concise message on job row (T-6.8 / T-1.3)
        job.error = f"{type(exc).__name__}: {str(exc).strip() or 'Internal processing failure'}"
        job.payload = {**(job.payload or {}), "traceback_logged": True}
        # Failure classification for the user-facing state (NEEDS MORE
        # EVIDENCE vs FAILED): carried on the payload, never inferred from text.
        kind = getattr(exc, "failure_kind", None)
        if kind:
            job.payload = {**(job.payload or {}), "failure_kind": kind}
        # A failure that arrives with a pending cancel request grades as
        # CANCELLED (operator intent wins); otherwise failed/retry.
        # Refresh only the flag: nothing else pending here is disturbed,
        # and a refresh failure must not mask the original error.
        try:
            await db.refresh(job, attribute_names=["cancel_requested"])
            cancelled = bool(job.cancel_requested)
        except Exception:
            cancelled = False
        if cancelled:
            terminate_job_procs(job.id)
            job.status = JOB_CANCELLED
            job.error = f"cancelled by operator: {job.error}"
            job.completed_at = utcnow()
        elif job.attempts >= job.max_attempts or getattr(exc, "retryable", True) is False:
            # deterministic failures (no usable evidence, every level failed)
            # cannot succeed on a retry: fail now, don't loop the queue
            job.status = JOB_FAILED
            job.completed_at = utcnow()
            db.add(
                JobLog(
                    id=new_id("log"),
                    job_id=job.id,
                    stage=job.stage or "failed",
                    level="ERROR",
                    message=f"Job execution failed: {job.error}",
                    context_json={
                        "error_summary": job.error,
                        "failure_kind": kind,
                        "attempts": job.attempts,
                        "retryable": False,
                    },
                )
            )
        else:
            job.status = JOB_QUEUED
            job.stage = None
            db.add(
                JobLog(
                    id=new_id("log"),
                    job_id=job.id,
                    stage="retry_queued",
                    level="WARNING",
                    message=f"Job attempt {job.attempts} failed (will retry): {job.error}",
                    context_json={"error": job.error, "attempts": job.attempts, "retryable": True},
                )
            )
    try:
        if not abandoned:
            _withdraw_success_claim(job)
            if job.status in TERMINAL_STAGE:
                job.stage = TERMINAL_STAGE[job.status]
                if job.status in (JOB_SUCCEEDED, JOB_PARTIAL):
                    job.progress = 100.0
            # One compare-and-swap write, valid only while this worker still holds the lease (see _finalize_fenced).
            if not await _finalize_fenced(db, job, lease):
                log.warning("job %s: lease lost before the final write; the current lease holder's state stands", job_id)
    finally:
        heartbeat_task.cancel()
        try:
            await heartbeat_task
        except asyncio.CancelledError:
            pass
        # Ownership cleanup is unconditional: even if the final commit
        # itself raises, the next claim rebinds context and the registry
        # never accumulates dead entries.
        set_current_job(None)
        unregister_worker(job_id)
        discard_job(job_id)
        db.expire_all()
        if seen[4] == RECONSTRUCT_SESSION:
            _release_job_models()
    return await db.get(Job, job_id, populate_existing=True)  # the row as it stands now (not this worker's stale copy)


async def _emit_completion(db: AsyncSession, job: Job) -> None:
    from apps.api.models import Notification

    if job.entity_type == "evidence" and job.type == PROCESS_EVIDENCE:
        evidence = await db.get(Evidence, job.entity_id)
        if evidence is not None:
            db.add(
                Notification(
                    id=f"ntf_{uuid.uuid4().hex[:12]}",
                    type="evidence.processed",
                    title="Evidence processed",
                    body=evidence.name,
                    entity_type="evidence",
                    entity_id=evidence.id,
                )
            )


TRASH_SWEEP_INTERVAL_SECONDS = 24 * 3600


async def sweep_trash(db: AsyncSession) -> int:
    """Permanently delete worlds that have sat in the trash for 30+ days (see apps/api/world_lifecycle.py)."""
    from apps.api.world_lifecycle import purge_expired_trash

    purged = await purge_expired_trash(db)
    if purged:
        log.info("trash sweep purged %d world(s): %s", len(purged), [p["id"] for p in purged])
    return len(purged)


async def worker_loop(poll_seconds: float = 1.0) -> None:
    """Background worker. Started with the API process or standalone worker daemon."""
    from apps.api.db import get_sessionmaker

    maker = get_sessionmaker()
    # A previous process may have died mid-job: reap once at startup so
    # stranded 'running' jobs become pickable again instead of wedging.
    # Also recover any jobs whose worker processes died.
    try:
        async with maker() as db:
            await reap_stale_jobs(db)
            # Recover any jobs whose worker processes died
            await recover_orphaned_jobs(db)
    except Exception:
        log.exception("startup recovery failed")
    next_trash_sweep = 0.0
    while True:
        try:
            if time.monotonic() >= next_trash_sweep:
                next_trash_sweep = time.monotonic() + TRASH_SWEEP_INTERVAL_SECONDS
                async with maker() as db:
                    await sweep_trash(db)
            async with maker() as db:
                await reap_stale_jobs(db)
                # Check for dead workers periodically
                dead_jobs = get_dead_worker_jobs()
                if dead_jobs:
                    log.warning("Found %d dead worker jobs, recovering...", len(dead_jobs))
                    await recover_orphaned_jobs(db, None)
                job = await process_next_job(db)
            if job is None:
                await asyncio.sleep(poll_seconds)
        except asyncio.CancelledError:
            log.info("worker_loop received cancellation")
            break
        except Exception:
            log.exception("worker loop error")
            await asyncio.sleep(poll_seconds * 2)
