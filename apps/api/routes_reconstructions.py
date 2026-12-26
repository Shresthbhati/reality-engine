"""Routes: the one-action product surface.

    POST /api/reconstructions        photos in -> (world, session, evidence, job) out
    GET  /api/worlds/{id}/status     everything the UI needs to show a world's state

The user never creates a World or Session or attaches anything: the first
evidence creates both, later evidence joins the SAME world, and the
reconstruction job rebuilds that world from the union of its evidence.
Worlds/Sessions/Jobs remain available as advanced routes.
"""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from fastapi import APIRouter, Depends, Form, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api import jobs as jobrunner
from apps.api import worldstore_service
from apps.api.auth import AuthContext, get_auth_context
from apps.api.db import get_db
from apps.api.models import (
    ActivityEvent,
    Evidence,
    Job,
    Location,
    Session,
    Upload,
    World,
    WorldVersion,
    new_id,
    utcnow,
)
from apps.api.reconstruction_state import (
    ACTIVE_STATES,
    LABELS,
    batch_headline,
    derive_state,
    failure_message,
)
from apps.api.routes_misc import (
    _max_files_per_session,
    _max_upload_bytes,
    _read_bounded_upload,
    _safe_filename,
    vet_upload,
)
from apps.api.storage import store_bytes
from apps.api.tenancy import assert_visible, team_stamp, world_scope
from engine.pipeline.facade import summarize_capture_quality
from evidence.image_check import DECLARABLE_CLASSES, inspect_image

reconstructions = APIRouter(prefix="/api/reconstructions", tags=["reconstructions"])
world_status = APIRouter(prefix="/api/worlds", tags=["reconstructions"], dependencies=[Depends(world_scope)])

MAX_FILES_PER_REQUEST = 300
#: frames kept from one video (evenly spaced in time; the video itself is
#: also stored as evidence). "Never blindly process every frame."
VIDEO_FRAME_BUDGET = 24


class ImportFromPathIn(BaseModel):
    """Request body for POST /api/reconstructions/from-path.

    ``path`` is a local directory or media file on this machine. The API reads
    the disk itself -- remote callers are refused (403) before any path is
    touched.
    """
    path: str
    name: str | None = None
    world_id: str | None = None
    session_id: str | None = None
    evidence_class: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    altitude: float | None = None
    accuracy: float | None = None
    heading: float | None = None
    speed: float | None = None
    dense_cpu: bool = False


def _pick_video_frames(path: str, candidates):
    """(selected_candidates, selection_label): sharp, well-spaced keyframes (capture_quality.pick_keyframes); falls
    back to the repo's uniform-time policy if scoring fails or leaves fewer than 2 frames."""
    from engine.pipeline.facade import score_and_pick_video_frames
    from evidence.frames import UniformTimeSamplingStrategy

    try:
        scores, idx = score_and_pick_video_frames(path, len(candidates), VIDEO_FRAME_BUDGET)
        if len(idx) >= 2:
            return [candidates[i] for i in idx], f"sharpness_ranked_windows(target={VIDEO_FRAME_BUDGET})"
    except Exception:  # cv2 missing / decode trouble: the old policy still works
        pass
    return (UniformTimeSamplingStrategy(target_count=VIDEO_FRAME_BUDGET).select(candidates),
            f"uniform_time_sampling(target={VIDEO_FRAME_BUDGET})")


async def _video_frames(path, fname: str, evidence_class: str | None):
    """(frames, problem): sample the video with the repo's frame-selection policy
    and return decodable frames as (name, jpeg_bytes, digest, facts_dict, extra_meta).
    ``problem`` is a human reason when the video cannot yield usable frames."""
    from evidence.importers import _enumerate_video_candidates, _extract_selected_frames

    try:
        candidates, container = await asyncio.to_thread(_enumerate_video_candidates, str(path))
        selected, selection = await asyncio.to_thread(_pick_video_frames, str(path), candidates)
        extracted = await asyncio.to_thread(_extract_selected_frames, str(path), selected)
    except Exception as exc:  # corrupt/unsupported container, no cv2, ...
        return [], f"video could not be read ({type(exc).__name__}: {exc})"
    stem = PurePosixPath(fname).stem
    by_index = {c.frame_index: c for c in selected}
    frames = []
    for idx, jpeg in extracted:
        digest, fpath = store_bytes(jpeg)
        facts = inspect_image(fpath, evidence_class)
        if not facts.ok:
            continue
        cand = by_index[idx]
        frames.append((f"{stem}#frame-{idx:06d}.jpg", jpeg, digest, facts.to_dict(), {
            "source_video": fname, "frame_index": idx, "video_timestamp_s": cand.timestamp_s,
            "fps": container.get("fps"), "selection": selection, "frames_seen": len(candidates),
        }))
    if not frames:
        return [], "no decodable frames could be extracted from the video"
    return frames, None


@reconstructions.post("", status_code=202)
async def create_reconstruction(
    files: list[UploadFile],
    world_id: str | None = Form(default=None),
    session_id: str | None = Form(default=None),
    name: str | None = Form(default=None),
    evidence_class: str | None = Form(default=None),
    latitude: float | None = Form(default=None),
    longitude: float | None = Form(default=None),
    altitude: float | None = Form(default=None),
    accuracy: float | None = Form(default=None),
    heading: float | None = Form(default=None),
    speed: float | None = Form(default=None),
    dense_cpu: bool = Form(default=False),
    filter_duplicates: bool = Form(default=False),
    plane_sweep_max_views: int | None = Form(default=None, ge=2, le=8),
    plane_sweep_stride: int | None = Form(default=None, ge=1, le=8),
    plane_sweep_planes: int | None = Form(default=None, ge=8, le=128),
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth_context),
) -> dict:
    """Build (or improve) a world from photographs.

    No world_id -> a new World is created. With world_id -> the photos join
    that World and its model is rebuilt from ALL of its evidence."""
    from apps.api.validation import (
        require_finite,
        require_latitude,
        require_longitude,
        require_name,
    )

    await assert_visible(db, World, world_id, auth)  # a foreign world is a 404 before any file is read
    if world_id is None and auth.tenant_id != "default":
        from apps.api.billing_service import check_scan_quota
        has_quota, quota_reason = await check_scan_quota(db, auth.tenant_id)
        if not has_quota:
            raise HTTPException(status_code=402, detail=quota_reason)
    if not files:
        raise HTTPException(422, "no files were provided")
    if len(files) > MAX_FILES_PER_REQUEST:
        raise HTTPException(413, f"at most {MAX_FILES_PER_REQUEST} files per request")
    if evidence_class is not None and evidence_class not in DECLARABLE_CLASSES:
        raise HTTPException(422, f"evidence_class must be one of {sorted(DECLARABLE_CLASSES)}")
    if (latitude is None) != (longitude is None):
        raise HTTPException(422, "latitude and longitude must be given together")

    dense_cfg = {"enabled": True, "max_views": plane_sweep_max_views, "stride": plane_sweep_stride,
                 "planes": plane_sweep_planes}
    accepted: list[tuple[str, str | None, bytes, str, str, dict, dict]] = []
    rejected: list[dict] = []
    for f in files:
        data = await _read_bounded_upload(f)
        fname = _safe_filename(f.filename)
        if not data:
            rejected.append({"name": fname, "reason": "empty file"})
            continue
        try:
            kind = vet_upload(fname, f.content_type, data)
        except ValueError as exc:
            rejected.append({"name": fname, "reason": str(exc)})
            continue
        digest, path = store_bytes(data)
        if kind == "photo":
            facts = inspect_image(path, evidence_class)
            if not facts.ok:
                rejected.append({"name": fname, "reason": facts.reason})
                continue
            facts_dict = facts.to_dict()
            ph_int = None
            try:
                from evidence.dedup import compute_phash, hash_to_hex
                ph_int = compute_phash(path)
                facts_dict["phash"] = hash_to_hex(ph_int)
            except Exception:
                logging.getLogger(__name__).warning("perceptual hash failed", exc_info=True)
            accepted.append((fname, f.content_type, data, kind, digest, facts_dict,
                             {"_path": str(path), "_phash": ph_int, "_sharpness": facts.sharpness or 0.0}))
        elif kind == "video":
            frames, problem = await _video_frames(path, fname, evidence_class)
            if problem:
                rejected.append({"name": fname, "reason": problem})
                continue
            # the original video is kept as evidence (never re-encoded); its
            # sampled frames are DERIVED photo evidence that carry its identity
            seen = int(frames[0][4].get("frames_seen", len(frames)))
            accepted.append((fname, f.content_type, data, kind, digest, {},
                             {"frames_extracted": len(frames), "frames_seen": seen, "frames_kept": len(frames),
                              "duplicates_dropped": max(seen - len(frames), 0)}))
            for fr_name, jpeg, fr_digest, fr_facts, fr_meta in frames:
                accepted.append((fr_name, "image/jpeg", jpeg, "photo", fr_digest, fr_facts, fr_meta))
        elif kind == "point_cloud":
            meta = {}
            if fname.lower().endswith(".ply"):
                from evidence.importers import _parse_ply_header
                p_meta = _parse_ply_header(data)
                meta["point_cloud_format"] = "ply"
                if p_meta.get("vertex_count") is not None:
                    meta["vertex_count"] = p_meta.get("vertex_count")
            elif fname.lower().endswith(".pcd"):
                from evidence.importers import _parse_pcd_header
                p_meta = _parse_pcd_header(data)
                meta["point_cloud_format"] = "pcd"
                if p_meta.get("point_count") is not None:
                    meta["vertex_count"] = p_meta.get("point_count")
            elif fname.lower().endswith((".las", ".laz")):
                meta["point_cloud_format"] = "las"
            accepted.append((fname, f.content_type, data, kind, digest, meta, {}))
        elif kind == "mesh":
            meta = {}
            if fname.lower().endswith(".obj"):
                v_count = data.count(b"\nv ") + (1 if data.startswith(b"v ") else 0)
                meta["mesh_format"] = "obj"
                meta["vertex_count"] = v_count
            elif fname.lower().endswith((".gltf", ".glb")):
                meta["mesh_format"] = "glb" if data.startswith(b"glTF") else "gltf"
            accepted.append((fname, f.content_type, data, kind, digest, meta, {}))
        else:
            accepted.append((fname, f.content_type, data, kind, digest, {}, {}))

    photos = [a for a in accepted if a[3] == "photo"]
    if photos and len(photos) > 1:
        try:
            from evidence.dedup import deduplicate_images
            photo_items = [(a[0], a[6]["_path"]) for a in photos if a[6].get("_path")]
            quality_map = {a[0]: a[6].get("_sharpness", 0.0) for a in photos}
            dedup_res = deduplicate_images(photo_items, hash_type="phash", quality_scores=quality_map)
            dup_records = {d.duplicate_id: d for d in dedup_res.duplicates}
            if filter_duplicates and dup_records:
                filtered_accepted = []
                for a in accepted:
                    if a[0] in dup_records:
                        d = dup_records[a[0]]
                        rejected.append({
                            "name": a[0],
                            "reason": f"near_duplicate of {d.canonical_id} (pHash distance {d.distance})"
                        })
                    else:
                        filtered_accepted.append(a)
                accepted = filtered_accepted
                photos = [a for a in accepted if a[3] == "photo"]
            elif dup_records:
                for a in photos:
                    if a[0] in dup_records:
                        d = dup_records[a[0]]
                        a[6]["near_duplicate_of"] = d.canonical_id
                        a[6]["phash_distance"] = d.distance
        except Exception:
            logging.getLogger(__name__).warning("near-duplicate check failed", exc_info=True)

    for a in accepted:
        if isinstance(a[6], dict):
            a[6].pop("_path", None)
            a[6].pop("_phash", None)
            a[6].pop("_sharpness", None)

    point_clouds_or_meshes = [a for a in accepted if a[3] in ("point_cloud", "mesh")]
    if not photos and not point_clouds_or_meshes:
        raise HTTPException(422, {
            "message": "none of the files is a usable photograph, point cloud, or mesh",
            "rejected": rejected,
        })

    # F1: warn before reconstructing. Never blocks: a failure here must not stop the upload.
    capture_quality = None
    try:
        from engine.pipeline.facade import assess_capture_quality

        qa = await asyncio.to_thread(assess_capture_quality, [(a[0], a[2]) for a in photos])
        if qa.get("available"):
            for a in photos:
                a[6]["capture_quality"] = qa["photos"].get(a[0])
            capture_quality = {"summary": qa["summary"], "provisional_note": qa["provisional_note"],
                               "photos": {k: {"verdict": v["verdict"], "reasons": v["reasons"]}
                                          for k, v in qa["photos"].items()}}
    except Exception:
        capture_quality = None

    now = datetime.now(timezone.utc)
    if world_id:
        world = await db.get(World, world_id)
        if world is None:
            raise HTTPException(404, "World not found")
    else:
        world = World(
            id=new_id("wld"),
            owner_id=auth.user_id,
            team_id=team_stamp(auth),
            name=require_name(name or f"Reconstruction {now:%Y-%m-%d %H:%M}", "world name"),
            latitude=require_latitude(latitude) if latitude is not None else None,
            longitude=require_longitude(longitude) if longitude is not None else None,
        )
        db.add(world)
        db.add(ActivityEvent(id=new_id("act"), type="world.created", entity_type="world",
                             entity_id=world.id, summary=f"World '{world.name}' created from photos"))
        await db.flush()

    if session_id:
        session = await db.get(Session, session_id)
        if session is None:
            raise HTTPException(404, "Session not found")
        if session.world_id != world.id:
            raise HTTPException(400, "Session does not belong to this world")
    else:
        session = Session(
            id=new_id("ses"), name=f"Capture {now:%Y-%m-%d %H:%M:%S}", status="uploaded",
            owner_id=auth.user_id, team_id=world.team_id or team_stamp(auth), world_id=world.id, uploaded_at=utcnow(), captured_at=now,
        )
        db.add(session)
        await db.flush()

    gps = None
    ev_out = []
    for fname, mime, data, kind, digest, facts, extra_meta in accepted:
        up = Upload(id=new_id("upl"), team_id=session.team_id, session_id=session.id, status="completed", filename=fname,
                    mime_type=mime, size=len(data), checksum=digest,
                    artifact_uri=f"sha256://{digest}", completed_at=utcnow())
        db.add(up)
        await db.flush()
        meta = {"verified": True, "verified_at": now.isoformat(), "verified_by": "ingest sha256"}
        if facts:
            meta["image_facts"] = facts
            if facts.get("gps") and gps is None:
                gps = tuple(facts["gps"])
        if evidence_class:
            meta["declared_evidence_class"] = evidence_class
        meta.update(extra_meta)
        ev = Evidence(id=new_id("ev"), team_id=session.team_id, name=fname, type=kind, session_id=session.id, upload_id=up.id,
                      processing_state="processed", mime_type=mime, size=len(data), checksum=digest,
                      artifact_uri=up.artifact_uri, metadata_json=meta, processed_at=utcnow())
        db.add(ev)
        if latitude is not None and longitude is not None:
            db.add(Location(
                id=new_id("loc"),
                entity_type="evidence",
                entity_id=ev.id,
                latitude=require_latitude(latitude),
                longitude=require_longitude(longitude),
                altitude=require_finite(altitude, "altitude") if altitude is not None else None,
                accuracy=require_finite(accuracy, "accuracy") if accuracy is not None else None,
                heading=require_finite(heading, "heading") if heading is not None else None,
                speed=require_finite(speed, "speed") if speed is not None else None,
                source="device",
                captured_at=utcnow(),
            ))
        ev_out.append({"id": ev.id, "name": fname, "type": kind, "evidence_class": facts.get("evidence_class")})
    # location: only what a device / the file itself actually reported
    if latitude is not None and longitude is not None:
        db.add(Location(id=new_id("loc"), entity_type="session", entity_id=session.id,
                        latitude=require_latitude(latitude), longitude=require_longitude(longitude),
                        altitude=require_finite(altitude, "altitude") if altitude is not None else None,
                        accuracy=require_finite(accuracy, "accuracy") if accuracy is not None else None,
                        heading=require_finite(heading, "heading") if heading is not None else None,
                        speed=require_finite(speed, "speed") if speed is not None else None,
                        source="device", captured_at=utcnow()))
    elif gps is not None:
        db.add(Location(id=new_id("loc"), entity_type="session", entity_id=session.id,
                        latitude=gps[0], longitude=gps[1], source="exif", captured_at=utcnow()))
    db.add(ActivityEvent(id=new_id("act"), type="evidence.created", entity_type="session",
                         entity_id=session.id, summary=f"{len(accepted)} file(s) added to '{world.name}'"))
    await db.flush()

    job_id = None
    coalesced = False
    if photos:
        # A reconstruction still waiting in the queue for this world will read the
        # union of evidence when it runs, so it already covers this batch.
        queued = (await db.execute(
            select(Job).where(Job.type == jobrunner.RECONSTRUCT_SESSION, Job.status == "queued",
                              Job.entity_id.in_(select(Session.id).where(Session.world_id == world.id)))
        )).scalars().first()
        if queued is not None:
            job, coalesced = queued, True
            if dense_cpu:       # the queued run reads the union of evidence, so it must also honour this opt-in
                job.payload = {**(job.payload or {}), "dense_cpu": dense_cfg}
        else:
            job = jobrunner.enqueue_job(db, jobrunner.RECONSTRUCT_SESSION, "session", session.id,
                                        payload={"dense_cpu": dense_cfg} if dense_cpu else None, team_id=session.team_id)
            coalesced = False
        job_id = job.id
        session.status = "processing"
        session.processing_started_at = utcnow()
    else:
        session.status = "completed"
        session.processing_finished_at = utcnow()
    await db.commit()
    res = {
        "world_id": world.id, "session_id": session.id, "job_id": job_id,
        "evidence": ev_out, "rejected": rejected, "coalesced": coalesced,
        "created_world": world_id is None,
        "capture_quality": capture_quality,
    }
    video_metas = [a[6] for a in accepted if a[3] == "video"]
    if video_metas:
        res["frames_seen"] = sum(int(m.get("frames_seen", 0)) for m in video_metas)
        res["frames_kept"] = sum(int(m.get("frames_kept", 0)) for m in video_metas)
        res["duplicates_dropped"] = sum(int(m.get("duplicates_dropped", 0)) for m in video_metas)
    return res


def _resolve_local_import_path(raw: str) -> Path:
    """Resolve a local import path and reject traversal or escaping file symlinks."""
    raw = (raw or "").strip()
    if not raw:
        raise HTTPException(422, "path is required")
    src = Path(os.path.expandvars(os.path.expanduser(raw)))
    if ".." in src.parts:
        raise HTTPException(422, "path traversal is not allowed")
    try:
        resolved = src.resolve(strict=True)
    except FileNotFoundError as exc:
        raise HTTPException(404, f"path does not exist on this machine: {raw}") from exc
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(422, f"invalid local path: {exc}") from exc
    if not resolved.is_dir() and not resolved.is_file():
        raise HTTPException(422, "path is not a file or directory")
    if src.is_symlink() and resolved.is_file():
        try:
            resolved.relative_to(src.parent.resolve(strict=True))
        except (OSError, ValueError):
            raise HTTPException(422, "symlink escape is not allowed") from None
    return resolved


@reconstructions.post("/from-path", status_code=202)
async def import_from_path(
    body: ImportFromPathIn,
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth_context),
) -> dict:
    """Import photos/video from a local directory or file into a reconstruction.

    The API reads the disk itself. Remote callers are refused (403) before any
    path is touched. Returns the world/session/job identifiers plus the
    imported evidence details.
    """
    # Local-only enforcement: prove remote callers cannot probe local paths.
    if not auth.is_loopback:
        raise HTTPException(403, "local-path import is only available from this machine")

    from apps.api.validation import (
        require_latitude,
        require_longitude,
        require_name,
    )

    if body.evidence_class is not None and body.evidence_class not in DECLARABLE_CLASSES:
        raise HTTPException(422, f"evidence_class must be one of {sorted(DECLARABLE_CLASSES)}")
    if (body.latitude is None) != (body.longitude is None):
        raise HTTPException(422, "latitude and longitude must be given together")

    # Resolve before any file is read; reject traversal and symlink escapes.
    p = _resolve_local_import_path(body.path)

    # Visibility check: a foreign world is a 404 before any file is read.
    await assert_visible(db, World, body.world_id, auth)
    if body.world_id is None and auth.tenant_id != "default":
        from apps.api.billing_service import check_scan_quota

        has_quota, quota_reason = await check_scan_quota(db, auth.tenant_id)
        if not has_quota:
            raise HTTPException(status_code=402, detail=quota_reason)

    # Collect media files from the path. Non-media files are rejected
    # individually; an empty result (no media at all) is a 422.
    size_limit = _max_upload_bytes()
    max_files = _max_files_per_session()
    source_files: list[Path] = []
    if p.is_dir():
        # the folder and every folder below it (a room is often shot as one subfolder per wall); symlinked folders are not followed
        def _walk_sorted(top: Path):
            for root, dirs, files in os.walk(top, followlinks=False):
                dirs.sort()
                for name in sorted(files):
                    yield Path(root) / name

        for candidate in _walk_sorted(p):
            if candidate.is_symlink():
                try:
                    resolved = candidate.resolve(strict=True)
                except (OSError, RuntimeError, ValueError):
                    continue
                try:
                    resolved.relative_to(p)
                except ValueError:
                    raise HTTPException(422, f"symlink escape is not allowed: {candidate.name}") from None
                if not resolved.is_file():
                    continue
                candidate = resolved
            elif not candidate.is_file():
                continue
            if len(source_files) >= max_files:
                raise HTTPException(413, f"at most {max_files} files may be imported from one path")
            source_files.append(candidate)
    else:
        source_files = [p]
    if not source_files:
        raise HTTPException(
            422, {"message": "no photos or videos in path", "path": str(p)}
        )

    # Read, validate, and store each source file.
    accepted: list[tuple] = []
    rejected: list[dict] = []
    oversized: list[str] = []  # names refused for size alone: if that is ALL that went wrong, the answer is 413, not "no media"
    for fpath in source_files:
        try:
            if fpath.stat().st_size > size_limit:
                rejected.append({"name": fpath.name, "reason": f"file exceeds {size_limit} bytes"})
                oversized.append(fpath.name)
                continue
            data = fpath.read_bytes()
        except OSError as exc:
            rejected.append({"name": fpath.name, "reason": f"cannot read file ({exc})"})
            continue
        if not data:
            rejected.append({"name": fpath.name, "reason": "empty file"})
            continue
        if len(data) > size_limit:
            rejected.append({"name": fpath.name, "reason": f"file exceeds {size_limit} bytes"})
            oversized.append(fpath.name)
            continue
        try:
            kind = vet_upload(fpath.name, None, data)
        except ValueError as exc:
            rejected.append({"name": fpath.name, "reason": str(exc)})
            continue
        digest, stored_path = store_bytes(data)
        if kind == "photo":
            from evidence.image_check import inspect_image as _inspect_image

            facts = _inspect_image(str(stored_path), body.evidence_class)
            if not facts.ok:
                rejected.append({"name": fpath.name, "reason": facts.reason})
                continue
            facts_dict = facts.to_dict()
            ph_int = None
            try:
                from evidence.dedup import compute_phash, hash_to_hex

                ph_int = compute_phash(str(stored_path))
                facts_dict["phash"] = hash_to_hex(ph_int)
            except Exception:
                logging.getLogger(__name__).warning("perceptual hash failed", exc_info=True)
            accepted.append(
                (
                    fpath.name,
                    None,
                    data,
                    kind,
                    digest,
                    facts_dict,
                    {
                        "_path": str(stored_path),
                        "_phash": ph_int,
                        "_sharpness": facts.sharpness or 0.0,
                    },
                )
            )
        elif kind == "video":
            frames, problem = await _video_frames(str(stored_path), fpath.name, body.evidence_class)
            if problem:
                rejected.append({"name": fpath.name, "reason": problem})
                continue
            seen = int(frames[0][4].get("frames_seen", len(frames))) if frames else 0
            accepted.append(
                (
                    fpath.name,
                    None,
                    data,
                    kind,
                    digest,
                    {},
                    {
                        "frames_extracted": len(frames),
                        "frames_seen": seen,
                        "frames_kept": len(frames),
                        "duplicates_dropped": max(seen - len(frames), 0),
                    },
                )
            )
            for fr_name, jpeg, fr_digest, fr_facts, fr_meta in frames:
                accepted.append((fr_name, "image/jpeg", jpeg, "photo", fr_digest, fr_facts, fr_meta))
        else:
            accepted.append((fpath.name, None, data, kind, digest, {}, {}))

    # Byte-identical files (same sha256) are one piece of evidence: a second row would violate the per-session
    # UNIQUE(team_id, session_id, checksum) and turn the whole import into a 500. Keep the first, report the rest.
    seen_digest: dict[str, str] = {}
    unique: list[tuple] = []
    for a in accepted:
        first = seen_digest.setdefault(a[4], a[0])
        if first != a[0]:
            rejected.append({"name": a[0], "reason": f"identical to {first} (same file content)"})
        else:
            unique.append(a)
    accepted = unique

    if not accepted and oversized and len(oversized) == len(rejected):
        raise HTTPException(
            413, f"{', '.join(oversized[:5])} exceeds the {size_limit}-byte upload limit; split the capture or raise UPLOAD_MAX_BYTES"
        )

    # Deduplicate photos by perceptual hash (same as POST /api/reconstructions).
    photos = [a for a in accepted if a[3] == "photo"]
    if photos and len(photos) > 1:
        try:
            from evidence.dedup import deduplicate_images

            photo_items = [(a[0], a[6]["_path"]) for a in photos if a[6].get("_path")]
            quality_map = {a[0]: a[6].get("_sharpness", 0.0) for a in photos}
            dedup_res = deduplicate_images(photo_items, hash_type="phash", quality_scores=quality_map)
            dup_records = {d.duplicate_id: d for d in dedup_res.duplicates}
            if dup_records:
                for a in photos:
                    if a[0] in dup_records:
                        d = dup_records[a[0]]
                        a[6]["near_duplicate_of"] = d.canonical_id
                        a[6]["phash_distance"] = d.distance
        except Exception:
            logging.getLogger(__name__).warning("near-duplicate check failed", exc_info=True)

    # Strip internal metadata before storing.
    for a in accepted:
        if isinstance(a[6], dict):
            a[6].pop("_path", None)
            a[6].pop("_phash", None)
            a[6].pop("_sharpness", None)

    point_clouds_or_meshes = [a for a in accepted if a[3] in ("point_cloud", "mesh")]
    if not photos and not point_clouds_or_meshes:
        raise HTTPException(
            422,
            f"no photos or videos in path {p}",
        )

    # Capture quality assessment (warns, never blocks).
    capture_quality = None
    try:
        from engine.pipeline.facade import assess_capture_quality

        qa = await asyncio.to_thread(assess_capture_quality, [(a[0], a[2]) for a in photos])
        if qa.get("available"):
            for a in photos:
                a[6]["capture_quality"] = qa["photos"].get(a[0])
            capture_quality = {
                "summary": qa["summary"],
                "provisional_note": qa["provisional_note"],
                "photos": {
                    k: {"verdict": v["verdict"], "reasons": v["reasons"]}
                    for k, v in qa["photos"].items()
                },
            }
    except Exception:
        capture_quality = None

    # Create or join the world.
    now = datetime.now(timezone.utc)
    if body.world_id:
        world = await db.get(World, body.world_id)
        if world is None:
            raise HTTPException(404, "World not found")
    else:
        world = World(
            id=new_id("wld"),
            owner_id=auth.user_id,
            team_id=team_stamp(auth),
            name=require_name(body.name or f"Reconstruction {now:%Y-%m-%d %H:%M}", "world name"),
            latitude=require_latitude(body.latitude) if body.latitude is not None else None,
            longitude=require_longitude(body.longitude) if body.longitude is not None else None,
        )
        db.add(world)
        db.add(
            ActivityEvent(
                id=new_id("act"),
                type="world.created",
                entity_type="world",
                entity_id=world.id,
                summary=f"World '{world.name}' created from local path",
            )
        )
        await db.flush()

    # Create or join the session.
    if body.session_id:
        session = await db.get(Session, body.session_id)
        if session is None:
            raise HTTPException(404, "Session not found")
        if session.world_id != world.id:
            raise HTTPException(400, "Session does not belong to this world")
    else:
        session = Session(
            id=new_id("ses"),
            name=f"Capture {now:%Y-%m-%d %H:%M:%S}",
            status="uploaded",
            owner_id=auth.user_id,
            team_id=world.team_id or team_stamp(auth),
            world_id=world.id,
            uploaded_at=utcnow(),
            captured_at=now,
        )
        db.add(session)
        await db.flush()

    # Register evidence.
    gps = None
    ev_out = []
    for fname, mime, data, kind, digest, facts, extra_meta in accepted:
        up = Upload(
            id=new_id("upl"),
            team_id=session.team_id,
            session_id=session.id,
            status="completed",
            filename=fname,
            mime_type=mime,
            size=len(data),
            checksum=digest,
            artifact_uri=f"sha256://{digest}",
            completed_at=utcnow(),
        )
        db.add(up)
        await db.flush()
        meta = {"verified": True, "verified_at": now.isoformat(), "verified_by": "ingest sha256"}
        if facts:
            meta["image_facts"] = facts
            if facts.get("gps") and gps is None:
                gps = tuple(facts["gps"])
        meta.update(extra_meta)
        ev = Evidence(
            id=new_id("ev"),
            team_id=session.team_id,
            name=fname,
            type=kind,
            session_id=session.id,
            upload_id=up.id,
            processing_state="processed",
            mime_type=mime,
            size=len(data),
            checksum=digest,
            artifact_uri=up.artifact_uri,
            metadata_json=meta,
            processed_at=utcnow(),
        )
        db.add(ev)
        ev_out.append({"id": ev.id, "name": fname, "type": kind, "evidence_class": facts.get("evidence_class") if facts else None})
    db.add(
        ActivityEvent(
            id=new_id("act"),
            type="evidence.created",
            entity_type="session",
            entity_id=session.id,
            summary=f"{len(accepted)} file(s) added from local path",
        )
    )
    await db.flush()

    # Enqueue the reconstruction job.
    job_id = None
    coalesced = False
    if photos:
        queued = (
            await db.execute(
                select(Job).where(
                    Job.type == jobrunner.RECONSTRUCT_SESSION,
                    Job.status == "queued",
                    Job.entity_id.in_(select(Session.id).where(Session.world_id == world.id)),
                )
            )
        ).scalars().first()
        if queued is not None:
            job, coalesced = queued, True
        else:
            dense_cfg = {"enabled": True} if body.dense_cpu else None
            job = jobrunner.enqueue_job(
                db, jobrunner.RECONSTRUCT_SESSION, "session", session.id,
                payload=dense_cfg, team_id=session.team_id,
            )
            coalesced = False
        job_id = job.id
        session.status = "processing"
        session.processing_started_at = utcnow()
    else:
        session.status = "completed"
        session.processing_finished_at = utcnow()
    await db.commit()

    res = {
        "world_id": world.id,
        "session_id": session.id,
        "job_id": job_id,
        "evidence": ev_out,
        "rejected": rejected,
        "coalesced": coalesced,
        "created_world": body.world_id is None,
        "imported_from": {"path": str(p), "files": len(source_files)},
        "capture_quality": capture_quality,
    }
    video_metas = [a[6] for a in accepted if a[3] == "video"]
    if video_metas:
        res["frames_seen"] = sum(int(m.get("frames_seen", 0)) for m in video_metas)
        res["frames_kept"] = sum(int(m.get("frames_kept", 0)) for m in video_metas)
        res["duplicates_dropped"] = sum(int(m.get("duplicates_dropped", 0)) for m in video_metas)
    return res


def _dense_state(attempts: list) -> dict:
    d = next((a for a in attempts if a.get("level") == 3), None)
    if d is not None and d.get("outcome") == "succeeded":
        return {"state": "dense", "detail": d.get("detail") or ""}
    why = (f"dense reconstruction {d.get('outcome')}: {d.get('detail')}" if d is not None
           else "dense reconstruction was not attempted for this version")
    return {"state": "sparse", "detail": why}


def _rows_to_versions(rows: list[WorldVersion], head_id: str | None) -> list[dict]:
    out = []
    for n, v in enumerate(sorted(rows, key=lambda r: (r.created_at, r.id)), start=1):
        rep = v.report or {}
        out.append({
            "id": v.id, "number": n, "label": f"V{n}", "is_current": v.id == head_id,
            "parent_version_id": v.parent_version_id,
            "created_at": v.created_at.isoformat() if v.created_at else None,
            "level": rep.get("level"), "model_state": rep.get("model_state"),
            "images_used": len((rep.get("evidence") or {}).get("input_ids") or []),
            # what THIS version was built from and which photographs it placed (None = the version predates the
            # record). The evidence panel uses it when an earlier version is being inspected: the current
            # model's per-photo facts must not be shown as if they described the old one.
            "evidence_ids": ((rep.get("evidence") or {}).get("all_ids")),
            "registered_ids": ((rep.get("evidence") or {}).get("registered_ids")),
            # how THIS version was built and what it changed versus its parent (all from its own report), so an
            # earlier version can be understood without the current version's facts standing in for it
            "changes": rep.get("changes"),
            "change_counts": (rep.get("physical") or {}).get("counts") if (rep.get("physical") or {}).get("available") else None,
            "strategy": (((rep.get("stages") or {}).get("reconstruction") or {}).get("colmap_session")),
            "verdict": ((rep.get("verdict") or {}).get("verdict") if isinstance(rep.get("verdict"), dict) else rep.get("verdict")),
            "dense": _dense_state(rep.get("attempts") or []),
        })
    return out


@world_status.get("/{world_id}/status")
async def get_world_status(world_id: str, db: AsyncSession = Depends(get_db)) -> dict:
    world = await db.get(World, world_id)
    if world is None:
        raise HTTPException(404, "World not found")

    sessions = (await db.execute(select(Session).where(Session.world_id == world_id))).scalars().all()
    sid = [s.id for s in sessions]
    ev_rows = (await db.execute(
        select(Evidence).where(Evidence.session_id.in_(sid)).order_by(Evidence.created_at, Evidence.id)
    )).scalars().all() if sid else []
    job = (await db.execute(
        select(Job).where(Job.type == jobrunner.RECONSTRUCT_SESSION, Job.entity_type == "session",
                          Job.entity_id.in_(sid)).order_by(Job.created_at.desc()).limit(1)
    )).scalars().first() if sid else None
    versions = (await db.execute(
        select(WorldVersion).where(WorldVersion.world_id == world_id)
    )).scalars().all()
    head = next((v for v in versions if v.id == world.current_version_id), None)
    # a corrected version carries no report of its own: it is described by the nearest ancestor that has one
    report = await worldstore_service.nearest_report(db, head.id) if head is not None else {}
    ev_report = report.get("evidence") or {}

    failure_kind = (job.payload or {}).get("failure_kind") if job is not None else None
    state = derive_state(job.status if job else None, job.stage if job else None, failure_kind)
    # Evidence uploaded but no job yet is still "capturing"; a settled world
    # with no job record but a version is inspectable.
    if job is None and head is not None:
        state = "READY_TO_INSPECT" if report.get("status") == "SUCCESS" else "PARTIALLY_COMPLETE"

    per_image = {p["evidence_id"]: p for p in (ev_report.get("contribution") or {}).get("per_image", [])}
    records = {r["evidence_id"]: r for r in ev_report.get("records", [])}
    evidence = []
    for ev in ev_rows:
        facts = (ev.metadata_json or {}).get("image_facts") or {}
        rec = records.get(ev.id, {})
        contrib = per_image.get(ev.id, {})
        evidence.append({
            "id": ev.id, "name": ev.name, "type": ev.type, "size": ev.size,
            "session_id": ev.session_id,
            "evidence_class": rec.get("evidence_class") or facts.get("evidence_class"),
            "class_basis": rec.get("class_basis") or facts.get("class_basis"),
            "used_for_geometry": rec.get("used_for_geometry", facts.get("geometry_eligible")),
            "registered": rec.get("registered"),
            "contribution": contrib.get("label"),
            "in_current_model": ev.id in set(ev_report.get("all_ids") or []),
            # attempts / waiting|registered / ever registered: a photo that could not be
            # placed is "waiting" and is retried on every rebuild, never discarded
            "registration": (ev.metadata_json or {}).get("registration"),
            # pre-reconstruction check (provisional thresholds): {verdict, reasons, metrics, overlap} | None
            "capture_quality": (ev.metadata_json or {}).get("capture_quality"),
        })

    failure = None
    if job is not None and job.status == "failed":
        failure = {"kind": failure_kind or "error", "message": failure_message(job.error),
                   "job_id": job.id}
    elif job is not None and job.status == "cancelled":
        failure = {"kind": "cancelled", "message": failure_message(job.error), "job_id": job.id}

    in_progress = state in ACTIVE_STATES
    return {
        "world_id": world.id,
        "name": world.name,
        "state": state,
        "state_label": LABELS.get(state, state),
        "in_progress": in_progress,
        "job": None if job is None else {
            "id": job.id, "status": job.status, "stage": job.stage,
            "session_id": job.entity_id,
            "admission": (job.payload or {}).get("admission"),
            "created_at": job.created_at.isoformat() if job.created_at else None,
        },
        "has_model": head is not None,
        "model": None if head is None else {
            "version_id": head.id,
            "level": report.get("level"),
            "level_name": report.get("level_name"),
            "model_state": report.get("model_state"),
            "outcome": report.get("status"),
            "attempts": report.get("attempts", []),
            # sparse vs dense, from the recorded level-3 attempt (the level number alone cannot say: refined
            # worlds report level 4/5). "sparse" always carries WHY dense is absent.
            "dense": _dense_state(report.get("attempts") or []),
            "scale": ((report.get("stages") or {}).get("scale") or {}),
            # Plan F3: CPU plane-sweep dense geometry (status disabled|skipped|ran|refused + why) and
            # Plan F2: device-depth scale estimate (or why refused); None when the run predates them
            "plane_sweep": ((report.get("stages") or {}).get("plane_sweep")),
            "device_depth_scale": ((report.get("stages") or {}).get("device_depth_scale")),
            # which entities kept their previous id (matched by measured spatial continuity) and which are only
            # related (split / merge / ambiguous) -- identity is never forced
            "identity": report.get("identity"),
            "capture_quality": report.get("capture_quality"),
            # model.capture_readiness: {status: ready|needs_more_photos|blocked|unknown, reason, user_message, actions[],
            # frame{shared_frame, registered_ids, unregistered_ids}, images[].diagnosis, artifact{sha256}}; None when not run
            "capture_readiness": report.get("capture_readiness"),
            "structure_points": report.get("structure_points", []),
            "images_used": len(ev_report.get("input_ids") or []),
            "images_registered": len(ev_report.get("registered_ids") or []),
            # what this version changed relative to its predecessor (measured, see world_delta)
            "changes": report.get("changes", []),
            "verdict": (report.get("verdict") or {}).get("verdict"),
            "uncertainties": (report.get("verdict") or {}).get("uncertainties", []),
            # explicit conflicts (both hypotheses + provenance + history), never silently resolved
            "conflicts": report.get("conflicts", []),
            # what changed in the WORLD, per region (added / extended / refined / preserved / represented
            # differently / not reproduced); {"available": false, "reason": ...} when it could not be measured
            "physical": report.get("physical"),
            # how the sparse model was produced: full | incremental | reused, with the measured
            # alternatives (what a full rebuild registered vs the incremental step) and whether the
            # coordinate frame was preserved. None for backends without a persistent COLMAP session.
            "strategy": ((report.get("stages") or {}).get("reconstruction") or {}).get("colmap_session"),
        },
        # the newest run, including one whose candidate was NOT adopted (HEAD kept)
        "last_run": None if job is None or not isinstance(job.payload, dict) or "adopted" not in job.payload else {
            "adopted": job.payload.get("adopted"), "verdict": job.payload.get("verdict"),
            "reasons": job.payload.get("reasons", []), "changes": job.payload.get("changes", []),
            "kept_version_id": job.payload.get("kept_version_id"),
            "unchanged": bool(job.payload.get("unchanged")),
        },
        "evidence": evidence,
        "evidence_summary": {
            "count": len(ev_rows),
            "headline": batch_headline((ev_report.get("contribution") or {}).get("summary")),
            "quality": ev_report.get("quality", []),
            "excluded": ev_report.get("excluded", []),
        },
        "guidance": report.get("guidance", []),
        "capture_quality": summarize_capture_quality(e["capture_quality"] for e in evidence if e["type"] == "photo"),
        "versions": _rows_to_versions(list(versions), world.current_version_id),
        "failure": failure,
    }


@world_status.get("/{world_id}/capture-coverage")
async def get_capture_coverage(
    world_id: str, db: AsyncSession = Depends(get_db), auth: AuthContext = Depends(get_auth_context)
) -> dict:
    """Which walls of the reconstructed room were seen / seen weakly / not seen, with "take N more photos" hints.

    Read-only: consumes the current WorldIR room footprint (``footprint_polygon_xyz_m``) and the registered camera
    poses. Extra photos go through POST /api/reconstructions with this world_id (the existing refining path)."""
    from apps.api.routes_worlds import world_cameras
    from apps.api.worldstore_service import get_current_worldir
    from engine.pipeline.facade import wall_coverage_for_world

    if await db.get(World, world_id) is None:
        raise HTTPException(404, "World not found")
    world = await get_current_worldir(db, world_id)
    if world is None:
        return {"available": False, "reason": "this world has no reconstructed model yet", "walls": [], "hints": []}
    best = None
    for ent in (world.entities or {}).values():
        cp = getattr(ent, "custom_properties", None) or {}
        poly = cp.get("footprint_polygon_xyz_m")
        if poly and not cp.get("superseded_by") and (best is None or (cp.get("floor_area_m2") or 0) > best[1]):
            best = (cp, cp.get("floor_area_m2") or 0, poly)
    if best is None:
        return {"available": False, "reason": "no measured room footprint in the current model", "walls": [],
                "hints": []}
    cams = (await world_cameras(world_id, None, db, auth))["cameras"]
    if not cams:
        return {"available": False, "reason": "no registered camera poses for the current model", "walls": [],
                "hints": []}
    return wall_coverage_for_world(best[2], cams, best[0].get("footprint_basis"))
