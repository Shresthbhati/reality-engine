"""Routes: uploads → evidence, worlds, jobs, notifications, activity."""

from __future__ import annotations

import logging

import os

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api import jobs as jobrunner
from apps.api.db import get_db
from apps.api.auth import AuthContext, get_auth_context
from apps.api.tenancy import assert_visible, evidence_scope, team_for_session, upload_scope, visible
from apps.api.models import (
    ActivityEvent,
    Evidence,
    EvidenceDecision,
    Job,
    Location,
    Notification,
    Session,
    Upload,
    World,
    new_id,
    utcnow,
)
from apps.api.routes_sessions import _latest_location, _location_out
from apps.api.storage import (
    resolve_artifact,
    store_bytes,
    stage_chunk,
    assemble_staged,
    clear_staging,
    staging_root,
    staging_path,
    validate_staging_id,
)


def _evidence_dict(ev: Evidence) -> dict:
    return {
        "id": ev.id,
        "name": ev.name,
        "type": ev.type,
        "session_id": ev.session_id,
        "processing_state": ev.processing_state,
        "mime_type": ev.mime_type,
        "size": ev.size,
        "checksum": ev.checksum,
        "created_at": ev.created_at.isoformat() if ev.created_at else None,
        "processed_at": ev.processed_at.isoformat() if ev.processed_at else None,
        "metadata": ev.metadata_json or {},
    }


uploads = APIRouter(prefix="/api/uploads", tags=["uploads"], dependencies=[Depends(upload_scope)])
evidence = APIRouter(prefix="/api/evidence", tags=["evidence"], dependencies=[Depends(evidence_scope)])

_TYPE_BY_MIME = {
    "image/jpeg": "photo", "image/png": "photo", "image/heic": "photo",
    "image/webp": "photo", "image/tiff": "photo",
    "video/mp4": "video", "video/quicktime": "video",
}


def _safe_filename(raw: str | None) -> str:
    """Client filenames are untrusted: strip directory components (some
    browsers send full paths), control characters, and header-breaking
    quotes/CRLF before the name is stored or reflected in
    Content-Disposition. Never empty, never overlong."""
    name = (raw or "unnamed").replace("\\", "/").split("/")[-1]
    name = "".join(c for c in name if c.isprintable() and c not in '"\r\n').strip(" .")
    return name[:200] or "unnamed"


def _max_upload_bytes() -> int:
    default = 1024**3
    try:
        value = int(os.environ.get("UPLOAD_MAX_BYTES", str(default)))
    except ValueError:
        return default
    return value if value > 0 else default


def _max_files_per_session() -> int:
    default = 2000
    try:
        value = int(os.environ.get("UPLOAD_MAX_FILES_PER_SESSION", str(default)))
    except ValueError:
        return default
    return value if value > 0 else default


async def _read_bounded_upload(file, limit: int | None = None, detail: str | None = None) -> bytes:
    """Read an upload without loading an unbounded body into memory: one
    byte past the limit is enough to refuse with 413."""
    if limit is None:
        limit = _max_upload_bytes()
    chunks = []
    remaining = limit + 1
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
        if remaining <= 0:
            raise HTTPException(
                413, detail or f"upload exceeds {limit} bytes; split the capture or raise UPLOAD_MAX_BYTES"
            )
    return b"".join(chunks)


_VIDEO_EXT = (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm")
_HEIC_BRANDS = (b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1")
#: Content that is never evidence: executables, scripts and markup. Refused for every non-image/video upload so a
#: renamed binary or an HTML/SVG page cannot sit in the store under a data-file name.
_ACTIVE_CONTENT_PREFIXES = (b"MZ", b"\x7fELF", b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xca\xfe\xba\xbe", b"#!")
_MARKUP_PREFIXES = (b"<!doctype", b"<html", b"<svg", b"<script", b"<?php")


def _sniff_media(data: bytes) -> str | None:
    """'photo' / 'video' / 'point_cloud' / 'mesh' from the file's own magic bytes, or None."""
    head = data[:16]
    if head[:3] == b"\xff\xd8\xff" or head[:8] == b"\x89PNG\r\n\x1a\n" or head[:4] in (b"II*\x00", b"MM\x00*"):
        return "photo"
    if head[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "photo"
    if data[4:8] == b"ftyp":
        return "photo" if data[8:12] in _HEIC_BRANDS else "video"
    if head[:4] == b"\x1aE\xdf\xa3" or (head[:4] == b"RIFF" and data[8:12] == b"AVI "):
        return "video"
    if head[:4] == b"glTF":
        return "mesh"
    if head[:3] == b"ply":
        return "point_cloud"
    return None


def _upload_allow_any_type() -> bool:
    return os.environ.get("UPLOAD_ALLOW_ANY_TYPE", "").strip().lower() in ("1", "true", "yes")


def vet_upload(filename: str, mime: str | None, data: bytes) -> str:
    """The evidence kind for this upload, or raise ValueError(reason).

    Bytes win over labels: a JPEG sent as application/octet-stream is a photo; an HTML page sent as image/jpeg is
    refused. Unknown types are refused unless UPLOAD_ALLOW_ANY_TYPE=1. The offline reconstruction test seam
    (REALITY_TEST_BACKEND, 'pixels not inspected') keeps its placeholder photographs."""
    declared = _classify(filename, mime)
    sniffed = _sniff_media(data)
    if sniffed:
        if declared in ("photo", "video", "point_cloud", "mesh") and declared != sniffed:
            raise ValueError(f"content is a {sniffed} but the file is declared as a {declared}")
        return sniffed
    if declared in ("photo", "video"):
        if os.environ.get("REALITY_TEST_BACKEND", "").strip():
            return declared
        raise ValueError(f"not a valid {declared}: the bytes are not a supported {declared} format")
    if declared == "dataset" and not _upload_allow_any_type():
        raise ValueError("unsupported file type (accepted: photos, videos, point clouds, meshes, GNSS tracks, sensor logs)")
    if data[:8].startswith(_ACTIVE_CONTENT_PREFIXES) or data[:64].lstrip().lower().startswith(_MARKUP_PREFIXES):
        raise ValueError("file content is not evidence data (executable, script or markup)")
    return declared


def _classify(filename: str, mime: str | None) -> str:
    name = (filename or "").lower()
    if mime in _TYPE_BY_MIME:
        return _TYPE_BY_MIME[mime]
    if name.endswith(_VIDEO_EXT):
        return "video"
    if name.endswith((".heic", ".heif")):
        return "photo"
    if name.endswith((".las", ".laz", ".ply", ".pcd", ".e57")):
        return "point_cloud"
    if name.endswith((".obj", ".gltf", ".glb", ".fbx", ".dae")):
        return "mesh"
    if name.endswith((".gpx", ".nmea")):
        return "gnss"
    if name.endswith((".csv", ".json")):
        return "sensor_log"
    return "dataset"


def _is_evidence_dedup_conflict(exc: IntegrityError) -> bool:
    """True only for the unique-index conflict on evidence(team_id, session_id, checksum)."""
    msg = str(getattr(exc, "orig", exc)).lower()
    if "uq_evidence_team_session_checksum" in msg:
        return True
    if "unique constraint failed" in msg and "evidence.team_id" in msg and "evidence.session_id" in msg and "evidence.checksum" in msg:
        return True
    return False


async def _record_deduplicated_upload(
    db: AsyncSession,
    *,
    team_id: str,
    session_id: str | None,
    filename: str,
    mime_type: str | None,
    size: int,
    digest: str,
    existing_ev: Evidence,
) -> dict:
    up = Upload(
        id=new_id("upl"),
        team_id=team_id,
        session_id=session_id,
        status="completed",
        filename=filename,
        mime_type=mime_type,
        size=size,
        checksum=digest,
        artifact_uri=existing_ev.artifact_uri,
        completed_at=utcnow(),
    )
    db.add(up)
    await db.flush()
    if session_id:
        s = await db.get(Session, session_id)
        if s is not None:
            s.uploaded_at = utcnow()
            if s.status == "created":
                s.status = "uploaded"
    await db.commit()
    job = jobrunner.enqueue_job(
        db, jobrunner.PROCESS_EVIDENCE, "evidence", existing_ev.id, team_id=team_id
    )
    await db.commit()
    return {
        "upload_id": up.id,
        "evidence_id": existing_ev.id,
        "job_id": job.id,
        "checksum": digest,
        "deduplicated": True,
    }


@uploads.post("", status_code=201)
async def create_upload(
    file: UploadFile,
    session_id: str | None = None,
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth_context),
) -> dict:
    await assert_visible(db, Session, session_id, auth)
    team_id = await team_for_session(db, session_id, auth)
    data = await _read_bounded_upload(file)
    if not data:
        raise HTTPException(400, "Empty upload")
    safe_name = _safe_filename(file.filename)
    try:
        kind = vet_upload(safe_name, file.content_type, data)
    except ValueError as exc:
        raise HTTPException(415, str(exc)) from exc
    if session_id:
        limit = _max_files_per_session()
        stored = (await db.execute(
            select(func.count()).select_from(Upload).where(Upload.session_id == session_id)
        )).scalar_one()
        if stored >= limit:
            raise HTTPException(
                413, f"session already holds {stored} uploads (limit {limit}); raise UPLOAD_MAX_FILES_PER_SESSION"
            )
    digest, _stored_path = store_bytes(data)

    # Idempotency: an upload of byte-identical content reuses the existing
    # evidence ONLY within the same (team_id, session_id) ownership boundary.
    # Physical blob storage (store_bytes -> sha256://) remains content-addressed
    # and shared on disk, while logical Evidence records and IDs are strictly
    # tenant- and session-scoped so one tenant/session can never discover or
    # reference another's evidence_id.
    dedup_filters = [
        Evidence.team_id == team_id,
        Evidence.checksum == digest,
        Evidence.session_id == session_id if session_id is not None else Evidence.session_id.is_(None),
    ]
    existing = await db.execute(select(Evidence).where(*dedup_filters))
    existing_ev = existing.scalars().first()
    if existing_ev:
        return await _record_deduplicated_upload(
            db,
            team_id=team_id,
            session_id=session_id,
            filename=safe_name,
            mime_type=file.content_type,
            size=len(data),
            digest=digest,
            existing_ev=existing_ev,
        )

    try:
        up = Upload(
            id=new_id("upl"),
            team_id=team_id,
            session_id=session_id,
            status="completed",
            filename=safe_name,
            mime_type=file.content_type,
            size=len(data),
            checksum=digest,
            artifact_uri=f"sha256://{digest}",
            completed_at=utcnow(),
        )
        db.add(up)
        await db.flush()
        if session_id:
            s = await db.get(Session, session_id)
            if s is not None:
                s.uploaded_at = utcnow()
                if s.status == "created":
                    s.status = "uploaded"
        ev = Evidence(
            id=new_id("ev"),
            team_id=team_id,
            name=up.filename,
            type=kind,
            session_id=session_id,
            upload_id=up.id,
            processing_state="uploaded",
            mime_type=up.mime_type,
            size=up.size,
            checksum=digest,
            artifact_uri=up.artifact_uri,
        )
        db.add(ev)
        db.add(
            ActivityEvent(
                id=new_id("act"),
                type="evidence.created",
                entity_type="evidence",
                entity_id=ev.id,
                summary=f"Evidence '{ev.name}' uploaded",
                team_id=team_id,
            )
        )
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        if not _is_evidence_dedup_conflict(exc):
            raise
        existing = await db.execute(select(Evidence).where(*dedup_filters))
        existing_ev = existing.scalars().first()
        if existing_ev is None:
            raise
        return await _record_deduplicated_upload(
            db,
            team_id=team_id,
            session_id=session_id,
            filename=safe_name,
            mime_type=file.content_type,
            size=len(data),
            digest=digest,
            existing_ev=existing_ev,
        )
    job = jobrunner.enqueue_job(db, jobrunner.PROCESS_EVIDENCE, "evidence", ev.id, team_id=ev.team_id)
    await db.commit()
    return {
        "upload_id": up.id,
        "evidence_id": ev.id,
        "job_id": job.id,
        "checksum": digest,
        "deduplicated": False,
    }


@uploads.post("/resumable/start", status_code=201)
async def resumable_start(
    filename: str = Form(...),
    mime_type: str | None = Form(None),
    total_size: int = Form(...),
    session_id: str | None = Form(None),
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth_context),
) -> dict:
    """Begin a resumable upload: create a pending Upload row and an empty
    staging file. Returns the upload_id to pair with /resumable/chunk and
    /resumable/{id}/finalize. Content is validated on finalize, not here."""
    if total_size <= 0:
        raise HTTPException(400, "total_size must be positive")
    if total_size > _max_upload_bytes():
        raise HTTPException(
            413, f"upload exceeds {_max_upload_bytes()} bytes; split the capture or raise UPLOAD_MAX_BYTES"
        )
    await assert_visible(db, Session, session_id, auth)
    if session_id:
        limit = _max_files_per_session()
        stored = (await db.execute(
            select(func.count()).select_from(Upload).where(Upload.session_id == session_id)
        )).scalar_one()
        if stored >= limit:
            raise HTTPException(
                413, f"session already holds {stored} uploads (limit {limit})"
            )
    up = Upload(
        id=new_id("upl"),
        team_id=await team_for_session(db, session_id, auth),
        session_id=session_id,
        status="pending",
        filename=_safe_filename(filename),
        mime_type=mime_type,
        size=total_size,
        checksum=None,
        artifact_uri=None,
        completed_at=None,
    )
    db.add(up)
    await db.flush()
    # Initialize an empty staging file so the first chunk lands at offset 0.
    (staging_root() / f"{up.id}.partial").write_bytes(b"")
    await db.commit()
    return {"upload_id": up.id, "offset": 0, "total_size": total_size}


@uploads.post("/resumable/chunk", status_code=200)
async def resumable_chunk(
    upload_id: str = Form(...),
    offset: int = Form(...),
    total_size: int = Form(...),
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth_context),
) -> dict:
    """Append one chunk to a staged resumable upload. Returns the new offset.

    The client sends chunks in order; on interruption it resumes from the last
    acknowledged offset returned by this endpoint."""
    await assert_visible(db, Upload, upload_id, auth)
    up = await db.get(Upload, upload_id)
    if up is None:
        raise HTTPException(404, "Upload not found")
    if up.status != "pending":
        raise HTTPException(409, f"Upload {upload_id} is already {up.status}")
    # The size stored at start is the limit; the total_size sent here is not trusted.
    data = await _read_bounded_upload(file, max(0, up.size - offset), "chunk exceeds the size declared at start")
    new_offset = stage_chunk(upload_id, offset, data)
    return {"upload_id": upload_id, "offset": new_offset, "total_size": up.size}


@uploads.post("/resumable/{upload_id}/finalize", status_code=201)
async def resumable_finalize(
    upload_id: str, db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth_context),
) -> dict:
    """Finish a staged resumable upload: hash the staged bytes, store them
    content-addressed, complete the Upload row, and create Evidence + job."""
    # Explicit visibility check for the path id. The uploads router already
    # installs upload_scope as a router-level dependency (which calls
    # assert_visible for this same path param), so this is defense in depth,
    # not a new authorization boundary -- verified by independent review.
    await assert_visible(db, Upload, upload_id, auth)
    try:
        validate_staging_id(upload_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    up = await db.get(Upload, upload_id)
    if up is None:
        raise HTTPException(404, "Upload not found")
    if up.status != "pending":
        raise HTTPException(409, f"Upload {upload_id} is already {up.status}")
    stage = staging_path(upload_id)
    if not stage.exists():
        raise HTTPException(409, f"Upload {upload_id} has no staged chunks")
    data = stage.read_bytes()
    if len(data) != up.size:
        raise HTTPException(
            409, f"staged {len(data)} bytes but upload declared {up.size} bytes"
        )
    try:
        kind = vet_upload(up.filename, up.mime_type, data)
    except ValueError as exc:
        clear_staging(upload_id)
        raise HTTPException(415, str(exc)) from exc
    digest, _ = store_bytes(data)
    up.status = "completed"
    up.checksum = digest
    up.artifact_uri = f"sha256://{digest}"
    up.completed_at = utcnow()
    await db.flush()
    ev = Evidence(
        id=new_id("ev"),
        team_id=up.team_id,
        name=up.filename,
        type=kind,
        session_id=up.session_id,
        upload_id=up.id,
        processing_state="uploaded",
        mime_type=up.mime_type,
        size=up.size,
        checksum=digest,
        artifact_uri=up.artifact_uri,
    )
    db.add(ev)
    if up.session_id:
        s = await db.get(Session, up.session_id)
        if s is not None:
            s.uploaded_at = utcnow()
            if s.status == "created":
                s.status = "uploaded"
    db.add(
        ActivityEvent(
            id=new_id("act"),
            type="evidence.created",
            entity_type="evidence",
            entity_id=ev.id,
            summary=f"Evidence '{ev.name}' uploaded (resumable)",
            team_id=up.team_id,
        )
    )
    await db.commit()
    job = jobrunner.enqueue_job(db, jobrunner.PROCESS_EVIDENCE, "evidence", ev.id, team_id=ev.team_id)
    await db.commit()
    clear_staging(upload_id)
    return {
        "upload_id": up.id,
        "evidence_id": ev.id,
        "job_id": job.id,
        "checksum": digest,
    }


@evidence.get("")
async def list_evidence(
    session_id: str | None = None, db: AsyncSession = Depends(get_db), auth: AuthContext = Depends(get_auth_context)
) -> dict:
    q = select(Evidence).order_by(Evidence.created_at.desc()).limit(200)
    if (scope := visible(Evidence, auth)) is not None:
        q = q.where(scope)
    if session_id:
        q = q.where(Evidence.session_id == session_id)
    res = await db.execute(q)
    return {"items": [_evidence_dict(e) for e in res.scalars().all()]}


@evidence.get("/{evidence_id}")
async def get_evidence(evidence_id: str, db: AsyncSession = Depends(get_db)) -> dict:
    ev = await db.get(Evidence, evidence_id)
    if ev is None:
        raise HTTPException(404, "Evidence not found")
    loc = None
    if ev.session_id:
        loc = await _latest_location(db, "session", ev.session_id)
    loc_out = _location_out(loc).model_dump(mode="json") if loc else None
    return {**_evidence_dict(ev), "location": loc_out}


@evidence.delete("/{evidence_id}", status_code=204)
async def delete_evidence(evidence_id: str, db: AsyncSession = Depends(get_db)) -> Response:
    """Remove the application Evidence record.

    The content-addressed artifact is deliberately left in the store: other
    records may reference the same sha256, and artifacts are immutable. Only
    the application record and its upload row are deleted.
    """
    ev = await db.get(Evidence, evidence_id)
    if ev is None:
        raise HTTPException(404, "Evidence not found")
    name, session_id, upload_id, owner = ev.name, ev.session_id, ev.upload_id, ev.team_id  # owner read before the row goes
    decision = await db.get(EvidenceDecision, evidence_id)
    if decision is not None:
        await db.delete(decision)
    await db.delete(ev)
    if upload_id:
        up = await db.get(Upload, upload_id)
        if up is not None:
            await db.delete(up)
    db.add(
        ActivityEvent(
            id=new_id("act"),
            type="evidence.deleted",
            entity_type="evidence",
            entity_id=evidence_id,
            summary=f"Evidence '{name}' removed",
            team_id=owner,
        )
    )
    await db.commit()
    return Response(status_code=204)


@evidence.get("/{evidence_id}/artifact")
async def evidence_artifact(evidence_id: str, db: AsyncSession = Depends(get_db)):
    ev = await db.get(Evidence, evidence_id)
    if ev is None or not ev.artifact_uri:
        raise HTTPException(404, "Artifact not found")
    path = resolve_artifact(ev.artifact_uri)
    if path is None:
        raise HTTPException(410, "Artifact missing from store")
    return FileResponse(
        path,
        media_type=ev.mime_type or "application/octet-stream",
        # Re-sanitize: rows written before filename hygiene may hold raw
        # client bytes (paths, quotes, CRLF) that must never reach headers.
        filename=_safe_filename(ev.name),
        headers={"X-Content-Type-Options": "nosniff"},
    )


# ----------------------------------------------------------------------------------------------- pre-flight check
_CHECK_MAX_FILES = 300
_SOFT_RATIO = 0.4  # a photo is "relatively soft" below this fraction of the set's median sharpness
_MIN_GOOD_SET = 8  # fewer usable photographs than this -> suggest more angles


@uploads.post("/check")
async def check_uploads(files: list[UploadFile]) -> dict:
    """Tell the user what is wrong with a set of photographs BEFORE uploading it. Nothing is stored.

    Per file: decodable?, size, relative sharpness, exact duplicate of an earlier file in the set, GPS present, and
    whether it looks like a photograph at all. Sharpness is a ranking inside the set, not a calibrated blur score, so
    `relatively_soft` is only reported for sets of 3+ usable photographs and says so. Advisory: the caller never has
    to obey it."""
    import asyncio
    import hashlib
    import statistics
    import tempfile
    from pathlib import Path

    from evidence.image_check import GEOMETRY_CLASSES, inspect_image

    if not files:
        raise HTTPException(422, "no files to check")
    if len(files) > _CHECK_MAX_FILES:
        raise HTTPException(413, f"at most {_CHECK_MAX_FILES} files can be checked at once")

    rows: list[dict] = []
    first_seen: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="re-check-") as tmp:
        for i, f in enumerate(files):
            name = _safe_filename(f.filename)
            data = await _read_bounded_upload(f)
            digest = hashlib.sha256(data).hexdigest()
            kind = _classify(name, f.content_type)
            row: dict = {"name": name, "size": len(data), "kind": kind, "sha256": digest,
                         "duplicate_of": first_seen.get(digest), "near_duplicate_of": None,
                         "near_duplicate_distance": None, "phash": None, "decodable": None,
                         "width": None, "height": None, "sharpness": None, "has_gps": False,
                         "looks_like_photo": None, "too_small": False, "problem": None}
            first_seen.setdefault(digest, name)
            if kind == "photo":
                path = Path(tmp) / f"{i}.bin"
                path.write_bytes(data)
                facts = await asyncio.to_thread(inspect_image, path, None)
                row.update(decodable=facts.ok or facts.width > 0, width=facts.width or None,
                           height=facts.height or None, sharpness=facts.sharpness, has_gps=facts.gps is not None,
                           is_360=facts.is_360, projection=facts.projection)
                if facts.ok:
                    row["looks_like_photo"] = facts.evidence_class in GEOMETRY_CLASSES
                    try:
                        from evidence.dedup import compute_phash, hash_to_hex
                        ph_int = await asyncio.to_thread(compute_phash, path)
                        row["phash"] = hash_to_hex(ph_int)
                        row["_phash_int"] = ph_int
                    except Exception:
                        logging.getLogger(__name__).warning("perceptual hash failed", exc_info=True)
                else:
                    row["too_small"] = facts.width > 0 and "too small" in (facts.reason or "")
                    row["decodable"] = facts.width > 0
                    row["problem"] = facts.reason
            elif kind == "point_cloud":
                row.update(decodable=True, looks_like_photo=None)
                if name.endswith(".ply"):
                    from evidence.importers import _parse_ply_header
                    p_meta = _parse_ply_header(data)
                    row.update(point_cloud_format="ply", vertex_count=p_meta.get("vertex_count"))
                elif name.endswith(".pcd"):
                    from evidence.importers import _parse_pcd_header
                    p_meta = _parse_pcd_header(data)
                    row.update(point_cloud_format="pcd", vertex_count=p_meta.get("point_count"))
                elif name.endswith((".las", ".laz")):
                    row.update(point_cloud_format="las")
            elif kind == "mesh":
                row.update(decodable=True, looks_like_photo=None)
                if name.endswith(".obj"):
                    v_count = data.count(b"\nv ") + (1 if data.startswith(b"v ") else 0)
                    row.update(mesh_format="obj", vertex_count=v_count)
                elif name.endswith((".gltf", ".glb")):
                    row.update(mesh_format="glb" if data.startswith(b"glTF") else "gltf")
            rows.append(row)

    # Near-duplicate detection via perceptual hash (pHash)
    try:
        from evidence.dedup import DEFAULT_PHASH_THRESHOLD, hamming_distance
        for i, r in enumerate(rows):
            if r.get("_phash_int") is None or r.get("duplicate_of") is not None:
                continue
            for j in range(i):
                prev = rows[j]
                if prev.get("_phash_int") is None:
                    continue
                dist = hamming_distance(r["_phash_int"], prev["_phash_int"])
                if dist <= DEFAULT_PHASH_THRESHOLD:
                    # Compare sharpness: keep higher sharpness canonical
                    r_sharp = r.get("sharpness") or 0.0
                    prev_sharp = prev.get("sharpness") or 0.0
                    if r_sharp > prev_sharp and prev.get("near_duplicate_of") is None:
                        prev["near_duplicate_of"] = r["name"]
                        prev["near_duplicate_distance"] = dist
                    else:
                        r["near_duplicate_of"] = prev["name"]
                        r["near_duplicate_distance"] = dist
                    break
    except Exception:
        logging.getLogger(__name__).warning("near-duplicate check failed", exc_info=True)
    finally:
        for r in rows:
            r.pop("_phash_int", None)

    sharp = [r["sharpness"] for r in rows if r["sharpness"] is not None and r["duplicate_of"] is None]
    median = statistics.median(sharp) if len(sharp) >= 3 else None
    for r in rows:
        r["relatively_soft"] = bool(median and r["sharpness"] is not None and r["sharpness"] < _SOFT_RATIO * median)

    def usable(r: dict) -> bool:
        if r["kind"] == "photo":
            return bool(r["decodable"]) and not r["too_small"] and r["looks_like_photo"] is not False \
                and r["duplicate_of"] is None
        if r["kind"] in ("point_cloud", "mesh"):
            return bool(r.get("decodable")) and r["duplicate_of"] is None
        return False

    n_usable = sum(1 for r in rows if usable(r))
    n_flagged = sum(1 for r in rows if r["relatively_soft"] or r["duplicate_of"] or r.get("near_duplicate_of") or r["too_small"]
                    or r["decodable"] is False or (r["kind"] == "photo" and r["looks_like_photo"] is False))
    near_dups_count = sum(1 for r in rows if r.get("near_duplicate_of") is not None)
    verdict = "no_usable_photos" if n_usable == 0 else "add_angles" if n_usable < _MIN_GOOD_SET else \
        "has_problems" if n_flagged else "good"
    return {"files": rows, "summary": {"total": len(rows), "usable": n_usable, "flagged": n_flagged,
                                       "near_duplicate_count": near_dups_count,
                                       "soft_threshold": None if median is None else _SOFT_RATIO * median,
                                       "verdict": verdict}}
