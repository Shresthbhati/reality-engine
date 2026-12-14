"""Server-owned registration evidence and candidate construction for adoption proposals.

Nothing here reads a number from a request. The chain is:

  session --(newest finished RECONSTRUCT_SESSION job)--> its adopted reconstruction version (WorldStore + PLY points)
  target HEAD version ------------------------------------> its persisted PLY points
  both clouds --> ``adoption.registration.measure_pair`` (real ``align_session`` solver) --> measured overlap / Sim(3)
  scale / geometric inliers / 4x4 transform --> content-addressed, tamper-evident ``FileRegistrationEvidenceStore``
  keyed (target world, source reconstruction version, target HEAD version).

``feature_inlier_ratio`` is not measurable from geometry alone (see adoption.registration.evidence), so the Decision
027 confidence is None / tier UNKNOWN until a real feature-matching measurement exists: such a proposal is
non-automatic and needs an explicit, audited human acceptance at commit. Any missing input is a refusal, never a default.

The candidate is the source reconstruction's own WorldIR, re-expressed in the target frame by the measured transform:
entity positions, and every geometry the candidate's entities reference (point-cloud / mesh artifacts are rewritten
content-addressed, bounds recomputed). A representation that cannot be re-framed faithfully fails closed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from adoption.registration import (
    EvidenceStoreError,
    FileRegistrationEvidenceStore,
    MeasuredRegistration,
    PointCloudError,
    SessionCloud,
    StoredRecord,
    measure_pair,
)
from apps.api import jobs as jobrunner
from apps.api import worldstore_service
from apps.api.models import Job, World, WorldVersion
from apps.api.models import Session as CaptureSession
from engine.pipeline.stages.artifacts import get_bytes
from registration.cross_session import align_session
from world_ir.geometry_data import _MAGIC as POINTCLOUD_MAGIC
from world_ir.geometry_data import MeshData, PointCloudData
from world_ir.schema_v1 import Geometry, Vector3
from world_ir.world_v1 import WorldIR

_ORIENTATION_KEYS = ("rotation", "quaternion", "orientation", "rotation_euler", "rotation_deg")
_POSITION_KEYS = ("position_m", "position", "start_xyz_m")


def evidence_store() -> FileRegistrationEvidenceStore:
    return FileRegistrationEvidenceStore(worldstore_service.worldstore_root() / "registration-evidence")


# ------------------------------------------------------------------------------------------ reconstruction lookup


@dataclass(frozen=True)
class SessionReconstruction:
    session: CaptureSession
    source_world: World
    job_id: str
    version: WorldVersion


async def resolve_session_reconstruction(db: AsyncSession, session_id: str) -> SessionReconstruction:
    """The session's newest finished, adopted, hash-verified reconstruction version. 409 when there is none."""

    def unavailable(why: str) -> HTTPException:
        return HTTPException(409, f"session '{session_id}' has no persisted reconstruction to adopt ({why}); reconstruct the session first")

    sess = await db.get(CaptureSession, session_id)
    source = await db.get(World, sess.world_id) if sess is not None and sess.world_id else None
    if sess is None or source is None:
        raise unavailable("the session is unknown or not attached to a world")
    jobs = await db.execute(
        select(Job).where(Job.entity_type == "session", Job.entity_id == session_id, Job.type == jobrunner.RECONSTRUCT_SESSION,
                          Job.status.in_(["succeeded", "partial"])).order_by(Job.created_at.desc(), Job.id.desc()))
    store = worldstore_service.get_store()
    for job in jobs.scalars():
        payload = job.payload or {}
        vid = payload.get("version_id")
        if not vid or payload.get("adopted") is not True:
            continue
        row = await db.get(WorldVersion, vid)
        if row is None or row.world_id != source.id:
            continue
        try:
            if store.verify_version(vid):  # a damaged persisted version is not a reconstruction
                continue
        except Exception:  # noqa: BLE001 -- unreadable == unavailable
            continue
        return SessionReconstruction(sess, source, job.id, row)
    raise unavailable("no finished reconstruction whose adopted version verifies")


# ------------------------------------------------------------------------------------------------ measurement


def parse_points_ply(data: bytes) -> np.ndarray:
    """The job's binary PLY (``element vertex N``, float32 x y z, little endian) -> (N, 3) float64."""
    end = data.find(b"end_header\n")
    if end < 0:
        raise PointCloudError("points artifact is not a PLY (no end_header)")
    header = data[:end].decode("ascii", "replace").splitlines()
    if "format binary_little_endian 1.0" not in header:
        raise PointCloudError("only binary little-endian PLY points are supported")
    n = next((int(h.split()[2]) for h in header if h.startswith("element vertex ")), None)
    props = [h for h in header if h.startswith("property ")]
    if n is None or props != ["property float x", "property float y", "property float z"]:
        raise PointCloudError("PLY must be a plain float x/y/z vertex list")
    body = data[end + len(b"end_header\n"):]
    if len(body) != n * 12:
        raise PointCloudError(f"PLY body is {len(body)} bytes, expected {n * 12}")
    return np.frombuffer(body, dtype="<f4").reshape(n, 3).astype(np.float64)


def _points_of(row: WorldVersion, what: str) -> np.ndarray:
    uri = row.points_artifact_uri
    if not uri:
        raise HTTPException(422, f"Automatic cross-session alignment refused: {what} version {row.id} has no persisted point cloud, "
                                 "so no registration can be measured.")
    try:
        return parse_points_ply(get_bytes(uri))
    except (FileNotFoundError, PointCloudError) as exc:
        raise HTTPException(422, f"Automatic cross-session alignment refused: the point cloud of {what} version {row.id} is unusable ({exc}).") from exc


async def nearest_points_version(db: AsyncSession, head: WorldVersion, max_hops: int = 256) -> WorldVersion:
    """HEAD's own persisted cloud, else the nearest ancestor's. A manual edit commits a version without a cloud but does
    not change the reconstruction frame, so the cloud of the version the edits descend from is the world's geometry.
    The version that supplied the points is recorded on the proposal; none in the lineage -> refusal."""
    row: WorldVersion | None = head
    for _ in range(max_hops):
        if row is None:
            break
        if row.points_artifact_uri:
            return row
        row = await db.get(WorldVersion, row.parent_version_id) if row.parent_version_id else None
    raise HTTPException(422, f"Automatic cross-session alignment refused: target HEAD version {head.id} and its ancestors have no "
                             "persisted point cloud, so no registration can be measured.")


def measure_and_store(target_world_id: str, head: WorldVersion, session_id: str, source_version: WorldVersion,
                      target_points_row: WorldVersion | None = None) -> tuple[MeasuredRegistration, StoredRecord]:
    """Measure source reconstruction -> target HEAD from the persisted point clouds, persist the record (idempotent).
    The record is keyed to HEAD's id; ``target_points_row`` is the (ancestor) version whose cloud stands for HEAD."""
    try:
        source = SessionCloud.create(session_id, source_version.id, _points_of(source_version, "source reconstruction"))
        target = SessionCloud.create(f"world:{target_world_id}", head.id, _points_of(target_points_row or head, "target HEAD"))
        measured = measure_pair(source, target, align_session)
        record = evidence_store().put(target_world_id, measured)
    except PointCloudError as exc:
        raise HTTPException(422, f"Automatic cross-session alignment refused: unusable point cloud ({exc}).") from exc
    except EvidenceStoreError as exc:
        raise HTTPException(503, f"registration evidence could not be persisted; nothing was proposed: {exc}") from exc
    return measured, record


def verified_record(target_world_id: str, source_version_id: str, head_id: str, record_id: str) -> StoredRecord:
    """Re-read the stored measurement (hash-verified); 409 if it is gone or was altered."""
    try:
        rec = evidence_store().get(target_world_id, source_version_id, head_id, record_id)
    except EvidenceStoreError as exc:
        raise HTTPException(409, f"the registration evidence for this proposal failed verification: {exc}") from exc
    if rec is None:
        raise HTTPException(409, "the registration evidence for this proposal is missing")
    return rec


def matrix_of(measured: MeasuredRegistration) -> np.ndarray:
    if measured.transform is None:
        raise HTTPException(422, "Automatic cross-session alignment refused: the solver produced no transform.")
    m = np.asarray(measured.transform, dtype=np.float64)
    if m.shape != (4, 4) or not np.isfinite(m).all() or not math.isclose(float(np.linalg.det(m[:3, :3])), 1.0, abs_tol=1e-6):
        raise HTTPException(422, "Automatic cross-session alignment refused: the solver transform is not a proper rigid transform.")
    return m


# ------------------------------------------------------------------------------------------------- re-framing


def _is_identity_rotation(m: np.ndarray) -> bool:
    return bool(np.allclose(m[:3, :3], np.eye(3), atol=1e-9))


def _move(p: Any, m: np.ndarray) -> Any:
    def f(x: float, y: float, z: float) -> list[float]:
        return [float(v) for v in m[:3, :3] @ np.array([x, y, z]) + m[:3, 3]]

    if isinstance(p, dict) and {"x", "y", "z"} <= set(p):
        x, y, z = f(float(p["x"]), float(p["y"]), float(p["z"]))
        return {**p, "x": x, "y": y, "z": z}
    if isinstance(p, (list, tuple)) and len(p) >= 3:
        return [*f(float(p[0]), float(p[1]), float(p[2])), *p[3:]]
    return p


def _unsupported(what: str) -> HTTPException:
    return HTTPException(409, f"cannot re-express {what} in the target frame without distorting it; refusing this adoption")


def _reframe_geometry(g: Geometry, m: np.ndarray, artifacts: Any) -> None:
    ident = bool(np.allclose(m, np.eye(4), atol=1e-9))
    if g.data_uri:
        if ident:
            return
        raw = artifacts.get(g.data_uri)
        rot, trans = m[:3, :3], m[:3, 3]
        if raw[:8] == POINTCLOUD_MAGIC:
            pc = PointCloudData.from_bytes(raw)
            pts = np.array(pc.points, dtype=np.float64).reshape(-1, 3) @ rot.T + trans
            new: Any = PointCloudData(points=tuple(map(tuple, pts.tolist())), colors=pc.colors)
        else:
            try:
                mesh = MeshData.from_bytes(raw)
            except Exception as exc:  # noqa: BLE001
                raise _unsupported(f"geometry '{g.id}' ({g.type.value}, undecodable artifact)") from exc
            pts = np.array(mesh.vertices, dtype=np.float64).reshape(-1, 3) @ rot.T + trans
            normals = None
            if mesh.normals is not None:
                normals = tuple(map(tuple, (np.array(mesh.normals, dtype=np.float64).reshape(-1, 3) @ rot.T).tolist()))
            new = MeshData(vertices=tuple(map(tuple, pts.tolist())), faces=mesh.faces, normals=normals, uvs=mesh.uvs,
                           units=mesh.units, frame=mesh.frame)
        g.data_uri, g.data_hash = artifacts.put(new.to_bytes())
        if len(pts):
            g.bounds_min, g.bounds_max = Vector3(*map(float, pts.min(axis=0))), Vector3(*map(float, pts.max(axis=0)))
        return
    if g.bounds_min is None or g.bounds_max is None or ident:
        return
    if not _is_identity_rotation(m):
        raise _unsupported(f"geometry '{g.id}' ({g.type.value}) that has bounds but no data under a rotation")
    t = m[:3, 3]
    g.bounds_min = Vector3(g.bounds_min.x + t[0], g.bounds_min.y + t[1], g.bounds_min.z + t[2])
    g.bounds_max = Vector3(g.bounds_max.x + t[0], g.bounds_max.y + t[1], g.bounds_max.z + t[2])


def reframe_candidate(cand: WorldIR, m: np.ndarray, artifacts: Any) -> WorldIR:
    """Re-express ``cand`` (a private copy) in the target frame by the 4x4 ``m`` (p_target = M p_source). The candidate
    keeps only the geometries its entities reference; every one of those is transformed, or the call raises 409."""
    rot_id = _is_identity_rotation(m)
    for e in cand.entities.values():
        tf = getattr(e, "transform", None)
        if isinstance(tf, dict):
            if not rot_id and any(k in tf for k in _ORIENTATION_KEYS):
                raise _unsupported(f"the orientation of entity '{e.id}'")
            if "position" in tf:
                tf["position"] = _move(tf["position"], m)
        cp = e.custom_properties
        if cp:
            for k in _POSITION_KEYS:
                if k in cp:
                    cp[k] = _move(cp[k], m)
    wanted = {gid for e in cand.entities.values() for gid in (e.geometry_ids or [])}
    missing = sorted(wanted - set(cand.geometries))
    if missing:
        raise HTTPException(409, f"the reconstruction references geometries it does not contain: {missing[:5]}")
    cand.geometries = {gid: g for gid, g in cand.geometries.items() if gid in wanted}
    for g in cand.geometries.values():
        _reframe_geometry(g, m, artifacts)
    return cand
