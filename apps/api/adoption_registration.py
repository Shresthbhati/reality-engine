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
from scipy.spatial.transform import Rotation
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
from world_ir.artifact_store import ArtifactNotFoundError
from world_ir.compose import (  # the same rigid re-basing used when composing worlds
    _props,
    _Tf,
    _up_axis,
)
from world_ir.geometry_data import _MAGIC as POINTCLOUD_MAGIC
from world_ir.geometry_data import MeshData, PointCloudData
from world_ir.schema_v1 import Entity, Geometry, Vector3
from world_ir.world_v1 import WorldIR

_ORIENTATION_KEYS = ("rotation", "quaternion", "orientation", "rotation_euler", "rotation_deg")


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



def source_artifact_store(recon: SessionReconstruction, target_store: Any) -> Any:
    """Where to resolve (and write) the geometry payloads of a source reconstruction.

    Production does not keep a world's geometry payloads in the WorldStore's own store: the reconstruction job writes them to
    ``<worldstore>/pipeline-artifacts`` (apps/api/jobs.py), the evidence-to-world flow to the run's ``<run>/artifacts``; the export
    and viewer routes resolve through the same set. Reads consult the target WorldStore store first (where adopted payloads end
    up), then ``pipeline-artifacts``, then the source run's stores; writes (re-framed or copied payloads) always land in the
    target WorldStore store, so an adopted world depends on neither the source run directory nor the pipeline cache."""
    from apps.api.evidence_world_stage import EvidenceWorldError, evidence_root, run_artifact_store
    from world_ir.artifact_store import ChainedArtifactStore, FileArtifactStore

    stores = [target_store.artifacts, FileArtifactStore(worldstore_service.worldstore_root() / "pipeline-artifacts")]
    try:
        stores += list(run_artifact_store(evidence_root(recon.source_world.team_id, recon.source_world.id, recon.job_id)).stores)
    except EvidenceWorldError:
        pass
    return ChainedArtifactStore(stores)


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
        try:
            raw = artifacts.get(g.data_uri)
        except ArtifactNotFoundError as exc:
            raise HTTPException(409, f"the payload of geometry '{g.id}' ({g.data_uri}) is not in any artifact store of the source "
                                     "reconstruction; refusing this adoption rather than adopting a geometry with no data") from exc
        if ident:
            g.data_uri, g.data_hash = artifacts.put(raw)  # content-addressed: same uri, but now present in the target's own store
            return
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
    # Bounds-only geometry (planes, boxes, regions of interest): the extent is an axis-aligned box. A translation moves it
    # exactly; under a rotation the exact image of a box is not axis-aligned, so the re-framed bound is the ENCLOSING axis-aligned
    # box of the rotated corners -- still a valid containing bound, but looser, and recorded as such rather than passed off as tight.
    lo, hi = np.array([g.bounds_min.x, g.bounds_min.y, g.bounds_min.z]), np.array([g.bounds_max.x, g.bounds_max.y, g.bounds_max.z])
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    moved = corners @ m[:3, :3].T + m[:3, 3]
    g.bounds_min, g.bounds_max = Vector3(*map(float, moved.min(axis=0))), Vector3(*map(float, moved.max(axis=0)))
    if not _is_identity_rotation(m):
        g.quality_metrics = {**(g.quality_metrics or {}), "bounds_reframing": {
            "method": "enclosing_aabb_of_rotated_box", "tight": False,
            "note": "re-framed by a registration rotation; the box contains the true region but is larger than it"}}


class _FrameTf(_Tf):
    """world_ir.compose's rigid transform without id namespacing (adoption keeps the candidate's own ids)."""

    def ns(self, i):  # noqa: D102
        return i


def _pure_yaw(m: np.ndarray) -> float | None:
    """The angle theta when M's rotation is exactly a rotation about +Y (up) -- Ry(theta) = [[c,0,s],[0,1,0],[-s,0,c]] -- else None."""
    r = m[:3, :3]
    if not (np.isclose(r[1, 1], 1.0, atol=1e-9) and np.allclose([r[0, 1], r[1, 0], r[1, 2], r[2, 1]], 0.0, atol=1e-9)):
        return None
    return float(math.atan2(r[0, 2], r[0, 0]))


def _reframe_orientation(e: Entity, m: np.ndarray, yaw: float | None, up: str) -> None:
    """Compose the registration rotation onto an entity's orientation, in the representation the entity already uses.

    * ``transform["rotation"]`` as ``[0, yaw_rad, 0]`` (what the edit commands write: a rotation about +Y): exact only
      when M is itself a rotation about +Y (gravity-aligned registration) -> yaw + theta. A general rotation cannot be
      written back in that representation, so it is refused rather than approximated.
    * ``transform["rotation"]`` as an explicit ``{"w","x","y","z"}`` quaternion: R_M composed onto it, exactly.
    * ``transform["rotation"]`` as a bare 4-list: the repository writes both [w,x,y,z] and [x,y,z,w], so the order cannot
      be known from the data -> refused (identity rotations never get here).
    * ``yaw_rad`` / ``yaw_deg`` custom properties follow the same rule as the yaw vector and stay consistent with it.
    Any other orientation field name is refused: its convention is unknown."""
    tf = e.transform if isinstance(e.transform, dict) else None
    cp = e.custom_properties or {}
    if up != "y":
        if (tf and "rotation" in tf) or any(k in cp for k in ("yaw_rad", "yaw_deg")):
            raise _unsupported(f"the orientation of entity '{e.id}' in a {up.upper()}-up candidate")
    if tf is not None:
        for k in _ORIENTATION_KEYS:
            if k != "rotation" and k in tf:
                raise _unsupported(f"the '{k}' orientation field of entity '{e.id}'")
        rot = tf.get("rotation")
        if isinstance(rot, dict) and {"w", "x", "y", "z"} <= set(rot):
            q = Rotation.from_quat([float(rot["x"]), float(rot["y"]), float(rot["z"]), float(rot["w"])])
            x, y, z, w = (Rotation.from_matrix(m[:3, :3]) * q).as_quat()
            tf["rotation"] = {**rot, "w": float(w), "x": float(x), "y": float(y), "z": float(z)}
        elif isinstance(rot, (list, tuple)) and len(rot) == 3:
            if yaw is None or not (float(rot[0]) == 0.0 and float(rot[2]) == 0.0):
                raise _unsupported(f"the Euler orientation {list(rot)} of entity '{e.id}' under this rotation")
            tf["rotation"] = [0.0, float(rot[1]) + yaw, 0.0]
        elif rot is not None:
            raise _unsupported(f"the orientation of entity '{e.id}' (a {len(rot) if hasattr(rot, '__len__') else '?'}-element "
                               "rotation whose component order is not recorded)")
    for key, unit in (("yaw_rad", 1.0), ("yaw_deg", 180.0 / math.pi)):
        if key in cp:
            if yaw is None:
                raise _unsupported(f"'{key}' of entity '{e.id}' under this rotation")
            cp[key] = float(cp[key]) + yaw * unit


def reframe_candidate(cand: WorldIR, m: np.ndarray, artifacts: Any) -> WorldIR:
    """Re-express ``cand`` (a private copy) in the target frame by the 4x4 ``m`` (p_target = M p_source), then keep only
    the geometries the candidate's entities reference and transform every one of them. Positions, direction/point/bounds
    fields of ``custom_properties`` (via world_ir.compose), and orientations are all moved; anything that cannot be moved
    faithfully raises 409 so a partially re-framed candidate is never adopted."""
    ident = bool(np.allclose(m, np.eye(4), atol=1e-9))
    rot_id = _is_identity_rotation(m)
    up = _up_axis(cand, "candidate") if not rot_id else "y"
    yaw = _pure_yaw(m)
    ftf = _FrameTf(m[:3, :3], m[:3, 3], "")
    for e in cand.entities.values():
        tf = getattr(e, "transform", None)
        if not rot_id:
            _reframe_orientation(e, m, yaw, up)
        if isinstance(tf, dict) and "position" in tf:
            tf["position"] = _move(tf["position"], m)
        cp = e.custom_properties
        if cp and not ident:
            warn: list = []
            _props(cp, ftf, None, warn)
            if warn:
                raise _unsupported(f"entity '{e.id}': {'; '.join(warn)}")
    wanted = {gid for e in cand.entities.values() for gid in (e.geometry_ids or [])}
    missing = sorted(wanted - set(cand.geometries))
    if missing:
        raise HTTPException(409, f"the reconstruction references geometries it does not contain: {missing[:5]}")
    cand.geometries = {gid: g for gid, g in cand.geometries.items() if gid in wanted}
    for g in cand.geometries.values():
        _reframe_geometry(g, m, artifacts)
    return cand
