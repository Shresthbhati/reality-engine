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
from world_ir.geometry_data import MeshData, PointCloudData, payload_is_observations
from world_ir.schema_v1 import Entity, Geometry, Vector3
from world_ir.similarity import (
    Kind,
    Similarity,
    SimilarityError,
    TransformReport,
    plan_basis_of,
    rebase_up_coordinates,
    refuse_if_metric_scale_contradicted,
    transform_entity_evidence,
    transform_properties,
    transform_quality_metrics,
)
from world_ir.similarity import aabb as _sim_aabb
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


#: A measured scale is applied only if its own standard error is below this fraction of the scale (a loose estimate would
#: re-scale every length by a number the registration itself does not trust).
SCALE_REL_STD_ERROR_MAX = 0.02
#: The refined Sim(3) matrix and the independently estimated Umeyama scale must agree to this relative difference.
SCALE_CONSISTENCY = 0.02
#: Repeated registrations of the same pair must agree on the scale to this relative spread, else the scale is not trusted.
SCALE_SPREAD_TOLERANCE = 0.02


def scale_spread(scales: list[float]) -> float:
    """Relative spread (max-min)/mean of repeated scale measurements of the same pair. Needs >= 2 finite values."""
    vals = [float(v) for v in scales if v is not None and math.isfinite(v) and v > 0]
    if len(vals) < 2:
        raise ValueError("a spread needs at least two finite positive scale measurements")
    return (max(vals) - min(vals)) / (sum(vals) / len(vals))


def similarity_of(measured: MeasuredRegistration, record: StoredRecord, *, repeat_scales: list[float] | None = None) -> Similarity:
    """The measured Sim(3) of source -> target as a validated :class:`Similarity`, or a 422 refusal naming exactly why not.

    Requires: a converged Sim(3) refinement (``sim3_transform``), a measured scale whose std error is small, agreement between the
    refined matrix's scale and the Umeyama estimate, and -- when repeated measurements are supplied -- a spread within tolerance.
    Nothing is defaulted: an unmeasured scale never becomes 1.0 here (the caller keeps UNKNOWN / rigid for that case)."""
    sc = measured.scale
    if sc is None or sc.value is None or measured.sim3_transform is None:
        raise HTTPException(422, "Automatic cross-session alignment refused: the Sim(3) scale was not measured, so no similarity can be applied. "
                                 f"Evidence record: {record.record_id}.")
    if sc.std_error is None or sc.std_error / sc.value > SCALE_REL_STD_ERROR_MAX:
        raise HTTPException(422, f"Automatic cross-session alignment refused: the measured scale {sc.value:.4f} is too uncertain to apply "
                                 f"(std error {sc.std_error}, limit {SCALE_REL_STD_ERROR_MAX:.0%} of the scale). Evidence record: {record.record_id}.")
    try:
        sim = Similarity.from_matrix(np.asarray(measured.sim3_transform, dtype=np.float64), scale_std_error=sc.std_error,
                                     method="umeyama_sim3_v1", evidence_ref=record.record_id)
    except SimilarityError as exc:
        raise HTTPException(422, f"Automatic cross-session alignment refused: the measured transform is not a similarity ({exc}). "
                                 f"Evidence record: {record.record_id}.") from exc
    if abs(sim.scale - sc.value) / sc.value > SCALE_CONSISTENCY:
        raise HTTPException(422, f"Automatic cross-session alignment refused: the refined transform's scale {sim.scale:.4f} disagrees with the "
                                 f"measured scale {sc.value:.4f}. Evidence record: {record.record_id}.")
    if repeat_scales:
        spread = scale_spread([sc.value, *repeat_scales])
        if spread > SCALE_SPREAD_TOLERANCE:
            raise HTTPException(422, f"Automatic cross-session alignment refused: repeated registrations disagree on the scale (relative spread "
                                     f"{spread:.1%}, tolerance {SCALE_SPREAD_TOLERANCE:.0%}). Evidence record: {record.record_id}.")
    return sim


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


def _reframe_geometry(g: Geometry, sim: Similarity, artifacts: Any, up: str = "y", report: TransformReport | None = None) -> None:
    """Re-express one geometry (payload, bounds, quality metrics) under ``sim`` -- a rigid transform when ``sim.is_rigid``."""
    report = report if report is not None else TransformReport()
    m = sim.matrix()  # [[s R, t], [0, 1]]: p' = m p moves points exactly; directions use the unit rotation sim.rotation
    ident = sim.is_identity
    rot_id = bool(np.allclose(sim.rotation, np.eye(3), atol=1e-9))
    if g.quality_metrics and not ident:
        extent = [g.bounds_max.x - g.bounds_min.x, g.bounds_max.y - g.bounds_min.y, g.bounds_max.z - g.bounds_min.z] \
            if g.bounds_min is not None and g.bounds_max is not None else None
        g.quality_metrics = transform_quality_metrics(g.quality_metrics, sim, up, where=f"geometry '{g.id}'.quality_metrics", report=report,
                                                      extent=extent)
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
            if mesh.normals is not None:  # normals are directions: the UNIT rotation, never the scaled linear part
                normals = tuple(map(tuple, (np.array(mesh.normals, dtype=np.float64).reshape(-1, 3) @ sim.rotation.T).tolist()))
            new = MeshData(vertices=tuple(map(tuple, pts.tolist())), faces=mesh.faces, normals=normals, uvs=mesh.uvs,
                           units=mesh.units, frame=mesh.frame)
        g.data_uri, g.data_hash = artifacts.put(new.to_bytes())
        if not payload_is_observations(g):
            if len(pts):
                g.bounds_min, g.bounds_max = Vector3(*map(float, pts.min(axis=0))), Vector3(*map(float, pts.max(axis=0)))
            report.note(Kind.POINTS)
            return
        # observations moved above; the declared box moves below, as a box (never re-measured from them)
    if g.bounds_min is None or g.bounds_max is None or ident:
        return
    # Bounds-only geometry (planes, boxes, regions of interest): the extent is an axis-aligned box. A scale + translation moves it
    # exactly; under a rotation the exact image of a box is not axis-aligned, so the re-framed bound is the ENCLOSING axis-aligned
    # box of the rotated corners -- still a valid containing bound, but looser, and recorded as such rather than passed off as tight.
    lo, hi = _sim_aabb([g.bounds_min.x, g.bounds_min.y, g.bounds_min.z], [g.bounds_max.x, g.bounds_max.y, g.bounds_max.z], sim)
    g.bounds_min, g.bounds_max = Vector3(*lo), Vector3(*hi)
    report.note(Kind.POINTS)
    if not rot_id:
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


def _reframe_surfaces(cand: WorldIR, sim: Similarity, up: str, report: TransformReport) -> None:
    for sid, sf in cand.surfaces.items():
        if sf.area is not None and not sim.is_rigid:
            unit = (sf.area.unit or "").strip().lower()
            if unit not in ("m2", "model_units2"):
                raise _unsupported(f"the area of surface '{sid}' (unit {sf.area.unit!r} is not a declared area unit)")
            sf.area.precision = sim.propagate_sigma(sf.area.value, sf.area.precision, 2) if sf.area.precision is not None else sf.area.precision
            sf.area.value = sim.area(sf.area.value)
            if sf.area.uncertain is not None and sf.area.uncertain.sigma is not None:
                raise _unsupported(f"the formal uncertainty of the area of surface '{sid}' (UncertainScalar re-expression is not declared)")
            report.note(Kind.AREA)
        if sf.normal_direction is not None:
            n = sim.direction([sf.normal_direction.x, sf.normal_direction.y, sf.normal_direction.z])
            sf.normal_direction = Vector3(*n)
            report.note(Kind.DIRECTION)
        if sf.custom_attributes and not sim.is_rigid:
            transform_properties(sf.custom_attributes, sim, up, where=f"surface '{sid}'.custom_attributes", report=report)


def reframe_candidate_reported(cand: WorldIR, m: np.ndarray, artifacts: Any) -> tuple[WorldIR, TransformReport]:
    """Re-express ``cand`` (a private copy) in the target frame by the 4x4 ``m`` (p_target = M p_source), where ``M`` is a rigid transform
    or a similarity ``[[sR, t], [0, 1]]`` (issue #507), then keep only the geometries the candidate's entities reference and transform every
    one of them.

    Under a non-unit scale EVERY schema-declared length is multiplied by ``s``, every area by ``s^2``, every volume by ``s^3`` and every
    up-axis coordinate by ``s`` plus the up translation (world_ir.similarity); a metric-looking field the schema does not declare, a world
    that declares a metric scale, or anything else that cannot be moved faithfully raises 409, so a partially re-framed candidate is never
    adopted. Returns the candidate and a :class:`TransformReport` of what moved."""
    try:
        sim = Similarity.from_matrix(m)
    except SimilarityError as exc:
        raise HTTPException(409, f"cannot re-express the candidate: the registration transform is not a similarity ({exc})") from exc
    report = TransformReport()
    ident = sim.is_identity
    rot_id = bool(np.allclose(sim.rotation, np.eye(3), atol=1e-9))
    try:
        up = _up_axis(cand, "candidate")  # always from the candidate: a Z-up world's elevations move by t_z, not t_y
    except ValueError as exc:
        raise HTTPException(409, f"cannot re-express the candidate: {exc}") from exc
    if not ident and cand.transforms:
        raise _unsupported("the world-level entity transforms (georeferencing / adapters) of the candidate")
    try:
        if not sim.is_rigid:
            refuse_if_metric_scale_contradicted(cand.metadata, sim)
    except SimilarityError as exc:
        raise HTTPException(409, f"cannot re-express the candidate: {exc}") from exc
    m_rigid = np.eye(4)
    m_rigid[:3, :3] = sim.rotation
    yaw = _pure_yaw(m_rigid)
    ftf = _FrameTf(sim.rotation, sim.translation, "")
    sm = sim.matrix()
    # A room's recorded plan basis re-expresses its 2D plan fields (and those of the objects that name its room_id).
    rooms = {}
    for e in cand.entities.values():
        cp0 = e.custom_properties if isinstance(e.custom_properties, dict) else {}
        b0 = plan_basis_of(cp0.get("footprint_basis"))
        if b0 is not None:
            rooms[e.id] = b0
    try:
        for e in cand.entities.values():
            tf = getattr(e, "transform", None)
            if not rot_id:
                _reframe_orientation(e, m_rigid, yaw, up)
            if isinstance(tf, dict) and "position" in tf:
                tf["position"] = _move(tf["position"], sm)
                report.note(Kind.POINT)
            cp = e.custom_properties
            basis = plan_basis_of(cp.get("footprint_basis")) if isinstance(cp, dict) else None
            if basis is None and isinstance(cp, dict):
                basis = rooms.get(cp.get("room_id"))
            if cp and not ident:
                transform_entity_evidence(cp, sim, where=f"entity '{e.id}'", report=report)
                if sim.is_rigid:
                    warn: list = []
                    _props(cp, ftf, basis, warn)
                    if warn:
                        raise _unsupported(f"entity '{e.id}': {'; '.join(warn)}")
                    rebase_up_coordinates(cp, sim, up, where=f"entity '{e.id}'", report=report)
                else:
                    transform_properties(cp, sim, up, where=f"entity '{e.id}'", report=report, plan_basis=basis)
            if not sim.is_rigid and isinstance(tf, dict):
                extra = {k: v for k, v in tf.items() if k not in ("position", *_ORIENTATION_KEYS)}
                transform_properties(extra, sim, up, where=f"entity '{e.id}'.transform", report=report, plan_basis=basis)
                tf.update(extra)
            if not sim.is_rigid:
                for r in e.relationships:
                    if r.metadata:
                        transform_properties(r.metadata, sim, up, where=f"entity '{e.id}' relationship", report=report)
        if not sim.is_rigid:
            for oid, ob in cand.observations.items():
                if ob.metadata:
                    transform_properties(ob.metadata, sim, up, where=f"observation '{oid}'", report=report)
        if not ident:
            _reframe_surfaces(cand, sim, up, report)
        wanted = {gid for e in cand.entities.values() for gid in (e.geometry_ids or [])}
        missing = sorted(wanted - set(cand.geometries))
        if missing:
            raise HTTPException(409, f"the reconstruction references geometries it does not contain: {missing[:5]}")
        cand.geometries = {gid: g for gid, g in cand.geometries.items() if gid in wanted}
        for g in cand.geometries.values():
            _reframe_geometry(g, sim, artifacts, up, report)
    except SimilarityError as exc:
        raise HTTPException(409, f"cannot re-express the candidate in the target frame without distorting it; refusing this adoption: {exc}") from exc
    if not ident:  # lineage: what was applied to this candidate, newest last
        cand.metadata = {**(cand.metadata or {}), "transform_history": [*((cand.metadata or {}).get("transform_history") or []), {
            "kind": "session_adoption_similarity" if not sim.is_rigid else "session_adoption_rigid", "applied": sim.to_dict(),
            "rigid": sim.is_rigid, "report": report.to_dict()}]}
    return cand, report


def reframe_candidate(cand: WorldIR, m: np.ndarray, artifacts: Any) -> WorldIR:
    """:func:`reframe_candidate_reported` without the report (the original signature)."""
    return reframe_candidate_reported(cand, m, artifacts)[0]
