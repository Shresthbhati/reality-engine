"""Routes: Multi-session world adoption contract & progressive project evolution (Task 6.2 / 6.3).

Implements Decision 027 from docs/engineering/DESIGN_DECISIONS.md:
- POST /api/worlds/{world_id}/adoptions: propose adopting a session's finished reconstruction into the world's HEAD.
- GET  /api/worlds/{world_id}/adoptions/{adoption_id}: retrieve a proposal, its change set and its registration evidence.
- POST /api/worlds/{world_id}/adoptions/{adoption_id}/commit: atomic commit with version increment and Rule 18 protection.
- POST /api/worlds/{world_id}/adoptions/{adoption_id}/reject: reject/cancel a proposal.

The server owns every figure that scores an alignment (apps.api.adoption_registration): the request names only the
session and an acceptance floor, and rejects anything else. A proposal is bound to its source session, the source
reconstruction version, the target world and the target HEAD it was measured against; it is stale (409) as soon as
either version moves.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api import adoption_registration as areg
from apps.api import worldstore_service
from apps.api.auth import AuthContext, get_auth_context
from apps.api.db import get_db
from apps.api.models import Session as CaptureSession
from apps.api.models import World, WorldEditCommand, WorldVersion, utcnow
from apps.api.tenancy import assert_visible, world_scope
from provenance import Provenance
from world_ir.artifact_store import FileArtifactStore
from world_ir.incremental import apply_incremental_update
from world_ir.schema_v1 import Entity
from world_ir.world_v1 import WorldIR
from worldgraph.contracts import SCALE_TOLERANCE

log = logging.getLogger("reality.api.adoptions")

adoptions_router = APIRouter(prefix="/api/worlds", tags=["adoptions"], dependencies=[Depends(world_scope)])


def _proposals_dir() -> Path:
    d = worldstore_service.worldstore_root() / "adoption-proposals"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write_proposal(path: Path, data: dict[str, Any]) -> None:
    """Whole-file atomic replace: a reader (or a crash) sees the old or the new proposal, never a torn one."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(data, indent=2))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class ChangeSetModel(BaseModel):
    matched: list[str] = Field(default_factory=list)
    new: list[str] = Field(default_factory=list)
    updated: list[str] = Field(default_factory=list)
    uncertain: list[str] = Field(default_factory=list)
    conflicting: list[str] = Field(default_factory=list)


class AdoptionProposalIn(BaseModel):
    """Only the session and the acceptance floor come from the caller. The candidate world is the session's persisted
    reconstruction and the alignment evidence is measured by the server from persisted data; any other field (a
    claimed overlap / inlier ratio / scale / candidate) is rejected, so a client cannot assert registration quality."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    min_confidence: float = Field(default=0.60, ge=0.0, le=1.0)


class AdoptionProposalOut(BaseModel):
    adoption_id: str
    world_id: str
    session_id: str
    parent_version_id: str | None
    source_world_id: str | None = None
    source_version_id: str | None = None
    registration_record_id: str | None = None
    alignment_confidence: float | None  # None == UNKNOWN: the three Decision 027 figures were not all measured
    alignment_tier: str  # HIGH, MODERATE, LOW, UNKNOWN
    automatic: bool = False  # False: committing needs an explicit accept_unverified_alignment
    change_set: ChangeSetModel
    status: str  # PROPOSED, ADOPTED, REJECTED
    created_at: str
    summary: dict[str, Any] = Field(default_factory=dict)
    registration: dict[str, Any] = Field(default_factory=dict)
    applied_similarity: dict[str, Any] | None = None  # the Sim(3) applied to the candidate; None = rigid (scale within tolerance / unmeasured)
    transform_report: dict[str, Any] = Field(default_factory=dict)  # what the transform changed, per quantity kind


class CommitAdoptionIn(BaseModel):
    resolutions: dict[str, str] = Field(default_factory=dict)  # entity_id -> "keep_edit" | "accept_reconstruction" | "drop"
    #: Required (and audited) when the proposal's alignment confidence is UNKNOWN; ignored when it is measured.
    accept_unverified_alignment: bool = False


class CommitAdoptionOut(BaseModel):
    adoption_id: str
    world_id: str
    version_id: str
    parent_version_id: str | None
    status: str
    stats: dict[str, int]
    message: str
    registration_record_id: str | None = None


def _out(d: dict[str, Any]) -> AdoptionProposalOut:
    return AdoptionProposalOut(
        adoption_id=d["adoption_id"], world_id=d["world_id"], session_id=d["session_id"],
        parent_version_id=d.get("parent_version_id"), source_world_id=d.get("source_world_id"),
        source_version_id=d.get("source_version_id"), registration_record_id=d.get("registration_record_id"),
        alignment_confidence=d.get("alignment_confidence"), alignment_tier=d.get("alignment_tier", "UNKNOWN"),
        automatic=bool(d.get("automatic", False)), change_set=ChangeSetModel(**d["change_set"]), status=d["status"],
        created_at=d["created_at"], summary=d.get("summary", {}), registration=d.get("registration", {}),
        applied_similarity=d.get("applied_similarity"), transform_report=d.get("transform_report", {}))


#: An adoption id becomes a file name: a single plain path component, never a separator or a dot segment
#: (on Windows a backslash is a separator inside one URL segment, so "..\\..\\x" would escape the store).
_ADOPTION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _load_proposal(world_id: str, adoption_id: str) -> tuple[Path, dict[str, Any]]:
    if not _ADOPTION_ID_RE.match(adoption_id):
        # Same answer as a missing proposal: an invalid id names nothing, and nothing outside the store is touched.
        raise HTTPException(status_code=404, detail=f"Adoption proposal '{adoption_id}' not found")
    path = _proposals_dir() / f"{adoption_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Adoption proposal '{adoption_id}' not found")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("world_id") != world_id:
        raise HTTPException(status_code=404, detail=f"Adoption '{adoption_id}' does not belong to world '{world_id}'")
    return path, data


def _find_open(world_id: str, session_id: str, source_version_id: str, parent_version_id: str) -> dict[str, Any] | None:
    """Idempotency: re-proposing the same (session, source version, HEAD) returns the still-open proposal."""
    for p in sorted(_proposals_dir().glob("adp_*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (d.get("status") == "PROPOSED" and d.get("world_id") == world_id and d.get("session_id") == session_id
                and d.get("source_version_id") == source_version_id and d.get("parent_version_id") == parent_version_id):
            return d
    return None


def _get_entity_pos_3d(entity: Entity) -> tuple[float, float, float] | None:
    """Extract (x, y, z) position from entity transform or custom properties."""
    tf = getattr(entity, "transform", None)
    if isinstance(tf, dict) and "position" in tf:
        p = tf["position"]
        if isinstance(p, dict):
            return (float(p.get("x", 0)), float(p.get("y", 0)), float(p.get("z", 0)))
        if isinstance(p, (list, tuple)) and len(p) >= 3:
            return (float(p[0]), float(p[1]), float(p[2]))
    cp = entity.custom_properties or {}
    for key in ("position_m", "position", "start_xyz_m"):
        pos = cp.get(key)
        if isinstance(pos, (list, tuple)) and len(pos) >= 3:
            return (float(pos[0]), float(pos[1]), float(pos[2]))
    lo, hi = cp.get("bounds_min"), cp.get("bounds_max")  # rooms carry a box, no position
    if isinstance(lo, (list, tuple)) and isinstance(hi, (list, tuple)) and len(lo) >= 3 and len(hi) >= 3:
        return tuple((float(a) + float(b)) / 2 for a, b in zip(lo[:3], hi[:3]))
    return None


def _remap_ids(world: WorldIR, mapping: dict[str, str]) -> WorldIR:
    """A copy of ``world`` with every string that IS a mapped id rewritten, as a dict key or a value, at any depth.

    By value, not by a list of reference keys: WorldIR names ids under ``host``, ``wall``, ``room_a`` as well as ``*_id(s)``,
    so compose's key pattern and ``rekey_entities``' key list would both leave some behind."""
    def walk(v: Any) -> Any:
        if isinstance(v, dict):
            return {mapping.get(k, k): x if k in ("name", "type", "source_entity_id") else walk(x) for k, x in v.items()}
        if isinstance(v, list):
            return [walk(x) for x in v]
        return mapping.get(v, v) if isinstance(v, str) else v

    return WorldIR.from_dict(walk(world.to_dict()))


#: The world sections an entity points into by id; adoption carries what the adopted entities refer to (CT04).
_CARRIED = ("materials", "surfaces", "components", "observations")


def _strings(v: Any):
    """Every string in ``v``, dict keys included, at any depth."""
    if isinstance(v, dict):
        for k, x in v.items():
            yield from _strings(k)
            yield from _strings(x)
    elif isinstance(v, list):
        for x in v:
            yield from _strings(x)
    elif isinstance(v, str):
        yield v


def _referenced(world: WorldIR, roots: list[Any]) -> tuple[dict[str, dict[str, Any]], set[str]]:
    """Every item of the ``_CARRIED`` sections that names one of ``roots`` (a surface names its wall, not the reverse)
    or is named by them, directly or through another such item, and every ``artifact://`` payload any of them names.
    By value, for the reason given in ``_remap_ids``."""
    ids = {r.id for r in roots}
    found = {section: {k: v for k, v in getattr(world, section).items() if not ids.isdisjoint(_strings(v.to_dict()))}
             for section in _CARRIED}
    uris: set[str] = set()
    todo = [item.to_dict() for item in (*roots, *(v for items in found.values() for v in items.values()))]
    while todo:
        for s in _strings(todo.pop()):
            if s.startswith("artifact://"):
                uris.add(s)
            for section in _CARRIED:
                item = getattr(world, section).get(s)
                if item is not None and s not in found[section]:
                    found[section][s] = item
                    todo.append(item.to_dict())
    return found, uris


def _separate_clashing_items(base_world: WorldIR, world: WorldIR, prefix: str) -> WorldIR:
    """A material, surface, ... under a base id but with other content is another one: it gets a new id. Repeats until
    nothing clashes: renaming a material changes the surface that names it."""
    while clash := {k: prefix + k for section in _CARRIED for k, v in getattr(world, section).items()
                    if (b := getattr(base_world, section).get(k)) is not None and b.to_dict() != v.to_dict()}:
        world = _remap_ids(world, clash)
    return world


def _is_user_edit(entity: Entity, user_edited_ids: set[str] | None = None) -> bool:
    """Check if an entity represents an intentional manual user edit (protected by Rule 18)."""
    if user_edited_ids and entity.id in user_edited_ids:
        return True
    cp = entity.custom_properties or {}
    if cp.get("is_manual_edit") is True or cp.get("manual_edit") is True:
        return True
    prov = getattr(entity, "provenance", None)
    if prov is not None:
        p_val = prov.value if hasattr(prov, "value") else str(prov)
        if p_val in ("USER_EDIT", "MANUAL", "DESIGN_OPTION", "user_edit", "manual"):
            return True
    return False


def _separate_reused_ids(base_world: WorldIR, candidate_world: WorldIR, session_id: str, user_edited_ids: set[str] | None) -> WorldIR:
    """A copy of the candidate in which an id that only REPEATS a base id no longer claims to be that object.

    Every session numbers its entities from the same start, so an equal id across two reconstructions is not identity.
    Repeated id + different type, or > 0.15 apart (the "ambiguous" limit of `_compute_change_set`; WORLD units, which are
    metres only in a metric world) -> a new session-qualified id. A user-edited base entity keeps the id: Rule 18 must see it."""
    prefix = f"s-{session_id[:8]}-"
    renamed: dict[str, str] = {}
    for eid, cand in candidate_world.entities.items():
        base = base_world.entities.get(eid)
        if base is None or _is_user_edit(base, user_edited_ids):
            continue
        base_pos, cand_pos = _get_entity_pos_3d(base), _get_entity_pos_3d(cand)
        if base.type != cand.type or (base_pos is not None and cand_pos is not None and math.dist(base_pos, cand_pos) > 0.15):
            renamed[eid] = prefix + eid

    geometries = {gid: prefix + gid for eid in renamed for gid in candidate_world.entities[eid].geometry_ids
                  if gid in candidate_world.geometries}
    out = _remap_ids(candidate_world, {**geometries, **renamed})
    out = _separate_clashing_items(base_world, out, prefix)
    for old, new in renamed.items():
        out.entities[new].custom_properties["source_entity_id"] = old
    return out


def _compute_change_set(
    base_world: WorldIR,
    candidate_world: WorldIR,
    user_edited_ids: set[str] | None = None,
) -> tuple[ChangeSetModel, dict[str, Any]]:
    """Compare candidate session entities against base world HEAD and categorize into 5 states."""
    matched: list[str] = []
    new: list[str] = []
    updated: list[str] = []
    uncertain: list[str] = []
    conflicting: list[str] = []
    matched_as: dict[str, str] = {}  # candidate id -> the base id it was recognised as by place

    # Index base entities by ID and spatial positions
    base_by_id = dict(base_world.entities)
    base_positions: dict[str, tuple[float, float, float]] = {}
    for eid, ent in base_by_id.items():
        pos = _get_entity_pos_3d(ent)
        if pos is not None:
            base_positions[eid] = pos

    for c_id, c_ent in candidate_world.entities.items():
        cp = c_ent.custom_properties or {}
        is_partial = (
            cp.get("coverage_state") == "PARTIALLY_OBSERVED"
            or cp.get("partially_observed") is True
            or cp.get("uncertain") is True
            or (c_ent.confidence is not None and c_ent.confidence < 0.50)
        )

        # 1. Direct ID match
        if c_id in base_by_id:
            base_ent = base_by_id[c_id]
            base_is_edit = _is_user_edit(base_ent, user_edited_ids)

            base_pos = _get_entity_pos_3d(base_ent)
            cand_pos = _get_entity_pos_3d(c_ent)

            if base_pos is not None and cand_pos is not None:
                dist = math.dist(base_pos, cand_pos)
            else:
                dist = 0.0

            if base_is_edit and dist > 0.02:
                # Rule 18 Protection: late reconstruction clashes with manual edit
                conflicting.append(c_id)
            elif dist > 0.05:
                # Geometric clash > 5 cm
                conflicting.append(c_id)
            elif is_partial:
                uncertain.append(c_id)
            elif dist <= 0.02:
                matched.append(c_id)
            else:
                updated.append(c_id)
            continue

        # 2. Spatial proximity match to an existing base entity of the same type
        cand_pos = _get_entity_pos_3d(c_ent)
        spatial_match_id = None
        min_spatial_dist = 1e9

        if cand_pos is not None:
            for b_id, b_pos in base_positions.items():
                b_ent = base_by_id[b_id]
                if b_ent.type == c_ent.type:
                    d = math.dist(cand_pos, b_pos)
                    if d < min_spatial_dist:
                        min_spatial_dist = d
                        spatial_match_id = b_id

        if spatial_match_id is not None and min_spatial_dist <= 0.02:
            base_ent = base_by_id[spatial_match_id]
            if _is_user_edit(base_ent, user_edited_ids):
                conflicting.append(c_id)
            elif is_partial:
                uncertain.append(c_id)
            else:
                matched.append(spatial_match_id)
                matched_as[c_id] = spatial_match_id
        elif spatial_match_id is not None and min_spatial_dist <= 0.05:
            base_ent = base_by_id[spatial_match_id]
            if _is_user_edit(base_ent, user_edited_ids):
                conflicting.append(c_id)
            else:
                updated.append(spatial_match_id)
                matched_as[c_id] = spatial_match_id
        elif spatial_match_id is not None and min_spatial_dist <= 0.15:
            # Ambiguous proximity
            conflicting.append(c_id)
        else:
            # Completely new entity
            if is_partial:
                uncertain.append(c_id)
            else:
                new.append(c_id)

    cs = ChangeSetModel(
        matched=sorted(list(set(matched))),
        new=sorted(list(set(new))),
        updated=sorted(list(set(updated))),
        uncertain=sorted(list(set(uncertain))),
        conflicting=sorted(list(set(conflicting))),
    )

    summary = {
        "total_candidate_entities": len(candidate_world.entities),
        "matched_count": len(cs.matched),
        "new_count": len(cs.new),
        "updated_count": len(cs.updated),
        "uncertain_count": len(cs.uncertain),
        "conflicting_count": len(cs.conflicting),
        "matched_as": matched_as,
    }
    return cs, summary


def _registration_summary(measured: Any, record: Any, ev: Any, target_points_version_id: str) -> dict[str, Any]:
    return {
        "record_id": record.record_id, "status": measured.status, "method": measured.method, "produced_by": measured.produced_by,
        "solver_method": measured.solver.method, "overlap_ratio": ev.overlap_ratio.value, "scale_factor": ev.scale_factor.value,
        "feature_inlier_ratio": ev.feature_inlier_ratio.value,  # None: not measurable from geometry alone
        "geometric_inlier_fraction": measured.geometric_inlier_fraction, "transform": measured.transform,
        "source": {"session_id": measured.source.session_id, "version_id": measured.source.world_version_id},
        "target": {"session_id": measured.target.session_id, "version_id": measured.target.world_version_id,
                   "points_from_version_id": target_points_version_id},
    }


@adoptions_router.post("/{world_id}/adoptions", response_model=AdoptionProposalOut)
async def propose_adoption(
    world_id: str,
    payload: AdoptionProposalIn,
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth_context),
) -> AdoptionProposalOut:
    """Propose adopting a session's finished reconstruction into the world's HEAD.

    The server measures the registration (overlap, Sim(3) scale, inliers, transform) between the session's persisted
    reconstruction and the target HEAD, stores that evidence, and builds the candidate from the session's own
    reconstruction re-framed by the measured transform. Missing evidence is a refusal; a confidence that cannot be
    computed is UNKNOWN and the proposal is non-automatic."""
    # The session id arrives in the body: a session this caller cannot see is "not found", like a missing one.
    await assert_visible(db, CaptureSession, payload.session_id, auth)

    world_row = await db.get(World, world_id)
    if world_row is None:
        raise HTTPException(status_code=404, detail=f"World '{world_id}' not found")
    head_vid = world_row.current_version_id
    if not head_vid:
        raise HTTPException(status_code=409, detail=f"World '{world_id}' has no committed HEAD version")
    head_row = await db.get(WorldVersion, head_vid)
    store = worldstore_service.get_store()
    try:
        base_world = store.load_version(head_vid)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load HEAD version '{head_vid}': {exc}") from exc
    if head_row is None:
        raise HTTPException(status_code=409, detail=f"HEAD version '{head_vid}' has no application record")

    recon = await areg.resolve_session_reconstruction(db, payload.session_id)
    await assert_visible(db, World, recon.source_world.id, auth)
    if recon.version.id == head_vid:
        raise HTTPException(status_code=409, detail=f"session '{payload.session_id}' reconstruction is already this world's HEAD; nothing to adopt")

    existing = _find_open(world_id, payload.session_id, recon.version.id, head_vid)
    if existing is not None:
        return _out(existing)

    points_row = await areg.nearest_points_version(db, head_row)
    measured, record = areg.measure_and_store(world_id, head_row, payload.session_id, recon.version, points_row)
    if measured.status != "measured":
        raise HTTPException(
            status_code=422,
            detail=("Automatic cross-session alignment refused: registration could not be measured "
                    f"({measured.status}: {measured.status_reason}). System offers manual 3-point correspondence alignment "
                    "or creation of a separate room cluster."))
    # Gauge difference (issue #507). Two relative-gauge sessions differ by a scale, so a measured Sim(3) scale away from 1 is applied as a
    # SIMILARITY (every declared length x s, area x s^2, positions s R p + t) instead of being refused. It is applied only when the scale was
    # measured with a small standard error from a converged Sim(3) refinement (areg.similarity_of); an UNMEASURED scale (None) is not evidence of
    # a mismatch and stays UNKNOWN (explicit acceptance still required) with the rigid transform, exactly as before.
    measured_scale = measured.scale.value if measured.scale is not None else None
    similarity = None
    if measured_scale is not None and abs(measured_scale - 1.0) > SCALE_TOLERANCE:
        similarity = areg.similarity_of(measured, record)
    ev = measured.to_registration_evidence(transform_ref=record.record_id)
    c_align, tier = ev.confidence(), ev.tier()
    if c_align is not None and c_align < payload.min_confidence:
        raise HTTPException(
            status_code=422,
            detail=(f"Automatic cross-session alignment refused: alignment confidence {c_align:.2f} is below threshold "
                    f"{payload.min_confidence:.2f} (tier={tier}, overlap={ev.overlap_ratio.value}, scale={ev.scale_factor.value}). "
                    "System offers manual 3-point correspondence alignment or creation of a separate room cluster."))
    automatic = c_align is not None

    # The candidate: the source reconstruction's own WorldIR, entities AND geometry re-framed by the measured transform.
    try:
        source_world = store.load_version(recon.version.id)
    except Exception as exc:
        raise HTTPException(status_code=409, detail=f"source reconstruction {recon.version.id} cannot be loaded: {exc}") from exc
    cand_world, transform_report = areg.reframe_candidate_reported(
        WorldIR.from_dict(source_world.to_dict()), similarity.matrix() if similarity is not None else areg.matrix_of(measured),
        areg.source_artifact_store(recon, store))
    if not cand_world.entities:
        raise HTTPException(status_code=409, detail=f"source reconstruction {recon.version.id} contains no entities to adopt")

    res_cmds = await db.execute(
        select(WorldEditCommand.entity_id).where(WorldEditCommand.world_id == world_id, WorldEditCommand.undone.is_(False)))
    user_edited_ids = set(res_cmds.scalars().all())
    cand_world = _separate_reused_ids(base_world, cand_world, payload.session_id, user_edited_ids)
    cs, summary = _compute_change_set(base_world, cand_world, user_edited_ids=user_edited_ids)

    # A candidate recognised as a base object under another id takes that id, references and all: commit looks entities up
    # by the change set's (base) ids. Where the candidate already holds that id, only the references move; nothing is dropped.
    matched_as = summary.pop("matched_as")
    if matched_as:
        taken, kept = set(cand_world.entities), {}
        for c, b in matched_as.items():
            if b in taken:  # also a second candidate matching the same object
                kept[c] = cand_world.entities.pop(c)
            taken.add(b)
        cand_world = _remap_ids(cand_world, matched_as)
        cand_world.entities.update(kept)
        for c, b in matched_as.items():
            if c not in kept:
                props = cand_world.entities[b].custom_properties
                props.setdefault("source_entity_id", c)
        # The remap rewrote references inside materials, surfaces, ...: one that equalled a HEAD item may not any more.
        cand_world = _separate_clashing_items(base_world, cand_world, f"s-{payload.session_id[:8]}-")

    adoption_id = f"adp_{uuid.uuid4().hex[:12]}"
    now = utcnow().isoformat()
    proposal_data = {
        "adoption_id": adoption_id,
        "world_id": world_id,
        "session_id": payload.session_id,
        "parent_version_id": head_vid,
        "source_world_id": recon.source_world.id,
        "source_version_id": recon.version.id,
        "source_job_id": recon.job_id,
        "registration_record_id": record.record_id,
        "registration": _registration_summary(measured, record, ev, points_row.id),
        "alignment_confidence": c_align,
        "alignment_tier": tier,
        "automatic": automatic,
        "change_set": cs.model_dump(),
        "status": "PROPOSED",
        "created_at": now,
        "summary": summary,
        "applied_similarity": similarity.to_dict() if similarity is not None else None,  # None: the rigid transform was applied
        "transform_report": transform_report.to_dict(),
        "candidate_world": cand_world.to_dict(),
        "audit": [{"event": "proposed", "at": now, "by": auth.user_id, "tenant": auth.tenant_id,
                   "registration_record_id": record.record_id, "automatic": automatic,
                   "applied_scale": similarity.scale if similarity is not None else 1.0}],
    }
    _write_proposal(_proposals_dir() / f"{adoption_id}.json", proposal_data)
    return _out(proposal_data)


@adoptions_router.get("/{world_id}/adoptions/{adoption_id}", response_model=AdoptionProposalOut)
async def get_adoption_proposal(
    world_id: str,
    adoption_id: str,
    auth: AuthContext = Depends(get_auth_context),
) -> AdoptionProposalOut:
    """Retrieve an existing adoption proposal, its change set and the registration evidence behind it."""
    _, data = _load_proposal(world_id, adoption_id)
    return _out(data)


@adoptions_router.post("/{world_id}/adoptions/{adoption_id}/commit", response_model=CommitAdoptionOut)
async def commit_adoption(
    world_id: str,
    adoption_id: str,
    payload: CommitAdoptionIn | None = None,
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth_context),
) -> CommitAdoptionOut:
    """Approve and commit an adoption proposal into the world's version history.

    Merges matched, new, and updated entities (with their geometry). Strictly protects existing manual user edits
    against overwrite (Rule 18). Refused (409, proposal left PROPOSED) when HEAD or the source reconstruction has moved
    since the proposal, or when the alignment is UNKNOWN and was not explicitly accepted."""
    prop_path, prop = _load_proposal(world_id, adoption_id)
    if prop["status"] == "ADOPTED":
        raise HTTPException(status_code=409, detail=f"Adoption '{adoption_id}' has already been committed")
    if prop["status"] == "REJECTED":
        raise HTTPException(status_code=409, detail=f"Adoption '{adoption_id}' was rejected and cannot be committed")

    world_row = await db.get(World, world_id)
    if world_row is None:
        raise HTTPException(status_code=404, detail=f"World '{world_id}' not found")

    # A proposal is only valid against the HEAD it was measured against. Never rebase it onto a newer HEAD (that would
    # silently overwrite later corrections): refuse, leave it PROPOSED/unadopted, and let the caller propose again.
    parent_vid = prop.get("parent_version_id")
    if not parent_vid or world_row.current_version_id != parent_vid:
        raise HTTPException(
            status_code=409,
            detail=(f"Adoption '{adoption_id}' is stale: it was proposed against version {parent_vid} but HEAD is "
                    f"{world_row.current_version_id}; propose the session again against the current version"))
    # ... and against the source reconstruction it was built from.
    source_vid = prop.get("source_version_id")
    recon = await areg.resolve_session_reconstruction(db, prop["session_id"])
    if not source_vid or recon.version.id != source_vid:
        raise HTTPException(
            status_code=409,
            detail=(f"Adoption '{adoption_id}' is stale: it was built from reconstruction {source_vid} but the session's "
                    f"current reconstruction is {recon.version.id}; propose the session again"))
    record_id = prop.get("registration_record_id") or ""
    areg.verified_record(world_id, source_vid, parent_vid, record_id)
    resolutions = payload.resolutions if payload else {}
    accepted_unverified = bool(payload and payload.accept_unverified_alignment) and not prop.get("automatic")
    if not prop.get("automatic") and not accepted_unverified:
        raise HTTPException(
            status_code=409,
            detail=(f"Adoption '{adoption_id}' has UNKNOWN alignment confidence (the feature-match evidence was not measured); "
                    "review it and commit with accept_unverified_alignment=true to adopt it explicitly"))

    store = worldstore_service.get_store()
    base_world = store.load_version(parent_vid)
    cand_world = WorldIR.from_dict(prop["candidate_world"])
    cs = prop["change_set"]

    updated_entities: list[Entity] = []
    preserved_edits_count = 0

    for eid in cs["new"]:
        if eid in cand_world.entities:
            e = cand_world.entities[eid]
            e.provenance = Provenance.RECONSTRUCTED
            updated_entities.append(e)

    for eid in cs["updated"]:
        if eid in cand_world.entities:
            base_e = base_world.entities.get(eid)
            if base_e and _is_user_edit(base_e) and resolutions.get(eid) != "accept_reconstruction":
                preserved_edits_count += 1  # Rule 18: keep base user edit
            else:
                updated_entities.append(cand_world.entities[eid])

    for eid in cs["conflicting"]:
        res = resolutions.get(eid, "keep_edit")
        base_e = base_world.entities.get(eid)
        if base_e and _is_user_edit(base_e):
            if res == "accept_reconstruction" and eid in cand_world.entities:
                updated_entities.append(cand_world.entities[eid])
            else:
                preserved_edits_count += 1
        elif res == "accept_reconstruction" and eid in cand_world.entities:
            updated_entities.append(cand_world.entities[eid])

    for eid in cs["uncertain"]:
        if resolutions.get(eid) == "accept" and eid in cand_world.entities:
            updated_entities.append(cand_world.entities[eid])

    # An adoption that adopts nothing is not an adoption. Minting a version identical to HEAD and reporting
    # ADOPTED (all-zero stats) hid the fact that every candidate was kept as the existing state; the caller must
    # resolve the conflicts/uncertain entities or reject the proposal instead.
    if not updated_entities:
        counts = ", ".join(f"{k}={len(v)}" for k, v in cs.items())
        raise HTTPException(
            status_code=409,
            detail=(f"Adoption '{adoption_id}' would change nothing: no candidate entity is adopted "
                    f"(change set: {counts}; {preserved_edits_count} existing edit(s) kept). Resolve the "
                    "conflicting/uncertain entities with 'accept_reconstruction' or reject the proposal."),
        )

    # The geometry the adopted entities reference travels with them (already re-framed in the candidate). A geometry id
    # that already names different geometry in the base for another entity is a clash: refuse rather than overwrite it.
    geometries: dict[str, Any] = {}
    for e in updated_entities:
        base_e = base_world.entities.get(e.id)
        owned = set(base_e.geometry_ids or []) if base_e is not None else set()
        for gid in e.geometry_ids or []:
            g = cand_world.geometries.get(gid)
            if g is None:
                raise HTTPException(status_code=409, detail=f"entity '{e.id}' references geometry '{gid}' missing from the candidate")
            if gid in base_world.geometries and gid not in owned and base_world.geometries[gid].data_hash != g.data_hash:
                raise HTTPException(status_code=409, detail=f"geometry id '{gid}' already names different geometry in the world; nothing was adopted")
            geometries[gid] = g

    inc_res = apply_incremental_update(base_world, updated_entities, updated_geometries=list(geometries.values()))
    synthesized_world = inc_res.new_world
    synthesized_world.name = base_world.name
    # New dicts: apply_incremental_update shares these containers with base_world.
    carried, uris = _referenced(cand_world, [*updated_entities, *geometries.values()])
    for section, items in carried.items():
        setattr(synthesized_world, section, {**getattr(synthesized_world, section), **items})
    # Exports read pipeline-artifacts only, while re-framed meshes (and a run's textures) live in other stores.
    payloads = areg.source_artifact_store(recon, store)
    pipeline = FileArtifactStore(worldstore_service.worldstore_root() / "pipeline-artifacts")
    for uri in sorted(uris):
        try:
            pipeline.put(payloads.get(uri))
        except (KeyError, ValueError):  # ValueError: not a well-formed artifact URI
            log.warning("adoption %s: payload %s is in no source store", adoption_id, uri)

    # expect_parent makes the HEAD move one conditional UPDATE: a correction that lands between the check above and
    # here wins, and this commit fails with 409 instead of chaining onto (and overwriting) it.
    try:
        new_version_row = await worldstore_service.commit_version(
            db=db,
            world_id=world_id,
            world=synthesized_world,
            parent=parent_vid,
            expect_parent=parent_vid,
            source_session_ids=[prop["session_id"]],
            label=f"adoption:{adoption_id}",
        )
    except (worldstore_service.ConcurrentModificationError, worldstore_service.AdoptionVerificationError) as exc:
        raise HTTPException(status_code=409, detail=f"Adoption '{adoption_id}' was not committed: {exc}") from exc

    now = utcnow().isoformat()
    prop["status"] = "ADOPTED"
    prop["committed_version_id"] = new_version_row.id
    prop["committed_at"] = now
    prop.setdefault("audit", []).append({
        "event": "committed", "at": now, "by": auth.user_id, "tenant": auth.tenant_id, "version_id": new_version_row.id,
        "registration_record_id": record_id, "accepted_unverified_alignment": accepted_unverified})
    _write_proposal(prop_path, prop)

    stats = {
        "matched": len(cs["matched"]),
        "new": len(cs["new"]),
        "updated": len(cs["updated"]),
        "geometries": len(geometries),
        "preserved_user_edits": preserved_edits_count,
        "total_entities_now": len(synthesized_world.entities),
    }
    return CommitAdoptionOut(
        adoption_id=adoption_id, world_id=world_id, version_id=new_version_row.id, parent_version_id=parent_vid,
        status="ADOPTED", stats=stats, message="Session adopted successfully into project world model.",
        registration_record_id=record_id)


@adoptions_router.post("/{world_id}/adoptions/{adoption_id}/reject")
async def reject_adoption(
    world_id: str,
    adoption_id: str,
    auth: AuthContext = Depends(get_auth_context),
) -> dict[str, str]:
    """Reject and cancel an adoption proposal."""
    prop_path, prop = _load_proposal(world_id, adoption_id)
    if prop["status"] == "ADOPTED":
        raise HTTPException(status_code=409, detail=f"Adoption '{adoption_id}' was already committed and cannot be rejected")
    now = utcnow().isoformat()
    prop["status"] = "REJECTED"
    prop["rejected_at"] = now
    prop.setdefault("audit", []).append({"event": "rejected", "at": now, "by": auth.user_id, "tenant": auth.tenant_id})
    _write_proposal(prop_path, prop)
    return {"adoption_id": adoption_id, "status": "REJECTED"}
