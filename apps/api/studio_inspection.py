"""Studio world inspection API (read-only).

Exposes WorldIR entities with geometry quality, uncertainty, provenance and
evidence ledger entries so Studio can show what was reconstructed, how
confidently, and from which engines.

GET /api/studio/worlds/{world_id}/inspection
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.auth import AuthContext, enforce_project_isolation, get_auth_context
from apps.api.db import get_db
from apps.api.models import World
from apps.api.worldstore_service import load_worldir_from_store
from world_ir.geometry_quality import assess_world_geometry, quality_issues
from world_ir.observations import ledger_of
from world_ir.uncertainty_model import propagate_entity_uncertainty

studio_inspection = APIRouter(prefix="/api/studio", tags=["studio-inspection"])


class EntityInspection(BaseModel):
    entity_id: str
    type: str
    name: str
    provenance: str
    confidence: float | None = None
    geometry_ids: list[str] = []
    semantic_labels: list[str] = []
    relationships: list[dict] = []
    observation_count: int = 0
    uncertainty: dict[str, Any]
    geometry_quality: dict[str, Any] | None = None


class InspectionResponse(BaseModel):
    world_id: str
    name: str
    version_id: str | None
    global_provenance: str
    global_confidence: float | None
    entities: list[EntityInspection]
    geometry_summary: list[dict[str, Any]]
    evidence_ledger: dict[str, Any]
    quality_issues: list[list[Any]]


async def _load_world_for_inspection(
    world_id: str, db: AsyncSession, auth: AuthContext
) -> tuple[World, Any]:
    w = await db.get(World, world_id)
    if w is None:
        raise HTTPException(404, "World not found")
    enforce_project_isolation(w, auth)
    return w


def _entity_rel_list(entity) -> list[dict]:
    out: list[dict] = []
    for r in getattr(entity, "relationships", []) or []:
        out.append(
            {
                "kind": getattr(r, "kind", None).value if getattr(r, "kind", None) is not None else None,
                "target_id": getattr(r, "target_id", None),
                "confidence": getattr(r, "confidence", None),
            }
        )
    return out


@studio_inspection.get("/worlds/{world_id}/inspection")
async def inspect_world(
    world_id: str,
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth_context),
) -> InspectionResponse:
    w = await _load_world_for_inspection(world_id, db, auth)

    world = load_worldir_from_store(w, w.current_version_id)
    if world is None:
        raise HTTPException(404, "No WorldIR version available for this world")

    store = __import__("worldstore.store", fromlist=["WorldStore"]).WorldStore
    store = store  # noqa: F841 -- placeholder; use worldstore_service.get_store() below
    from apps.api.worldstore_service import get_store

    gs = get_store()
    artifact_store = gs.artifacts
    quality_list = assess_world_geometry(world, artifact_store)
    quality_by_id = {q.geometry_id: q for q in quality_list}
    issues = quality_issues(world, artifact_store)

    observations, decisions = ledger_of(world)
    # Count observations per entity from entity.observations
    obs_counts = {eid: len(getattr(e, "observations", []) or []) for eid, e in world.entities.items()}

    entities_out: list[EntityInspection] = []
    for eid, ent in sorted(world.entities.items()):
        prof = propagate_entity_uncertainty(world, eid)
        gids = list(getattr(ent, "geometry_ids", []) or [])
        gq = None
        for gid in gids:
            q = quality_by_id.get(gid)
            if q is not None:
                gq = q.to_dict()
                break
        entities_out.append(
            EntityInspection(
                entity_id=eid,
                type=getattr(ent.type, "value", str(ent.type)),
                name=ent.name,
                provenance=getattr(ent.provenance, "value", str(ent.provenance)),
                confidence=ent.confidence,
                geometry_ids=gids,
                semantic_labels=list(getattr(ent, "semantic_labels", []) or []),
                relationships=_entity_rel_list(ent),
                observation_count=obs_counts.get(eid, 0),
                uncertainty=prof.to_dict(),
                geometry_quality=gq,
            )
        )

    geometry_summary_out: list[dict[str, Any]] = []
    for gid, g in sorted(world.geometries.items()):
        q = quality_by_id.get(gid)
        geometry_summary_out.append(
            {
                "geometry_id": gid,
                "type": getattr(g.type, "value", str(g.type)),
                "status": q.status if q else "unknown",
                "n_vertices": q.n_vertices if q else None,
                "n_triangles": q.n_triangles if q else None,
                "non_manifold_edges": q.non_manifold_edges if q else None,
                "boundary_edges": q.boundary_edges if q else None,
                "surface_closure": q.surface_closure if q else None,
                "declared_count_mismatch": q.declared_count_mismatch if q else None,
                "bounds_mismatch": q.bounds_mismatch if q else None,
            }
        )

    ledger_obs, ledger_decs = ledger_of(world)
    ambiguous = [d for d in ledger_decs if d.state.value == "AMBIGUOUS"]

    return InspectionResponse(
        world_id=world.id,
        name=world.name,
        version_id=w.current_version_id,
        global_provenance=world.global_provenance.value,
        global_confidence=world.global_confidence,
        entities=entities_out,
        geometry_summary=geometry_summary_out,
        evidence_ledger={
            "observation_count": len(ledger_obs),
            "decision_count": len(ledger_decs),
            "ambiguous_decision_count": len(ambiguous),
        },
        quality_issues=[list(i) for i in issues],
    )
