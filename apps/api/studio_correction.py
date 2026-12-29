"""Studio correction recording API.

Records user corrections to WorldIR entities (e.g. "this wall plane is wrong",
"this object is misclassified") as WorldIR corrections with provenance, and
stores them in WorldStore so subsequent exports reflect the correction.

POST /api/studio/worlds/{world_id}/corrections
GET  /api/studio/worlds/{world_id}/corrections
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.auth import AuthContext, enforce_project_isolation, get_auth_context
from apps.api.db import get_db
from apps.api.models import World, utcnow
from apps.api.worldstore_service import get_store, load_worldir_from_store
from world_ir.correction_log import commit_correction_atomically, correction_log
from world_ir.corrections import (
    CORRECTABLE_PROPERTIES,
    apply_correction,
    make_correction,
)
from world_ir.world_v1 import WorldIR

studio_correction = APIRouter(prefix="/api/studio", tags=["studio-correction"])


class CorrectionBody(BaseModel):
    entity_id: str = Field(min_length=1, max_length=200)
    operation: str = Field(min_length=1, max_length=50)  # reclassify | dimension
    note: str = Field("", max_length=1000)
    expected_version_id: str | None = Field(None, max_length=200)
    # operation-specific payload
    new_class: str | None = Field(None, max_length=200)
    property: str | None = Field(None, max_length=100)
    value: float | None = None


class CorrectionRecordOut(BaseModel):
    record_id: str
    operation: str
    actor_id: str
    actor_kind: str
    created_at: float
    base_version_id: str
    new_version_id: str
    entity_ids: list[str]
    changes: list[dict[str, Any]]
    lineage: list[dict[str, Any]]
    note: str | None


class CorrectionsListOut(BaseModel):
    world_id: str
    version_id: str | None
    corrections: list[CorrectionRecordOut]


async def _load_world_for_correction(
    world_id: str, db: AsyncSession, auth: AuthContext
) -> World:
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


@studio_correction.post("/worlds/{world_id}/corrections", status_code=201)
async def record_correction_route(
    world_id: str,
    body: CorrectionBody,
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth_context),
) -> dict:
    w = await _load_world_for_correction(world_id, db, auth)

    head_id = w.current_version_id
    if not head_id:
        raise HTTPException(409, "the world has no committed version to correct against")

    world = load_worldir_from_store(w, head_id)
    if world is None:
        raise HTTPException(404, "No WorldIR version available for this world")

    store = get_store()
    eid = f"ent-{body.entity_id}"
    ent = world.entities.get(eid)
    if ent is None:
        raise HTTPException(404, "Entity not found")

    actor_id = str(getattr(auth, "user_id", "") or "user")

    if body.operation == "reclassify":
        if not body.new_class:
            raise HTTPException(422, "new_class is required for reclassify")

        def mutate(work: WorldIR) -> dict[str, Any]:
            from world_ir.corrections import reclassify_entity

            reclassify_entity(work, eid, body.new_class, body.note, user_id=actor_id)
            return {"entity_ids": [eid], "lineage": [{"from_ids": [eid], "to_id": eid, "relation": "reclassify"}]}

        try:
            stored, rec = commit_correction_atomically(
                store,
                expected_base_version_id=body.expected_version_id,
                mutate=mutate,
                operation="reclassify",
                actor_id=actor_id,
                actor_kind="user",
                note=body.note or None,
                source_session_ids=list(w.current_version_id and []),
            )
        except Exception as exc:
            if isinstance(exc, HTTPException):
                raise exc
            raise HTTPException(422, f"correction could not be applied: {exc}") from exc

        # Advance the database HEAD so subsequent reads see the correction.
        w.current_version_id = stored.version_id
        w.updated_at = utcnow()
        await db.commit()

        return {
            "version_id": stored.version_id,
            "parent_version_id": head_id,
            "decision": {
                "kind": "reclassify",
                "entity_id": body.entity_id,
                "new_class": body.new_class,
                "note": body.note or None,
                "actor_id": actor_id,
            },
            "record": rec.to_dict(),
        }

    if body.operation == "dimension":
        if body.property is None or body.property not in CORRECTABLE_PROPERTIES:
            raise HTTPException(
                422,
                f"'{body.property}' is not a correctable dimension; allowed: {sorted(CORRECTABLE_PROPERTIES)}",
            )
        if body.value is None:
            raise HTTPException(422, "value is required for dimension correction")

        record = make_correction(world, eid, body.property, float(body.value), body.note or None)

        def mutate(work: WorldIR) -> dict[str, Any]:
            target = work.entities.get(eid)
            if target is None:
                raise HTTPException(404, "Entity not found in working copy")
            applied = apply_correction(work, record, entity=target)
            if not applied:
                raise HTTPException(422, "the dimension correction could not be applied to this world")
            return {"entity_ids": [eid]}

        try:
            stored, rec = commit_correction_atomically(
                store,
                expected_base_version_id=body.expected_version_id,
                mutate=mutate,
                operation="dimension",
                actor_id=actor_id,
                actor_kind="user",
                note=body.note or None,
                source_session_ids=list(w.current_version_id and []),
            )
        except Exception as exc:
            if isinstance(exc, HTTPException):
                raise exc
            raise HTTPException(422, f"correction could not be applied: {exc}") from exc

        # Advance the database HEAD so subsequent reads see the correction.
        w.current_version_id = stored.version_id
        w.updated_at = utcnow()
        await db.commit()

        return {
            "version_id": stored.version_id,
            "parent_version_id": head_id,
            "decision": {
                "kind": "dimension",
                "entity_id": body.entity_id,
                "property": body.property,
                "value": float(body.value),
                "note": body.note or None,
                "actor_id": actor_id,
            },
            "record": rec.to_dict(),
        }

    raise HTTPException(422, f"unknown operation '{body.operation}'; supported: reclassify, dimension")


@studio_correction.get("/worlds/{world_id}/corrections")
async def list_corrections(
    world_id: str,
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth_context),
) -> CorrectionsListOut:
    w = await _load_world_for_correction(world_id, db, auth)

    head_id = w.current_version_id
    world = load_worldir_from_store(w, head_id) if head_id else None
    if world is None:
        raise HTTPException(404, "No WorldIR version available for this world")

    records = correction_log(world)
    return CorrectionsListOut(
        world_id=world.id,
        version_id=head_id,
        corrections=[CorrectionRecordOut(**r.to_dict()) for r in records],
    )
