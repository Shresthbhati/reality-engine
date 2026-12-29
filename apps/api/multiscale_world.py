"""Multi-scale world API: hierarchy and drift endpoints.

Exposes the world hierarchy registered by
``world_ir.hierarchy_registration`` through read-only endpoints:

  GET /api/worlds/{world_id}/hierarchy   chain with uncertainty at each level
  GET /api/worlds/{world_id}/drift        scale drift between adjacent levels
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from apps.api.auth import AuthContext, enforce_project_isolation, get_auth_context
from apps.api.db import get_db
from apps.api.models import World
from apps.api.routes_worlds import _worldstore_root
from world_ir.hierarchy_registration import HierarchyRegistration, load_registration
from worldstore.store import WorldStore


multiscale_world = APIRouter(prefix="/api/worlds", tags=["multiscale-world"])


async def _load_world_ir(world_id: str, db, auth: AuthContext | None = None):
    """Load the current WorldIR for a world, with optional tenant isolation."""
    w = await db.get(World, world_id)
    if w is None:
        raise HTTPException(404, "World not found")
    if auth is not None:
        enforce_project_isolation(w, auth)
    if not w.current_version_id:
        raise HTTPException(404, "World has no reconstruction versions yet")
    try:
        store = WorldStore(_worldstore_root())
        return store.load_version(w.current_version_id)
    except Exception as exc:  # pragma: no cover - store errors surface as 409
        raise HTTPException(409, f"World IR unreadable: {exc}") from exc


@multiscale_world.get("/{world_id}/hierarchy")
async def world_hierarchy(
    world_id: str,
    db=Depends(get_db),
    auth: AuthContext = Depends(get_auth_context),
) -> dict:
    """Return the registered world hierarchy with uncertainty at each level.

    The response is JSON-serialisable and reports SfM-gauge units (never
    metres without measured control points). Confidence is None where
    unmeasured.
    """
    world = await _load_world_ir(world_id, db, auth)
    reg: HierarchyRegistration | None = load_registration(world)
    if reg is None:
        raise HTTPException(404, "No hierarchy registration found for this world")
    return reg.to_dict()


@multiscale_world.get("/{world_id}/drift")
async def world_drift(
    world_id: str,
    db=Depends(get_db),
    auth: AuthContext = Depends(get_auth_context),
) -> dict:
    """Report scale drift between adjacent hierarchy levels.

    Drift is only detectable on scale-anchored (metric) links. An
    all-SfM-gauge chain reports scale as-is with no drift claims.
    """
    world = await _load_world_ir(world_id, db, auth)
    reg: HierarchyRegistration | None = load_registration(world)
    if reg is None:
        raise HTTPException(404, "No hierarchy registration found for this world")

    drift_links = [
        {
            "child_entity_id": link.child_entity_id,
            "parent_entity_id": link.parent_entity_id,
            "child_level": link.child_level,
            "parent_level": link.parent_level,
            "scale": link.scale,
            "scale_anchored": link.scale_anchored,
            "drift_detected": link.drift_detected,
            "drift_detail": link.drift_detail,
            "cumulative_scale": link.cumulative_scale,
        }
        for link in reg.links
        if link.drift_detected or link.scale_anchored
    ]

    return {
        "world_id": reg.world_id,
        "drift_tolerance": reg.drift_tolerance,
        "drift_detected": reg.drift_detected,
        "scale_consistent": reg.scale_consistent,
        "all_sfm_gauge": reg.all_sfm_gauge,
        "units": reg.to_dict()["units"],
        "links": drift_links,
    }
