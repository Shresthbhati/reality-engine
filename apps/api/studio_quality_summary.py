"""Studio geometry quality summary API.

Aggregates geometry_quality.py results per world into a summary Studio can
display: watertightness, non-manifold edges, surface completeness,
per-region quality.

GET /api/studio/worlds/{world_id}/quality-summary
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.auth import AuthContext, enforce_project_isolation, get_auth_context
from apps.api.db import get_db
from apps.api.models import World
from apps.api.worldstore_service import get_store, load_worldir_from_store
from world_ir.geometry_quality import assess_world_geometry

studio_quality_summary = APIRouter(prefix="/api/studio", tags=["studio-quality-summary"])


async def _load_world_for_summary(
    world_id: str, db: AsyncSession, auth: AuthContext
) -> World:
    w = await db.get(World, world_id)
    if w is None:
        raise HTTPException(404, "World not found")
    enforce_project_isolation(w, auth)
    return w


@studio_quality_summary.get("/worlds/{world_id}/quality-summary")
async def quality_summary(
    world_id: str,
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth_context),
) -> dict[str, Any]:
    w = await _load_world_for_summary(world_id, db, auth)

    world = load_worldir_from_store(w, w.current_version_id)
    if world is None:
        raise HTTPException(404, "No WorldIR version available for this world")

    store = get_store()
    artifact_store = store.artifacts
    qualities = assess_world_geometry(world, artifact_store)

    total = len(qualities)
    ok_count = sum(1 for q in qualities if q.status == "ok")
    payload_problems = sum(
        1 for q in qualities if q.status in ("missing_artifact", "hash_mismatch", "undecodable", "no_payload", "unsupported_payload")
    )

    total_vertices = sum(q.n_vertices or 0 for q in qualities if q.status == "ok")
    total_triangles = sum(q.n_triangles or 0 for q in qualities if q.status == "ok")
    total_non_manifold = sum(q.non_manifold_edges for q in qualities if q.status == "ok")
    total_boundary = sum(q.boundary_edges for q in qualities if q.status == "ok")
    total_degenerate = sum(q.degenerate_triangles for q in qualities if q.status == "ok")
    total_duplicate = sum(q.duplicate_triangles for q in qualities if q.status == "ok")
    total_unreferenced = sum(q.unreferenced_vertices for q in qualities if q.status == "ok")
    total_bad_normals = sum(q.bad_normals for q in qualities if q.status == "ok")

    closed_meshes = sum(1 for q in qualities if q.status == "ok" and q.surface_closure is not None and q.surface_closure >= 1.0)
    meshes_with_closure = sum(1 for q in qualities if q.status == "ok" and q.surface_closure is not None)

    per_region: list[dict[str, Any]] = []
    for q in qualities:
        g = world.geometries.get(q.geometry_id)
        per_region.append(
            {
                "geometry_id": q.geometry_id,
                "type": getattr(g.type, "value", str(g.type)) if g else "unknown",
                "status": q.status,
                "detail": q.detail,
                "n_vertices": q.n_vertices,
                "n_triangles": q.n_triangles,
                "non_manifold_edges": q.non_manifold_edges,
                "boundary_edges": q.boundary_edges,
                "surface_closure": q.surface_closure,
                "watertight": q.status == "ok" and q.surface_closure is not None and q.surface_closure >= 1.0,
                "declared_count_mismatch": q.declared_count_mismatch,
                "bounds_mismatch": q.bounds_mismatch,
                "units": q.units,
                "frame": q.frame,
                "reconstruction_quality": (g.quality_metrics or {}).get("reconstruction_quality") if g else None,
            }
        )

    return {
        "world_id": world.id,
        "version_id": w.current_version_id,
        "geometry_count": total,
        "ok_count": ok_count,
        "payload_problem_count": payload_problems,
        "total_vertices": total_vertices,
        "total_triangles": total_triangles,
        "non_manifold_edges": total_non_manifold,
        "boundary_edges": total_boundary,
        "degenerate_triangles": total_degenerate,
        "duplicate_triangles": total_duplicate,
        "unreferenced_vertices": total_unreferenced,
        "bad_normals": total_bad_normals,
        "watertight_meshes": closed_meshes,
        "meshes_with_closure": meshes_with_closure,
        "watertightness_ratio": (closed_meshes / meshes_with_closure) if meshes_with_closure else None,
        # measured by the reconstruction solver (px, deg, counts); None = nothing was measured
        "reconstruction_quality": world.metadata.get("reconstruction_quality"),
        "per_region": per_region,
    }
