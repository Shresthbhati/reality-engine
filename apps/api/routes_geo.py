"""/api/geo: import real map context (OpenStreetMap via Overpass) and elevation tiles (GE04)."""

from __future__ import annotations

import asyncio
import math
import tempfile
from pathlib import Path

import httpx
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api import worldstore_service
from apps.api.auth import AuthContext, Role, get_auth_context
from apps.api.db import get_db
from apps.api.models import World, new_id
from apps.api.routes_misc import _max_upload_bytes, _read_bounded_upload, _safe_filename
from apps.api.routes_worlds import _worldstore_root
from apps.api.tenancy import team_stamp, visible
from geo import osm_context as osm
from geo import terrain

geo = APIRouter(prefix="/api/geo", tags=["geo"])


class GeoContextIn(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    radius_m: float = Field(default=300, ge=50, le=1000)
    name: str | None = Field(default=None, max_length=200)


def _make_client() -> httpx.Client | None:
    """Overridable seam (tests inject a MockTransport client); None = a real client."""
    return None


@geo.post("/context")
async def import_context(
    body: GeoContextIn, db: AsyncSession = Depends(get_db), auth: AuthContext = Depends(get_auth_context)
) -> dict:
    cache = _worldstore_root() / "osm-cache"
    try:
        data, source = await asyncio.to_thread(
            osm.fetch_overpass, body.lat, body.lon, body.radius_m, client=_make_client(), cache_dir=cache)
    except osm.OverpassRateLimited as exc:
        raise HTTPException(429, str(exc)) from exc
    except osm.OverpassError as exc:
        raise HTTPException(502, str(exc)) from exc
    name = (body.name or "").strip() or f"OSM context {body.lat:.4f}, {body.lon:.4f}"
    elements = data["elements"]
    world = osm.osm_to_world(elements, body.lat, body.lon, name, radius_m=body.radius_m)

    # Reuse is by name *within the caller's tenant*: another tenant's same-named world must never receive this version.
    q = select(World).where(World.name == name)
    if (scope := visible(World, auth)) is not None:
        q = q.where(scope)
    w = (await db.execute(q)).scalars().first()
    if w is None:
        w = World(id=new_id("wld"), owner_id=auth.user_id, team_id=team_stamp(auth), name=name, description=f"{osm.ATTRIBUTION} (ODbL). Imported map context, not a capture.",
                  latitude=body.lat, longitude=body.lon)
        db.add(w)
        await db.commit()
    row = await worldstore_service.commit_version(db, world_id=w.id, world=world, parent=None)
    return {
        "world_id": w.id, "version_id": row.id, "counts_by_kind": osm.counts_by_kind(world),
        "estimated_count": osm.estimated_count(world), "element_count": len(elements),
        "attribution": osm.ATTRIBUTION, "source": source,
    }


@geo.post("/terrain")
async def import_terrain_tile(
    file: UploadFile = File(...),
    source: str = Form(...),
    licence: str = Form(...),
    year: int = Form(...),
    vertical_accuracy_m: float = Form(...),
    auth: AuthContext = Depends(get_auth_context),
) -> dict:
    """Import one user-supplied single-band GeoTIFF elevation tile (GE04).

    Validates provenance metadata and georeferencing via
    ``geo.terrain.import_elevation_tile_geotiff``. Missing/nodata cells are
    counted and preserved as missing -- never filled with 0.
    """
    if not auth.is_authenticated:
        raise HTTPException(401, "Authentication required")
    if auth.role < Role.EDITOR:
        raise HTTPException(403, "Forbidden: editor role or higher required")

    data = await _read_bounded_upload(file, limit=_max_upload_bytes())
    if not data:
        raise HTTPException(422, "Uploaded elevation tile file is empty")

    safe_name = _safe_filename(file.filename or "tile.tif")
    with tempfile.TemporaryDirectory() as tmp_dir:
        tile_path = Path(tmp_dir) / safe_name
        tile_path.write_bytes(data)
        try:
            grid = await asyncio.to_thread(
                terrain.import_elevation_tile_geotiff,
                tile_path,
                source=source,
                licence=licence,
                year=year,
                vertical_accuracy_m=vertical_accuracy_m,
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(422, str(exc)) from exc

    rows, cols = grid.elevation.shape
    missing_count = grid.missing_cell_count
    valid_count = grid.valid_cell_count
    missing_mask = ~np.isfinite(grid.elevation)
    if math.isfinite(grid.nodata):
        missing_mask = missing_mask | (grid.elevation == grid.nodata)
    valid_values = grid.elevation[~missing_mask]

    return {
        "shape": [int(rows), int(cols)],
        "bounds": [float(b) for b in grid.bounds],
        "resolution_m": float(grid.resolution_m),
        "crs": grid.crs,
        "nodata": float(grid.nodata) if math.isfinite(grid.nodata) else None,
        "cell_count": int(grid.elevation.size),
        "valid_cell_count": valid_count,
        "missing_cell_count": missing_count,
        "min_elevation_m": float(np.min(valid_values)) if valid_count > 0 else None,
        "max_elevation_m": float(np.max(valid_values)) if valid_count > 0 else None,
        "elevation_source": grid.elevation_source,
        "elevation_licence": grid.elevation_licence,
        "elevation_year": grid.elevation_year,
        "vertical_accuracy_m": grid.vertical_accuracy_m,
    }
