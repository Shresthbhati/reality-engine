"""Route (B18): the part of a recorded photograph behind one observation, so an attribute can be shown with its evidence.

The browser sends an observation id, never a path or a box: the photo and the box come from the version's observations
table. Either one missing is a 404, never a guessed or whole-photo substitute."""
from __future__ import annotations

import asyncio
import io

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.auth import AuthContext, get_auth_context
from apps.api.db import get_db
from apps.api.models import Evidence, WorldVersion
from apps.api.routes_worlds import _version_row
from apps.api.storage import resolve_artifact
from apps.api.tenancy import assert_visible, world_scope
from engine.core.image_io import open_oriented
from world_ir.observation_table import ObservationTable

crops = APIRouter(prefix="/api/worlds/{world_id}", tags=["worlds"], dependencies=[Depends(world_scope)])

_MAX_EDGE_PX = 512


async def _observations_table(db: AsyncSession, row: WorldVersion) -> ObservationTable | None:
    """The version's table. A correction version records none of its own, so the nearest ancestor's is used."""
    seen: set[str] = set()
    while row is not None and row.id not in seen:
        seen.add(row.id)
        uri = (row.report or {}).get("observations_artifact_uri")
        if uri:
            path = resolve_artifact(str(uri))
            return ObservationTable.load(path) if path else None
        parent = await db.get(WorldVersion, row.parent_version_id) if row.parent_version_id else None
        row = parent if parent is not None and parent.world_id == row.world_id else None
    return None


def _crop_png(path, box: tuple[float, float, float, float]) -> bytes | None:
    image = open_oriented(path).convert("RGB")  # boxes are recorded in EXIF-upright full-image pixels
    x0, y0 = max(int(box[0]), 0), max(int(box[1]), 0)
    x1, y1 = min(int(round(box[2])), image.width), min(int(round(box[3])), image.height)
    if x1 <= x0 or y1 <= y0:
        return None
    crop = image.crop((x0, y0, x1, y1))
    crop.thumbnail((_MAX_EDGE_PX, _MAX_EDGE_PX))
    out = io.BytesIO()
    crop.save(out, "PNG")
    return out.getvalue()


@crops.get("/observation-crop")
async def observation_crop(
    world_id: str,
    obs_id: str = Query(..., pattern=r"^[A-Za-z0-9_.:#-]{1,64}$"),
    version: str | None = None,
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth_context),
) -> Response:
    table = await _observations_table(db, await _version_row(db, world_id, version, auth=auth))
    hits = [] if table is None else (table.obs_id == obs_id).nonzero()[0]
    if len(hits) != 1:
        raise HTTPException(404, "No recorded observation with this id")
    image_id = str(table.image_id[hits[0]])
    await assert_visible(db, Evidence, image_id, auth)  # the table names the photo; the tenant must still own it
    evidence = await db.get(Evidence, image_id)
    path = resolve_artifact(evidence.artifact_uri) if evidence is not None and evidence.artifact_uri else None
    if path is None:
        raise HTTPException(404, "The photograph for this observation is not stored")
    box = tuple(float(v) for v in table.bbox_px[hits[0]])
    try:
        png = await asyncio.to_thread(_crop_png, path, box)
    except (OSError, ValueError) as exc:  # undecodable or oversized photograph
        raise HTTPException(404, "The photograph for this observation cannot be decoded") from exc
    if png is None:
        raise HTTPException(404, "No box is recorded for this observation")
    return Response(content=png, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})
