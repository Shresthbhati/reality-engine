"""The place API (docs/BUILD_SPEC.md section 16, PL04): which administrative areas hold a position or a world.

Borders are map data shared by every caller; worlds are not, so every world listed or counted here passes the same
tenant rule as the world routes. Every answer that shows boundary data names its source, licence, year (null when
unknown) and attribution. A world's own latitude/longitude carry no accuracy, so the resolver answers "uncertain" for
them; a world without them takes its position, and the accuracy, from the anchor of the one site it is placed in.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
from dataclasses import asdict, dataclass

import shapely
from fastapi import APIRouter, Depends, HTTPException, Query
from pyproj import Proj
from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry
from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.auth import AuthContext, get_auth_context
from apps.api.db import database_url, get_db
from apps.api.models import (
    BoundarySourceRow,
    PlaceRelationRow,
    PlaceRow,
    Site,
    SiteAnchor,
    SitePlacement,
    World,
)
from apps.api.tenancy import assert_visible, visible
from apps.api.worldstore_service import worldstore_root
from geo import boundaries
from geo.place_resolver import PlaceIndex, PlaceMatch, resolve
from world_ir.compose import yaw_matrix
from world_ir.places import level_name

places = APIRouter(prefix="/api", tags=["places"])

_NO_DATA = "no boundary data imported"
_NOT_PLACED = "not placed on the map"
_PAGE = 200
_MAX_TOLERANCE_M = 100_000.0


# -- the index ---------------------------------------------------------------


@dataclass(frozen=True)
class _Loaded:
    index: PlaceIndex
    shapes: dict[str, BaseGeometry]
    broken: frozenset[str]  # places whose shape file cannot be read

    def require_complete(self) -> None:
        """A place left out of a search would read as "no boundary here", so search only with all of them."""
        if self.broken:
            raise _unreadable(min(self.broken))


_cache: tuple[tuple, _Loaded] | None = None


def _unreadable(place_id: str) -> HTTPException:
    return HTTPException(503, f"the boundary shape file of place '{place_id}' is missing or unreadable; "
                              "run scripts/import_boundaries.py again")


def _load(root, rows: list[PlaceRow]) -> _Loaded:
    entries, shapes, broken = [], {}, set()
    for row in rows:
        try:
            geometry = boundaries.load_shape(root, row.geometry_path)
            if geometry.is_empty:
                raise ValueError("empty shape")
        except (boundaries.BoundaryError, OSError, ValueError, KeyError, TypeError, AttributeError,
                IndexError, shapely.errors.ShapelyError):
            broken.add(row.id)
            continue
        shapes[row.id] = geometry
        entries.append((boundaries.to_place(row), geometry))
    return _Loaded(PlaceIndex(tuple(entries)), shapes, frozenset(broken))


async def _loaded(db: AsyncSession) -> _Loaded:
    """Every shape, read once and again only when an import changed a source. A load with a broken file is not kept,
    so a repaired file is picked up."""
    global _cache
    root = worldstore_root()
    sources = (await db.execute(select(BoundarySourceRow.id, BoundarySourceRow.url, BoundarySourceRow.retrieved_at)
                                .order_by(BoundarySourceRow.id))).all()
    key = (database_url(), str(root.resolve()), tuple(tuple(s) for s in sources))
    if _cache is not None and _cache[0] == key:
        return _cache[1]
    rows = (await db.execute(select(PlaceRow).order_by(PlaceRow.id))).scalars().all()
    loaded = await asyncio.to_thread(_load, root, list(rows))
    if not loaded.broken:
        _cache = (key, loaded)
    return loaded


# -- what an answer looks like -----------------------------------------------


async def _sources(db: AsyncSession) -> dict[str, dict]:
    rows = (await db.execute(select(BoundarySourceRow).order_by(BoundarySourceRow.id))).scalars().all()
    return {r.id: {"id": r.id, "name": r.name, "url": r.url, "licence": r.licence, "attribution": r.attribution,
                   "year": r.year, "retrieved_at": r.retrieved_at} for r in rows}


def _place(place, sources: dict[str, dict]) -> dict:
    """`place` is a Place or a PlaceRow."""
    return {"id": place.id, "name": place.name, "system": place.system, "level": place.level,
            "level_name": level_name(place.country, place.level), "country": place.country,
            "valid_from": place.valid_from, "valid_to": place.valid_to, "source": sources.get(place.source_id)}


def _match(match: PlaceMatch, sources: dict[str, dict]) -> dict:
    found = [match.place] if match.place else list(match.candidates)
    names = [level_name(p.country, match.level) for p in found]
    return {**asdict(match), "level_name": names[0] if len(set(names)) == 1 else None,
            "place": _place(match.place, sources) if match.place else None,
            "candidates": [_place(p, sources) for p in match.candidates]}


def _matches(loaded: _Loaded, lat: float, lon: float, accuracy_m: float | None,
             sources: dict[str, dict]) -> list[dict]:
    """One answer per imported level, smallest areas first."""
    loaded.require_complete()
    levels = sorted({p.level for p, _ in loaded.index.entries if p.level is not None}, reverse=True)
    return [_match(m, sources) for m in resolve(lat, lon, accuracy_m, loaded.index, levels)]


async def _place_or_404(db: AsyncSession, place_id: str) -> PlaceRow:
    row = await db.get(PlaceRow, place_id)
    if row is None:
        raise HTTPException(404, "Place not found")
    return row


# -- cursors -----------------------------------------------------------------


def _cursor(kind: str, place_id: str, last: str) -> str:
    return base64.urlsafe_b64encode(json.dumps([kind, place_id, last]).encode()).decode()


def _after(cursor: str | None, kind: str, place_id: str) -> str:
    """The last id of the page before, or "" for the first page."""
    if cursor is None:
        return ""
    try:
        data = json.loads(base64.b64decode(cursor.encode("ascii"), altchars=b"-_", validate=True))
    except (ValueError, RecursionError):  # RecursionError: deeply nested JSON
        data = None
    if not (isinstance(data, list) and len(data) == 3 and data[:2] == [kind, place_id] and isinstance(data[2], str)):
        raise HTTPException(422, "bad cursor")
    return data[2]


async def _positions(db: AsyncSession, worlds: list[World], auth: AuthContext) -> dict[str, dict]:
    """Where each world is, by id; a world whose position is not known is absent.

    Its own latitude/longitude win. Otherwise the placement centre in a site, turned and laid off from that site's anchor.
    Exactly one placement only: two placements (or two sites) disagree about where the world is, and neither is picked."""
    found = {w.id: {"lat": w.latitude, "lon": w.longitude, "accuracy_m": None, "from": "world"}
             for w in worlds if w.latitude is not None and w.longitude is not None}
    rest = [w.id for w in worlds if w.id not in found]
    if not rest:
        return found
    placed: dict[str, list[SitePlacement]] = {}
    for p in (await db.execute(select(SitePlacement).where(SitePlacement.world_id.in_(rest)))).scalars():
        placed.setdefault(p.world_id, []).append(p)
    single = {wid: ps[0] for wid, ps in placed.items() if len(ps) == 1}
    q = select(Site, SiteAnchor).join(SiteAnchor, SiteAnchor.site_id == Site.id).where(
        Site.id.in_([p.site_id for p in single.values()]))
    if (scope := visible(Site, auth)) is not None:
        q = q.where(scope)
    anchored = {site.id: (site, anchor) for site, anchor in (await db.execute(q)).all()}
    for wid, p in single.items():
        if p.site_id not in anchored:
            continue
        site, a = anchored[p.site_id]
        east, south = yaw_matrix(a.rotation_deg) @ [(p.cell_x + 0.5) * site.grid_cell_m + p.offset_x_m,
                                                    (p.cell_z + 0.5) * site.grid_cell_m + p.offset_z_m]
        local = Proj(proj="aeqd", lat_0=a.lat, lon_0=a.lon, datum="WGS84")
        lon, lat = local(float(east), float(-south), inverse=True)
        found[wid] = {"lat": lat, "lon": lon, "accuracy_m": a.accuracy_m, "from": "site_anchor", "site_id": site.id}
    return found


# -- routes ------------------------------------------------------------------


@places.get("/places/resolve")  # before /places/{place_id}, or "resolve" is read as an id
async def resolve_position(
    lat: float = Query(ge=-90, le=90, allow_inf_nan=False),
    lon: float = Query(ge=-180, le=180, allow_inf_nan=False),
    accuracy_m: float | None = Query(default=None, ge=0, allow_inf_nan=False),
    db: AsyncSession = Depends(get_db),
) -> dict:
    # allow_inf_nan does not stop inf for a query value with no upper bound, and the resolver
    # raises ValueError on it: refuse non-finite accuracy here, at the API layer, as a 422.
    if accuracy_m is not None and not math.isfinite(accuracy_m):
        raise HTTPException(422, "accuracy_m must be a finite distance in metres or omitted")
    loaded = await _loaded(db)
    sources = await _sources(db)
    matches = await asyncio.to_thread(_matches, loaded, lat, lon, accuracy_m, sources)
    return {"matches": matches, "sources": list(sources.values()), "reason": None if matches else _NO_DATA}


@places.get("/places/{place_id}")
async def get_place(place_id: str, db: AsyncSession = Depends(get_db)) -> dict:
    row = await _place_or_404(db, place_id)
    sources = await _sources(db)
    parents = (await db.execute(
        select(PlaceRelationRow, PlaceRow).join(PlaceRow, PlaceRow.id == PlaceRelationRow.parent_id)
        .where(PlaceRelationRow.child_id == place_id).order_by(PlaceRow.level.desc(), PlaceRow.id))).all()
    return {"place": _place(row, sources),
            "parents": [{**_place(p, sources), "kind": r.kind, "overlap_fraction": r.overlap_fraction}
                        for r, p in parents]}


@places.get("/places/{place_id}/children")
async def get_children(
    place_id: str,
    cursor: str | None = None,
    limit: int = Query(default=_PAGE, ge=1, le=_PAGE),
    db: AsyncSession = Depends(get_db),
) -> dict:
    row = await _place_or_404(db, place_id)
    after = _after(cursor, "children", place_id)
    mine = PlaceRelationRow.parent_id == place_id
    total = await db.scalar(select(func.count()).select_from(PlaceRelationRow).where(mine))
    found = (await db.execute(
        select(PlaceRelationRow, PlaceRow).join(PlaceRow, PlaceRow.id == PlaceRelationRow.child_id)
        .where(mine, PlaceRow.id > after).order_by(PlaceRow.id).limit(limit + 1))).all()
    sources = await _sources(db)
    return {"place": _place(row, sources), "total": total,
            "children": [{**_place(p, sources), "kind": r.kind, "overlap_fraction": r.overlap_fraction}
                         for r, p in found[:limit]],
            "next_cursor": _cursor("children", place_id, found[limit - 1][1].id) if len(found) > limit else None}


def _simplified(shape: BaseGeometry, tolerance_m: float) -> BaseGeometry:
    """Simplified in a local metre projection; the answer is a valid polygon in degrees."""
    centre = shape.centroid
    local = Proj(proj="aeqd", lat_0=centre.y, lon_0=centre.x, datum="WGS84")
    flat = shapely.transform(shape, local, interleaved=False).simplify(tolerance_m, preserve_topology=True)
    back = shapely.transform(flat, lambda x, y: local(x, y, inverse=True), interleaved=False)
    return back if back.is_valid else boundaries._polygons(shapely.make_valid(back))


@places.get("/places/{place_id}/geometry")
async def get_geometry(
    place_id: str,
    tolerance_m: float = Query(default=0.0, ge=0, le=_MAX_TOLERANCE_M, allow_inf_nan=False),
    db: AsyncSession = Depends(get_db),
) -> dict:
    row = await _place_or_404(db, place_id)
    shape = (await _loaded(db)).shapes.get(place_id)
    if shape is None:
        raise _unreadable(place_id)
    if tolerance_m:
        shape = await asyncio.to_thread(_simplified, shape, tolerance_m)
    return {"type": "Feature", "geometry": mapping(shape),
            "properties": {**_place(row, await _sources(db)), "tolerance_m": tolerance_m}}


@places.get("/places/{place_id}/worlds")
async def get_place_worlds(
    place_id: str,
    cursor: str | None = None,
    limit: int = Query(default=_PAGE, ge=1, le=_PAGE),
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth_context),
) -> dict:
    row = await _place_or_404(db, place_id)
    after = _after(cursor, "worlds", place_id)
    loaded = await _loaded(db)
    loaded.require_complete()
    # The tenant rule is part of the query, so another team's world is never read, counted or paged over.
    in_box = and_(World.latitude.between(row.min_lat, row.max_lat), World.longitude.between(row.min_lon, row.max_lon))
    via_site = and_(or_(World.latitude.is_(None), World.longitude.is_(None)),
                    World.id.in_(select(SitePlacement.world_id)))
    q = select(World).where(World.status != "trashed", or_(in_box, via_site)).order_by(World.id)
    if (scope := visible(World, auth)) is not None:
        q = q.where(scope)
    if auth.project_id is not None:  # a token scoped to one world
        q = q.where(World.id == auth.project_id)
    worlds = (await db.execute(q)).scalars().all()

    positions = await _positions(db, worlds, auth)

    def inside() -> list[dict]:
        # ponytail: resolves every world in the place's box on every page; store a world-to-place table if slow.
        found = []
        for w in worlds:
            if (at := positions.get(w.id)) is None:
                continue
            match = resolve(at["lat"], at["lon"], at["accuracy_m"], loaded.index, [row.level])[0]
            held = [match.place] if match.place else match.candidates
            if any(p.id == place_id for p in held):
                found.append({"id": w.id, "name": w.name, "status": match.status, "reason": match.reason})
        return found

    found = await asyncio.to_thread(inside)
    rest = [w for w in found if w["id"] > after]
    return {"place": _place(row, await _sources(db)), "total": len(found), "worlds": rest[:limit],
            "next_cursor": _cursor("worlds", place_id, rest[limit - 1]["id"]) if len(rest) > limit else None}


@places.get("/worlds/{world_id}/place")
async def get_world_place(
    world_id: str, db: AsyncSession = Depends(get_db), auth: AuthContext = Depends(get_auth_context)
) -> dict:
    await assert_visible(db, World, world_id, auth)
    w = await db.get(World, world_id)
    if w is None:
        raise HTTPException(404, "World not found")
    # Physical and administrative are separate structures, joined only by the position.
    answer = {"world_id": w.id, "position": None, "physical": [{"kind": "world", "id": w.id, "name": w.name}],
              "administrative": [], "sources": [], "reason": _NOT_PLACED}
    at = (await _positions(db, [w], auth)).get(w.id)
    if at is None:
        return answer
    answer["position"] = at
    loaded = await _loaded(db)
    sources = await _sources(db)
    matches = await asyncio.to_thread(_matches, loaded, at["lat"], at["lon"], at["accuracy_m"], sources)
    return {**answer, "administrative": matches, "sources": list(sources.values()),
            "reason": None if matches else _NO_DATA}
