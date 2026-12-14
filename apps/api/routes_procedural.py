"""Routes: procedural room construction (Phase 4 of the golden loop).

"Create Room" is real end to end: a validated RoomGrammarSpec is run
through the same procedural/room_grammar.py the reality CLI uses,
merged into the world's current WorldIR (or a fresh one), and
committed as a new WorldStore version through worldstore_service --
the same single write path reconstruction uses. No frontend-only
state anywhere in this chain.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from apps.api import worldstore_service
from apps.api.db import get_db
from apps.api.tenancy import world_scope
from apps.api.models import ActivityEvent, World, new_id
from procedural.room_grammar import RoomGrammarSpec, WallOpening
from procedural import building_grammar, district_grammar, layout_solver, spec_store
from procedural.urban_grammar import CityGrammarSpec, CorridorGrammarSpec
from world_ir.world_v1 import WorldIR

procedural = APIRouter(prefix="/api/worlds/{world_id}", tags=["procedural"], dependencies=[Depends(world_scope)])
templates_router = APIRouter(prefix="/api/procedural", tags=["procedural"])


@templates_router.get("/templates")
async def list_room_templates() -> dict:
    """Default room dimensions (data only; the UI just fills form fields)."""
    from procedural.templates import ROOM_TEMPLATES

    return {
        "label": "Default dimensions only; edit before building.",
        "templates": [{"name": n, **dims} for n, dims in ROOM_TEMPLATES.items()],
    }


class OpeningIn(BaseModel):
    wall: str
    kind: str
    lateral_offset: float
    width: float
    bottom: float
    top: float


class RoomIn(BaseModel):
    name: str
    width: float
    depth: float
    height: float
    openings: list[OpeningIn] = []
    seed: int = 0
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)


def _spec_from_body(body: RoomIn) -> RoomGrammarSpec:
    import math

    if not body.name or not body.name.strip():
        raise HTTPException(422, "room name must be a non-empty string")
    if len(body.name) > 200:
        raise HTTPException(422, "room name must be at most 200 chars")
    if len(body.openings) > 200:
        raise HTTPException(413, "too many wall openings (at most 200)")
    numerics = {
        "width": body.width,
        "depth": body.depth,
        "height": body.height,
        **{f"origin[{i}]": v for i, v in enumerate(body.origin)},
    }
    for opening in body.openings:
        numerics.update({
            f"opening.lateral_offset": opening.lateral_offset,
            f"opening.width": opening.width,
            f"opening.bottom": opening.bottom,
            f"opening.top": opening.top,
        })
    for label, value in numerics.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise HTTPException(422, f"room {label} must be a number")
        if not math.isfinite(value):
            raise HTTPException(422, f"room {label} must be finite (no NaN/infinity)")
    try:
        return RoomGrammarSpec(
            name=body.name,
            width=body.width,
            depth=body.depth,
            height=body.height,
            openings=[WallOpening(**o.model_dump()) for o in body.openings],
            seed=body.seed,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@procedural.post("/rooms", status_code=201)
async def create_room(
    world_id: str, body: RoomIn, db: AsyncSession = Depends(get_db)
) -> dict:
    w = await db.get(World, world_id)
    if w is None:
        raise HTTPException(404, "World not found")

    spec = _room_spec(body)
    result = await _create(db, w, world_id, spec)
    return {**result, "room_entity_id": spec.entity_id}


class AttachIn(BaseModel):
    to: str
    side: str


class CorridorIn(BaseModel):
    name: str
    length: float
    width: float = 2.0
    height: float = 2.6
    axis: str = "x"
    connects: list[str] = []
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    attach: Optional[AttachIn] = None


class CityIn(BaseModel):
    name: str
    blocks_x: int = 3
    blocks_y: int = 3
    lot_size: float = 20.0
    street_width: float = 8.0
    min_height: float = 6.0
    max_height: float = 30.0
    seed: int = 0
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)


def _check_name_and_numbers(body: BaseModel) -> None:
    import math

    if not body.name or not body.name.strip() or len(body.name) > 200:
        raise HTTPException(422, "name must be 1-200 characters")
    for key, value in body.model_dump().items():
        for v in value if isinstance(value, tuple) else [value]:
            if isinstance(v, float) and not math.isfinite(v):
                raise HTTPException(422, f"{key} must be finite (no NaN/infinity)")


@procedural.post("/corridors", status_code=201)
async def create_corridor(
    world_id: str, body: CorridorIn, db: AsyncSession = Depends(get_db)
) -> dict:
    w = await db.get(World, world_id)
    if w is None:
        raise HTTPException(404, "World not found")
    spec = _corridor_spec(body)
    result = await _create(db, w, world_id, spec)
    return {**result, "corridor_entity_id": spec.entity_id}


@procedural.post("/cities", status_code=201)
async def create_city(
    world_id: str, body: CityIn, db: AsyncSession = Depends(get_db)
) -> dict:
    w = await db.get(World, world_id)
    if w is None:
        raise HTTPException(404, "World not found")
    spec = _city_spec(body)
    result = await _create(db, w, world_id, spec)
    return {**result, "city_entity_id": spec.entity_id}


async def _generate_and_commit(db, w, world_id, kind, name, generate, verb="created") -> dict:
    """Run a grammar against the world's current WorldIR and commit the
    result as a new WorldStore version (the one write path)."""
    # Generation is a pure function of the current HEAD, so when another
    # writer moves HEAD between our read and adopt we reload and re-run;
    # bounded so a genuinely hot world still ends in an honest 409.
    for attempt in range(5):
        await db.refresh(w)
        current = await worldstore_service.get_current_worldir(db, world_id)
        before_ids = set(current.entities) if current is not None else set()
        try:
            world: WorldIR = generate(current)
        except spec_store.UnknownSpec as exc:
            raise HTTPException(404, f"no generated object {exc}") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

        added_ids = [eid for eid in world.entities if eid not in before_ids]

        base_head = w.current_version_id
        # A generated object is built on the world's current capture, not instead of
        # it. The new version must carry the parent version's source sessions, or every
        # reconstructed entity loses its trace as soon as a room is built on it.
        # Generated entities themselves still trace to "none" (see entity_provenance).
        parent_sessions: list[str] = []
        if base_head is not None:
            parent_row = await worldstore_service.get_current_version_row(db, world_id)
            parent_sessions = list((parent_row.source_session_ids if parent_row else None) or [])
        try:
            version = await worldstore_service.commit_version(
                db,
                world_id=world_id,
                world=world,
                parent=base_head,
                source_session_ids=parent_sessions,
                expect_parent=base_head,
            )
            break
        except worldstore_service.ConcurrentModificationError as exc:
            if attempt == 4:
                raise HTTPException(409, str(exc)) from exc
    db.add(
        ActivityEvent(
            id=new_id("act"),
            type=f"{kind}.{verb}",
            entity_type="world",
            entity_id=world_id,
            summary=f"{kind.capitalize()} '{name}' {verb}",
        )
    )
    await db.commit()
    return {"version_id": version.id, "entity_ids_added": added_ids}


# ---------------------------------------------------------------------------
# Stored specs (C1): spec builders, create/edit/delete/list
# ---------------------------------------------------------------------------


def _room_spec(body: RoomIn) -> spec_store.GeneratedSpec:
    _spec_from_body(body)  # full validation (HTTP 422/413)
    return spec_store.GeneratedSpec(
        "room", body.name,
        params={"width": body.width, "depth": body.depth, "height": body.height,
                "openings": [o.model_dump() for o in body.openings], "seed": body.seed},
        seed=body.seed, origin=list(body.origin))


def _corridor_spec(body: CorridorIn) -> spec_store.GeneratedSpec:
    _check_name_and_numbers(body)
    if len(body.connects) > 50:
        raise HTTPException(413, "too many connected rooms (at most 50)")
    try:
        CorridorGrammarSpec(
            name=body.name, length=body.length, width=body.width,
            height=body.height, axis=body.axis, connects=body.connects)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    connects = list(body.connects)
    attach = body.attach.model_dump() if body.attach else None
    if attach and attach["to"] not in connects:
        connects.append(attach["to"])
    try:
        return spec_store.GeneratedSpec(
            "corridor", body.name,
            params={"length": body.length, "width": body.width, "height": body.height,
                    "axis": body.axis, "connects": connects},
            origin=list(body.origin), attach=attach)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def _city_spec(body: CityIn) -> spec_store.GeneratedSpec:
    _check_name_and_numbers(body)
    try:
        CityGrammarSpec(
            name=body.name, blocks_x=body.blocks_x, blocks_y=body.blocks_y,
            lot_size=body.lot_size, street_width=body.street_width,
            min_height=body.min_height, max_height=body.max_height, seed=body.seed)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return spec_store.GeneratedSpec(
        "city", body.name,
        params={"blocks_x": body.blocks_x, "blocks_y": body.blocks_y,
                "lot_size": body.lot_size, "street_width": body.street_width,
                "min_height": body.min_height, "max_height": body.max_height,
                "seed": body.seed},
        seed=body.seed, origin=list(body.origin))


# ---------------------------------------------------------------------------
# Apartments (C3): constraint-solved room layouts
# ---------------------------------------------------------------------------


class ApartmentRoomIn(BaseModel):
    id: str
    kind: str
    min_area: float
    max_area: float
    aspect_max: Optional[float] = None   # None -> solver's per-kind default


class ApartmentIn(BaseModel):
    name: str
    rooms: list[ApartmentRoomIn]
    entrance: str
    footprint: Optional[tuple[float, float]] = None
    adjacency: list[tuple[str, str, str]] = []
    seed: int = 0
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)


class ApartmentSolveIn(ApartmentIn):
    max_alternatives: int = 3


class ApartmentCommitIn(ApartmentIn):
    """Pick a plan by index (re-solved server-side) or post its rects."""
    plan_index: Optional[int] = None
    rects: Optional[dict[str, tuple[float, float, float, float]]] = None


def _apartment_spec(body: ApartmentIn) -> layout_solver.ApartmentSpec:
    import math

    if any(not math.isfinite(v) for v in body.origin):
        raise HTTPException(422, "origin must be finite (no NaN/infinity)")
    try:
        return layout_solver.ApartmentSpec(
            name=body.name, rooms=[r.model_dump() for r in body.rooms],
            entrance=body.entrance, footprint=body.footprint,
            adjacency=[tuple(a) for a in body.adjacency], seed=body.seed)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@procedural.post("/apartments/solve")
async def solve_apartment(
    world_id: str, body: ApartmentSolveIn, db: AsyncSession = Depends(get_db)
) -> dict:
    """Candidate layouts for a spec. Read-only: nothing is committed."""
    if await db.get(World, world_id) is None:
        raise HTTPException(404, "World not found")
    spec = _apartment_spec(body)
    try:
        result = await run_in_threadpool(
            layout_solver.solve_layout, spec, body.max_alternatives)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return result.to_dict()


@procedural.post("/apartments", status_code=201)
async def create_apartment(
    world_id: str, body: ApartmentCommitIn, db: AsyncSession = Depends(get_db)
) -> dict:
    w = await db.get(World, world_id)
    if w is None:
        raise HTTPException(404, "World not found")
    gspec = await run_in_threadpool(_apartment_gspec, body)
    result = await _create(db, w, world_id, gspec)
    return {**result, "apartment_entity_id": gspec.entity_id}


def _apartment_gspec(body: ApartmentCommitIn) -> spec_store.GeneratedSpec:
    """Validate + solve (when no valid rects were posted) into a stored spec.
    Sync and CPU-bound: callers run it in a threadpool where it matters."""
    spec = _apartment_spec(body)
    if body.rects is not None:
        problems = layout_solver.validate_plan(spec, body.rects)
        if problems:
            raise HTTPException(422, "plan does not satisfy the apartment spec: "
                                     + "; ".join(problems))
        rects, index = body.rects, body.plan_index or 0
    else:
        index = body.plan_index or 0
        if not 0 <= index < 10:
            raise HTTPException(422, "plan_index must be in 0..9")
        result = layout_solver.solve_layout(spec, index + 1)
        if not result.ok:
            raise HTTPException(422, "no valid apartment layout: "
                                     + "; ".join(result.violations))
        if index >= len(result.plans):
            raise HTTPException(422, f"plan_index {index} out of range: the solver found "
                                     f"{len(result.plans)} distinct plan(s)")
        rects = result.plans[index].rects
    params = spec.to_dict()
    params.pop("name")
    params["rects"] = {k: [float(v) for v in r] for k, r in rects.items()}
    params["plan_index"] = index
    return spec_store.GeneratedSpec("apartment", spec.name, params=params, seed=spec.seed,
                                    origin=list(body.origin))


# ---------------------------------------------------------------------------
# Buildings (C4): storeys + facade + stairs + roof over one stored floor layout
# ---------------------------------------------------------------------------


class FloorLayoutIn(BaseModel):
    """ApartmentSpec fields minus name/footprint (the footprint is derived from
    the building minus its stairs core). `rects` is the solved plan; omit it."""
    rooms: list[ApartmentRoomIn]
    entrance: str
    adjacency: list[tuple[str, str, str]] = []
    seed: int = 0
    rects: Optional[dict[str, tuple[float, float, float, float]]] = None


class BuildingCoreIn(BaseModel):
    stairs: bool = True
    side: str = "east"


class BuildingFacadeIn(BaseModel):
    bay: float = 3.0
    window_w: float = 1.5
    window_h: float = 1.2
    sill: float = 0.9
    entrance: bool = True


class BuildingIn(BaseModel):
    name: str
    footprint: tuple[float, float]
    storeys: int = 1
    storey_heights: Optional[list[float]] = None
    floor_layout: Optional[FloorLayoutIn] = None
    plan_index: int = 0
    core: BuildingCoreIn = BuildingCoreIn()
    facade: BuildingFacadeIn = BuildingFacadeIn()
    roof: bool = True
    seed: int = 0
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)


def _building_spec(body: BuildingIn) -> spec_store.GeneratedSpec:
    """Validate everything (422) and solve the floor layout ONCE; the solved
    rects are stored so every later regeneration reuses the same plan."""
    _check_name_and_numbers(body)
    if body.storey_heights is not None and len(body.storey_heights) > building_grammar.MAX_STOREYS:
        raise HTTPException(422, f"storey_heights is limited to {building_grammar.MAX_STOREYS}")
    layout = None
    if body.floor_layout is not None:
        layout = body.floor_layout.model_dump()
        layout["adjacency"] = [list(a) for a in layout["adjacency"]]
        if layout["rects"] is None:
            layout.pop("rects")
        else:
            layout["rects"] = {k: [float(v) for v in r] for k, r in layout["rects"].items()}
    try:
        b = building_grammar.BuildingSpec(
            name=body.name, footprint=body.footprint, storeys=body.storeys,
            storey_heights=body.storey_heights, floor_layout=layout,
            plan_index=body.plan_index, core=body.core.model_dump(),
            facade=body.facade.model_dump(), roof=body.roof, seed=body.seed)
        plan = building_grammar.floor_plan(b)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    params = b.to_params()
    if plan is not None:
        params["floor_layout"] = {
            **{k: v for k, v in layout.items() if k != "rects"},
            "rects": {k: [float(v) for v in r] for k, r in plan.rects.items()}}
    return spec_store.GeneratedSpec("building", body.name, params=params, seed=body.seed,
                                    origin=list(body.origin))


@procedural.post("/buildings", status_code=201)
async def create_building(
    world_id: str, body: BuildingIn, db: AsyncSession = Depends(get_db)
) -> dict:
    w = await db.get(World, world_id)
    if w is None:
        raise HTTPException(404, "World not found")
    gspec = await run_in_threadpool(_building_spec, body)
    result = await _create(db, w, world_id, gspec)
    return {**result, "building_entity_id": gspec.entity_id}


# ---------------------------------------------------------------------------
# Districts (C5): named streets + parcels + building families + detail policy
# ---------------------------------------------------------------------------


class DistrictFamilyIn(BaseModel):
    name: Optional[str] = None
    storeys: int = 3
    storey_height: float = 3.0
    facade: dict[str, float | bool] = {}
    stairs: bool = True


class DistrictDetailIn(BaseModel):
    max_full: Optional[int] = district_grammar.DEFAULT_MAX_FULL
    full_within: Optional[float] = None
    focus: Optional[tuple[float, float]] = None


class ParcelOverrideIn(BaseModel):
    family: Optional[int] = None
    detail: Optional[str] = None


class DistrictIn(BaseModel):
    name: str
    layout: str = "grid"
    blocks_x: int = 4
    blocks_y: int = 4
    lot_w: float = 24.0
    lot_d: float = 24.0
    street_width: float = 8.0
    setback: float = 3.0
    cross_every: int = 4
    families: Optional[list[DistrictFamilyIn]] = None   # None -> 3 seeded defaults, stored
    detail: DistrictDetailIn = DistrictDetailIn()
    parcels: dict[str, ParcelOverrideIn] = {}
    seed: int = 0
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)


def _district_spec(body: DistrictIn) -> spec_store.GeneratedSpec:
    _check_name_and_numbers(body)
    try:
        d = district_grammar.DistrictSpec(
            name=body.name, layout=body.layout, blocks_x=body.blocks_x,
            blocks_y=body.blocks_y, lot_w=body.lot_w, lot_d=body.lot_d,
            street_width=body.street_width, setback=body.setback,
            cross_every=body.cross_every,
            families=([f.model_dump(exclude_none=True) for f in body.families]
                      if body.families is not None else None),
            detail=body.detail.model_dump(),
            parcels={k: v.model_dump(exclude_none=True) for k, v in body.parcels.items()},
            seed=body.seed)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return spec_store.GeneratedSpec("district", body.name, params=d.to_params(),
                                    seed=body.seed, origin=list(body.origin))


@procedural.post("/districts", status_code=201)
async def create_district(
    world_id: str, body: DistrictIn, db: AsyncSession = Depends(get_db)
) -> dict:
    w = await db.get(World, world_id)
    if w is None:
        raise HTTPException(404, "World not found")
    gspec = await run_in_threadpool(_district_spec, body)
    result = await _create(db, w, world_id, gspec)
    return {**result, "district_entity_id": gspec.entity_id}


_BUILDERS = {
    "room": (RoomIn, _room_spec),
    "corridor": (CorridorIn, _corridor_spec),
    "city": (CityIn, _city_spec),
    "apartment": (ApartmentCommitIn, _apartment_gspec),
    "building": (BuildingIn, _building_spec),
    "district": (DistrictIn, _district_spec),
}


def _fix_apartment_patch(fields: dict, edits: dict) -> None:
    # stored rects belong to the stored brief: any structural edit re-solves
    if set(edits) - {"origin"}:
        fields.pop("rects", None)


def _fix_building_patch(fields: dict, edits: dict) -> None:
    heights = fields.get("storey_heights")
    if "storeys" in edits and "storey_heights" not in edits and heights:
        n = edits["storeys"]
        fields["storey_heights"] = (heights + [heights[-1]] * max(n, 0))[:n]
    if "plan_index" in edits and fields.get("floor_layout"):
        fields["floor_layout"] = {k: v for k, v in fields["floor_layout"].items() if k != "rects"}


def _fix_district_patch(fields: dict, edits: dict) -> None:
    # a patched `parcels` replaces the whole override map (null/{} clears it)
    if edits.get("parcels") is None and "parcels" in edits:
        edits["parcels"] = {}


_PATCH_FIX = {"apartment": _fix_apartment_patch, "building": _fix_building_patch,
              "district": _fix_district_patch}


def _name_in_use(world: Optional[WorldIR], name: str, kind: str = "") -> bool:
    if world is None:
        return False
    taken = {s.name for s in spec_store.load_specs(world).values()}
    legacy = {f"{name}-room", f"{name}-corridor", f"{name}-city", f"{name}-floor",
              f"{name}-apartment", f"{name}-building"}
    if kind in ("apartment", "building"):
        # these namespace every id as "{name}-..."; refuse any collision
        if any(eid.startswith(f"{name}-") for eid in world.entities):
            return True
    return name in taken or bool(legacy & set(world.entities))


async def _create(db, w, world_id, spec: spec_store.GeneratedSpec) -> dict:
    def gen(current):
        old = (spec_store.load_specs(current) if current is not None else {}).get(spec.entity_id)
        if (old is not None and old.kind == spec.kind and old.params == spec.params
                and old.attach == spec.attach and (spec.attach or old.origin == spec.origin)):
            return current  # byte-identical resubmit: idempotent, commit dedups
        if _name_in_use(current, spec.name, spec.kind):
            raise HTTPException(
                409, f"a generated object named {spec.name!r} already exists; "
                     "PUT to edit it or DELETE it first")
        return spec_store.generate(current, spec)

    return await _generate_and_commit(db, w, world_id, spec.kind, spec.name, gen)


@procedural.get("/generated")
async def list_generated(world_id: str, db: AsyncSession = Depends(get_db)) -> list:
    if await db.get(World, world_id) is None:
        raise HTTPException(404, "World not found")
    current = await worldstore_service.get_current_worldir(db, world_id)
    if current is None:
        return []
    return [
        {"entity_id": sid, "kind": s.kind, "name": s.name, "params": s.params,
         "origin": s.origin, "attach": s.attach, "depends_on": s.depends_on}
        for sid, s in spec_store.load_specs(current).items()
    ]


class _Patch(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RoomPatch(_Patch):
    width: Optional[float] = None
    depth: Optional[float] = None
    height: Optional[float] = None
    openings: Optional[list[OpeningIn]] = None
    seed: Optional[int] = None
    origin: Optional[tuple[float, float, float]] = None


class CorridorPatch(_Patch):
    length: Optional[float] = None
    width: Optional[float] = None
    height: Optional[float] = None
    axis: Optional[str] = None
    connects: Optional[list[str]] = None
    origin: Optional[tuple[float, float, float]] = None
    attach: Optional[AttachIn] = None


class CityPatch(_Patch):
    blocks_x: Optional[int] = None
    blocks_y: Optional[int] = None
    lot_size: Optional[float] = None
    street_width: Optional[float] = None
    min_height: Optional[float] = None
    max_height: Optional[float] = None
    seed: Optional[int] = None
    origin: Optional[tuple[float, float, float]] = None


class ApartmentPatch(_Patch):
    rooms: Optional[list[ApartmentRoomIn]] = None
    entrance: Optional[str] = None
    footprint: Optional[tuple[float, float]] = None
    adjacency: Optional[list[tuple[str, str, str]]] = None
    seed: Optional[int] = None
    plan_index: Optional[int] = None
    rects: Optional[dict[str, tuple[float, float, float, float]]] = None
    origin: Optional[tuple[float, float, float]] = None


class BuildingPatch(_Patch):
    footprint: Optional[tuple[float, float]] = None
    storeys: Optional[int] = None
    storey_heights: Optional[list[float]] = None
    floor_layout: Optional[FloorLayoutIn] = None
    plan_index: Optional[int] = None
    core: Optional[BuildingCoreIn] = None
    facade: Optional[BuildingFacadeIn] = None
    roof: Optional[bool] = None
    seed: Optional[int] = None
    origin: Optional[tuple[float, float, float]] = None


class DistrictPatch(_Patch):
    layout: Optional[str] = None
    blocks_x: Optional[int] = None
    blocks_y: Optional[int] = None
    lot_w: Optional[float] = None
    lot_d: Optional[float] = None
    street_width: Optional[float] = None
    setback: Optional[float] = None
    cross_every: Optional[int] = None
    families: Optional[list[DistrictFamilyIn]] = None
    detail: Optional[DistrictDetailIn] = None
    parcels: Optional[dict[str, ParcelOverrideIn]] = None
    seed: Optional[int] = None
    origin: Optional[tuple[float, float, float]] = None


def _find_spec(current: Optional[WorldIR], kind: str, name: str):
    sid = f"{name}-{kind}"
    specs = spec_store.load_specs(current) if current is not None else {}
    if sid in specs and specs[sid].kind == kind:
        return sid, specs
    if current is not None and sid in current.entities:
        raise HTTPException(
            409, f"{kind} {name!r} was created before specs were stored; it has "
                 "no stored parameters to regenerate from (recreate it to enable edits)")
    raise HTTPException(404, f"{kind} {name!r} not found")


def _edit_route(path: str, kind: str, patch_model):
    async def edit(world_id: str, name: str, patch,
                   db: AsyncSession = Depends(get_db)) -> dict:
        w = await db.get(World, world_id)
        if w is None:
            raise HTTPException(404, "World not found")
        stats: dict = {}

        def gen(current):
            sid, specs = _find_spec(current, kind, name)
            old = specs[sid]
            body_cls, build = _BUILDERS[kind]
            fields = {**old.params, "origin": tuple(old.origin), "attach": old.attach}
            if kind == "corridor" and old.attach:
                fields["connects"] = [c for c in old.params.get("connects", [])
                                      if c != old.attach["to"]]
            edits = patch.model_dump(exclude_unset=True)
            if kind in _PATCH_FIX:
                _PATCH_FIX[kind](fields, edits)
            try:
                new = build(body_cls(name=name, **{**fields, **edits}))
            except ValidationError as exc:
                raise HTTPException(422, exc.errors(include_url=False,
                                                    include_context=False,
                                                    include_input=False)) from exc
            new_params = {**new.params, "origin": new.origin, "attach": new.attach}
            world, changed, removed, unchanged = spec_store.regenerate(
                current, sid, new_params)
            stats.update(changed=changed, removed=removed, unchanged=unchanged)
            return world

        result = await _generate_and_commit(db, w, world_id, kind, name, gen, verb="updated")
        return {
            "version_id": result["version_id"],
            "changed": len(stats["changed"]),
            "removed": len(stats["removed"]),
            "unchanged": len(stats["unchanged"]),
            "entity_ids_changed": stats["changed"],
        }

    edit.__name__ = f"edit_{kind}"
    # `from __future__ import annotations` makes annotations strings that
    # can't see this local; assign the real body model so FastAPI treats it
    # as the request body.
    edit.__annotations__["patch"] = patch_model
    procedural.put(f"/{path}/{{name}}")(edit)


def _delete_route(path: str, kind: str):
    async def delete(world_id: str, name: str, cascade: bool = False,
                     db: AsyncSession = Depends(get_db)) -> dict:
        w = await db.get(World, world_id)
        if w is None:
            raise HTTPException(404, "World not found")
        stats: dict = {}

        def gen(current):
            sid, specs = _find_spec(current, kind, name)
            deps = spec_store.dependents(specs, sid, include_connects=True)
            if deps and not cascade:
                names = [specs[d].name for d in deps]
                raise HTTPException(
                    409, f"{kind} {name!r} has dependents: {', '.join(names)}; "
                         "delete them first or pass ?cascade=true")
            world, removed = spec_store.delete_specs(current, [sid, *deps])
            stats.update(removed=removed, cascaded=[specs[d].name for d in deps])
            return world

        result = await _generate_and_commit(db, w, world_id, kind, name, gen, verb="deleted")
        return {"version_id": result["version_id"], "removed": len(stats["removed"]),
                "entity_ids_removed": stats["removed"], "cascaded": stats["cascaded"]}

    delete.__name__ = f"delete_{kind}"
    procedural.delete(f"/{path}/{{name}}")(delete)


for _path, _kind, _patch in (("rooms", "room", RoomPatch),
                             ("corridors", "corridor", CorridorPatch),
                             ("cities", "city", CityPatch),
                             ("apartments", "apartment", ApartmentPatch),
                             ("buildings", "building", BuildingPatch),
                             ("districts", "district", DistrictPatch)):
    _edit_route(_path, _kind, _patch)
    _delete_route(_path, _kind)
