"""Routes: assistant tool layer (Phase F, first slice). Deterministic, no LLM.

    GET  /api/assistant/tools                      JSON-schema style tool list
    POST /api/worlds/{id}/assistant/call           {tool, args}: read tools run; propose_edit stores a plan (no commit)
    POST /api/worlds/{id}/assistant/confirm        {plan_id}: executes via _generate_and_commit or the command path

Edits are restricted to the existing safe paths: update a generated object's params (PUT semantics), delete one
(dependents check), or one entity command (the same function as POST /commands). Renames and anything else are 422.
Only the user who proposed a plan may confirm it. A plan is bound to the HEAD it was previewed against; if HEAD
moved (or the plan expired) confirm answers 409 and marks it stale. Table `assistant_plans` is created via create_all.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ValidationError
from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Mapped, mapped_column

from apps.api import worldstore_service
from apps.api.auth import AuthContext, get_auth_context
from apps.api.db import get_db
from apps.api.tenancy import world_scope
from apps.api.models import Base, World, WorldMeasurement, new_id, utcnow
from apps.api.routes_procedural import (
    _BUILDERS, _PATCH_FIX, ApartmentPatch, BuildingPatch, CityPatch, CorridorPatch, DistrictPatch, RoomPatch,
    _find_spec, _generate_and_commit,
)
from apps.api.routes_worlds_commands import apply_command, commit_edit, record_command
from assistant import tools
from assistant.copilot_engine import RealityCopilotEngine
from procedural import spec_store
from world_ir.diff import diff_worlds
from world_ir.measure import COORD_LIMIT

assistant_tools = APIRouter(prefix="/api/assistant", tags=["assistant"])
assistant = APIRouter(prefix="/api/worlds/{world_id}/assistant", tags=["assistant"], dependencies=[Depends(world_scope)])

PLAN_TTL = timedelta(minutes=30)
_PATCHES = {"room": RoomPatch, "corridor": CorridorPatch, "city": CityPatch,
            "apartment": ApartmentPatch, "building": BuildingPatch, "district": DistrictPatch}
_ID_CAP = 50
_PARAM_KEYS = {
    "move": {"position", "dx", "dy", "dz"}, "rotate": {"yaw_deg", "yaw_rad", "rotation"},
    "transform": {"position", "rotation", "yaw_rad", "yaw_deg"}, "delete": set(), "replace": {"catalog_id"},
    "surface_finish": {"surface_finish", "color_rgb", "name", "class_name", "design_layer"},
    "create": {"catalog_id", "position", "yaw_deg", "yaw_rad"},
}


class AssistantPlan(Base):
    __tablename__ = "assistant_plans"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    world_id: Mapped[str] = mapped_column(ForeignKey("worlds.id"), index=True)
    base_version_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    operation: Mapped[dict] = mapped_column(JSON)
    preview: Mapped[dict] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(16), default="proposed")  # proposed | confirmed | stale
    result_version_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class CallIn(BaseModel):
    tool: str
    args: dict = {}


class ConfirmIn(BaseModel):
    plan_id: str


# ---------------------------------------------------------------- edit planning

def _gen_for(op: dict, stats: dict):
    """Build gen(current) -> WorldIR for a validated operation, mirroring the PUT/DELETE routes. Raises
    HTTPException (from _find_spec / validation) or ValueError, which callers turn into 422."""
    kind, name = op["kind"], op["name"]

    if op["op"] == "delete_generated":
        def gen(current):
            sid, specs = _find_spec(current, kind, name)
            deps = spec_store.dependents(specs, sid, include_connects=True)
            if deps and not op.get("cascade"):
                raise HTTPException(409, f"{kind} {name!r} has dependents: "
                                         f"{', '.join(specs[d].name for d in deps)}; pass cascade=true to delete them too")
            world, removed = spec_store.delete_specs(current, [sid, *deps])
            stats.update(cascaded=[specs[d].name for d in deps])
            return world
        return gen

    try:
        patch = _PATCHES[kind].model_validate(op.get("patch") or {})
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_url=False, include_context=False, include_input=False)) from exc
    if not patch.model_fields_set:
        raise HTTPException(422, "patch is empty; nothing to change")

    def gen(current):
        sid, specs = _find_spec(current, kind, name)
        old = specs[sid]
        body_cls, build = _BUILDERS[kind]
        fields = {**old.params, "origin": tuple(old.origin), "attach": old.attach}
        if kind == "corridor" and old.attach:
            fields["connects"] = [c for c in old.params.get("connects", []) if c != old.attach["to"]]
        edits = patch.model_dump(exclude_unset=True)
        if kind in _PATCH_FIX:
            _PATCH_FIX[kind](fields, edits)
        try:
            new = build(body_cls(name=name, **{**fields, **edits}))
        except ValidationError as exc:
            raise HTTPException(422, exc.errors(include_url=False, include_context=False, include_input=False)) from exc
        new_params = {**new.params, "origin": new.origin, "attach": new.attach}
        world, changed, removed, unchanged = spec_store.regenerate(current, sid, new_params)
        stats.update(unchanged=len(unchanged))
        return world
    return gen


def _bad_number(value: Any) -> bool:
    if isinstance(value, dict):
        return any(map(_bad_number, value.values()))
    if isinstance(value, (list, tuple)):
        return any(map(_bad_number, value))
    return isinstance(value, (int, float)) and not abs(value) <= COORD_LIMIT  # NaN, infinity, huge


def _check_operation(raw: Any) -> dict:
    op = raw if isinstance(raw, dict) else {}
    name = op.get("op")
    if name in ("rename", "rename_generated", "rename_entity"):
        raise HTTPException(422, "rename is not allowed: names are identities that dependents reference")
    if name not in tools.EDIT_OPS:
        raise HTTPException(422, f"unknown operation {name!r}; allowed: {', '.join(tools.EDIT_OPS)}")
    try:
        tools.validate_args(tools.TOOLS["propose_edit"]["parameters"]["properties"]["operation"], op, "operation")
    except tools.ToolError as exc:
        raise HTTPException(422, str(exc)) from exc
    if _bad_number(op):
        raise HTTPException(422, f"numbers must be finite and within +/-{COORD_LIMIT:g}")
    if name == "entity_command":
        command = op.get("command_type")
        if command is None or {"kind", "name", "patch", "cascade"} & op.keys():
            raise HTTPException(422, "entity_command takes command_type, entity_id and params")
        if command != "create" and "entity_id" not in op:
            raise HTTPException(422, "operation.entity_id is required")
        unknown = set(op.get("params") or {}) - _PARAM_KEYS[command]
        if unknown:
            raise HTTPException(422, f"unknown params for {command}: {', '.join(sorted(unknown))}")
        return op
    if "kind" not in op or "name" not in op:
        raise HTTPException(422, "operation.kind and operation.name are required")
    if {"command_type", "entity_id", "params"} & op.keys():
        raise HTTPException(422, "command_type, entity_id and params are only valid for entity_command")
    if name == "delete_generated" and "patch" in op:
        raise HTTPException(422, "patch is only valid for update_generated")
    if name == "update_generated" and "cascade" in op:
        raise HTTPException(422, "cascade is only valid for delete_generated")
    return op


def _capped(ids) -> list:
    return sorted(ids)[:_ID_CAP]


def _preview(current, result, op: dict, stats: dict) -> dict:
    d = diff_worlds(current, result)
    warnings = []
    if stats.get("cascaded"):
        warnings.append(f"also deletes dependents: {', '.join(stats['cascaded'])}")
    if op["op"] == "update_generated" and len(d.modified_entity_ids) + len(d.added_entity_ids) + len(d.removed_entity_ids) == 0:
        warnings.append("this edit changes no entities")
    if op["op"] == "delete_generated":
        warnings.append("deletion is versioned: the previous version stays available")
    return {"entities_added": len(d.added_entity_ids), "entities_changed": len(d.modified_entity_ids),
            "entities_removed": len(d.removed_entity_ids),
            "added_ids": _capped(d.added_entity_ids), "changed_ids": _capped(d.modified_entity_ids),
            "removed_ids": _capped(d.removed_entity_ids), "warnings": warnings}


def _spot(world, entity_id: str) -> dict | None:
    """Position and size of an entity; None where nothing is recorded."""
    ent = world.entities.get(entity_id)
    if ent is None:
        return None
    box = next((g for g in (world.geometries.get(i) for i in ent.geometry_ids)
                if g is not None and g.bounds_min is not None and g.bounds_max is not None), None)
    size = None if box is None else {a: getattr(box.bounds_max, a) - getattr(box.bounds_min, a) for a in "xyz"}
    return {"position": (ent.transform or {}).get("position"), "size": size}


async def _preview_command(db: AsyncSession, world_id: str, current, op: dict) -> dict:
    """Run the real edit on the loaded copy (never saved) and report before/after."""
    command, entity_id = op["command_type"], op["entity_id"]
    metric = await _scale_state(db, world_id) == "metric"
    if command in ("create", "replace") and not metric:
        raise HTTPException(422, "catalogue furniture is sized in metres and this world has no metric scale")
    before = _spot(current, entity_id)
    try:
        done = apply_command(current, command, entity_id, op.get("params") or {})
    except HTTPException as exc:
        raise HTTPException(422, exc.detail) from exc
    warnings = [] if metric else ["this world has no metric scale: lengths are model units, not metres"]
    warnings.append("the result is recorded as generated (an edit), with unknown confidence")
    warnings += done.get("warnings", [])
    return {"units": "m" if metric else "model_units", "before": before, "after": _spot(current, entity_id),
            "warnings": warnings}


async def _propose(db: AsyncSession, w: World, world_id: str, args: dict, user_id: str) -> dict:
    op = _check_operation(args["operation"])
    current = await worldstore_service.get_current_worldir(db, world_id)
    if current is None:
        raise HTTPException(422, "world has no committed version to edit")
    if op["op"] == "entity_command":
        if op["command_type"] == "create":
            op = {**op, "entity_id": new_id("ent")}  # the server names new entities
        preview = await _preview_command(db, world_id, current, op)
    else:
        stats: dict = {}
        try:
            result = _gen_for(op, stats)(current)
        except HTTPException as exc:
            raise HTTPException(422, exc.detail) from exc
        except (ValueError, spec_store.UnknownSpec) as exc:
            raise HTTPException(422, str(exc)) from exc
        preview = _preview(current, result, op, stats)
    now = utcnow()
    plan = AssistantPlan(id=new_id("plan"), world_id=world_id, base_version_id=w.current_version_id,
                         operation=op, preview={**preview, "_proposer": user_id}, status="proposed",
                         expires_at=now + PLAN_TTL)
    db.add(plan)
    await db.commit()
    return {"plan_id": plan.id, "operation": op, "base_version_id": plan.base_version_id, "preview": preview,
            "warnings": preview["warnings"], "requires_confirmation": True, "expires_at": plan.expires_at.isoformat()}


# ---------------------------------------------------------------------- routes

@assistant_tools.get("/tools")
async def list_tools() -> dict:
    return {"tools": tools.tool_schemas()}


async def _scale_state(db: AsyncSession, world_id: str) -> str:
    rows = (await db.execute(select(WorldMeasurement.scale_state).where(
        WorldMeasurement.world_id == world_id))).scalars().all()
    return "metric" if any(s in ("metric", "authored") for s in rows) else "unknown"


@assistant.post("/call")
async def call(world_id: str, body: CallIn, db: AsyncSession = Depends(get_db),
               auth: AuthContext = Depends(get_auth_context)) -> dict:
    w = await db.get(World, world_id)
    if w is None:
        raise HTTPException(404, "World not found")
    spec = tools.TOOLS.get(body.tool)
    if spec is None:
        raise HTTPException(422, f"unknown tool {body.tool!r}")
    try:
        tools.validate_args(spec["parameters"], body.args)
    except tools.ToolError as exc:
        raise HTTPException(422, str(exc)) from exc
    if body.tool == "propose_edit":
        return {"tool": body.tool, "result": await _propose(db, w, world_id, body.args, auth.user_id)}
    current = await worldstore_service.get_current_worldir(db, world_id)
    if current is None:
        raise HTTPException(422, "world has no committed version to query")
    ctx = tools.Context(world=current, scale_state=await _scale_state(db, world_id))
    try:
        return {"tool": body.tool, "result": tools.call_read_tool(body.tool, body.args, ctx)}
    except tools.ToolError as exc:
        raise HTTPException(422, str(exc)) from exc


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


@assistant.post("/confirm")
async def confirm(world_id: str, body: ConfirmIn, db: AsyncSession = Depends(get_db),
                  auth: AuthContext = Depends(get_auth_context)) -> dict:
    w = await db.get(World, world_id)
    if w is None:
        raise HTTPException(404, "World not found")
    plan = await db.get(AssistantPlan, body.plan_id)
    if plan is None or plan.world_id != world_id:
        raise HTTPException(404, "plan not found")
    if plan.preview.get("_proposer", auth.user_id) != auth.user_id:
        raise HTTPException(403, "this plan was proposed by another user; propose the edit again")
    if plan.status == "confirmed":
        raise HTTPException(409, f"plan already confirmed as version {plan.result_version_id}")
    reason = None
    if plan.status == "stale":
        reason = "plan is stale"
    elif _aware(plan.expires_at) < datetime.now(timezone.utc):
        reason = "plan expired"
    elif plan.base_version_id != w.current_version_id:
        reason = "the world changed since this plan was previewed"
    if reason:
        plan.status = "stale"
        await db.commit()
        raise HTTPException(409, f"{reason}; propose the edit again")
    plan_id, op, base = plan.id, plan.operation, plan.base_version_id
    preview = {k: v for k, v in plan.preview.items() if k != "_proposer"}
    # Claim the plan first, in the same transaction as the write: of two confirms at once only one gets past here.
    claimed = await db.execute(update(AssistantPlan).where(
        AssistantPlan.id == plan_id, AssistantPlan.status == "proposed").values(status="confirmed"))
    if claimed.rowcount != 1:
        raise HTTPException(409, "plan already used; propose the edit again")

    if op["op"] == "entity_command":
        command, entity_id, params = op["command_type"], op["entity_id"], op.get("params") or {}
        worldir = worldstore_service.load_worldir_from_store(w, base)
        if worldir is None:
            raise HTTPException(422, "world has no committed version to edit")
        worldir.id = world_id
        inverse = apply_command(worldir, command, entity_id, params)
        desc = f"Agent: {command} {entity_id}"
        record = dict(cmd_type=command, entity_id=entity_id, params=params, inverse_params=inverse)
    else:
        stats: dict = {}
        gen = _gen_for(op, stats)

        def on_base(current):  # _generate_and_commit rebases onto a newer HEAD; a confirmed plan must not
            if w.current_version_id != base:
                raise HTTPException(409, "the world changed since this plan was previewed; propose the edit again")
            return gen(current)

        verb = "updated" if op["op"] == "update_generated" else "deleted"
        desc = f"Agent: {verb} {op['kind']} {op['name']}"
        record = dict(cmd_type=op["op"], entity_id=op["name"][:128], params=op, inverse_params={})

    async def history(version_id):  # committed together with the new version, or not at all
        await db.execute(update(AssistantPlan).where(AssistantPlan.id == plan_id).values(result_version_id=version_id))
        await record_command(db, w, description=desc, before=base, after=version_id, **record)

    if op["op"] == "entity_command":
        version_id = await commit_edit(db, world_id, worldir, base, desc, before_commit=history)
        added = [entity_id] if command == "create" else []
    else:
        result = await _generate_and_commit(db, w, world_id, op["kind"], op["name"], on_base, verb=verb,
                                            label=desc, before_commit=history)
        version_id, added = result["version_id"], result["entity_ids_added"]
    return {"plan_id": plan_id, "status": "confirmed", "version_id": version_id,
            "entity_ids_added": added, "preview": preview}


class AskIn(BaseModel):
    query: Any


@assistant.post("/ask")
async def ask_copilot(world_id: str, body: AskIn, db: AsyncSession = Depends(get_db)) -> dict:
    w = await db.get(World, world_id)
    if w is None:
        raise HTTPException(404, "World not found")
    current = await worldstore_service.get_current_worldir(db, world_id)
    if current is None:
        raise HTTPException(422, "world has no committed version to query")
    scale_state = await _scale_state(db, world_id)
    engine = RealityCopilotEngine(world=current, scale_state=scale_state)
    response = engine.ask(body.query)
    return response.to_dict()


class CapturePlanIn(BaseModel):
    max_recommendations: int = 5
    camera_height_m: float = 1.6
    camera_fov_deg: float = 65.0


@assistant.post("/capture-plan")
async def plan_capture(
    world_id: str,
    body: Optional[CapturePlanIn] = None,
    db: AsyncSession = Depends(get_db),
) -> dict:
    w = await db.get(World, world_id)
    if w is None:
        raise HTTPException(404, "World not found")
    current = await worldstore_service.get_current_worldir(db, world_id)
    if current is None:
        raise HTTPException(422, "world has no committed version to query")
    params = body or CapturePlanIn()
    from planning.capture_planner import plan_next_best_view_capture
    result = plan_next_best_view_capture(
        world=current,
        max_recommendations=params.max_recommendations,
        camera_height_m=params.camera_height_m,
        camera_fov_deg=params.camera_fov_deg,
    )
    return result.to_dict()
