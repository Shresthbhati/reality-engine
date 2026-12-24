"""Commands, mutations, and undo/redo history for world entities (T-4b.1 and T-6.7).

Provides:
- POST /api/worlds/{world_id}/commands: execute move, rotate, transform, delete, replace, surface_finish
- POST /api/worlds/{world_id}/undo: revert most recent active command
- POST /api/worlds/{world_id}/redo: re-apply most recently undone command
- GET /api/worlds/{world_id}/commands: list persistent edit command history
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import replace
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api import worldstore_service as wss
from apps.api.auth import AuthContext, enforce_project_isolation, get_auth_context
from apps.api.db import get_db
from apps.api.models import World, WorldEditCommand, WorldVersion, new_id, utcnow
from world_ir.measure import COORD_LIMIT
from world_ir.validation import _up_axis
from world_ir.schema_v1 import (
    ConfidenceVector,
    Entity,
    EntityType,
    Geometry,
    GeometryType,
    Material,
    Provenance,
    SurfaceFinish,
    Uncertainty,
    Vector3,
)
from world_ir.world_v1 import WorldIR

commands_router = APIRouter(tags=["commands"])


class WorldCommandIn(BaseModel):
    command_type: str  # move, rotate, delete, replace, surface_finish, transform
    entity_id: str
    params: dict = {}
    description: str | None = None


def _num(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise HTTPException(422, "a number is required") from None
    if not abs(number) <= COORD_LIMIT:  # also refuses NaN and infinity
        raise HTTPException(422, f"numbers must be finite and within +/-{COORD_LIMIT:g}")
    return number


def _position(p) -> dict:
    if isinstance(p, (list, tuple)) and len(p) >= 3:
        return {"x": _num(p[0]), "y": _num(p[1]), "z": _num(p[2])}
    if isinstance(p, dict):
        return {axis: _num(p.get(axis, 0.0)) for axis in "xyz"}
    raise HTTPException(422, "position must be [x, y, z] or {x, y, z}")


def _yaw(params: dict) -> float:
    if "yaw_deg" in params:
        return math.radians(_num(params["yaw_deg"]))
    if "yaw_rad" in params:
        return _num(params["yaw_rad"])
    r = params.get("rotation")
    if not isinstance(r, (list, tuple)) or len(r) < 2:
        raise HTTPException(422, "rotate requires 'yaw_deg', 'yaw_rad', or 'rotation'")
    return _num(r[1])


def _set_yaw(ent: Entity, yaw_rad: float) -> None:
    ent.transform = {**(ent.transform or {}), "rotation": [0.0, yaw_rad, 0.0]}
    ent.custom_properties = {**(ent.custom_properties or {}), "yaw_rad": yaw_rad}


# Stored boxes are in world coordinates (world_ir/schema_v1.py, Geometry), so an edit has to rewrite them, not only
# Entity.transform. A geometry with a mesh or point payload (data_uri) is left alone: exporters place the payload where
# it is stored, so moving only its bounds would make the two disagree.
def _up(worldir: WorldIR) -> tuple[int, float]:
    """(axis index, sign) of the world's up; +y when the world records none."""
    axis = _up_axis(worldir)
    up = ((worldir.metadata or {}).get("compiled_from") or {}).get("up")
    return axis, -1.0 if isinstance(up, (list, tuple)) and len(up) == 3 and float(up[axis]) < 0 else 1.0


def _boxes(worldir: WorldIR, ent: Entity) -> list[Geometry]:
    found = (worldir.geometries.get(g) for g in ent.geometry_ids)
    return [g for g in found if g is not None and g.bounds_min is not None and g.bounds_max is not None]


def _corners(g: Geometry) -> list[list[float]]:
    return [[g.bounds_min.x, g.bounds_min.y, g.bounds_min.z], [g.bounds_max.x, g.bounds_max.y, g.bounds_max.z]]


def _union(boxes: list) -> list[list[float]]:
    return [[min(b[0][a] for b in boxes) for a in range(3)], [max(b[1][a] for b in boxes) for a in range(3)]]


def _put(worldir: WorldIR, ent: Entity, old: Geometry, lo: list, hi: list) -> None:
    """Point `ent` at a new copy of `old` with these bounds. `old` stays as it was, so undo gets its box back."""
    new = replace(old, id=f"{old.id.split('~')[0]}~{uuid4().hex[:6]}", bounds_min=Vector3(*(_num(v) for v in lo)),
                  bounds_max=Vector3(*(_num(v) for v in hi)))
    worldir.geometries[new.id] = new
    ent.geometry_ids = [new.id if g == old.id else g for g in ent.geometry_ids]


def _item_box(worldir: WorldIR, dims: dict, pos: dict, yaw: float) -> tuple[list, list]:
    """A catalogue item's box: base centre at `pos`, standing along the world's up, turned by `yaw` (axis-aligned hull)."""
    axis, sign = _up(worldir)
    u, v = [a for a in range(3) if a != axis]
    width, depth, height = (float(dims.get(k, 1.0)) for k in ("width", "depth", "height"))
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    at = [pos["x"], pos["y"], pos["z"]]
    half = [0.0, 0.0, 0.0]
    half[u], half[v] = (width * c + depth * s) / 2, (width * s + depth * c) / 2
    lo, hi = [p - h for p, h in zip(at, half)], [p + h for p, h in zip(at, half)]
    lo[axis], hi[axis] = sorted((at[axis], at[axis] + sign * height))
    return lo, hi


def _catalogue_item(ent: Entity):
    """The catalogue entry whose box this entity is drawn with, or None."""
    catalog_id = (ent.custom_properties or {}).get("catalog_id")
    if not catalog_id or not ent.geometry_ids or not all(g.startswith("geom-cat-") for g in ent.geometry_ids):
        return None
    from engine.furniture.catalog import get_catalog_item

    return get_catalog_item(str(catalog_id))


def _replace_boxes(worldir: WorldIR, ent: Entity, old_position: dict | None, turned: bool) -> None:
    """Bring the stored boxes to the entity's new position and/or yaw."""
    item = _catalogue_item(ent)
    pos = (ent.transform or {}).get("position")
    boxes = _boxes(worldir, ent)
    if item is not None and pos:  # rebuilt from its own size, so turning never makes it grow
        for g in boxes:
            _put(worldir, ent, g, *_item_box(worldir, item.dimensions, pos,
                                             float(ent.custom_properties.get("yaw_rad") or 0.0)))
        return
    boxes = [g for g in boxes if not g.data_uri]
    if not boxes:
        return
    props = dict(ent.custom_properties or {})
    kept = props.get("unturned_boxes")
    now = [_corners(g) for g in boxes]
    if pos != old_position:
        # no recorded old position: a scanned or built thing is positioned by its centre
        was = ([old_position.get(a, 0.0) for a in "xyz"] if old_position
               else [(lo + hi) / 2 for lo, hi in zip(*_union(now))])
        delta = [pos[a] - w for a, w in zip("xyz", was)]
        now = [[[c + d for c, d in zip(corner, delta)] for corner in box] for box in now]
        if kept:
            kept = [[[c + d for c, d in zip(corner, delta)] for corner in box] for box in kept]
    if turned:
        axis, sign = _up(worldir)
        a, b = (axis + 1) % 3, (axis + 2) % 3
        yaw = sign * float(props.get("yaw_rad") or 0.0)
        kept = kept or now
        pivot = [(lo + hi) / 2 for lo, hi in zip(*_union(kept))]
        now = []
        for lo, hi in kept:
            centre = [(x + y) / 2 for x, y in zip(lo, hi)]
            half = [(y - x) / 2 for x, y in zip(lo, hi)]
            c, s = math.cos(yaw), math.sin(yaw)
            off_a, off_b = centre[a] - pivot[a], centre[b] - pivot[b]
            centre[a], centre[b] = pivot[a] + off_a * c - off_b * s, pivot[b] + off_a * s + off_b * c
            half[a], half[b] = abs(c) * half[a] + abs(s) * half[b], abs(s) * half[a] + abs(c) * half[b]
            now.append([[x - h for x, h in zip(centre, half)], [x + h for x, h in zip(centre, half)]])
    if kept:
        props["unturned_boxes"] = kept
        ent.custom_properties = props
    for g, (lo, hi) in zip(boxes, now):
        _put(worldir, ent, g, lo, hi)


def apply_command(worldir: WorldIR, cmd_type: str, entity_id: str, params: dict) -> dict:
    """Apply one edit to `worldir` in memory and return what undo needs. The only implementation of the edits:
    the command route, redo and the assistant's propose/confirm all call it."""
    ent = worldir.entities.get(entity_id)
    if cmd_type not in ("move", "rotate", "transform", "delete", "replace", "surface_finish", "create"):
        raise HTTPException(422, f"Unknown command type '{cmd_type}'")
    if cmd_type == "create":
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", entity_id):
            raise HTTPException(422, "a new entity id may only contain letters, digits, '_' and '-' (up to 64)")
        if ent is not None:
            raise HTTPException(409, f"Entity '{entity_id}' already exists")
        inverse: dict = {"created": True}
    elif ent is None:
        raise HTTPException(404, f"Entity '{entity_id}' not found in world")
    else:
        inverse = {"entity": copy.deepcopy(ent.to_dict())}
    old_position = (ent.transform or {}).get("position") if ent is not None else None

    if cmd_type == "move":
        if params.get("position") is not None:
            new_pos = _position(params["position"])
        elif any(k in params for k in ("dx", "dy", "dz")):
            cur = (ent.transform or {}).get("position")
            if not cur:
                raise HTTPException(422, "this entity has no recorded position; give 'position', not a delta")
            new_pos = {axis: _num(_num(cur.get(axis, 0.0)) + _num(params.get("d" + axis, 0.0))) for axis in "xyz"}
        else:
            raise HTTPException(422, "move requires 'position' or delta 'dx'/'dy'/'dz'")
        ent.transform = {**(ent.transform or {}), "position": new_pos}
        _replace_boxes(worldir, ent, old_position, turned=False)

    elif cmd_type == "rotate":
        _set_yaw(ent, _yaw(params))
        _replace_boxes(worldir, ent, old_position, turned=True)

    elif cmd_type == "transform":
        turns = any(k in params for k in ("rotation", "yaw_rad", "yaw_deg"))
        if "position" not in params and not turns:
            raise HTTPException(422, "transform requires 'position' or a rotation")
        if "position" in params:
            ent.transform = {**(ent.transform or {}), "position": _position(params["position"])}
        if turns:
            _set_yaw(ent, _yaw(params))
        _replace_boxes(worldir, ent, old_position, turned=turns)

    elif cmd_type == "delete":
        del worldir.entities[entity_id]
        return inverse

    elif cmd_type in ("replace", "create"):
        from engine.furniture.catalog import get_catalog_item

        catalog_id = params.get("catalog_id")
        if not catalog_id:
            raise HTTPException(422, f"{cmd_type} command requires 'catalog_id'")
        cat_item = get_catalog_item(str(catalog_id))
        if not cat_item:
            raise HTTPException(422 if cmd_type == "create" else 404, f"Catalog item '{catalog_id}' not found")

        if cmd_type == "create":
            ent = Entity(id=entity_id, type=EntityType.FURNITURE, name=cat_item.name,
                         transform={"position": _position(params.get("position"))})
            if "yaw_deg" in params or "yaw_rad" in params:
                _set_yaw(ent, _yaw(params))
            worldir.entities[entity_id] = ent
        elif _catalogue_item(ent) is None and _boxes(worldir, ent):
            # the old thing's position may be its centre; the new item's is its base centre, on the same spot
            axis, sign = _up(worldir)
            lo, hi = _union([_corners(g) for g in _boxes(worldir, ent)])
            base = [(x + y) / 2 for x, y in zip(lo, hi)]
            base[axis] = lo[axis] if sign > 0 else hi[axis]
            ent.transform = {**(ent.transform or {}), "position": _position(base)}
        pos = (ent.transform or {}).get("position")
        if not pos:
            raise HTTPException(422, "this entity has no position or box to put the item on; move it first")

        geom_id = f"geom-cat-{cat_item.id}-{uuid4().hex[:6]}"
        mat_id = f"mat-cat-{cat_item.id}-{uuid4().hex[:6]}"

        box = _item_box(worldir, cat_item.dimensions, pos, float((ent.custom_properties or {}).get("yaw_rad") or 0.0))
        worldir.geometries[geom_id] = Geometry(
            id=geom_id,
            type=GeometryType.BOX,
            bounds_min=Vector3(*(_num(v) for v in box[0])),
            bounds_max=Vector3(*(_num(v) for v in box[1])),
            provenance=Provenance.GENERATED,
        )
        worldir.materials[mat_id] = Material(
            id=mat_id,
            name=f"{cat_item.name} Material",
            class_name=cat_item.category,
            surface_finish=SurfaceFinish.SMOOTH,
            color_rgb=cat_item.color_rgb,
            provenance=Provenance.GENERATED,
            confidence=None,
        )

        ent.name = cat_item.name
        ent.type = EntityType.FURNITURE
        ent.geometry_ids = [geom_id]
        ent.material_ids = [mat_id]
        ent.semantic_labels = ["furniture", cat_item.category, "cc0_catalog"]
        ent.custom_properties = dict(ent.custom_properties or {})
        ent.custom_properties.pop("unturned_boxes", None)
        ent.custom_properties.update({
            "catalog_id": cat_item.id,
            "catalog_name": cat_item.name,
            "category": cat_item.category,
            "license": cat_item.license,
            "license_url": cat_item.license_url,
            "author": cat_item.author,
            "dimensions": cat_item.dimensions,
        })

    elif cmd_type == "surface_finish":
        try:
            finish_val = SurfaceFinish(params.get("surface_finish"))
        except ValueError:
            finish_val = SurfaceFinish.SMOOTH
        color_rgb = (0.8, 0.8, 0.8)
        if isinstance(params.get("color_rgb"), (list, tuple)) and len(params["color_rgb"]) == 3:
            color_rgb = tuple(_num(c) for c in params["color_rgb"])
        mat_name = str(params.get("name", "Custom Finish"))
        mat_class = str(params.get("class_name", "finish"))

        mat_id = f"mat-{ent.id}-{uuid4().hex[:6]}"
        worldir.materials[mat_id] = Material(
            id=mat_id,
            name=mat_name,
            class_name=mat_class,
            surface_finish=finish_val,
            color_rgb=color_rgb,
            provenance=Provenance.GENERATED,
            confidence=None,
        )
        ent.material_ids = [mat_id]
        ent.custom_properties = dict(ent.custom_properties or {})
        ent.custom_properties["surface_finish"] = finish_val.value
        ent.custom_properties["material"] = mat_class
        ent.custom_properties["material_label"] = mat_name
        ent.custom_properties["design_layer"] = params.get("design_layer", "finish")

    # An edit is never measured or observed evidence, whatever the entity was before.
    ent.provenance = Provenance.GENERATED
    ent.confidence = None
    ent.confidence_basis = None
    ent.confidence_vector = ConfidenceVector()
    ent.uncertainty = Uncertainty()
    ent.statement_state = None
    return inverse


async def record_command(db: AsyncSession, w: World, *, cmd_type: str, entity_id: str, description: str,
                         params: dict, inverse_params: dict, before: str | None, after: str) -> WorldEditCommand:
    """Add one edit to the world's undo history; the caller commits (see commit_edit's before_commit)."""
    seq = (await db.execute(
        select(func.max(WorldEditCommand.sequence)).where(WorldEditCommand.world_id == w.id))).scalar() or 0
    record = WorldEditCommand(
        id=new_id("cmd"), world_id=w.id, team_id=w.team_id, command_type=cmd_type, entity_id=entity_id,
        description=description, params=params, inverse_params=inverse_params, version_id_before=before,
        version_id_after=after, undone=False, sequence=seq + 1, created_at=utcnow(),
    )
    db.add(record)
    return record


async def commit_edit(db: AsyncSession, world_id: str, worldir: WorldIR, base: str | None, label: str,
                      before_commit=None) -> str:
    """Save `worldir` as a new version only if HEAD is still `base` (atomic, in commit_version)."""
    parent = await db.get(WorldVersion, base) if base else None
    try:
        row = await wss.commit_version(db, world_id=world_id, world=worldir, parent=base,
                                       expect_parent=base, label=label, before_commit=before_commit,
                                       source_session_ids=list(parent.source_session_ids or []) if parent else [])
    except wss.ConcurrentModificationError:
        await db.rollback()
        raise HTTPException(409, "the world changed while this edit was being applied; "
                                 "propose the edit again") from None
    return row.id


def _unedit(current: dict, old: dict, new: dict) -> dict:
    """`current` with what one edit changed (old -> new) put back; anything changed again since then stays."""
    result = dict(current)
    for key in {*current, *old, *new}:
        if key == "custom_properties":
            result[key] = _unedit(current.get(key) or {}, old.get(key) or {}, new.get(key) or {})
        elif current.get(key) == new.get(key):
            if key in old:
                result[key] = old[key]
            else:
                result.pop(key, None)
    return result


@commands_router.post("/{world_id}/commands", status_code=201)
async def execute_world_command(
    world_id: str,
    body: WorldCommandIn,
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth_context),
) -> dict:
    """Execute an edit command on a world entity (T-4b.1 and T-6.7).

    Mutations advance HEAD with provenance GENERATED and persist in WorldEditCommand
    for lossless, reloadable undo/redo with complete world isolation.
    """
    w = await db.get(World, world_id)
    if w is None:
        raise HTTPException(404, "World not found")
    enforce_project_isolation(w, auth)

    worldir = wss.load_worldir_from_store(w)
    if worldir is None:
        raise HTTPException(404, "WorldIR not available for current version")
    worldir.id = w.id

    cmd_type = body.command_type.lower()
    entity_id = body.entity_id
    base = w.current_version_id
    inverse_params = apply_command(worldir, cmd_type, entity_id, body.params)
    desc = body.description or f"{cmd_type.capitalize()} {entity_id}"
    records: list[WorldEditCommand] = []

    async def history(version_id):
        records.append(await record_command(db, w, cmd_type=cmd_type, entity_id=entity_id, description=desc,
                                            params=body.params, inverse_params=inverse_params,
                                            before=base, after=version_id))

    version_id = await commit_edit(db, world_id, worldir, base, desc, before_commit=history)
    record = records[0]

    return {
        "command_id": record.id,
        "world_id": world_id,
        "version_id": version_id,
        "command_type": cmd_type,
        "entity_id": entity_id,
        "sequence": record.sequence,
        "provenance": "generated",
        "description": desc,
    }


@commands_router.post("/{world_id}/undo")
async def undo_world_command(
    world_id: str,
    agent_only: bool = False,
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth_context),
) -> dict:
    """Revert the most recent active edit command for this world (T-6.7)."""
    w = await db.get(World, world_id)
    if w is None:
        raise HTTPException(404, "World not found")
    enforce_project_isolation(w, auth)

    res = await db.execute(
        select(WorldEditCommand)
        .where(WorldEditCommand.world_id == world_id, WorldEditCommand.undone.is_(False))
        .order_by(WorldEditCommand.sequence.desc())
        .limit(1)
    )
    cmd = res.scalars().first()
    if cmd is None:
        raise HTTPException(400, "Nothing to undo")

    if agent_only and not (cmd.description or "").startswith("Agent: "):
        raise HTTPException(409, "the most recent edit was not made by an agent; it is left alone")
    worldir = wss.load_worldir_from_store(w)
    if worldir is None:
        raise HTTPException(404, "WorldIR not available for current version")
    worldir.id = w.id
    base = w.current_version_id

    inv = cmd.inverse_params or {}
    cmd_type = cmd.command_type.lower()

    if agent_only or cmd_type.endswith("_generated"):
        # Bring back the whole earlier version, but only while the world still holds exactly what that edit left.
        before = wss.load_worldir_from_store(w, cmd.version_id_before)
        after = wss.load_worldir_from_store(w, cmd.version_id_after)
        if before is None or after is None:
            raise HTTPException(409, "the versions around that edit are not available; nothing was undone")
        after.id = w.id
        if wss._canonical_bytes(after) != wss._canonical_bytes(worldir):
            raise HTTPException(409, "the world changed since that edit; undoing it would discard later work")
        worldir = before
        worldir.id = w.id
    elif inv.get("created"):
        ent = worldir.entities.pop(cmd.entity_id, None)
        if ent:
            for gid in ent.geometry_ids:
                worldir.geometries.pop(gid, None)
            for mid in ent.material_ids:
                worldir.materials.pop(mid, None)
    elif inv.get("entity"):
        ent = worldir.entities.get(cmd.entity_id)
        if ent is None and cmd_type != "delete":
            raise HTTPException(409, "that object was removed from the world since the edit; nothing was undone")
        made = wss.load_worldir_from_store(w, cmd.version_id_after)
        new = made.entities.get(cmd.entity_id) if made else None
        old = inv["entity"]
        if ent is not None and new is not None:
            old = _unedit(ent.to_dict(), old, new.to_dict())
        worldir.entities[cmd.entity_id] = Entity.from_dict(old)
    else:  # records written before the whole entity was stored
        ent = worldir.entities.get(cmd.entity_id)
        if ent:
            if "position" in inv:
                ent.transform = {**(ent.transform or {}), "position": inv["position"]}
            if "rotation" in inv:
                ent.transform = {**(ent.transform or {}), "rotation": inv["rotation"]}
            if "yaw_rad" in inv:
                ent.custom_properties = {**(ent.custom_properties or {}), "yaw_rad": inv["yaw_rad"]}
            if "material_ids" in inv:
                ent.material_ids = inv["material_ids"]
            if "custom_properties" in inv:
                ent.custom_properties = inv["custom_properties"]

    # Claim the command in the same transaction as the HEAD move, so two undos cannot both apply it.
    claimed = await db.execute(
        update(WorldEditCommand)
        .where(WorldEditCommand.id == cmd.id, WorldEditCommand.undone.is_(False))
        .values(undone=True, undone_at=utcnow())
    )
    if claimed.rowcount != 1:
        raise HTTPException(409, "that edit is already being undone")
    result = {
        "undone": True,
        "command_id": cmd.id,
        "command_type": cmd.command_type,
        "entity_id": cmd.entity_id,
        "sequence": cmd.sequence,
        "description": f"Undo: {cmd.description}",
    }
    result["current_version_id"] = await commit_edit(db, world_id, worldir, base, result["description"])
    await db.commit()
    return result


@commands_router.post("/{world_id}/redo")
async def redo_world_command(
    world_id: str,
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth_context),
) -> dict:
    """Re-apply the most recently undone command for this world (T-6.7)."""
    w = await db.get(World, world_id)
    if w is None:
        raise HTTPException(404, "World not found")
    enforce_project_isolation(w, auth)

    res_active = await db.execute(
        select(func.max(WorldEditCommand.sequence))
        .where(WorldEditCommand.world_id == world_id, WorldEditCommand.undone.is_(False))
    )
    active_seq = res_active.scalar() or 0

    res = await db.execute(
        select(WorldEditCommand)
        .where(
            WorldEditCommand.world_id == world_id,
            WorldEditCommand.undone.is_(True),
            WorldEditCommand.sequence == active_seq + 1,
        )
        .limit(1)
    )
    cmd = res.scalars().first()
    if cmd is None:
        res = await db.execute(
            select(WorldEditCommand)
            .where(WorldEditCommand.world_id == world_id, WorldEditCommand.undone.is_(True))
            .order_by(WorldEditCommand.sequence.asc())
            .limit(1)
        )
        cmd = res.scalars().first()

    if cmd is None:
        raise HTTPException(400, "Nothing to redo")

    worldir = wss.load_worldir_from_store(w)
    if worldir is None:
        raise HTTPException(404, "WorldIR not available for current version")
    worldir.id = w.id

    if cmd.command_type.endswith("_generated"):
        raise HTTPException(409, "an undone room or building edit cannot be redone; propose it again")
    base = w.current_version_id
    cmd.inverse_params = apply_command(worldir, cmd.command_type.lower(), cmd.entity_id, cmd.params or {})
    cmd.undone = False
    cmd.undone_at = None

    async def history(version_id):  # undo compares against the versions around the edit as last applied
        cmd.version_id_before, cmd.version_id_after = base, version_id

    version_id = await commit_edit(db, world_id, worldir, base, f"Redo: {cmd.description}", before_commit=history)
    await db.commit()

    return {
        "redone": True,
        "command_id": cmd.id,
        "command_type": cmd.command_type,
        "entity_id": cmd.entity_id,
        "sequence": cmd.sequence,
        "current_version_id": version_id,
        "description": f"Redo: {cmd.description}",
    }


@commands_router.get("/{world_id}/commands")
async def get_world_commands(
    world_id: str,
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth_context),
) -> dict:
    """Retrieve persistent edit command history for this world (T-6.7).

    Guarantees strict per-world isolation: only commands recorded for world_id
    are returned, and reload preserves undo/redo status.
    """
    w = await db.get(World, world_id)
    if w is None:
        raise HTTPException(404, "World not found")
    enforce_project_isolation(w, auth)

    res = await db.execute(
        select(WorldEditCommand)
        .where(WorldEditCommand.world_id == world_id)
        .order_by(WorldEditCommand.sequence.asc())
    )
    cmds = res.scalars().all()

    can_undo = any(not c.undone for c in cmds)
    can_redo = any(c.undone for c in cmds)

    return {
        "world_id": world_id,
        "can_undo": can_undo,
        "can_redo": can_redo,
        "commands": [
            {
                "id": c.id,
                "command_type": c.command_type,
                "entity_id": c.entity_id,
                "description": c.description,
                "undone": c.undone,
                "sequence": c.sequence,
                "created_at": c.created_at.isoformat() if c.created_at else None,
                "undone_at": c.undone_at.isoformat() if c.undone_at else None,
            }
            for c in cmds
        ],
    }
