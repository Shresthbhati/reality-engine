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
from world_ir.validation import _up_axis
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
# Entity.transform. Exporters place a mesh or point payload (data_uri) where it is stored, so its bounds move only
# together with a new copy of the payload.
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


def _put(worldir: WorldIR, ent: Entity, old: Geometry, lo: list, hi: list, **changes) -> None:
    """Point `ent` at a new copy of `old` with these bounds. `old` stays as it was, so undo gets its box back."""
    new = replace(old, id=f"{old.id.split('~')[0]}~{uuid4().hex[:6]}", bounds_min=Vector3(*(_num(v) for v in lo)),
                  bounds_max=Vector3(*(_num(v) for v in hi)), **changes)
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


# A wall, room, door or window is described by more than its box: these move as one rigid body, payloads included.
_ARCH = {EntityType.ROOM, EntityType.CORRIDOR, EntityType.WALL, EntityType.DOOR, EntityType.WINDOW, EntityType.OPENING}
_OPENINGS = {EntityType.DOOR, EntityType.WINDOW, EntityType.OPENING}


def _dot(a, b) -> float:
    return sum(x * y for x, y in zip(a, b))


class _Rigid:
    """Turn by `turn` radians about the up vector through `pivot`, then shift by `delta`."""

    def __init__(self, up: list, turn: float, pivot: list, delta: list):
        self.up, self.turn, self.pivot, self.delta = up, turn, pivot, delta

    def vector(self, v, turn: float | None = None) -> list:
        angle = self.turn if turn is None else turn
        c, s, u = math.cos(angle), math.sin(angle), self.up
        cross = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
        along = _dot(u, v) * (1 - c)
        return [v[i] * c + cross[i] * s + u[i] * along for i in range(3)]

    def point(self, p) -> list:
        turned = self.vector([float(p[i]) - self.pivot[i] for i in range(3)])
        return [_num(self.pivot[i] + turned[i] + self.delta[i]) for i in range(3)]


def _up_vector(worldir: WorldIR, ent: Entity) -> list:
    """The up the entity's own plan or slab was measured in, else the world's."""
    cp = ent.custom_properties or {}
    own = (cp.get("wall_slab") or {}).get("up") or (cp.get("footprint_basis") or {}).get("up")
    if not own:
        axis, sign = _up(worldir)
        return [sign if i == axis else 0.0 for i in range(3)]
    length = math.sqrt(_dot(own, own)) or 1.0
    return [float(v) / length for v in own]


def _moved_properties(cp: dict, move: _Rigid) -> dict:
    """`cp` with every coordinate in it moved. Sizes, areas and offsets along a wall stay as they were."""
    cp = dict(cp)
    basis = cp.get("footprint_basis") or {}
    e1, e2 = basis.get("e1") or [1.0, 0.0, 0.0], basis.get("e2") or [0.0, 1.0, 0.0]  # the floor plan's defaults

    def plan(q):
        p = move.point([float(q[0]) * e1[i] + float(q[1]) * e2[i] for i in range(3)])
        return [round(_dot(p, e1), 5), round(_dot(p, e2), 5)]

    def xyz(p):
        return [round(v, 5) for v in move.point(p)]

    def vec(v):
        return [round(x, 6) for x in move.vector(v)]

    for key in ("footprint_polygon_m", "floor_polygon_2d", "boundary_polygon_2d", "footprint"):
        if isinstance(cp.get(key), list):
            cp[key] = [plan(q) for q in cp[key]]
    if cp.get("footprint_polygon_xyz_m"):
        cp["footprint_polygon_xyz_m"] = [xyz(p) for p in cp["footprint_polygon_xyz_m"]]
    if cp.get("ceiling_layers"):
        cp["ceiling_layers"] = [
            {**layer, **({"polygon_m": [plan(q) for q in layer["polygon_m"]]} if layer.get("polygon_m") else {}),
             **({"polygon_xyz_m": [xyz(p) for p in layer["polygon_xyz_m"]]} if layer.get("polygon_xyz_m") else {})}
            for layer in cp["ceiling_layers"]]
    if cp.get("plan_obb_centre_m"):
        cp["plan_obb_centre_m"] = plan(cp["plan_obb_centre_m"])
    turn = move.turn * (1.0 if _dot(move.vector(e1, math.pi / 2), e2) >= 0 else -1.0)
    for key, value in (("plan_obb_angle_deg", math.degrees(turn)), ("plan_obb_angle_rad", turn)):
        if cp.get(key) is not None:
            cp[key] = cp[key] + value
    if cp.get("floor_height_m") is not None:
        cp["floor_height_m"] = round(cp["floor_height_m"] + _dot(move.delta, move.up), 5)
    if isinstance(cp.get("position"), list) and len(cp["position"]) == 3:
        cp["position"] = xyz(cp["position"])
    if cp.get("bounds_min") and cp.get("bounds_max") and len(cp["bounds_min"]) == 3:
        ends = [move.point([(cp["bounds_max"] if n >> i & 1 else cp["bounds_min"])[i] for i in range(3)])
                for n in range(8)]
        cp["bounds_min"], cp["bounds_max"] = ([round(f(p[i] for p in ends), 5) for i in range(3)] for f in (min, max))
    slab = cp.get("wall_slab")
    if isinstance(slab, dict):
        slab = dict(slab)
        for key in ("start_xyz_m", "end_xyz_m"):
            if slab.get(key):
                slab[key] = xyz(slab[key])
        for key in ("direction", "outward", "up"):
            if slab.get(key):
                slab[key] = vec(slab[key])
        if slab.get("arc"):
            arc = slab["arc"]
            slab["arc"] = {**arc, "center_xyz_m": xyz(arc["center_xyz_m"]), "e1": vec(arc["e1"]), "e2": vec(arc["e2"])}
        cp["wall_slab"] = slab
    return cp


def _move_payload(worldir: WorldIR, ent: Entity, g: Geometry, move: _Rigid) -> bool:
    """Write a moved COPY of the mesh or points behind `g`; the stored artifact is never changed. False if unreadable."""
    from world_ir.artifact_store import FileArtifactStore
    from world_ir.geometry_data import MeshData, PointCloudData

    store = FileArtifactStore(wss.worldstore_root() / "pipeline-artifacts")
    try:
        data = store.get(g.data_uri)
        try:
            shape = MeshData.from_bytes(data)
            field = "vertices"
        except ValueError:
            shape = PointCloudData.from_bytes(data)
            field = "points"
        points = tuple(tuple(move.point(p)) for p in getattr(shape, field))
        changes = {field: points}
        if getattr(shape, "normals", None) is not None:
            changes["normals"] = tuple(tuple(move.vector(n)) for n in shape.normals)
        uri, digest = store.put(replace(shape, **changes).to_bytes())
    except Exception:  # noqa: BLE001 -- unreadable or unknown payload: the caller says it was not moved
        return False
    _put(worldir, ent, g, [min(p[i] for p in points) for i in range(3)], [max(p[i] for p in points) for i in range(3)],
         data_uri=uri, data_hash=digest)
    return True


def _relocate(worldir: WorldIR, ent: Entity, move: _Rigid, warnings: list) -> None:
    """Apply `move` to everything that says where `ent` is (its transform is the caller's)."""
    props = dict(ent.custom_properties or {})
    halves = dict(props.get("unturned_half") or {})
    total = float(props.get("turned_rad") or 0.0) + move.turn
    for g in _boxes(worldir, ent):
        if g.data_uri:
            if ent.type not in _ARCH or not _move_payload(worldir, ent, g, move):
                warnings.append(f"{ent.id}: its stored mesh/points are not moved; exports and checks still show "
                                "it where it was")
            continue
        lo, hi = _corners(g)
        key = g.id.split("~")[0]
        half = halves.get(key) or [(y - x) / 2 for x, y in zip(lo, hi)]
        if move.turn:
            halves[key] = half
        centre = move.point([(x + y) / 2 for x, y in zip(lo, hi)])
        # the axis-aligned hull of the box as first recorded, turned by the total: turning again never makes it grow
        axes = [move.vector([float(i == j) for i in range(3)], total) for j in range(3)]
        reach = [sum(abs(axes[j][i]) * half[j] for j in range(3)) for i in range(3)]
        _put(worldir, ent, g, [c - r for c, r in zip(centre, reach)], [c + r for c, r in zip(centre, reach)])
    if halves:
        props["unturned_half"], props["turned_rad"] = halves, total
    if ent.type in _ARCH:
        props = _moved_properties(props, move)
    ent.custom_properties = props


def _links(worldir: WorldIR, a: Entity, b: Entity) -> bool:
    return any(r.target_id == b.id for r in a.relationships) or any(r.target_id == a.id for r in b.relationships)


def _hosted(worldir: WorldIR, wall: Entity) -> list[Entity]:
    """The doors, windows and openings the records say this wall holds."""
    listed = {o.get("entity_id") for o in ((wall.custom_properties or {}).get("wall_slab") or {}).get("openings", [])}
    out = []
    for e in worldir.entities.values():
        cp = e.custom_properties or {}
        if e.type in _OPENINGS and (e.id in listed or (cp.get("in_wall") or {}).get("wall_id") == wall.id
                                    or cp.get("host_wall_id") == wall.id or _links(worldir, e, wall)):
            out.append(e)
    return out


def _walls_of(worldir: WorldIR, room: Entity) -> list[Entity]:
    out = []
    for e in worldir.entities.values():
        cp = e.custom_properties or {}
        if e.type == EntityType.WALL and (cp.get("room_id") == room.id or room.id in (cp.get("bounded_room_ids") or [])
                                          or _links(worldir, e, room)):
            out.append(e)
    return out


def _replace_boxes(worldir: WorldIR, ent: Entity, old_position: dict | None, old_yaw: float) -> tuple[dict, list]:
    """Bring everything stored about where `ent` is to its new position and yaw. Returns (the other entities
    changed with it, as they were before; warnings)."""
    item = _catalogue_item(ent)
    pos = (ent.transform or {}).get("position")
    boxes = _boxes(worldir, ent)
    if item is not None and pos:  # rebuilt from its own size, so turning never makes it grow
        for g in boxes:
            _put(worldir, ent, g, *_item_box(worldir, item.dimensions, pos,
                                             float(ent.custom_properties.get("yaw_rad") or 0.0)))
        return {}, []
    was = [old_position.get(a, 0.0) for a in "xyz"] if old_position else None
    # a scanned or built thing is positioned by its centre
    pivot = [(lo + hi) / 2 for lo, hi in zip(*_union([_corners(g) for g in boxes]))] if boxes else was
    if pivot is None:
        return {}, []
    delta = [0.0, 0.0, 0.0]
    if pos != old_position:
        delta = [pos[a] - w for a, w in zip("xyz", was or pivot)]
    turn = float((ent.custom_properties or {}).get("yaw_rad") or 0.0) - old_yaw
    if not turn and not any(delta):
        return {}, []
    move = _Rigid(_up_vector(worldir, ent), turn, pivot, delta)
    warnings: list = []
    carried: dict = {}
    others = _hosted(worldir, ent) if ent.type == EntityType.WALL else []
    for other in others:
        carried[other.id] = copy.deepcopy(other.to_dict())
        at = (other.transform or {}).get("position")
        if at:
            other.transform = {**other.transform, "position": dict(zip("xyz", move.point([at[a] for a in "xyz"])))}
        if turn:
            _set_yaw(other, float((other.custom_properties or {}).get("yaw_rad") or 0.0) + turn)
        _relocate(worldir, other, move, warnings)
    _relocate(worldir, ent, move, warnings)
    if ent.type in (EntityType.ROOM, EntityType.CORRIDOR) and _walls_of(worldir, ent):
        warnings.append("the room moved but its walls, floor and ceiling did not; they may no longer meet")
    if ent.type == EntityType.WALL and any(
            e.type in (EntityType.ROOM, EntityType.CORRIDOR) and ent in _walls_of(worldir, e)
            for e in worldir.entities.values()):
        warnings.append("the wall moved but its room's outline did not; they may no longer meet")
    return carried, warnings


def _create_ceiling_fan(worldir: WorldIR, entity_id: str, params: dict) -> Entity:
    """A user-placed ceiling fan (labelled user-specified). Only what the user gave is sized."""
    from engine.pipeline.single_image_fixtures import (
        BladeObservation,
        CylinderPart,
        RodPart,
        build_ceiling_fan,
    )

    def size(key):
        if params.get(key) is None:
            return None
        value = _num(params[key])
        if value <= 0:
            raise HTTPException(422, f"'{key}' must be positive")
        return value

    at = _position(params.get("position"))
    axis, sign = _up(worldir)
    down = tuple(-float(sign) if i == axis else 0.0 for i in range(3))
    count = params.get("blade_count", 0)
    if not isinstance(count, int) or not 0 <= count <= 12:
        raise HTTPException(422, "'blade_count' must be a whole number from 0 to 12")
    build = build_ceiling_fan(
        entity_id, axis_point=tuple(at[k] for k in "xyz"), axis=down, source="user",
        rod=RodPart(size("rod_length"), size("rod_radius")) if params.get("rod_length") is not None else None,
        motor=CylinderPart(size("motor_radius"), size("motor_height")),
        hub=CylinderPart(size("hub_radius"), size("hub_height")),
        blades=[BladeObservation(2 * math.pi * i / count, size("blade_length"), size("blade_width"))
                for i in range(count)])
    if any(e.id in worldir.entities for e in build.entities):
        raise HTTPException(409, "a part of this fan already exists")
    build.add_to(worldir)
    return build.entities[0]


def apply_command(worldir: WorldIR, cmd_type: str, entity_id: str, params: dict) -> dict:
    """Apply one edit to `worldir` in memory and return what undo needs. The only implementation of the edits:
    the command route, redo and the assistant's propose/confirm all call it."""
    ent = worldir.entities.get(entity_id)
    carried: dict = {}  # other entities this edit changes, as they were
    warnings: list = []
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
    old_yaw = float((ent.custom_properties or {}).get("yaw_rad") or 0.0) if ent is not None else 0.0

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
        carried, warnings = _replace_boxes(worldir, ent, old_position, old_yaw)

    elif cmd_type == "rotate":
        _set_yaw(ent, _yaw(params))
        carried, warnings = _replace_boxes(worldir, ent, old_position, old_yaw)

    elif cmd_type == "transform":
        turns = any(k in params for k in ("rotation", "yaw_rad", "yaw_deg"))
        if "position" not in params and not turns:
            raise HTTPException(422, "transform requires 'position' or a rotation")
        if "position" in params:
            ent.transform = {**(ent.transform or {}), "position": _position(params["position"])}
        if turns:
            _set_yaw(ent, _yaw(params))
        carried, warnings = _replace_boxes(worldir, ent, old_position, old_yaw)

    elif cmd_type == "delete":
        if (ent.custom_properties or {}).get("entity_class") == "electrical.fan":   # its parts go with it
            inverse["carried"] = {i: worldir.entities.pop(i).to_dict() for i in ent.component_ids if i in worldir.entities}
        del worldir.entities[entity_id]
        return inverse

    elif cmd_type == "create" and params.get("assembly") == "ceiling_fan":
        ent = _create_ceiling_fan(worldir, entity_id, params)
        return {**inverse, "created_ids": list(ent.component_ids), "carried": {}, "warnings": warnings}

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
        ent.custom_properties.pop("unturned_half", None)
        ent.custom_properties.pop("turned_rad", None)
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
    return {**inverse, "carried": carried, "warnings": warnings}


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
        "warnings": inverse_params.get("warnings", []),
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
        made = [worldir.entities.pop(i, None) for i in [*inv.get("created_ids", []), cmd.entity_id]]
        for ent in filter(None, made):
            for gid in ent.geometry_ids:
                worldir.geometries.pop(gid, None)
            for mid in ent.material_ids:
                worldir.materials.pop(mid, None)
    elif inv.get("entity"):
        made = wss.load_worldir_from_store(w, cmd.version_id_after)
        for eid, old in [(cmd.entity_id, inv["entity"]), *(inv.get("carried") or {}).items()]:
            ent = worldir.entities.get(eid)
            if ent is None and cmd_type != "delete":
                raise HTTPException(409, "that object was removed from the world since the edit; nothing was undone")
            new = made.entities.get(eid) if made else None
            if ent is not None and new is not None:
                old = _unedit(ent.to_dict(), old, new.to_dict())
            worldir.entities[eid] = Entity.from_dict(old)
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
