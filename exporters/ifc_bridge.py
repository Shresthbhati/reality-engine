"""WorldIR -> IFC bridge (P8-03: "WorldIR -> IFC via IfcOpenShell
(adapter, license recorded); do not rebuild BIM from scratch").

Uses the REAL ifcopenshell 0.8.x API: a proper IFC4 project (IfcProject
-> IfcSite -> IfcBuilding -> IfcBuildingStorey spatial hierarchy) and
one semantic IFC class per WorldIR architectural entity -- IfcWall,
IfcSlab (floor/ceiling), IfcColumn, IfcBeam, IfcDoor, IfcWindow,
IfcOpeningElement, IfcRoof, IfcBuildingElementProxy for anything else
with bounds. Each element gets real IfcExtrudedAreaSolid geometry from
its measured bounds_min/bounds_max (the same AABB every other exporter
consumes) and a Name carrying "<worldir_id> <name>" so the reverse path
(IFC -> WorldIR, later) can trace elements back to their evidence.

Units: the file declares metres, square metres and cubic metres, and every number is written in them.
Import converts from whatever length unit a file declares.

Openings and Voiding (Epic E04-2):
  - Doors, windows, and opening elements hosted by an IfcWall are carved
    using negative boolean voids via IfcOpeningElement + IfcRelVoidsElement.
  - Doors and windows filling the opening are connected to their opening
    via IfcRelFillsElement.
  - Clashes between solid host walls and embedded doors/windows are
    completely eliminated in BIM/IFC tools.

Honesty rules:

  - Entities without real bounds are skipped and REPORTED in the
    returned report, never invented.
  - A world with no exportable entities at all raises IFCBridgeError
    -- an empty BIM file would look like success while meaning nothing.
  - If ifcopenshell is not installed, importing this module raises
    ImportError with instructions; nothing degrades to fake output.
  - DETERMINISTIC: ifcopenshell normally mints random (uuid4) GlobalIds
    and stamps the header with the wall-clock time; this bridge
    overrides every GlobalId with a uuid5 derived from the WorldIR id +
    element identity and pins the header time_stamp to the epoch, so
    the same world -> byte-identical IFC (matching the determinism
    contract of the other exporters).

License: ifcopenshell is LGPL-3.0; recorded per the ledger's
LICENSES.yaml convention (see the ledger sync in this change).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Dict, Tuple, cast

from exporters.floorplan import _arc_pieces
from provenance import Provenance
from world_ir.schema_v1 import (
    Entity,
    EntityType,
    Geometry,
    GeometryType,
    Relationship,
    RelationshipKind,
    Vector3,
)
from world_ir.world_v1 import WorldIR

#: WorldIR EntityType -> IFC4 element class. Everything not listed
#: exports as IfcBuildingElementProxy (the honest IFC answer for "a
#: real element whose BIM class is unknown").
_ENTITY_IFC_CLASS = {
    EntityType.WALL.value: "IfcWall",
    EntityType.FLOOR.value: "IfcSlab",
    EntityType.CEILING.value: "IfcSlab",
    EntityType.ROOF.value: "IfcRoof",
    EntityType.COLUMN.value: "IfcColumn",
    EntityType.BEAM.value: "IfcBeam",
    EntityType.DOOR.value: "IfcDoor",
    EntityType.WINDOW.value: "IfcWindow",
    EntityType.OPENING.value: "IfcOpeningElement",
    EntityType.STAIRS.value: "IfcStair",
    EntityType.BUILDING.value: "IfcBuilding",
    EntityType.ROOM.value: "IfcSpace",
    EntityType.FURNITURE.value: "IfcFurnishingElement",
    EntityType.STOREY.value: "IfcBuildingStorey",
    EntityType.LEVEL.value: "IfcBuildingStorey",
    EntityType.CORRIDOR.value: "IfcSpace",
}

#: Where IFC2X3 names an occurrence differently (or only generically) than IFC4.
_IFC2X3_CLASS = {
    "IfcOutlet": "IfcFlowTerminal",
    "IfcLightFixture": "IfcFlowTerminal",
    "IfcSanitaryTerminal": "IfcFlowTerminal",
    "IfcSwitchingDevice": "IfcFlowController",
    "IfcElectricDistributionBoard": "IfcElectricDistributionPoint",
    "IfcFan": "IfcFlowMovingDevice",
}

_IMPORT_ERROR_MESSAGE = (
    "ifcopenshell is required for the IFC bridge "
    "(pip install ifcopenshell, LGPL-3.0); refusing to fake BIM output"
)


#: Pinned IFC header time_stamp. ifcopenshell stamps the wall-clock
#: time at file creation, which would break the repo's determinism
#: contract (same world -> byte-identical export); the epoch is a
#: fixed, honest "no authoring-time information" value.
_FIXED_HEADER_TIMESTAMP = "1970-01-01T00:00:00"

#: Written into IfcProject.Description. Earlier exports lack it: they declared millimetres but held metre numbers.
_METRE_MARKER = "ifc_length_unit=metre"


class IFCBridgeError(ValueError):
    pass


def _deterministic_guid(seed: str) -> str:
    """A valid 22-char IFC GlobalId derived deterministically from
    `seed` (uuid5 -> ifcopenshell's base64 compression). Same seed ->
    same GUID, forever; distinct seeds -> distinct GUIDs with the same
    collision resistance as uuid4."""
    import uuid

    import ifcopenshell.guid

    digest = uuid.uuid5(uuid.NAMESPACE_URL, f"reality-engine://ifc/{seed}").hex
    return ifcopenshell.guid.compress(digest)


def _normalize_unit_order(model) -> None:
    """Sort the project's IfcUnitAssignment.Units deterministically.

    ifcopenshell's unit.assign_unit collects units in a Python `set`
    of entity instances whose iteration order is id-hash based, i.e.
    it varies between processes; serializing that list as-is breaks
    byte determinism. Sorting by (class, UnitType, Name) gives a
    stable, schema-meaningful order."""
    for project in model.by_type("IfcProject"):
        assignment = project.UnitsInContext
        if assignment is None:
            continue
        units = sorted(
            assignment.Units,
            key=lambda u: (
                u.is_a(),
                str(getattr(u, "UnitType", "")),
                str(getattr(u, "Name", "")),
            ),
        )
        assignment.Units = units


def _reassign_relationship_guids(model, world_id: str) -> None:
    """Give every relationship object (IfcRelAggregates from
    root.create_entity, IfcRelContainedInSpatialStructure from
    spatial.assign_container, IfcRelVoidsElement and IfcRelFillsElement
    from feature operations) a deterministic GlobalId. These are
    created implicitly by the API with random GUIDs; their seeds use
    the (already deterministic) GlobalIds of the objects they relate,
    so the assignment order and values are stable."""
    # Deterministic GUIDs for all property sets
    for pset in sorted(model.by_type("IfcPropertySet"), key=lambda p: (str(getattr(p, "Name", "")), p.id())):
        pset.GlobalId = _deterministic_guid(f"{world_id}/pset/{pset.Name}/{pset.id()}")

    rels = (
        list(model.by_type("IfcRelAggregates"))
        + list(model.by_type("IfcRelContainedInSpatialStructure"))
        + list(model.by_type("IfcRelVoidsElement"))
        + list(model.by_type("IfcRelFillsElement"))
        + list(model.by_type("IfcRelDefinesByProperties"))
    )

    def _key(rel):
        relating = (
            getattr(rel, "RelatingObject", None)
            or getattr(rel, "RelatingStructure", None)
            or getattr(rel, "RelatingBuildingElement", None)
            or getattr(rel, "RelatingOpeningElement", None)
            or getattr(rel, "RelatingPropertyDefinition", None)
        )
        related = (
            getattr(rel, "RelatedObjects", None)
            or getattr(rel, "RelatedElements", None)
            or getattr(rel, "RelatedOpeningElement", None)
            or getattr(rel, "RelatedBuildingElement", None)
            or ()
        )
        if not isinstance(related, (list, tuple, set)) and related is not None:
            related = (related,)
        relating_id = relating.GlobalId if relating else ""
        related_ids = tuple(sorted(o.GlobalId for o in related if o is not None))
        return (rel.is_a(), relating_id, related_ids)

    for rel in sorted(rels, key=_key):
        cls, relating, related = _key(rel)
        rel_str = "+".join(related)
        rel.GlobalId = _deterministic_guid(
            f"{world_id}/rel/{cls}/{relating}/{rel_str}")
        if getattr(rel, "RelatedObjects", None):
            rel.RelatedObjects = sorted(
                rel.RelatedObjects, key=lambda o: o.GlobalId)
        elif getattr(rel, "RelatedElements", None):
            rel.RelatedElements = sorted(
                rel.RelatedElements, key=lambda o: o.GlobalId)


def _bounds_extent(geom) -> Tuple[float, float, float] | None:
    """Real AABB extent (dx, dy, dz) from measured bounds, or None."""
    if geom.bounds_min is None or geom.bounds_max is None:
        return None
    dx = geom.bounds_max.x - geom.bounds_min.x
    dy = geom.bounds_max.y - geom.bounds_min.y
    dz = geom.bounds_max.z - geom.bounds_min.z
    if dx <= 0 or dy <= 0 or dz <= 0:
        # Degenerate bounds: floor at 1 cm like the other exporters so
        # a zero-thickness plane still produces a usable solid.
        return (max(dx, 0.01), max(dy, 0.01), max(dz, 0.01))
    return (dx, dy, dz)


def _get_primary_geom(world, entity: Entity) -> Geometry | None:
    """Return the first geometry with valid bounds attached to the entity."""
    for gid in entity.geometry_ids:
        g = world.geometries.get(gid)
        if g is not None and g.bounds_min is not None and g.bounds_max is not None:
            return g
    return None


def _find_host_wall_id(world, entity: Entity, wall_ids: Sequence[str]) -> str | None:
    """Find the host wall entity ID for a door, window, or opening."""
    # 1. in_wall custom property
    in_wall = entity.custom_properties.get("in_wall")
    if isinstance(in_wall, dict) and in_wall.get("wall_id") in wall_ids:
        return in_wall["wall_id"]

    # 2. explicit relationships (PART_OF or ATTACHED_TO)
    for rel in entity.relationships:
        if rel.target_id in wall_ids and rel.kind in (RelationshipKind.PART_OF, RelationshipKind.ATTACHED_TO):
            return rel.target_id

    # 3. wall slab openings list or CONTAINS relationship on candidate walls
    for wid in wall_ids:
        wall = world.entities.get(wid)
        if not wall:
            continue
        ws = wall.custom_properties.get("wall_slab")
        if isinstance(ws, dict):
            for op in ws.get("openings", []):
                if isinstance(op, dict) and op.get("entity_id") == entity.id:
                    return wid
        for rel in wall.relationships:
            if rel.target_id == entity.id and rel.kind == RelationshipKind.CONTAINS:
                return wid

    # 4. spatial bounding box overlap check (within 15 cm tolerance)
    e_geom = _get_primary_geom(world, entity)
    if e_geom and e_geom.bounds_min and e_geom.bounds_max:
        eb_min, eb_max = e_geom.bounds_min, e_geom.bounds_max
        best_wall = None
        min_dist = float("inf")
        for wid in wall_ids:
            w_geom = _get_primary_geom(world, world.entities[wid])
            if not w_geom or not w_geom.bounds_min or not w_geom.bounds_max:
                continue
            wb_min, wb_max = w_geom.bounds_min, w_geom.bounds_max
            overlap_x = min(eb_max.x, wb_max.x) - max(eb_min.x, wb_min.x)
            overlap_y = min(eb_max.y, wb_max.y) - max(eb_min.y, wb_min.y)
            overlap_z = min(eb_max.z, wb_max.z) - max(eb_min.z, wb_min.z)
            if overlap_x >= -0.15 and overlap_y >= -0.15 and overlap_z >= -0.15:
                ec = ((eb_min.x + eb_max.x) / 2, (eb_min.y + eb_max.y) / 2, (eb_min.z + eb_max.z) / 2)
                wc = ((wb_min.x + wb_max.x) / 2, (wb_min.y + wb_max.y) / 2, (wb_min.z + wb_max.z) / 2)
                d = sum((a - b) ** 2 for a, b in zip(ec, wc))
                if d < min_dist:
                    min_dist = d
                    best_wall = wid
        if best_wall is not None:
            return best_wall

    return None


def _get_storey_elevation(world: WorldIR, entity: Entity, up: tuple) -> float:
    """Extract measured elevation for a storey entity."""
    cp = getattr(entity, "custom_properties", None) or {}
    for key in ("floor_elevation_m", "elevation_m", "floor_height_m", "elevation", "height_m"):
        val = cp.get(key)
        if val is not None:
            try:
                return float(val)
            except (ValueError, TypeError):
                pass
    geom = _get_primary_geom(world, entity)
    if geom and geom.bounds_min is not None:
        return _heights(geom, up)[0]
    return 0.0


def _resolve_target_storey(
    world: WorldIR,
    entity: Entity,
    storeys_by_id: dict[str, tuple[Any, float]],
    default_storey: Any,
) -> Any:
    """Find the matching IfcBuildingStorey for an entity."""
    # 1. Direct relationship to storey
    for rel in getattr(entity, "relationships", ()):
        if rel.target_id in storeys_by_id and rel.kind in (
            RelationshipKind.PART_OF,
            RelationshipKind.INSIDE,
            RelationshipKind.ATTACHED_TO,
            "part_of",
            "inside",
        ):
            return storeys_by_id[rel.target_id][0]

    # 2. Parent ID is a storey
    parent_id = getattr(entity, "parent_id", None)
    if parent_id and parent_id in storeys_by_id:
        return storeys_by_id[parent_id][0]

    # 3. custom_properties["storey_id"]
    cp = getattr(entity, "custom_properties", None) or {}
    s_id = cp.get("storey_id")
    if s_id and s_id in storeys_by_id:
        return storeys_by_id[s_id][0]

    # 4. Indirect through a parent room
    for rel in getattr(entity, "relationships", ()):
        if rel.kind in (RelationshipKind.INSIDE, RelationshipKind.PART_OF, "inside", "part_of"):
            target_ent = world.entities.get(rel.target_id)
            if target_ent and target_ent.type == EntityType.ROOM:
                for r_rel in getattr(target_ent, "relationships", ()):
                    if r_rel.target_id in storeys_by_id:
                        return storeys_by_id[r_rel.target_id][0]
                room_s_id = (getattr(target_ent, "custom_properties", None) or {}).get("storey_id")
                if room_s_id and room_s_id in storeys_by_id:
                    return storeys_by_id[room_s_id][0]

    # 5. By elevation matching if multiple storeys exist
    real_storeys = {k: v for k, v in storeys_by_id.items() if k != "_default"}
    if len(real_storeys) > 1:
        geom = _get_primary_geom(world, entity)
        if geom and geom.bounds_min is not None:
            z = _heights(geom, _declared_up(world))[0]
            candidate = None
            cand_elev = -float("inf")
            for _sid, (s_elem, elev) in real_storeys.items():
                if elev <= z + 0.15 and elev >= cand_elev:
                    cand_elev = elev
                    candidate = s_elem
            if candidate is not None:
                return candidate

    return default_storey


def _declared_up(world: WorldIR) -> tuple[float, ...]:
    """The world's up as a unit vector, tilted or not; z (the IFC axis) when the world does not say."""
    cf = world.metadata.get("compiled_from") if isinstance(world.metadata, dict) else None
    up = cf.get("up") if isinstance(cf, dict) else None
    norm = math.hypot(*up) if isinstance(up, (list, tuple)) and len(up) == 3 else 0.0
    return tuple(float(v) / norm for v in cast("list", up)) if norm else (0.0, 0.0, 1.0)


def _heights(geom: Geometry, up: tuple) -> tuple[float, float]:
    """Lowest and highest point of the bounds, measured along up."""
    ends = [(u * getattr(geom.bounds_min, a), u * getattr(geom.bounds_max, a)) for u, a in zip(up, "xyz")]
    return sum(map(min, ends)), sum(map(max, ends))


def _level_axis(up) -> tuple[float, ...]:
    """A unit vector across up: world x, or y when up runs along x."""
    seed = (0.0, 1.0, 0.0) if abs(up[0]) > 0.9 else (1.0, 0.0, 0.0)
    dot = sum(a * b for a, b in zip(seed, up))
    v = [a - dot * b for a, b in zip(seed, up)]
    norm = math.hypot(*v)
    return tuple(a / norm for a in v)


def _cross(a, b) -> tuple[float, ...]:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _make_vertical(builder, points: list, up: tuple, base: float, height: float):
    """Extrude the outline of ``points`` (any height) along up, from ``base`` to ``base + height`` measured on up."""
    ex = _level_axis(up)
    ey = _cross(up, ex)
    pts = [(float(sum(c * e for c, e in zip(p, ex))), float(sum(c * e for c, e in zip(p, ey)))) for p in points]
    return builder.extrude(builder.profile(builder.polyline(pts, closed=True)), magnitude=float(height),
                           position=tuple(float(base * u) for u in up), position_z_axis=tuple(float(u) for u in up),
                           position_x_axis=ex, extrusion_vector=(0.0, 0.0, 1.0))


def _straight_slab(slab: Any, up: tuple) -> tuple | None:
    """(start, direction, outward, up, length, height, thickness) of a straight wall_slab that states them all."""
    if not isinstance(slab, dict) or slab.get("arc"):
        return None
    start, end, out = slab.get("start_xyz_m"), slab.get("end_xyz_m"), slab.get("outward")
    thickness, height = slab.get("thickness_m"), slab.get("height_m")
    if not (start and out and thickness and height and (end or (slab.get("direction") and slab.get("length_m")))):
        return None
    d = slab.get("direction") or [e - s for s, e in zip(cast("list", start), cast("list", end))]
    norm = math.hypot(*d)
    if not norm:
        return None
    length = float(slab.get("length_m") or math.dist(cast("list", start), cast("list", end)))
    return (start, [v / norm for v in d], out, slab.get("up") or up, length, float(height), float(thickness))


def _make_prism(builder, line: tuple, s0: float, s1: float, t0: float, t1: float, z0: float, z1: float):
    """Box standing on a wall line: s along it, t from it towards outward, z along up. Any up axis, any turn."""
    start, d, out, up = line[:4]
    normal = _cross(up, d)
    side = 1.0 if sum(a * b for a, b in zip(normal, out)) >= 0 else -1.0
    corners = [[p + s * a + side * t * n for p, a, n in zip(start, d, normal)]
               for s, t in ((s0, t0), (s1, t0), (s1, t1), (s0, t1))]
    return _make_vertical(builder, corners, up, sum(p * u for p, u in zip(start, up)) + z0, z1 - z0)


def _make_box_cut(builder, wall_geom: Geometry, lo: tuple, hi: tuple, up: tuple):
    """Cut the opening box ``lo``..``hi`` clean through the thickness of a wall known only by its bounds."""
    w_lo, w_hi = ([getattr(v, a) for a in "xyz"] for v in (wall_geom.bounds_min, wall_geom.bounds_max))
    size = [max(h - l, 0.05) for l, h in zip(lo, hi)]
    up_i = max(range(3), key=lambda i: abs(up[i]))
    a, b = (i for i in range(3) if i != up_i)
    along, thin = (a, b) if w_hi[a] - w_lo[a] >= w_hi[b] - w_lo[b] else (b, a)
    pos, dims = [0.0] * 3, [0.0] * 3
    pos[along], dims[along] = lo[along], min(size[along], w_hi[along] - w_lo[along])
    pos[thin], dims[thin] = w_lo[thin] - 0.02, max(w_hi[thin] - w_lo[thin] + 0.04, size[thin])
    pos[up_i] = max(w_lo[up_i], lo[up_i])
    dims[up_i] = min(size[up_i], w_hi[up_i] - w_lo[up_i])
    profile = builder.rectangle(size=(dims[0], dims[1]), position=(pos[0], pos[1]))
    return builder.extrude(profile, magnitude=dims[2], position=(0.0, 0.0, pos[2]))


def _make_opening_solid(builder, wall_geom: Geometry, opening_geom: Geometry, up: tuple = (0.0, 0.0, 1.0)):
    """Construct an extruded solid for an opening cutting completely through wall thickness."""
    lo, hi = ([getattr(v, a) for a in "xyz"] for v in (opening_geom.bounds_min, opening_geom.bounds_max))
    return _make_box_cut(builder, wall_geom, tuple(lo), tuple(hi), up)


def _make_slab_opening_solid(builder, ws: dict, op: dict, wall_geom: Geometry, up: tuple = (0.0, 0.0, 1.0)):
    """Construct an opening cutout solid from wall_slab parameters and in-wall opening rect."""
    offset = float(op.get("offset_m", 0.0))
    sill = float(op.get("sill_m", 0.0))
    width = float(op.get("width_m", 0.9))
    height = float(op.get("height_m", 2.1))

    if ws.get("arc"):
        return _make_arc_solid(builder, ws, offset, offset + width, sill, sill + height, pad=0.02)

    line = _straight_slab(ws, up)
    if line:
        rise = min(float((op.get("head") or {}).get("rise_m") or 0.0), line[5] - sill - height)
        if rise > 0:
            return _make_arched_void(builder, line, offset, sill, width, height, rise)
        return _make_prism(builder, line, offset, offset + width, -0.02, line[6] + 0.02, sill, sill + height)

    start, d, u = ws.get("start_xyz_m"), ws.get("direction"), ws.get("up")
    if start and d and u:
        p0 = [s + offset * a + sill * b for s, a, b in zip(start, d, u)]
        p1 = [p + width * a + height * b for p, a, b in zip(p0, d, u)]
        return _make_box_cut(builder, wall_geom, tuple(map(min, p0, p1)), tuple(map(max, p0, p1)), u)
    return _make_opening_solid(builder, wall_geom, wall_geom, up)


def _make_arched_void(builder, line: tuple, offset: float, sill: float, width: float, height: float, rise: float):
    """The opening rectangle topped by a circular segment (``rise`` at mid-width), extruded through the wall."""
    start, d, out, up = line[:4]
    half, top = width / 2.0, sill + height
    radius = (half * half + rise * rise) / (2.0 * rise)
    xs = [half - width * i / 24.0 for i in range(25)]
    outline = [(offset, sill), (offset + width, sill)] + [
        (offset + half + x, top + rise - radius + math.sqrt(max(radius * radius - x * x, 0.0))) for x in xs]
    z = _cross(d, up)                                   # with x along d, the profile's y is then up
    t0 = -0.02 if sum(a * b for a, b in zip(z, out)) >= 0 else -(line[6] + 0.02)
    return builder.extrude(builder.profile(builder.polyline(outline, closed=True)), magnitude=float(line[6] + 0.04),
                           position=tuple(float(p + t0 * a) for p, a in zip(start, z)),
                           position_z_axis=tuple(map(float, z)), position_x_axis=tuple(map(float, d)),
                           extrusion_vector=(0.0, 0.0, 1.0))


def _make_arc_solid(builder, ws: dict, s0: float, s1: float, z0: float, z1: float, pad: float = 0.0):
    """Extrusion of the plan ring of a curved wall between arc offsets ``s0``..``s1`` and heights ``z0``..``z1``, as
    short straight pieces; ``pad`` widens it radially so a cut goes clean through."""
    arc = ws["arc"]
    r, start, sweep = float(arc["radius_m"]), float(arc["start_angle_rad"]), float(arc["sweep_rad"])
    centre, e1, up = arc["center_xyz_m"], arc["e1"], ws["up"]
    length = r * abs(sweep)
    mid = start + sweep / 2.0
    radial = [math.cos(mid) * a + math.sin(mid) * b for a, b in zip(e1, arc["e2"])]
    side = 1.0 if sum(a * b for a, b in zip(ws["outward"], radial)) > 0 else -1.0    # thickness away from the centre?
    pts = _arc_pieces({**arc, "start_angle_rad": start + math.copysign(s0 / r, sweep),
                       "sweep_rad": math.copysign((min(s1, length) - s0) / r, sweep)})
    u = [sum((p - c) * e for p, c, e in zip(point, centre, e1)) for point in pts]
    v = [sum((p - c) * e for p, c, e in zip(point, centre, arc["e2"])) for point in pts]
    inner = [((r - side * pad) / r * x, (r - side * pad) / r * y) for x, y in zip(u, v)]
    far = r + side * (float(ws["thickness_m"]) + pad)
    outer = [(far / r * x, far / r * y) for x, y in zip(u, v)]
    profile = builder.profile(builder.polyline(inner + outer[::-1], closed=True))
    # local frame (e1, up x e1 = e2, up), so any up axis works
    return builder.extrude(profile, magnitude=float(z1 - z0),
                           position=tuple(float(c + z0 * n) for c, n in zip(centre, up)),
                           position_z_axis=tuple(float(x) for x in up), position_x_axis=tuple(float(x) for x in e1),
                           extrusion_vector=(0.0, 0.0, 1.0))


def _resolve_ifc_class(entity: Entity) -> str:
    entity_class = entity.custom_properties.get("entity_class", "")
    if isinstance(entity_class, str) and entity_class:
        ec = entity_class.lower()
        if ec == "electrical.switchboard":
            return "IfcElectricDistributionBoard"
        if ec == "electrical.fan":
            return "IfcFan"
        ec = ec.replace("electrical.switchboard.module.", "electrical.")
        if ec.startswith("electrical.socket") or ec.startswith("electrical.plug"):
            return "IfcOutlet"
        if ec.startswith("electrical.switch"):
            return "IfcSwitchingDevice"
        if ec.startswith("electrical.light"):
            return "IfcLightFixture"
        if ec.startswith("plumbing"):
            return "IfcSanitaryTerminal"
        if ec.startswith("furniture"):
            return "IfcFurnishingElement"
    t_val = entity.type.value if hasattr(entity.type, "value") else str(entity.type)
    if t_val in _ENTITY_IFC_CLASS:
        return _ENTITY_IFC_CLASS[t_val]

    # Map ontology paths (e.g. storage/almirah, doors/hinged_door, electrical/socket_outlet)
    path = t_val.lower().replace(".", "/")
    if path.startswith("storage") or path.startswith("furniture") or path.startswith("seating"):
        return "IfcFurnishingElement"
    if path.startswith("doors") or "/door" in path:
        return "IfcDoor"
    if path.startswith("windows") or "/window" in path:
        return "IfcWindow"
    if path.startswith("structure/wall") or "/wall" in path:
        return "IfcWall"
    if path.startswith("structure/floor") or "/floor" in path or path.startswith("structure/ceiling") or "/ceiling" in path:
        return "IfcSlab"
    if path.startswith("structure/column") or "/column" in path:
        return "IfcColumn"
    if path.startswith("structure/beam") or "/beam" in path:
        return "IfcBeam"
    if path.startswith("structure/stair") or "/stair" in path:
        return "IfcStair"
    if "socket" in path or "plug" in path:
        return "IfcOutlet"
    if "switchboard" in path or "distribution_board" in path:
        return "IfcElectricDistributionBoard"
    if "switch" in path:
        return "IfcSwitchingDevice"
    if "light" in path:
        return "IfcLightFixture"
    if any(k in path for k in ("tap", "basin", "wc", "sink", "toilet")):
        return "IfcSanitaryTerminal"

    return "IfcBuildingElementProxy"


def _plain_box(geometry, up: tuple) -> tuple | None:
    """(long side, short side, height) of an authored box or plane, the only bounds that ARE the element's size. The bounds of a
    mesh or of points are a hull (a turned wall's gives neither area nor thickness), and so is anything under a tilted up."""
    if geometry.type not in (GeometryType.BOX, GeometryType.PLANE) or geometry.data_uri or max(map(abs, up)) < 1.0 - 1e-6:
        return None
    ext = [getattr(geometry.bounds_max, a) - getattr(geometry.bounds_min, a) for a in "xyz"]
    if min(ext) <= 0:
        return None
    height = ext.pop(max(range(3), key=lambda i: abs(up[i])))
    return max(ext), min(ext), height


def _area_3d(points) -> float:
    """Area of a planar polygon at any tilt (Newell)."""
    n = [0.0, 0.0, 0.0]
    for p, q in zip(points, list(points[1:]) + [points[0]]):
        for i, c in enumerate(_cross(p, q)):
            n[i] += c
    return math.hypot(*n) / 2.0


def _wall_sizes(entity: Entity, box: tuple | None) -> tuple:
    """(side area, thickness); None where the world does not say."""
    props = entity.custom_properties
    slab = props.get("wall_slab") or {}
    if slab:
        length, height = slab.get("length_m"), slab.get("height_m")
        if not length and slab.get("start_xyz_m") and slab.get("end_xyz_m") and not slab.get("arc"):
            length = math.dist(slab["start_xyz_m"], slab["end_xyz_m"])
        area = length * height if length and height else None
        assumed = props.get("thickness_basis") == "default_unmeasured"
        return area, None if assumed else slab.get("thickness_m")
    thickness = None if props.get("thickness_basis") == "default_unmeasured" else props.get("thickness_m")
    if box and box[0] >= 4 * box[1]:  # ponytail: a squat bounds-only box may be a turned wall, so it states nothing
        return box[0] * box[2], thickness or box[1]
    return None, thickness


def _enrich_element_property_sets(ifc_api, model, element, world, entity: Entity, geometry: Geometry, up: tuple,
                                  ifc_class: str) -> None:
    """Enrich IFC element with buildingSMART standard property sets (Epic E10-1). `ifc_class` is the IFC4 meaning,
    which IFC2X3 may write under a more general class.

    An architect may rely on these: a property is written only when the world holds a value for it (or it follows from
    real geometry). The held-only ones it lacks are named in Pset_RealityEngine.UnknownProperties."""
    name = entity.name or entity.id
    props = entity.custom_properties
    box = _plain_box(geometry, up)
    unknown: list = []

    def held(prop: str, key: str, cast) -> dict:
        if props.get(key) is None:
            unknown.append(prop)
            return {}
        return {prop: cast(props[key])}

    def sized(**values) -> dict:
        return {k: float(round(v, 3)) for k, v in values.items() if v}

    def write(pset_name: str, values: dict) -> None:
        pset = ifc_api.run("pset.add_pset", model, product=element, name=pset_name)
        ifc_api.run("pset.edit_pset", model, pset=pset, properties={"Reference": name, **values})

    # vertical extent is right however the element is turned about up
    rise = None
    if max(map(abs, up)) > 1.0 - 1e-6:
        low, high = _heights(geometry, up)
        rise = high - low if high - low > 0.02 else None

    if ifc_class == "IfcWall":
        area, thickness = _wall_sizes(entity, box)
        write("Pset_WallCommon", {
            **held("LoadBearing", "load_bearing", bool), **held("IsExternal", "is_external", bool),
            **held("ExtendToStructure", "extend_to_structure", bool), **held("FireRating", "fire_rating", str),
            **sized(GrossSideArea=area, NominalThickness=thickness)})

    elif ifc_class == "IfcSpace":
        polygon = props.get("footprint_polygon_m")
        area = props.get("floor_area_m2")
        if not area and polygon:
            area = _area_3d([(p[0], p[1], 0.0) for p in polygon])
        if not area and box:
            area = box[0] * box[1]
        height = props.get("height_m") or rise
        write("Pset_SpaceCommon", {
            **held("IsExternal", "is_external", bool),
            # net_* come from room_solids; once it has run, an absent net value is unknown, not the gross one
            **sized(GrossFloorArea=area, Height=height,
                    NetFloorArea=props.get("net_floor_area_m2") if "deducted_element_ids" in props else area,
                    NetVolume=props.get("net_volume_m3"),
                    GrossVolume=props.get("gross_volume_m3") or (area * height if area and height else None))})

    elif ifc_class == "IfcDoor":
        write("Pset_DoorCommon", {
            **held("IsExternal", "is_external", bool), **held("FireRating", "fire_rating", str),
            **held("AcousticRating", "acoustic_rating", str), **held("SecurityRating", "security_rating", str)})

    elif ifc_class == "IfcWindow":
        opening = next((o for w in world.entities.values()
                        for o in (w.custom_properties.get("wall_slab") or {}).get("openings") or []
                        if o.get("entity_id") == entity.id), props)
        width, height = opening.get("width_m"), opening.get("height_m")
        area = width * height if width and height else box[0] * box[2] if box else None
        write("Pset_WindowCommon", {
            **held("IsExternal", "is_external", bool), **held("FireRating", "fire_rating", str),
            **held("AcousticRating", "acoustic_rating", str), **sized(GlazingArea=area)})

    elif ifc_class == "IfcSlab":
        slab = props.get("slab") or {}
        polygon = slab.get("polygon_xyz_m")
        area = props.get("floor_area_m2") or (_area_3d(polygon) if polygon and len(polygon) >= 3 else None)
        if not area and box:
            area = box[0] * box[1]
        thickness = None
        if props.get("thickness_basis") != "default_unmeasured":
            thickness = slab.get("thickness_m") or props.get("thickness_m") or (box[2] if box else None)
        write("Pset_SlabCommon", {
            **held("LoadBearing", "load_bearing", bool), **held("IsExternal", "is_external", bool),
            **sized(GrossArea=area, Thickness=thickness)})

    elif ifc_class in ("IfcColumn", "IfcBeam"):
        write(f"Pset_{ifc_class[3:]}Common", {
            **held("LoadBearing", "load_bearing", bool), **held("IsExternal", "is_external", bool)})

    elif ifc_class == "IfcOutlet":
        write("Pset_OutletCommon", {
            **held("NominalVoltage", "voltage", float), **held("NumberOfGangs", "gangs", int)})

    elif ifc_class == "IfcSwitchingDevice":
        write("Pset_SwitchCommon", {
            **held("SwitchFunction", "function", str), **held("NumberOfGangs", "gangs", int)})

    elif ifc_class == "IfcSanitaryTerminal":
        words = f"{entity.name or entity.id} {props.get('entity_class', '')}".lower().replace(".", " ").split()
        kind = props.get("terminal_type") or ("SINK" if any("sink" in w for w in words) else
                                              "TOILET" if {"toilet", "wc"} & set(words) else None)
        if not kind:
            unknown.append("SanitaryTerminalType")
        write("Pset_SanitaryTerminalTypeCommon", {"SanitaryTerminalType": str(kind)} if kind else {})

    # 11. RealityEngine_Metadata
    meta = ifc_api.run("pset.add_pset", model, product=element, name="RealityEngine_Metadata")
    ifc_api.run("pset.edit_pset", model, pset=meta, properties={
        "EntityId": str(entity.id),
        "EntityType": str(getattr(entity.type, "value", str(entity.type))),
        "Provenance": str(getattr(entity.provenance, "value", str(entity.provenance))),
        "Confidence": None if entity.confidence is None else float(round(entity.confidence, 3)),
    })

    # 12. Pset_RealityEngine (BUILD_SPEC B19 / RE-ASSET-000002)
    # Carries attributes with Basis and Confidence.
    # Unknown attributes export as absent with Basis = "unknown", never a default.
    pset_re = ifc_api.run("pset.add_pset", model, product=element, name="Pset_RealityEngine")
    props_re: dict[str, Any] = {
        "EntityId": str(entity.id),
        "EntityType": str(getattr(entity.type, "value", str(entity.type))),
        "Basis": str(getattr(entity.provenance, "value", str(entity.provenance))),
        "Confidence": None if entity.confidence is None else float(round(entity.confidence, 3)),
    }
    attrs = (getattr(entity, "extra_fields", None) or {}).get("attributes")
    if not attrs and isinstance(getattr(entity, "custom_properties", None), dict):
        attrs = entity.custom_properties.get("attributes")

    if isinstance(attrs, dict):
        for attr_name, attr_data in attrs.items():
            safe_name = "".join(c for c in str(attr_name) if c.isalnum() or c in ("_", "-")) or "Attribute"
            if isinstance(attr_data, dict):
                val = attr_data.get("value")
                basis = str(attr_data.get("basis") or ("visual" if val is not None else "unknown"))
                conf = attr_data.get("p") if attr_data.get("p") is not None else attr_data.get("confidence")
                if val is not None and basis != "unknown":
                    props_re[safe_name] = str(val)
                props_re[f"{safe_name}_Basis"] = basis
                if conf is not None:
                    props_re[f"{safe_name}_Confidence"] = float(round(float(conf), 3))
            elif attr_data is not None:
                props_re[safe_name] = str(attr_data)
                props_re[f"{safe_name}_Basis"] = "user_stated"
            else:
                props_re[f"{safe_name}_Basis"] = "unknown"

    if unknown:
        props_re["UnknownProperties"] = ", ".join(unknown)
    ifc_api.run("pset.edit_pset", model, pset=pset_re, properties=props_re)


def export_world_to_ifc(world, path: str | Path, schema: str = "IFC4") -> Dict[str, Any]:
    """Write `world`'s architectural entities to a real IFC4 or IFC2X3 file.

    Returns a report: {"skipped": {entity_id: reason}, "written":
    [entity_id, ...]}. Raises IFCBridgeError when nothing was
    exportable (an empty BIM file is not a success).
    """
    try:
        import ifcopenshell
        import ifcopenshell.api as ifc_api
        import ifcopenshell.util.shape_builder as shape_builder
    except ImportError as exc:
        raise ImportError(_IMPORT_ERROR_MESSAGE) from exc

    schema_ver = str(schema).upper()
    if schema_ver not in ("IFC4", "IFC2X3"):
        raise IFCBridgeError(f"unsupported IFC schema version {schema!r}; expected 'IFC4' or 'IFC2X3'")

    model = ifc_api.run("project.create_file", version=schema_ver)
    if schema_ver == "IFC2X3":
        # IFC2X3 schema requires explicit OwnerHistory for root entities
        p = ifc_api.run("owner.add_person", model, family_name="Engineer")
        o = ifc_api.run("owner.add_organisation", model, name="RealityEngine")
        ifc_api.run("owner.add_person_and_organisation", model, person=p, organisation=o)
        ifc_api.run("owner.add_application", model)

    project = ifc_api.run("root.create_entity", model, ifc_class="IfcProject",
                          name=f"Reality Engine {world.id}")
    # Not unit.assign_unit's default: that declares millimetres, and every number below is WorldIR metres.
    ifc_api.run("unit.assign_unit", model, units=[ifc_api.run("unit.add_si_unit", model, unit_type=t)
                                                   for t in ("LENGTHUNIT", "AREAUNIT", "VOLUMEUNIT")])
    # IFC declares SI metres unconditionally; say in the file when the lengths are NOT physically measured metres (model units, an estimated
    # typical-size prior, or a calibration no independent held-out anchor has checked).
    from engine.multiengine.world_scale import scale_block

    _sb = scale_block(world)
    project.Description = (f"scale_kind={_sb['scale_kind']}; units={_sb['units']}; physically_measured={_sb['physically_measured']}; "
                           f"scale_sigma_rel={_sb['scale_sigma_rel']}; "
                           f"calibration_status={_sb['calibration_status']}" + (f"; {_sb['warnings'][0]}" if _sb["warnings"] else "")) + f"; {_METRE_MARKER}"
    model_ctx = ifc_api.run("context.add_context", model,
                            context_type="Model")
    body_ctx = ifc_api.run(
        "context.add_context", model, context_type="Model",
        context_identifier="Body", parent=model_ctx,
        target_view="MODEL_VIEW")
    site = ifc_api.run("root.create_entity", model, ifc_class="IfcSite",
                       name="Reality Engine Site")
    building = ifc_api.run("root.create_entity", model,
                           ifc_class="IfcBuilding", name="Reality Engine Building")
    # Determinism: replace every random GlobalId the API minted with a
    # uuid5-derived one seeded by the world id + the element's role.
    project.GlobalId = _deterministic_guid(f"{world.id}/project")
    site.GlobalId = _deterministic_guid(f"{world.id}/site")
    building.GlobalId = _deterministic_guid(f"{world.id}/building")

    up = _declared_up(world)
    # Discover storey entities (EntityType.STOREY, EntityType.LEVEL, or is_storey)
    storey_entities = [
        e for e in world.entities.values()
        if e.type in (EntityType.STOREY, EntityType.LEVEL)
        or (isinstance(getattr(e, "custom_properties", None), dict) and e.custom_properties.get("is_storey"))
    ]
    created_storeys: Dict[str, Tuple[Any, float]] = {}
    if storey_entities:
        for idx, s_ent in enumerate(sorted(storey_entities, key=lambda s: (_get_storey_elevation(world, s, up), s.id))):
            s_name = s_ent.name or f"Storey {idx}"
            s_elem = ifc_api.run("root.create_entity", model,
                                 ifc_class="IfcBuildingStorey", name=s_name)
            s_elem.GlobalId = _deterministic_guid(f"{world.id}/storey/{s_ent.id}")
            elev = _get_storey_elevation(world, s_ent, up)
            s_elem.Elevation = float(elev)
            created_storeys[s_ent.id] = (s_elem, elev)
        default_storey = list(created_storeys.values())[0][0]
    else:
        storey = ifc_api.run("root.create_entity", model,
                             ifc_class="IfcBuildingStorey", name="L0")
        storey.GlobalId = _deterministic_guid(f"{world.id}/storey")
        default_storey = storey
        created_storeys["_default"] = (storey, 0.0)

    # Spatial tree: project > site > building > storeys. IFC is invalid without it and tools may list nothing.
    ifc_api.run("aggregate.assign_object", model, products=[site], relating_object=project)
    ifc_api.run("aggregate.assign_object", model, products=[building], relating_object=site)
    ifc_api.run("aggregate.assign_object", model, products=[s for s, _ in created_storeys.values()],
                relating_object=building)

    builder = shape_builder.ShapeBuilder(model)
    written: list = []
    skipped: Dict[str, str] = {}

    created_products: Dict[str, Any] = {}
    wall_entities: Dict[str, Entity] = {}
    entity_geoms: Dict[str, Geometry] = {}

    in_turned_wall: Dict[str, tuple] = {}     # their bounds are only a hull, so the wall says how they stand
    for wall in world.entities.values():
        ws = wall.custom_properties.get("wall_slab") if wall.type == EntityType.WALL else None
        line = _straight_slab(ws, up)
        if line and any(max(map(abs, v)) < 1.0 - 1e-6 for v in (line[1], line[3])):
            in_turned_wall.update({o["entity_id"]: (line, o) for o in cast("dict", ws).get("openings", []) if o.get("entity_id")})

    for entity_id in sorted(world.entities):
        entity = world.entities[entity_id]
        ifc_class = _resolve_ifc_class(entity)
        if ifc_class in ("IfcBuilding", "IfcBuildingStorey"):
            skipped[entity_id] = (
                f"semantic container class {ifc_class} (spatial hierarchy container)"
            )
            continue
        geometry = _get_primary_geom(world, entity)
        if geometry is None:
            if not entity.geometry_ids:
                skipped[entity_id] = "no geometry attached"
            else:
                skipped[entity_id] = "geometry has no real bounds_min/bounds_max"
            continue
        extent = _bounds_extent(geometry)
        if extent is None:
            skipped[entity_id] = (
                "geometry has no real bounds_min/bounds_max")
            continue

        name = f"{entity.id} {entity.name}".strip()
        written_class = _IFC2X3_CLASS.get(ifc_class, ifc_class) if schema_ver == "IFC2X3" else ifc_class
        element = ifc_api.run("root.create_entity", model,
                              ifc_class=written_class, name=name)
        element.GlobalId = _deterministic_guid(f"{world.id}/entity/{entity.id}")
        if schema_ver == "IFC2X3":    # attributes IFC2X3 requires and IFC4 does not
            if written_class == "IfcSpace":
                element.InteriorOrExteriorSpace = "NOTDEFINED"
            elif written_class == "IfcStair":
                element.ShapeType = "NOTDEFINED"
            elif written_class == "IfcElectricDistributionPoint":
                element.DistributionPointFunction = "DISTRIBUTIONBOARD"

        target_storey = _resolve_target_storey(world, entity, created_storeys, default_storey)

        if ifc_class == "IfcSpace":
            ifc_api.run("aggregate.assign_object", model,
                        products=[element], relating_object=target_storey)
        elif ifc_class == "IfcOpeningElement":
            # Opening elements are hosted by IfcWall via IfcRelVoidsElement,
            # not directly contained in IfcBuildingStorey
            pass
        else:
            is_part = False
            for rel in getattr(entity, "relationships", ()):
                kind = getattr(rel, "kind", None)
                if (kind in (RelationshipKind.PART_OF, "part_of") or str(kind).endswith("PART_OF")) and rel.target_id in world.entities:
                    is_part = True
                    break
            if not is_part and getattr(entity, "parent_id", None) and entity.parent_id in world.entities:
                is_part = True

            if not is_part:
                ifc_api.run("spatial.assign_container", model,
                            products=[element], relating_structure=target_storey)

        dx, dy, dz = extent
        bmin = geometry.bounds_min
        assert bmin is not None

        # Non-convex polygon support (P6-01 / P8-03): If the entity or geometry defines
        # boundary_polygon_2d or floor_polygon_2d, extrude that exact 2D closed polygon
        # instead of a bounding box.
        polygon_2d = None
        if isinstance(getattr(entity, "custom_properties", None), dict):
            polygon_2d = (
                entity.custom_properties.get("floor_polygon_2d")
                or entity.custom_properties.get("boundary_polygon_2d")
                or entity.custom_properties.get("footprint")
            )
        geom_props = getattr(geometry, "custom_properties", None)
        if polygon_2d is None and isinstance(geom_props, dict):
            polygon_2d = (
                geom_props.get("floor_polygon_2d")
                or geom_props.get("boundary_polygon_2d")
                or geom_props.get("footprint")
            )

        slab = entity.custom_properties.get("wall_slab") if ifc_class == "IfcWall" else None
        line = _straight_slab(slab, up)
        floor = entity.custom_properties.get("slab") if ifc_class == "IfcSlab" else None
        if isinstance(slab, dict) and slab.get("arc"):
            solid = _make_arc_solid(builder, slab, 0.0, float(slab["length_m"]), 0.0, float(slab["height_m"]))
        elif line:      # the wall's real turned slab: its bounds are only the hull of it
            solid = _make_prism(builder, line, 0.0, line[4], 0.0, line[6], 0.0, line[5])
        elif entity_id in in_turned_wall and entity.type in (EntityType.DOOR, EntityType.WINDOW, EntityType.OPENING):
            wall_line, op = in_turned_wall[entity_id]
            at, sill = float(op.get("offset_m", 0.0)), float(op.get("sill_m", 0.0))
            pad = 0.02 if entity.type == EntityType.OPENING else 0.0     # a bare opening is the cut itself
            solid = _make_prism(builder, wall_line, at, at + float(op.get("width_m", 0.9)), -pad, wall_line[6] + pad,
                                sill, sill + float(op.get("height_m", 2.1)))
        elif isinstance(floor, dict) and len(floor.get("polygon_xyz_m") or ()) >= 3 and floor.get("thickness_m"):
            points, own_up = floor["polygon_xyz_m"], floor.get("up") or up
            thick = float(floor["thickness_m"])
            top = sum(c * u for c, u in zip(points[0], own_up))
            solid = _make_vertical(builder, points, own_up, top - thick if floor.get("direction", -1) < 0 else top, thick)
        elif polygon_2d and len(polygon_2d) >= 3:
            pts_2d = [(float(p[0]), float(p[1])) for p in polygon_2d]
            if (
                len(pts_2d) > 2
                and math.isclose(pts_2d[0][0], pts_2d[-1][0], abs_tol=1e-5)
                and math.isclose(pts_2d[0][1], pts_2d[-1][1], abs_tol=1e-5)
            ):
                pts_2d = pts_2d[:-1]
            basis = entity.custom_properties.get("footprint_basis") or {}    # plan coordinates are read in it
            e1 = basis.get("e1") or _level_axis(up)
            e2 = basis.get("e2") or _cross(up, e1)
            points = [[a * x + b * y for x, y in zip(e1, e2)] for a, b in pts_2d]
            # the outline is known, so the bounds give its two levels exactly, tilted or not (a hull would add the lean)
            i = max(range(3), key=lambda k: abs(up[k]))
            flat = [p[i] for p in points]
            low, high = sorted(((getattr(geometry.bounds_min, "xyz"[i]) - min(flat)) / up[i],
                                (getattr(geometry.bounds_max, "xyz"[i]) - max(flat)) / up[i]))
            solid = _make_vertical(builder, points, up, low, max(high - low, 0.01))
        else:
            profile = builder.rectangle(
                size=(dx, dy),
                position=(bmin.x, bmin.y),
            )
            solid = builder.extrude(profile, magnitude=dz,
                                    position=(0.0, 0.0, bmin.z))
        representation = builder.get_representation(context=body_ctx,
                                                    items=solid)
        ifc_api.run("geometry.assign_representation", model,
                    product=element, representation=representation)
        _enrich_element_property_sets(ifc_api, model, element, world, entity, geometry, up, ifc_class)
        written.append(entity_id)
        created_products[entity_id] = element
        entity_geoms[entity_id] = geometry
        if entity.type == EntityType.WALL:
            wall_entities[entity_id] = entity

    # Connect openings and fillings (doors / windows) to their host walls
    voided_openings = set()
    for entity_id in sorted(world.entities):
        entity = world.entities[entity_id]
        if entity.type not in (EntityType.DOOR, EntityType.WINDOW, EntityType.OPENING):
            continue
        if entity_id not in created_products:
            continue

        host_wall_id = _find_host_wall_id(world, entity, sorted(wall_entities.keys()))
        if not host_wall_id or host_wall_id not in created_products:
            continue

        host_wall_elem = created_products[host_wall_id]
        host_wall_geom = entity_geoms[host_wall_id]
        elem = created_products[entity_id]

        if entity.type == EntityType.OPENING:
            if entity_id not in voided_openings:
                ifc_api.run("feature.add_feature", model,
                            feature=elem, element=host_wall_elem)
                voided_openings.add(entity_id)
        else:
            op_key = f"{entity_id}-opening"
            if op_key not in voided_openings:
                opening_elem = ifc_api.run("root.create_entity", model,
                                           ifc_class="IfcOpeningElement",
                                           name=f"opening-{entity.id}")
                opening_elem.GlobalId = _deterministic_guid(f"{world.id}/opening/{entity.id}")

                e_geom = entity_geoms[entity_id]
                slab = world.entities[host_wall_id].custom_properties.get("wall_slab") or {}
                op = next((o for o in slab.get("openings", []) if o.get("entity_id") == entity_id), None)
                if op and (slab.get("arc") or _straight_slab(slab, up)):  # a box cut would slice a curve or turned wall
                    cut_solid = _make_slab_opening_solid(builder, slab, op, host_wall_geom, up)
                else:
                    cut_solid = _make_opening_solid(builder, host_wall_geom, e_geom, up)
                rep = builder.get_representation(context=body_ctx, items=cut_solid)
                ifc_api.run("geometry.assign_representation", model,
                            product=opening_elem, representation=rep)

                ifc_api.run("feature.add_feature", model,
                            feature=opening_elem, element=host_wall_elem)
                ifc_api.run("feature.add_filling", model,
                            opening=opening_elem, element=elem)
                voided_openings.add(op_key)
                written.append(f"opening-{entity.id}")

    for wall_id, wall_ent in sorted(wall_entities.items()):
        ws = wall_ent.custom_properties.get("wall_slab")
        if not isinstance(ws, dict):
            continue
        slab_openings = ws.get("openings", [])
        if not isinstance(slab_openings, list):
            continue
        host_wall_elem = created_products.get(wall_id)
        slab_host_geom = entity_geoms.get(wall_id)
        if not host_wall_elem or not slab_host_geom:
            continue

        for idx, op in enumerate(slab_openings):
            if not isinstance(op, dict):
                continue
            op_ent_id = op.get("entity_id")
            if op_ent_id and (op_ent_id in voided_openings or f"{op_ent_id}-opening" in voided_openings):
                continue
            op_key = f"{wall_id}-slab-op-{idx}"
            if op_key in voided_openings:
                continue

            opening_elem = ifc_api.run("root.create_entity", model,
                                       ifc_class="IfcOpeningElement",
                                       name=f"opening-{wall_id}-{idx + 1:02d}")
            opening_elem.GlobalId = _deterministic_guid(f"{world.id}/opening/{wall_id}/{idx}")

            cut_solid = _make_slab_opening_solid(builder, ws, op, slab_host_geom, up)
            rep = builder.get_representation(context=body_ctx, items=cut_solid)
            ifc_api.run("geometry.assign_representation", model,
                        product=opening_elem, representation=rep)
            ifc_api.run("feature.add_feature", model,
                        feature=opening_elem, element=host_wall_elem)
            voided_openings.add(op_key)
            written.append(f"opening-{wall_id}-{idx + 1:02d}")

    # IFC allows an opening only as a hole in an element: one with no host wall is reported, not written.
    for entity_id, elem in list(created_products.items()):
        if elem.is_a("IfcOpeningElement") and not elem.VoidsElements:
            ifc_api.run("root.remove_product", model, product=elem)
            del created_products[entity_id]
            written.remove(entity_id)
            skipped[entity_id] = "opening has no host wall to cut"

    # Aggregate parts into whole entities via IfcRelAggregates (BUILD_SPEC B19). A door, window or opening is not a
    # part of its wall: aggregated, the wall's own void would cut it away. It fills the hole and stands in its storey.
    for entity_id in written:
        entity = world.entities.get(entity_id)
        if not entity:
            continue
        parent_id = getattr(entity, "parent_id", None)
        if entity.type in (EntityType.DOOR, EntityType.WINDOW, EntityType.OPENING) and entity_id in created_products:
            elem = created_products[entity_id]
            if elem.is_a() != "IfcOpeningElement" and elem.FillsVoids:
                if not elem.ContainedInStructure:
                    ifc_api.run("spatial.assign_container", model, products=[elem], relating_structure=
                                _resolve_target_storey(world, entity, created_storeys, default_storey))
                continue
            if elem.is_a("IfcOpeningElement"):
                continue
        if not parent_id:
            for rel in getattr(entity, "relationships", ()):
                kind = getattr(rel, "kind", None)
                if (kind in (RelationshipKind.PART_OF, "part_of") or str(kind).endswith("PART_OF")) and rel.target_id in created_products:
                    parent_id = rel.target_id
                    break
        if parent_id and parent_id in created_products and entity_id in created_products:
            parent_elem = created_products[parent_id]
            elem = created_products[entity_id]
            ifc_api.run("aggregate.assign_object", model, products=[elem], relating_object=parent_elem)
        elif parent_id and parent_id not in created_products and entity_id in created_products:
            # Fallback if parent wasn't exportable (e.g. lacked bounds)
            elem = created_products[entity_id]
            target_s = _resolve_target_storey(world, entity, created_storeys, default_storey)
            ifc_api.run("spatial.assign_container", model, products=[elem], relating_structure=target_s)

    if not written:
        raise IFCBridgeError(
            "no entities were exportable to IFC -- the world has no "
            "BOX/PLANE geometry with real bounds; refusing to write an "
            "empty BIM file")

    # IFC requires a placement on anything with a shape. Solids carry world coordinates, so each is the origin.
    # IFC is z-up: a world that declares another up is turned by every product's placement, so it opens standing while
    # the solids keep world coordinates (which is what import_ifc_to_world reads back).
    uz = up[2]
    turn = None
    if uz < 1.0 - 1e-12:
        import numpy as np

        axis = np.cross(up, (0.0, 0.0, 1.0))
        k = np.array(((0.0, -axis[2], axis[1]), (axis[2], 0.0, -axis[0]), (-axis[1], axis[0], 0.0)))
        turn = np.eye(4)
        turn[:3, :3] = (np.eye(3) + k + k @ k * (1.0 - uz) / float(axis @ axis) if axis.any()
                        else np.diag((1.0, -1.0, -1.0)))      # exactly upside down: half a turn about x
    for product in model.by_type("IfcProduct"):
        if product.Representation and (turn is not None or product.ObjectPlacement is None):
            ifc_api.run("geometry.edit_object_placement", model, product=product,
                        **({} if turn is None else {"matrix": turn.copy()}))
    if schema_ver == "IFC2X3":    # some API calls leave OwnerHistory empty, which IFC2X3 forbids
        history = ifc_api.run("owner.create_owner_history", model)
        for root in model.by_type("IfcRoot"):
            if root.OwnerHistory is None:
                root.OwnerHistory = history

    _reassign_relationship_guids(model, world.id)
    _normalize_unit_order(model)
    model.header.file_name.time_stamp = _FIXED_HEADER_TIMESTAMP

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    model.write(str(path))
    return {"skipped": skipped, "written": written}


def _metres_per_length_unit(f) -> float:
    """Factor from a file's lengths to metres: its declared unit, except for this exporter's earlier files."""
    import ifcopenshell.util.unit

    scale = ifcopenshell.util.unit.calculate_unit_scale(f)
    # An untouched earlier export: declares mm, holds metres. A current export converted to mm keeps the marker.
    for project in f.by_type("IfcProject"):
        if (math.isclose(scale, 0.001) and str(project.Name).startswith("Reality Engine ")
                and _METRE_MARKER not in (project.Description or "")
                and f.header.file_name.time_stamp == _FIXED_HEADER_TIMESTAMP):
            return 1.0
    return scale


def _extract_ifc_geometry(elem, geom_id: str, scale: float) -> tuple[Geometry | None, dict[str, Any]]:
    rep = getattr(elem, "Representation", None)
    if not rep:
        return None, {}

    for r in getattr(rep, "Representations", ()):
        for item in getattr(r, "Items", ()):
            if item.is_a("IfcExtrudedAreaSolid"):
                depth = float(item.Depth) * scale
                pos = getattr(item, "Position", None)
                pos_coord = pos.Location.Coordinates if pos and hasattr(pos, "Location") else (0.0, 0.0, 0.0)
                z_min = float(pos_coord[2]) * scale
                z_max = z_min + depth

                swept = getattr(item, "SweptArea", None)
                if not swept:
                    continue

                pts_2d: list[tuple[float, float]] = []
                if swept.is_a("IfcArbitraryClosedProfileDef"):
                    curve = getattr(swept, "OuterCurve", None)
                    if curve and hasattr(curve, "Points") and hasattr(curve.Points, "CoordList"):
                        pts_2d = [(float(pt[0]), float(pt[1])) for pt in curve.Points.CoordList]
                    elif curve and hasattr(curve, "Points"):
                        pts_2d = [(float(pt.Coordinates[0]), float(pt.Coordinates[1])) for pt in curve.Points]
                elif swept.is_a("IfcRectangleProfileDef"):
                    dx = float(swept.XDim)
                    dy = float(swept.YDim)
                    spos = swept.Position.Location.Coordinates if hasattr(swept, "Position") and hasattr(swept.Position, "Location") else (0.0, 0.0)
                    cx, cy = float(spos[0]), float(spos[1])
                    pts_2d = [
                        (cx - dx / 2.0, cy - dy / 2.0),
                        (cx + dx / 2.0, cy - dy / 2.0),
                        (cx + dx / 2.0, cy + dy / 2.0),
                        (cx - dx / 2.0, cy + dy / 2.0),
                    ]

                axes = getattr(pos, "Axis", None) is not None or getattr(pos, "RefDirection", None) is not None
                if pts_2d and axes:    # an arc, or a wall standing on another up: read it through its own axes
                    import ifcopenshell.util.placement

                    m = ifcopenshell.util.placement.get_axis2placement(pos)
                    corners = [(m @ (x, y, z, 1.0))[:3] * scale
                               for x, y in pts_2d for z in (0.0, float(item.Depth))]
                    lo, hi = ([float(f(c[i] for c in corners)) for i in range(3)] for f in (min, max))
                    geom = Geometry(id=geom_id, type=GeometryType.BOX if len(pts_2d) == 4 else GeometryType.PLANE,
                                    bounds_min=Vector3(*lo), bounds_max=Vector3(*hi))
                    # a plan outline only means something when the solid stands on z
                    flat = [(float(c[0]), float(c[1])) for c in corners[::2]]
                    return geom, ({"boundary_polygon_2d": flat} if abs(m[2][2]) > 0.999 else {})

                if pts_2d:
                    pts_2d = [(x * scale, y * scale) for x, y in pts_2d]
                    xs = [p[0] for p in pts_2d]
                    ys = [p[1] for p in pts_2d]
                    geom = Geometry(
                        id=geom_id,
                        type=GeometryType.BOX if len(pts_2d) == 4 else GeometryType.PLANE,
                        bounds_min=Vector3(min(xs), min(ys), z_min),
                        bounds_max=Vector3(max(xs), max(ys), z_max),
                    )
                    return geom, {"boundary_polygon_2d": pts_2d}

            elif item.is_a("IfcTriangulatedFaceSet"):
                coords = [tuple(float(c) * scale for c in pt) for pt in item.Coordinates.CoordList]
                faces = [tuple(int(idx) - 1 for idx in face) for face in item.CoordIndex]
                xs = [c[0] for c in coords]
                ys = [c[1] for c in coords]
                zs = [c[2] for c in coords]
                geom = Geometry(
                    id=geom_id,
                    type=GeometryType.MESH,
                    vertex_count=len(coords),
                    triangle_count=len(faces),
                    bounds_min=Vector3(min(xs), min(ys), min(zs)),
                    bounds_max=Vector3(max(xs), max(ys), max(zs)),
                )
                return geom, {"vertices": coords, "faces": faces}

    return None, {}


def import_ifc_to_world(path: str | Path) -> WorldIR:
    """Import an IFC4 or IFC2X3 file into a WorldIR model with zero geometric drift.

    Restores:
      - World identifier from IfcProject.
      - Spatial hierarchy (IfcBuildingStorey -> EntityType.STOREY).
      - Semantic architectural entities (IfcWall, IfcSlab, IfcColumn, IfcBeam,
        IfcDoor, IfcWindow, IfcOpeningElement, IfcStair, IfcSpace,
        IfcFurnishingElement, IfcBuildingElementProxy).
      - Geometry bounds and 2D polygonal footprints / 3D meshes without drift.
      - Relationships and containment structures.
      - Property sets (Pset_RealityEngine, RealityEngine_Metadata).
    """
    try:
        import ifcopenshell
    except ImportError as exc:
        raise ImportError(_IMPORT_ERROR_MESSAGE) from exc

    f = ifcopenshell.open(str(path))
    scale = _metres_per_length_unit(f)
    projects = f.by_type("IfcProject")
    world_id = "imported-ifc"
    if projects:
        proj_name = projects[0].Name or ""
        if proj_name.startswith("Reality Engine "):
            world_id = proj_name.removeprefix("Reality Engine ").strip()
        elif proj_name:
            world_id = proj_name

    world = WorldIR(id=world_id)

    # 1. Discover IfcBuildingStorey entities
    storey_map: dict[int, str] = {}  # ifc entity id -> worldir entity id
    for s_elem in f.by_type("IfcBuildingStorey"):
        s_name = s_elem.Name or f"Storey_{s_elem.id()}"
        s_id = s_elem.GlobalId or f"storey-{s_elem.id()}"
        if " " in s_name:
            parts = s_name.split(" ", 1)
            if parts[0].startswith("storey-") or parts[0].startswith("level-"):
                s_id = parts[0]
                s_name = parts[1]

        elev = float(getattr(s_elem, "Elevation", 0.0) or 0.0) * scale
        s_ent = Entity(
            id=s_id,
            name=s_name,
            type=EntityType.STOREY,
            custom_properties={"elevation_m": elev, "is_storey": True},
        )
        world.entities[s_id] = s_ent
        storey_map[s_elem.id()] = s_id

    # 2. Invert _ENTITY_IFC_CLASS mapping
    class_to_type = {
        "IfcWall": EntityType.WALL,
        "IfcColumn": EntityType.COLUMN,
        "IfcBeam": EntityType.BEAM,
        "IfcDoor": EntityType.DOOR,
        "IfcWindow": EntityType.WINDOW,
        "IfcOpeningElement": EntityType.OPENING,
        "IfcStair": EntityType.STAIRS,
        "IfcStairFlight": EntityType.STAIRS,
        "IfcSpace": EntityType.ROOM,
        "IfcRoof": EntityType.ROOF,
        "IfcFurnishingElement": EntityType.FURNITURE,
    }

    # 3. Process products
    for elem in f.by_type("IfcProduct"):
        if elem.is_a("IfcProject") or elem.is_a("IfcSite") or elem.is_a("IfcBuilding") or elem.is_a("IfcBuildingStorey"):
            continue

        raw_name = elem.Name or f"element-{elem.id()}"
        ent_id = f"ent-{elem.id()}"
        ent_name = raw_name

        if " " in raw_name:
            cand_id, cand_name = raw_name.split(" ", 1)
            if cand_id and not cand_id.startswith("Reality"):
                ent_id = cand_id
                ent_name = cand_name

        custom_props: dict[str, Any] = {}
        provenance = Provenance.OBSERVED
        confidence = 1.0
        override_type = None

        for rel in getattr(elem, "IsDefinedBy", ()):
            pset = getattr(rel, "RelatingPropertyDefinition", None)
            if not pset or not pset.is_a("IfcPropertySet"):
                continue
            pset_name = pset.Name or ""
            props = {
                p.Name: getattr(p.NominalValue, "wrappedValue", None)
                for p in getattr(pset, "HasProperties", ())
            }

            if pset_name in ("RealityEngine_Metadata", "Pset_RealityEngine"):
                if "EntityId" in props and props["EntityId"]:
                    ent_id = str(props["EntityId"])
                if "EntityType" in props and props["EntityType"]:
                    try:
                        override_type = EntityType(props["EntityType"])
                    except ValueError:
                        pass
                if "Provenance" in props and props["Provenance"]:
                    try:
                        provenance = Provenance(props["Provenance"])
                    except ValueError:
                        pass
                elif "Basis" in props and props["Basis"]:
                    try:
                        provenance = Provenance(props["Basis"])
                    except ValueError:
                        pass
                if "Confidence" in props and props["Confidence"] is not None:
                    try:
                        confidence = float(props["Confidence"])
                    except (ValueError, TypeError):
                        pass
            else:
                custom_props[pset_name] = props

        if override_type:
            ent_type = override_type
        elif elem.is_a("IfcSlab"):
            ptype = str(getattr(elem, "PredefinedType", "")).upper()
            if "ROOF" in ptype or "ROOF" in ent_name.upper():
                ent_type = EntityType.ROOF
            elif "CEILING" in ptype or "CEILING" in ent_name.upper():
                ent_type = EntityType.CEILING
            else:
                ent_type = EntityType.FLOOR
        elif elem.is_a() in class_to_type:
            ent_type = class_to_type[elem.is_a()]
        else:
            ent_type = EntityType.STRUCTURE

        geom, extra_props = _extract_ifc_geometry(elem, f"geom-{ent_id}", scale)
        geometry_ids = []
        if geom is not None:
            world.geometries[geom.id] = geom
            geometry_ids.append(geom.id)
            custom_props.update(extra_props)

        relationships = []
        for rel in getattr(elem, "ContainedInStructure", ()):
            struct = getattr(rel, "RelatingStructure", None)
            if struct and struct.id() in storey_map:
                relationships.append(Relationship(
                    target_id=storey_map[struct.id()],
                    kind=RelationshipKind.INSIDE,
                    confidence=confidence,
                ))

        for rel in getattr(elem, "Decomposes", ()):
            parent = getattr(rel, "RelatingObject", None)
            if parent and parent.id() in storey_map:
                relationships.append(Relationship(
                    target_id=storey_map[parent.id()],
                    kind=RelationshipKind.INSIDE,
                    confidence=confidence,
                ))

        entity = Entity(
            id=ent_id,
            name=ent_name,
            type=ent_type,
            geometry_ids=geometry_ids,
            relationships=relationships,
            provenance=provenance,
            confidence=confidence,
            custom_properties=custom_props,
        )
        world.entities[ent_id] = entity

    return world
