"""Columns, pilasters, beams and bulkheads as explicit elements, and a room's net floor area and volume.

Gross = the measured footprint (and ceiling height). Net = gross minus the part of each obstruction that lies INSIDE
that footprint, so a footprint already traced around a column is not deducted twice. A value that cannot be computed
is left absent with the reason in ``net_measures_unknown``. Whether an element carries load is never decided here.

ponytail: nothing detects rectangular columns or beams from points yet; elements come from ``add_projection``, from
existing column/beam entities, and from lowered ("false_ceiling") layers the room semantics measured.
"""

from __future__ import annotations

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from provenance import Provenance
from world_ir import Entity, EntityType, Geometry, GeometryType, Vector3

CREATED_BY = "room_solids"
#: an obstruction starting this close to the floor stands on it
FLOOR_TOL_M = 0.05
_TYPES = {"column": EntityType.COLUMN, "pilaster": EntityType.COLUMN,
          "beam": EntityType.BEAM, "bulkhead": EntityType.STRUCTURE}


def _basis(basis: dict):
    return tuple(np.asarray(basis[k], float) for k in ("e1", "e2", "up"))


def add_projection(world, room_id: str, kind: str, plan_ab, bottom_m, top_m, *, confidence: float = 0.7,
                   provenance=Provenance.INFERRED, artifact_store=None, entity_id: str | None = None) -> Entity:
    """One column/pilaster/beam/bulkhead. ``plan_ab`` is in the room's footprint plan frame and the heights are above
    its floor; any of them may be None (not observed), and then no geometry is made up."""
    room = world.entities[room_id].custom_properties
    e1, e2, up = _basis(room["footprint_basis"])
    eid = entity_id or f"{kind}-{room_id}-{sum(1 for i in world.entities if i.startswith(f'{kind}-{room_id}-')) + 1:02d}"
    ent = Entity(id=eid, type=_TYPES[kind], name=f"{kind} {eid.rsplit('-', 1)[-1]}", semantic_labels=[kind],
                 provenance=provenance, confidence=confidence)
    ent.custom_properties.update({
        "room_id": room_id, "kind": kind, "structural": "unknown", "bottom_m": bottom_m, "top_m": top_m,
        "floor_height_m": room["floor_height_m"], "footprint_basis": room["footprint_basis"]})
    if plan_ab is not None:
        ent.custom_properties["footprint"] = [[float(a), float(b)] for a, b in plan_ab]
    if plan_ab is not None and bottom_m is not None and top_m is not None:
        from perception.architecture.room_layout import polygon_slab_mesh
        from perception.architecture.wall_slabs import _centre, _store_mesh

        z = float(room["floor_height_m"]) + top_m
        verts, faces = polygon_slab_mesh([a * e1 + b * e2 + z * up for a, b in plan_ab], up, top_m - bottom_m, -1, plan_ab)
        if verts:
            geom = _store_mesh(world, artifact_store, f"geom-{eid}", verts, faces, confidence, provenance)
            ent.geometry_ids = [geom.id]
            ent.transform = _centre(geom)
    world.entities[eid] = ent
    return ent


def _obstruction(world, ent: Entity, room_id: str, outline: Polygon, floor_h: float, basis):
    """(plan polygon, bottom, top) in the room's frame, None per unknown part; None if it is not this room's."""
    cp = ent.custom_properties
    if cp.get("room_id") not in (None, room_id):
        return None
    e1, e2, up = basis
    geom = next((world.geometries[g] for g in ent.geometry_ids if g in world.geometries), None)
    corners = None
    if geom is not None and geom.bounds_min is not None and geom.bounds_max is not None:
        lo, hi = geom.bounds_min, geom.bounds_max
        corners = np.array([(x, y, z) for x in (lo.x, hi.x) for y in (lo.y, hi.y) for z in (lo.z, hi.z)], float)

    poly = None
    if cp.get("footprint"):
        o1, o2, _ = _basis(cp["footprint_basis"])
        pts = [a * o1 + b * o2 for a, b in cp["footprint"]]
        poly = Polygon([(p @ e1, p @ e2) for p in pts])
    elif cp.get("radius_m") and cp.get("center_xyz_m"):      # a fitted round column
        c = np.asarray(cp["center_xyz_m"], float)
        poly = Point(c @ e1, c @ e2).buffer(float(cp["radius_m"]))

    if "bottom_m" in cp:
        off = float(cp.get("floor_height_m", floor_h)) - floor_h
        bottom, top = (None if cp.get(k) is None else cp[k] + off for k in ("bottom_m", "top_m"))
    elif corners is not None:
        heights = corners @ up - floor_h
        bottom, top = float(heights.min()), float(heights.max())
    else:
        bottom = top = None

    if cp.get("room_id") is None:        # not assigned: it is this room's only if it stands inside it
        here = poly if poly is not None else (
            None if corners is None else Point(corners.mean(axis=0) @ e1, corners.mean(axis=0) @ e2))
        if here is None or not outline.intersects(here):
            return None
    return poly, bottom, top


def _bulkheads(world, room: Entity, artifact_store) -> None:
    """A measured lowered ceiling over part of the room is a bulkhead from that layer up to the highest ceiling."""
    cp = room.custom_properties
    prefix = f"bulkhead-{room.id}-layer"
    for eid in [i for i, e in world.entities.items()
                if i.startswith(prefix) and e.custom_properties.get("created_by") == CREATED_BY]:
        for gid in world.entities.pop(eid).geometry_ids:
            world.geometries.pop(gid, None)
    top = cp.get("ceiling_height_max_m")
    for k, layer in enumerate(cp.get("ceiling_layers") or []):
        h, poly = layer.get("height_above_floor_m"), layer.get("polygon_m")
        if layer.get("role") == "false_ceiling" and poly and h is not None and top is not None and top > h:
            add_projection(world, room.id, "bulkhead", poly, h, top, artifact_store=artifact_store,
                           entity_id=f"{prefix}{k + 1}").custom_properties["created_by"] = CREATED_BY


def apply_room_net_measures(world, room_id: str, *, artifact_store=None) -> None:
    """Writes net floor area, gross and net volume and the elements deducted onto the room."""
    room = world.entities[room_id]
    cp = room.custom_properties
    for key in ("net_floor_area_m2", "gross_volume_m3", "net_volume_m3", "deducted_element_ids", "net_measures_unknown"):
        cp.pop(key, None)
    if not cp.get("footprint_polygon_m") or not cp.get("footprint_basis") or cp.get("floor_height_m") is None:
        cp["net_measures_unknown"] = ["no measured room footprint"]
        return
    _bulkheads(world, room, artifact_store)
    basis = _basis(cp["footprint_basis"])
    outline = Polygon(cp["footprint_polygon_m"])
    if not outline.is_valid or outline.area <= 0:
        cp["net_measures_unknown"] = ["room footprint is not a simple polygon"]
        return
    height = cp.get("ceiling_height_max_m") or cp.get("height_m")

    solids, floor_unknown, volume_unknown = {}, [], []
    for ent in world.entities.values():
        if ent.type not in (EntityType.COLUMN, EntityType.BEAM) and "bulkhead" not in ent.semantic_labels:
            continue
        found = _obstruction(world, ent, room_id, outline, float(cp["floor_height_m"]), basis)
        if found is None:
            continue
        poly, bottom, top = found
        if poly is not None and not poly.intersects(outline):
            continue
        if poly is None or bottom is None:
            # a beam hangs from the ceiling; anything else with an unknown footprint or base may stand on the floor
            if ent.type != EntityType.BEAM and "bulkhead" not in ent.semantic_labels:
                floor_unknown.append(f"{ent.id}: footprint or base not measured")
        if poly is None or bottom is None or top is None:
            volume_unknown.append(f"{ent.id}: footprint or height not measured")
        solids[ent.id] = (poly, bottom, top)

    if not floor_unknown:
        on_floor = [p for p, b, _ in solids.values() if p is not None and b is not None and b <= FLOOR_TOL_M]
        cp["net_floor_area_m2"] = round(outline.difference(unary_union(on_floor)).area, 4)
    if not height:
        volume_unknown.append("ceiling height not measured")
    else:
        cp["gross_volume_m3"] = round(outline.area * height, 4)
    if not volume_unknown:
        # slice between every base and top so overlapping elements are counted once
        levels = sorted({0.0, float(height)} | {min(max(z, 0.0), height) for _, b, t in solids.values() for z in (b, t)})
        cp["net_volume_m3"] = round(sum(
            (z1 - z0) * outline.difference(unary_union(
                [p for p, b, t in solids.values() if b < (z0 + z1) / 2 < t])).area
            for z0, z1 in zip(levels, levels[1:])), 4)
    cp["deducted_element_ids"] = sorted(solids)
    if floor_unknown or volume_unknown:
        cp["net_measures_unknown"] = floor_unknown + volume_unknown
