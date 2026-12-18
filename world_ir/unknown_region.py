"""Explicit "not observed" regions.

A compiler that saw part of a building and not the rest must be able to SAY so, instead of leaving a silent
hole that a viewer renders as empty space or a downstream tool fills in. An unknown region is an ordinary
entity (EntityType.UNKNOWN, so no schema change) marked `custom_properties["region_kind"] == "unknown_region"`
and `evidence_state == "UNOBSERVED"`. It carries NO evidence (provenance UNKNOWN, confidence None) and may
carry bounds only when the caller measured or was told them -- this module never invents an extent.
"""

from __future__ import annotations

from typing import Optional, Tuple

from provenance import Provenance
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType, Vector3

KIND = "unknown_region"
Bounds = Tuple[Tuple[float, float, float], Tuple[float, float, float]]


def is_unknown_region(entity) -> bool:
    props = getattr(entity, "custom_properties", None)
    return isinstance(props, dict) and props.get("region_kind") == KIND


def add_unknown_region(world, region_id: str, reason: str, bounds: Optional[Bounds] = None, frame: str = "") -> Entity:
    """Record that a region was not observed. `reason` is required (why nobody saw it: occluded, out of
    capture range, door closed...). With `bounds` a bounds-only BOX geometry is attached; without, the entity
    carries an explicit absence of geometry. Returns the entity."""
    if not reason:
        raise ValueError("an unknown region must say why it is unknown")
    if region_id in world.entities:
        raise ValueError(f"entity {region_id} already exists")
    geometry_ids = []
    if bounds is not None:
        gid = f"geom-{region_id}"
        world.geometries[gid] = Geometry(
            id=gid, type=GeometryType.BOX, bounds_min=Vector3(*bounds[0]), bounds_max=Vector3(*bounds[1]),
            provenance=Provenance.UNKNOWN, confidence=None, frame=frame,
        )
        geometry_ids.append(gid)
    entity = Entity(
        id=region_id, type=EntityType.UNKNOWN, name=region_id, geometry_ids=geometry_ids,
        provenance=Provenance.UNKNOWN, confidence=None,
        custom_properties={"region_kind": KIND, "evidence_state": "UNOBSERVED", "reason": reason},
    )
    world.entities[region_id] = entity
    return entity
