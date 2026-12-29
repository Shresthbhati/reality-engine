"""Promote B1 lifting hypotheses into WorldIR entities.

Every promoted entity carries:
- Provenance=ESTIMATED
- confidence=None
- ScaleStateClass from scale_safety.py
Rejects lifts with SCALE_REFUSED or DEPTH_NOT_ALIGNABLE verdicts.
"""

from __future__ import annotations

from reconstruction.lifting.lift_harness import EntityHypothesis
from reconstruction.lifting.scale_safety import ViewVerdict
from world_ir.schema_v1 import (
    Entity,
    EntityType,
    Geometry,
    GeometryType,
    Provenance,
    Vector3,
)
from world_ir.world_v1 import WorldIR

_CLASS_BY_NAME = {
    "wall": EntityType.WALL,
    "floor": EntityType.FLOOR,
    "ceiling": EntityType.CEILING,
    "column": EntityType.COLUMN,
    "beam": EntityType.BEAM,
    "door": EntityType.DOOR,
    "window": EntityType.WINDOW,
    "stairs": EntityType.STAIRS,
    "stair": EntityType.STAIRS,
    "chair": EntityType.FURNITURE,
    "table": EntityType.FURNITURE,
    "roof": EntityType.ROOF,
    "terrain": EntityType.TERRAIN,
}


def _entity_type_for(class_name: str) -> EntityType:
    return _CLASS_BY_NAME.get((class_name or "").lower(), EntityType.UNKNOWN)


def _rejection_prefix(verdict: ViewVerdict) -> str:
    return (verdict.rejection_reason or "").split(":")[0]


def promote_lift_to_worldir(
    world: WorldIR,
    hypothesis: EntityHypothesis,
    verdict: ViewVerdict,
) -> str | None:
    """Promote one lift hypothesis to a WorldIR entity.

    Returns the entity id, or None if the lift was rejected
    (SCALE_REFUSED, DEPTH_NOT_ALIGNABLE, refused hypothesis, or not liftable).
    """
    if not verdict.liftable:
        return None
    prefix = _rejection_prefix(verdict)
    if prefix in ("SCALE_REFUSED", "DEPTH_NOT_ALIGNABLE"):
        return None
    if hypothesis.is_refused:
        return None

    px, py, pz = hypothesis.position
    dx, dy, dz = hypothesis.dimensions
    geometry = Geometry(
        id=f"geom-{hypothesis.entity_id}",
        type=GeometryType.BOX,
        bounds_min=Vector3(px - dx / 2.0, py - dy / 2.0, pz - dz / 2.0),
        bounds_max=Vector3(px + dx / 2.0, py + dy / 2.0, pz + dz / 2.0),
        vertex_count=None,
        triangle_count=None,
        provenance=Provenance.ESTIMATED,
        units=hypothesis.scale_units or "",
        metric_status="metric" if hypothesis.is_physically_metric else "relative",
        evidence_ids=[],
    )
    world.geometries[geometry.id] = geometry

    entity = Entity(
        id=hypothesis.entity_id,
        type=_entity_type_for(hypothesis.class_name),
        name=hypothesis.class_name,
        geometry_ids=[geometry.id],
        custom_properties={
            "position": list(hypothesis.position),
            "dimensions": list(hypothesis.dimensions),
            "orientation": hypothesis.orientation,
            "scale_state": verdict.scale_state_class,
            "scale_units": hypothesis.scale_units,
            "is_physically_metric": hypothesis.is_physically_metric,
            "source_id": hypothesis.source_id,
            "point_count": hypothesis.point_count,
            "provenance_source": hypothesis.provenance,
        },
        confidence=None,
        provenance=Provenance.ESTIMATED,
    )
    world.entities[entity.id] = entity
    return entity.id


def promote_lifts_to_worldir(
    world: WorldIR,
    hypotheses: tuple[EntityHypothesis, ...],
    verdicts: tuple[ViewVerdict, ...],
) -> list[str]:
    """Promote all liftable hypotheses to WorldIR entities.

    Returns the list of promoted entity ids. Rejected lifts are skipped.
    """
    promoted: list[str] = []
    for h, v in zip(hypotheses, verdicts):
        eid = promote_lift_to_worldir(world, h, v)
        if eid is not None:
            promoted.append(eid)
    return promoted
