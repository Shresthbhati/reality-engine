"""B15 wiring: write ``world_ir.relations.derive_relations`` onto the reconstructed entities, so contents / container /
find read one source of containment. Needs a metric scale and a known up axis (the tolerances are metres); without
either nothing is claimed and the reason is recorded."""
from __future__ import annotations

from provenance import Provenance
from world_ir import EntityType, Relationship, RelationshipKind, WorldIR
from world_ir.relations import Box, derive_relations, interior_state

_KIND = {"on": RelationshipKind.RESTS_ON, "inside": RelationshipKind.INSIDE, "contains": RelationshipKind.CONTAINS,
         "attached_to": RelationshipKind.ATTACHED_TO, "adjacent_to": RelationshipKind.ADJACENT_TO}
_CONTAINER_WORDS = ("cupboard", "cabinet", "wardrobe", "almirah", "drawer", "fridge", "refrigerator")
_OBJECTS = (EntityType.UNKNOWN, EntityType.FURNITURE, EntityType.WALL, EntityType.FLOOR)
#: a wall whose axis-aligned box is thicker than this is rotated against the axes; its box says nothing about contact
MAX_WALL_BOX_M = 0.4


def _box(world: WorldIR, e, horiz) -> Box | None:
    geoms = [g for g in (world.geometries.get(i) for i in e.geometry_ids) if g is not None and g.bounds_min and g.bounds_max]
    if e.type not in _OBJECTS or not geoms:
        return None
    lo = tuple(min(getattr(g.bounds_min, a) for g in geoms) for a in "xyz")
    hi = tuple(max(getattr(g.bounds_max, a) for g in geoms) for a in "xyz")
    wall = e.type == EntityType.WALL
    if wall and min(hi[i] - lo[i] for i in horiz) > MAX_WALL_BOX_M:
        return None
    labels = " ".join([e.name, *e.semantic_labels]).lower()
    container = not wall and any(w in labels for w in _CONTAINER_WORDS) and "handle" not in labels
    # no step of this pipeline observes the inside of a closed container, so interior_observed stays False
    return Box(e.id, lo, hi, is_container=container, is_wall=wall)


def record_relations(world: WorldIR, *, metric: bool, up_known: bool, up_axis: int = 1) -> dict:
    """Mutates ``world``; idempotent. Returns (and records in ``world.metadata["relations"]``) what happened."""
    if not (metric and up_known):
        fact = {"status": "skipped", "reason": "needs a metric scale and a known up axis"}
    else:
        horiz = (0, 2) if up_axis == 1 else (0, 1)
        boxes = [b for b in (_box(world, e, horiz) for e in world.entities.values()) if b is not None]
        written = 0
        for a, kind, b in derive_relations(boxes, up_axis=up_axis):
            rels = world.entities[a].relationships
            if any(r.target_id == b and r.kind == _KIND[kind] for r in rels):
                continue
            rels.append(Relationship(_KIND[kind], b, confidence=None, provenance=Provenance.INFERRED,
                                     metadata={"relation": kind, "source": "world_ir.relations"}))
            written += 1
        for bx in boxes:
            if state := interior_state(bx):
                world.entities[bx.id].extra_fields["interior"] = state
        fact = {"status": "ran", "boxes": len(boxes), "relations_added": written}
    world.metadata["relations"] = fact
    return fact
