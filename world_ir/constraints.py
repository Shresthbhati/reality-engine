"""P111 architectural constraint checks for the ``compile_validate`` stage.

Returned as data (``ConstraintViolation``), never raised: an ``error`` violation makes the stage ``degraded``
(see ``violations_to_segment_fields``), a ``warning`` is only counted in the stage metrics.

Inventory (what already existed, so this module adds only the gaps):
  - ``validation._check_invariants`` invariant 7 blocks an opening with no surface, but only once the world has any
    surface and it accepts floors/ceilings as hosts; ``topology.revalidate_merged_topology`` (dangling_opening,
    opening_exceeds_host_wall) is a merge-time pass not run by ``compile_validate`` and only compares widths.
  - ``validation._check_cross_entity_consistency`` checks opening HEIGHT against the host wall (warning).
  - Nothing compared an opening's position along the wall, a wall base to its storey floor, or stair/storey links.
Added here: opening_without_host_wall, opening_outside_host_wall, wall_base_not_at_storey_floor,
stair_not_connecting_two_storeys.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot

from world_ir import WorldIR
from world_ir.schema_v1 import EntityType, RelationshipKind
from world_ir.validation import _entity_aabb

_OPENINGS = (EntityType.DOOR, EntityType.WINDOW, EntityType.OPENING)


@dataclass(frozen=True)
class ConstraintConfig:
    """Tolerances in metres. ``floor_tolerance_m`` matches perception.architecture.room_graph's floor-height band."""
    floor_tolerance_m: float = 0.05
    extent_tolerance_m: float = 0.05
    join_tolerance_m: float = 0.05         # endpoints this close are the same corner
    connectivity_tolerance_m: float = 0.5  # largest gap still reported as a missing wall join


@dataclass(frozen=True)
class ConstraintViolation:
    code: str
    entity_ids: tuple[str, ...]
    message: str
    severity: str  # "error" | "warning"


def _host_id(world: WorldIR, opening) -> str | None:
    cp = opening.custom_properties or {}
    host = cp.get("host_wall_id") or cp.get("surface_id")
    if host:
        return host
    for rel in opening.relationships:
        if rel.kind is RelationshipKind.ATTACHED_TO and rel.target_id in world.entities:
            return rel.target_id
    # the compiler wires a promoted window to its host wall(s) with PART_OF (struct plane and/or layout slab); a door that
    # is PART_OF a room is not hosted by it, so only a WALL target counts
    for rel in opening.relationships:
        tgt = world.entities.get(rel.target_id)
        if rel.kind is RelationshipKind.PART_OF and tgt is not None and tgt.type is EntityType.WALL:
            return rel.target_id
    return None


def _long_axis_span(box) -> tuple[int, float, float]:
    lo, hi = box
    axis = 0 if (hi[0] - lo[0]) >= (hi[1] - lo[1]) else 1
    return axis, lo[axis], hi[axis]


def _wall_storey(world: WorldIR, wall_id: str) -> str | None:
    sid = (world.entities[wall_id].custom_properties or {}).get("storey_id")
    if sid in world.entities:
        return sid
    rooms = {e.id for e in world.entities.values()
             if wall_id in ((e.custom_properties or {}).get("boundary_element_ids") or ())}
    for e in sorted(world.entities.values(), key=lambda x: x.id):
        if e.type is EntityType.STOREY and any(
                r.kind is RelationshipKind.CONTAINS and (r.target_id == wall_id or r.target_id in rooms)
                for r in e.relationships):
            return e.id
    return None


def _wall_segment(world: WorldIR, entity_id: str) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """The wall's 2D ground segment from its slab, else the long axis of its box."""
    entity = world.entities.get(entity_id)
    if entity is None:
        return None
    slab = (entity.custom_properties or {}).get("wall_slab") or {}
    start, end = slab.get("start_xyz_m"), slab.get("end_xyz_m")
    if start and end and len(start) >= 2 and len(end) >= 2:
        return (float(start[0]), float(start[1])), (float(end[0]), float(end[1]))
    box = _entity_aabb(world, entity)
    if box is None:
        return None
    axis, lo, hi = _long_axis_span(box)
    mid = (box[0][1 - axis] + box[1][1 - axis]) / 2.0
    return ((lo, mid), (hi, mid)) if axis == 0 else ((mid, lo), (mid, hi))


def _room_enclosure_violations(world: WorldIR, tol: float) -> list[ConstraintViolation]:
    """A room's boundary_element_ids must resolve to walls that close one loop; otherwise it is a warning
    (an incomplete room stays representable, it is just not enclosed)."""
    out: list[ConstraintViolation] = []
    for eid in sorted(world.entities):
        room = world.entities[eid]
        if room.type is not EntityType.ROOM:
            continue
        ids = [str(i) for i in ((room.custom_properties or {}).get("boundary_element_ids") or [])]
        if not ids:
            continue
        segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
        complete = True
        for wid in ids:
            wall = world.entities.get(wid)
            segment = _wall_segment(world, wid) if wall is not None and wall.type is EntityType.WALL else None
            if segment is None:
                complete = False
                break
            segments.append(segment)
        closed = False
        if complete and len(segments) >= 3:
            def key(p: tuple[float, float]) -> tuple[float, float]:
                return round(p[0] / tol), round(p[1] / tol)
            uses: dict[tuple[float, float], int] = {}
            for a, b in segments:
                uses[key(a)] = uses.get(key(a), 0) + 1
                uses[key(b)] = uses.get(key(b), 0) + 1
            closed = all(count == 2 for count in uses.values())
        if not closed:
            out.append(ConstraintViolation(
                "room_enclosure_incomplete", (eid, *ids),
                f"room {eid} boundary is not a closed loop of existing walls (boundary={ids})", "warning"))
    return out


def _relationship_cycle_violations(world: WorldIR) -> list[ConstraintViolation]:
    """CONTAINS is a hierarchy: a cycle is a contradiction (A contains B contains A)."""
    edges: dict[str, list[str]] = {}
    for eid, entity in world.entities.items():
        for rel in entity.relationships:
            if rel.kind is RelationshipKind.CONTAINS and rel.target_id in world.entities:
                edges.setdefault(eid, []).append(rel.target_id)
    cycles: set[tuple[str, ...]] = set()

    def walk(start: str, node: str, path: tuple[str, ...]) -> None:
        for nxt in edges.get(node, ()):
            if nxt == start:
                cycles.add(tuple(sorted(path)))
            elif nxt not in path and len(path) <= len(world.entities):
                walk(start, nxt, path + (nxt,))

    for start in sorted(edges):
        walk(start, start, (start,))
    return [ConstraintViolation(
        "contradictory_relationship", cycle,
        "containment cycle: " + " -> ".join(cycle + (cycle[0],)), "error") for cycle in sorted(cycles)]


def _wall_gap_violations(world: WorldIR, join_tol: float, max_gap: float) -> list[ConstraintViolation]:
    """Two collinear walls whose nearest ends are apart by more than a join tolerance but no more than
    max_gap look like one wall with a missing piece; report the orphaned end pair."""
    walls = [(eid, seg) for eid in sorted(world.entities)
             if world.entities[eid].type is EntityType.WALL and (seg := _wall_segment(world, eid)) is not None]
    out: list[ConstraintViolation] = []
    for i, (id1, (a1, b1)) in enumerate(walls):
        d1 = (b1[0] - a1[0], b1[1] - a1[1])
        n1 = hypot(*d1) or 1.0
        for id2, (a2, b2) in walls[i + 1:]:
            gap = min(hypot(p[0] - q[0], p[1] - q[1]) for p in (a1, b1) for q in (a2, b2))
            if not (join_tol < gap <= max_gap):
                continue
            d2 = (b2[0] - a2[0], b2[1] - a2[1])
            n2 = hypot(*d2) or 1.0
            if abs(d1[0] * d2[1] - d1[1] * d2[0]) / (n1 * n2) > 0.05:
                continue  # not collinear: a genuine corner, not a missing piece
            out.append(ConstraintViolation(
                "wall_connectivity_gap", (id1, id2),
                f"walls {id1} and {id2} have a {gap:.2f}m gap between their nearest ends", "warning"))
    return out


def _stair_storeys(world: WorldIR, stair_id: str) -> set[str]:
    out = {r.target_id for r in world.entities[stair_id].relationships
           if r.target_id in world.entities and world.entities[r.target_id].type is EntityType.STOREY}
    for e in world.entities.values():
        if e.type is EntityType.STOREY and any(r.target_id == stair_id for r in e.relationships):
            out.add(e.id)
    return out


def check_architectural_constraints(world: WorldIR, config: ConstraintConfig = ConstraintConfig()) -> list[ConstraintViolation]:
    out: list[ConstraintViolation] = []
    tol = config.extent_tolerance_m
    for eid in sorted(world.entities):
        e = world.entities[eid]
        if e.type in _OPENINGS:
            host_id = _host_id(world, e)
            host = world.entities.get(host_id) if host_id else None
            if host is None or host.type is not EntityType.WALL:
                out.append(ConstraintViolation(
                    "opening_without_host_wall", (eid,),
                    f"opening {eid} has no host wall (host={host_id!r})", "error"))
                continue
            ob, wb = _entity_aabb(world, e), _entity_aabb(world, host)
            if ob is None or wb is None:
                continue
            axis, w_lo, w_hi = _long_axis_span(wb)
            if ob[0][axis] < w_lo - tol or ob[1][axis] > w_hi + tol:
                out.append(ConstraintViolation(
                    "opening_outside_host_wall", (eid, host_id),
                    f"opening {eid} spans {ob[0][axis]:.2f}..{ob[1][axis]:.2f}m along host wall {host_id} "
                    f"({w_lo:.2f}..{w_hi:.2f}m)", "error"))
        elif e.type is EntityType.WALL:
            sid, box = _wall_storey(world, eid), _entity_aabb(world, e)
            floor = (world.entities[sid].custom_properties or {}).get("floor_height_m") if sid else None
            if box is None or not isinstance(floor, (int, float)):
                continue
            if abs(box[0][2] - float(floor)) > config.floor_tolerance_m:
                out.append(ConstraintViolation(
                    "wall_base_not_at_storey_floor", (eid, sid),
                    f"wall {eid} base z={box[0][2]:.2f}m is not at storey {sid} floor {float(floor):.2f}m "
                    f"(tolerance {config.floor_tolerance_m}m)", "error"))
    storeys = [i for i, x in world.entities.items() if x.type is EntityType.STOREY]
    for eid in sorted(i for i, x in world.entities.items() if x.type is EntityType.STAIRS):
        linked = _stair_storeys(world, eid)
        if len(linked) < 2:
            # a single-storey world has nothing to connect to: flag it, but do not degrade the job
            out.append(ConstraintViolation(
                "stair_not_connecting_two_storeys", (eid,),
                f"stair {eid} is linked to {len(linked)} storey(s); a stair must connect two",
                "error" if len(storeys) >= 2 else "warning"))
    out.extend(_room_enclosure_violations(world, config.join_tolerance_m))
    out.extend(_relationship_cycle_violations(world))
    out.extend(_wall_gap_violations(world, config.join_tolerance_m, config.connectivity_tolerance_m))
    return out


def violations_to_segment_fields(violations: list[ConstraintViolation]) -> tuple[list[str], dict[str, float]]:
    """Stage fields: only errors become stage warnings (=> ``degraded``); both severities are counted in metrics."""
    errors = [v for v in violations if v.severity == "error"]
    warnings = [f"constraint {v.code}: {v.message}" for v in errors]
    metrics = {"constraint_errors": float(len(errors)),
               "constraint_warnings": float(len(violations) - len(errors))}
    return warnings, metrics
