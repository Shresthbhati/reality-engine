"""Semantic / physical consistency findings: where an entity and its geometry contradict each other.

Every finding states WHAT conflicts, WHICH entities and artifacts are involved, WHETHER it is `confirmed` (exact
geometry proves it, or a distance lower bound proves it) or `suspected` (a bound or heuristic points at it but cannot
prove it), the basis, and what would resolve it. Nothing here edits the world, and a heuristic is never promoted to
a physical fact: bounds-only evidence produces `suspected`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from world_ir.invalidation import stale_representations
from world_ir.relationship_semantics import verify_relationships
from world_ir.representations import representation_conflicts
from world_ir.schema_v1 import EntityType, RelationshipKind as K
from world_ir.spatial_index import GridIndex
from world_ir.spatial_geometry import (
    RelationEvidence as E, footprint_of, judge_adjacency, judge_overlap, max_outside_distance, vertical_overlap,
)

_SPACES = {EntityType.ROOM, EntityType.CORRIDOR}
_OPENINGS = {EntityType.DOOR, EntityType.WINDOW, EntityType.OPENING}
_SURFACES = {EntityType.WALL, EntityType.FLOOR, EntityType.CEILING}
_LEVELS = {EntityType.STOREY, EntityType.LEVEL}
_HOST_LINKS = {K.PART_OF, K.ATTACHED_TO, K.EMBEDDED_IN, K.MOUNTED_ON}


@dataclass(frozen=True)
class Finding:
    code: str
    conflict: str
    entities: Tuple[str, ...]
    artifacts: Tuple[str, ...]          # geometry ids / payload uris that support the finding
    status: str                         # "confirmed" | "suspected"
    basis: str
    resolution: str

    def to_dict(self) -> dict:
        return {"code": self.code, "conflict": self.conflict, "entities": list(self.entities), "artifacts": list(self.artifacts),
                "status": self.status, "basis": self.basis, "resolution": self.resolution}


def _arts(world, *eids: str) -> Tuple[str, ...]:
    return tuple(sorted({g for e in eids if e in world.entities for g in world.entities[e].geometry_ids if g in world.geometries}))


def _z(v, default):
    """Index z for a footprint whose height is unknown: unbounded, so the pair is never wrongly excluded."""
    return default if v is None else v


def consistency_findings(world, store=None, v_axis: Optional[int] = None) -> List[Finding]:
    from world_ir.validation import _up_axis

    axis = _up_axis(world) if v_axis is None else v_axis
    fps = {eid: footprint_of(world, e, axis, store) for eid, e in world.entities.items()}
    out: List[Finding] = []
    ids = sorted(world.entities)

    # 1-2. openings against their hosts (and a better host nearby)
    walls = [i for i in ids if world.entities[i].type is EntityType.WALL and fps[i] is not None]
    for eid in ids:
        e, fo = world.entities[eid], fps[eid]
        if e.type not in _OPENINGS or fo is None:
            continue
        props = e.custom_properties if isinstance(e.custom_properties, dict) else {}
        hosts = [h for h in dict.fromkeys([props.get("host_wall_id"), *[r.target_id for r in e.relationships if r.kind in _HOST_LINKS]])
                 if h in world.entities and world.entities[h].type in _SURFACES and fps.get(h) is not None]
        for hid in hosts:
            fh = fps[hid]
            verdict = judge_adjacency(fo, fh, touch_tol=0.15, max_gap=0.5)
            if verdict.evidence is E.REJECTED:
                alt = {w: judge_adjacency(fo, fps[w], 0.15, 0.5).evidence for w in walls if w != hid}
                better = sorted((w for w, ev in alt.items() if ev in (E.CONFIRMED, E.CANDIDATE)), key=lambda w: (alt[w] is not E.CONFIRMED, w))
                out.append(Finding(
                    "opening_outside_host", f"{eid} is recorded as hosted by {hid} but lies outside it", (eid, hid, *better[:1]),
                    _arts(world, eid, hid), "confirmed", f"{verdict.basis} ({fo.basis} vs {fh.basis}; {verdict.measured})",
                    (f"reassign the host to {better[0]}" + ("" if alt[better[0]] is E.CONFIRMED else " (candidate: the opening's footprint is only a bound)"))
                    if better else f"move/re-detect {eid}, or drop its link to {hid}"))
            elif fh.exact:
                out_d = max_outside_distance(fh.polygon, fo.polygon)
                if out_d > 0.25:
                    out.append(Finding("opening_exceeds_host", f"{eid} extends {out_d:.2f} m past the plan footprint of {hid}", (eid, hid),
                                       _arts(world, eid, hid), "suspected", "the opening's footprint is only a bound; the host is exact",
                                       f"measure the opening's true extent or split it across hosts"))

    # 3. spaces that occupy the same region
    spaces = [i for i in ids if world.entities[i].type in _SPACES and fps[i] is not None]
    plan = {sid: ((min(x for x, _ in fps[sid].polygon), min(y for _, y in fps[sid].polygon), _z(fps[sid].zlo, -1e12)),
                  (max(x for x, _ in fps[sid].polygon), max(y for _, y in fps[sid].polygon), _z(fps[sid].zhi, 1e12))) for sid in spaces}
    for a, b in GridIndex(plan).candidate_pairs(0.0):
        vo = vertical_overlap(fps[a], fps[b])
        if vo is not None and vo < 0.1:
            continue
        if any(r.target_id == b and r.kind in (K.OVERLAPS, K.CONTAINS, K.INSIDE, K.PART_OF) for r in world.entities[a].relationships) \
           or any(r.target_id == a and r.kind in (K.OVERLAPS, K.CONTAINS, K.INSIDE, K.PART_OF) for r in world.entities[b].relationships):
            continue
        v = judge_overlap(fps[a], fps[b])
        if v.evidence in (E.CONFIRMED, E.CANDIDATE):
            out.append(Finding("spaces_share_region", f"{a} and {b} occupy overlapping plan regions on the same floor", (a, b), _arts(world, a, b),
                               "confirmed" if v.evidence is E.CONFIRMED else "suspected", f"{v.basis} {v.measured}",
                               "merge them, correct one footprint, or record an explicit OVERLAPS relationship"))

    # 4. room on an incompatible storey (floor elevation outside the storey's measured band)
    for eid in spaces:
        for r in world.entities[eid].relationships:
            tgt = world.entities.get(r.target_id)
            if tgt is not None and tgt.type in _LEVELS and r.kind in (K.PART_OF, K.INSIDE) and fps.get(r.target_id) and fps[eid].zlo is not None:
                lo, hi = fps[r.target_id].zlo, fps[r.target_id].zhi
                if lo is not None and not (lo - 0.5 <= fps[eid].zlo <= hi + 0.5):
                    out.append(Finding("room_on_wrong_storey", f"{eid} floor {fps[eid].zlo:.2f} is outside storey {r.target_id} band [{lo:.2f}, {hi:.2f}]",
                                       (eid, r.target_id), _arts(world, eid, r.target_id), "suspected",
                                       "storey geometry may be a thin slab: elevation compared with a 0.5 m slack", "re-assign the room to the storey at its elevation"))

    # 5. floors above ceilings (per room, by recorded links either direction)
    linked = {}
    for eid in ids:
        for r in world.entities[eid].relationships:
            if r.kind in (K.PART_OF, K.INSIDE) and r.target_id in world.entities:
                linked.setdefault(r.target_id, set()).add(eid)
            if r.kind is K.CONTAINS and r.target_id in world.entities:
                linked.setdefault(eid, set()).add(r.target_id)
    for room in spaces:
        mem = linked.get(room, set())
        fl = [m for m in mem if world.entities[m].type is EntityType.FLOOR and fps.get(m) and fps[m].zhi is not None]
        ce = [m for m in mem if world.entities[m].type is EntityType.CEILING and fps.get(m) and fps[m].zlo is not None]
        for f in sorted(fl):
            for c in sorted(ce):
                if fps[f].zhi > fps[c].zlo + 1e-6:
                    out.append(Finding("floor_above_ceiling", f"floor {f} top {fps[f].zhi:.2f} is above ceiling {c} bottom {fps[c].zlo:.2f} in room {room}",
                                       (room, f, c), _arts(world, f, c), "confirmed", "vertical extents of the stored geometries",
                                       "swap or correct the floor/ceiling classification or heights"))

    # 6. CONNECTS between spaces with no geometric support
    for eid in spaces:
        for r in world.entities[eid].relationships:
            if r.kind is K.CONNECTS and r.target_id in fps and fps[r.target_id] is not None and world.entities[r.target_id].type in _SPACES:
                vo = vertical_overlap(fps[eid], fps[r.target_id])
                if vo is not None and vo < 0.1:
                    continue  # stairs / lifts connect different floors; judged elsewhere
                v = judge_adjacency(fps[eid], fps[r.target_id], touch_tol=0.5, max_gap=1.5)
                if v.evidence is E.REJECTED:
                    out.append(Finding("connection_without_geometry", f"{eid} CONNECTS {r.target_id} but the spaces are not within reach of an opening",
                                       (eid, r.target_id), _arts(world, eid, r.target_id), "confirmed", f"{v.basis} {v.measured}",
                                       "add the connecting opening, or remove the relationship"))

    # 7. contradictory representations of one entity
    for eid, ga, gb, status in representation_conflicts(world):
        out.append(Finding("representations_disagree", f"geometries {ga} and {gb} of {eid} do not describe the same place", (eid,), (ga, gb),
                           status, "declared bounds of the two representations", "re-derive one from the other, or split into two entities"))

    # 8. stale derived representations
    for gid, src, why in stale_representations(world):
        owners = tuple(sorted(e for e, ent in world.entities.items() if gid in ent.geometry_ids))
        out.append(Finding("stale_representation", f"{gid} was derived from {src}: {why}", owners, (gid, src),
                           "confirmed" if why.startswith("stale") else "suspected", why, f"re-derive {gid} from {src}"))

    # 9. relationships recorded CONFIRMED that current geometry rejects
    for c in verify_relationships(world, axis, store):
        if c["status"] == "contradicted":
            out.append(Finding("confirmed_relationship_contradicted", f"{c['source']} {c['kind']} {c['target']} was CONFIRMED but current geometry rejects it",
                               (c["source"], c["target"]), _arts(world, c["source"], c["target"]), "confirmed", c["basis"],
                               "re-run relationship inference after the correction, or retract the relationship"))
    return sorted(out, key=lambda f: (f.code, f.entities, f.status))
