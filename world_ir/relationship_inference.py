"""Evidence-recorded relationship inference between building elements.

Each inference reads the CURRENT geometry (oriented footprints, never boxes alone), judges it with the verdict
functions of `spatial_geometry` and returns `InferredRelation` records that carry everything needed to audit them:
the algorithm and version, the thresholds and tolerances used, the coordinate frame/units/scale the comparison ran
in, the measured quantities, and the evidence class (CONFIRMED / CANDIDATE / UNKNOWN / REJECTED). Nothing is written
to the world: `apply_relations` is the single, explicit step that stores relations, and by default stores only
CONFIRMED and CANDIDATE ones, each labelled as such. When several candidates compete (a room that fits two storeys, a
door touching two walls) all are returned flagged `ambiguous`; none is chosen for the caller.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from world_ir.schema_v1 import EntityType, Relationship, RelationshipKind as K
from world_ir.spatial_geometry import (
    Footprint, RelationEvidence as E, RelationVerdict, footprint_of, judge_adjacency, judge_overlap,
    vertical_overlap, _ring_boundary_distance,
)
from world_ir.spatial_index import GridIndex

_SPACES = {EntityType.ROOM, EntityType.CORRIDOR}
_LEVELS = {EntityType.STOREY, EntityType.LEVEL}
_OPENINGS = {EntityType.DOOR, EntityType.WINDOW, EntityType.OPENING}
ALGORITHM_VERSION = "1"


@dataclass(frozen=True)
class InferenceConfig:
    adjacency_touch_tol_m: float = 0.5      # rooms separated by a wall of up to ~0.5 m still count as adjacent
    adjacency_max_gap_m: float = 1.5
    wall_boundary_tol_m: float = 0.3        # a wall slab within this distance of a room's boundary bounds the room
    opening_touch_tol_m: float = 0.15
    storey_elevation_slack_m: float = 0.5
    stair_min_plan_overlap_m2: float = 0.5
    include_unknown: bool = False           # also return UNKNOWN verdicts (frame/unit/scale conflicts, invalid footprints)


@dataclass(frozen=True)
class InferredRelation:
    source: str
    relation: str                           # a name from relationship_semantics.SPECS
    target: str
    verdict: RelationVerdict
    algorithm: str
    thresholds: Dict[str, float]
    frame: str
    units: str
    metric_status: str
    ambiguous: bool = False
    candidates_in_group: Tuple[str, ...] = ()

    def metadata(self) -> dict:
        return {"evidence_class": self.verdict.evidence.value, "evidence_basis": self.verdict.basis, "measured": dict(self.verdict.measured),
                "algorithm": f"{self.algorithm}/{ALGORITHM_VERSION}", "thresholds": dict(self.thresholds),
                "tolerances": {k: v for k, v in self.thresholds.items() if k.endswith("_m")},
                "frame": self.frame or "unrecorded", "units": self.units or "unrecorded", "metric_status": self.metric_status or "unrecorded",
                "ambiguous": self.ambiguous, "competing_with": list(self.candidates_in_group)}


def _fps(world, v_axis, store) -> Dict[str, Footprint]:
    return {eid: f for eid, e in world.entities.items() if (f := footprint_of(world, e, v_axis, store)) is not None}


def _rel(src, name, tgt, verdict, algo, thr, fa, ambiguous=False, group=()) -> InferredRelation:
    return InferredRelation(src, name, tgt, verdict, algo, dict(thr), fa.frame, fa.units, fa.metric_status, ambiguous, tuple(group))


def _keep(verdict: RelationVerdict, cfg: InferenceConfig) -> bool:
    return verdict.evidence in (E.CONFIRMED, E.CANDIDATE) or (cfg.include_unknown and verdict.evidence is E.UNKNOWN)


def _plan_boxes(fps: Dict[str, Footprint], ids: Iterable[str]):
    out = {}
    for i in ids:
        p = fps[i].polygon
        out[i] = ((min(x for x, _ in p), min(y for _, y in p), fps[i].zlo if fps[i].zlo is not None else -1e12),
                  (max(x for x, _ in p), max(y for _, y in p), fps[i].zhi if fps[i].zhi is not None else 1e12))
    return out


def infer_room_adjacency(world, v_axis: int, store=None, cfg: InferenceConfig = InferenceConfig()) -> List[InferredRelation]:
    fps = _fps(world, v_axis, store)
    spaces = sorted(i for i, e in world.entities.items() if e.type in _SPACES and i in fps)
    thr = {"touch_tol_m": cfg.adjacency_touch_tol_m, "max_gap_m": cfg.adjacency_max_gap_m}
    out = []
    for a, b in GridIndex(_plan_boxes(fps, spaces)).candidate_pairs(cfg.adjacency_max_gap_m):
        vo = vertical_overlap(fps[a], fps[b])
        if vo is not None and vo < 0.1:
            continue                     # stacked rooms touch at the slab but are not on the same level: see vertical connectivity
        v = judge_adjacency(fps[a], fps[b], cfg.adjacency_touch_tol_m, cfg.adjacency_max_gap_m)
        if _keep(v, cfg):
            out.append(_rel(a, "ADJACENT_TO", b, v, "room_adjacency", thr, fps[a]))
    return out


def infer_wall_room_association(world, v_axis: int, store=None, cfg: InferenceConfig = InferenceConfig()) -> List[InferredRelation]:
    """space BOUNDED_BY wall (derived relation): the wall slab lies on the room's boundary ring."""
    fps = _fps(world, v_axis, store)
    walls = sorted(i for i, e in world.entities.items() if e.type is EntityType.WALL and i in fps)
    thr = {"boundary_tol_m": cfg.wall_boundary_tol_m}
    out = []
    boxes = _plan_boxes(fps, walls)
    idx = GridIndex(boxes)
    for sid in sorted(i for i, e in world.entities.items() if e.type in _SPACES and i in fps):
        room = fps[sid]
        sb = _plan_boxes(fps, [sid])[sid]
        for wid in sorted(idx.query(sb, cfg.wall_boundary_tol_m)):
            w = fps[wid]
            vo = vertical_overlap(room, w)
            if vo is not None and vo < 0.1:
                continue
            gap = max(min(_ring_boundary_distance(p, room.polygon) for p in w.polygon), 0.0)
            if gap > cfg.wall_boundary_tol_m:
                continue
            ev = E.CONFIRMED if room.exact and w.exact else E.CANDIDATE
            v = RelationVerdict(ev, "wall slab on the room boundary" if ev is E.CONFIRMED else f"bounds only ({room.basis}/{w.basis})", {"boundary_gap_m": gap})
            out.append(_rel(sid, "BOUNDED_BY", wid, v, "wall_room_association", thr, room))
    return out


def _group_ambiguous(rels: List[InferredRelation], key) -> List[InferredRelation]:
    groups: Dict[str, List[InferredRelation]] = {}
    for r in rels:
        groups.setdefault(key(r), []).append(r)
    out = []
    for g in groups.values():
        names = tuple(sorted(r.target for r in g))
        amb = len(g) > 1
        out += [InferredRelation(r.source, r.relation, r.target, r.verdict, r.algorithm, r.thresholds, r.frame, r.units, r.metric_status, amb, names if amb else ())
                for r in g]
    return out


def infer_storey_membership(world, v_axis: int, store=None, cfg: InferenceConfig = InferenceConfig()) -> List[InferredRelation]:
    """room PART_OF storey: the room's floor elevation lies in the storey's z band and their plan footprints overlap."""
    fps = _fps(world, v_axis, store)
    storeys = sorted(i for i, e in world.entities.items() if e.type in _LEVELS and i in fps and fps[i].zlo is not None)
    thr = {"elevation_slack_m": cfg.storey_elevation_slack_m}
    found: List[InferredRelation] = []
    for sid in sorted(i for i, e in world.entities.items() if e.type in _SPACES and i in fps and fps[i].zlo is not None):
        room = fps[sid]
        for lid in storeys:
            lv = fps[lid]
            hi = max(lv.zlo + cfg.storey_elevation_slack_m, lv.zhi - cfg.storey_elevation_slack_m)   # half-open: a floor at the slab belongs to the storey above
            if not (lv.zlo - cfg.storey_elevation_slack_m <= room.zlo <= hi):
                continue
            plan = judge_overlap(room, lv, min_fraction=1e-9, ignore_vertical=True)
            if plan.evidence is E.REJECTED:
                continue
            ev = E.CONFIRMED if plan.evidence is E.CONFIRMED and room.exact and lv.exact else (E.UNKNOWN if plan.evidence is E.UNKNOWN else E.CANDIDATE)
            v = RelationVerdict(ev, f"floor elevation {room.zlo:.2f} in storey band [{lv.zlo:.2f}, {lv.zhi:.2f}]; plan {plan.basis}", {"room_floor_z": room.zlo, **plan.measured})
            if _keep(v, cfg):
                found.append(_rel(sid, "PART_OF", lid, v, "storey_membership", thr, room))
    return _group_ambiguous(found, lambda r: r.source)


def infer_vertical_connectivity(world, v_axis: int, store=None, cfg: InferenceConfig = InferenceConfig()) -> List[InferredRelation]:
    """space CONNECTS space across storeys through a STAIRS entity that spans both and overlaps both in plan."""
    fps = _fps(world, v_axis, store)
    spaces = sorted(i for i, e in world.entities.items() if e.type in _SPACES and i in fps and fps[i].zlo is not None)
    thr = {"min_plan_overlap_m2": cfg.stair_min_plan_overlap_m2}
    out: List[InferredRelation] = []
    for sid in sorted(i for i, e in world.entities.items() if e.type is EntityType.STAIRS and i in fps and fps[i].zlo is not None):
        st = fps[sid]
        touched = []
        for rid in spaces:
            r = fps[rid]
            if not (r.zlo - 0.1 <= st.zhi and st.zlo <= r.zhi + 0.1):
                continue
            plan = judge_overlap(st, r, min_fraction=1e-9, ignore_vertical=True)
            if plan.evidence in (E.CONFIRMED, E.CANDIDATE):
                area = plan.measured.get("overlap_area")          # only an exact footprint measures an area; a bound cannot be thresholded
                if area is None or area >= cfg.stair_min_plan_overlap_m2:
                    touched.append((rid, plan, r))
        for i, (a, pa, ra) in enumerate(touched):
            for b, pb, rb in touched[i + 1:]:
                if abs(ra.zlo - rb.zlo) < 0.5:
                    continue                                  # same floor: not a vertical connection
                ev = E.CONFIRMED if pa.evidence is E.CONFIRMED and pb.evidence is E.CONFIRMED and st.exact else E.CANDIDATE
                out.append(_rel(a, "CONNECTS", b, RelationVerdict(ev, f"stairs {sid} overlap both spaces and span their floor levels", {"via_z_span": st.zhi - st.zlo}),
                                "vertical_connectivity", thr, ra))
    return out


def infer_opening_hosts(world, v_axis: int, store=None, cfg: InferenceConfig = InferenceConfig()) -> List[InferredRelation]:
    """opening HOSTED_BY wall: the nearest walls whose footprint the opening touches; several => ambiguous."""
    fps = _fps(world, v_axis, store)
    walls = sorted(i for i, e in world.entities.items() if e.type is EntityType.WALL and i in fps)
    thr = {"touch_tol_m": cfg.opening_touch_tol_m, "max_gap_m": cfg.opening_touch_tol_m}
    found: List[InferredRelation] = []
    for oid in sorted(i for i, e in world.entities.items() if e.type in _OPENINGS and i in fps):
        for wid in walls:
            v = judge_adjacency(fps[oid], fps[wid], cfg.opening_touch_tol_m, cfg.opening_touch_tol_m)
            if _keep(v, cfg):
                found.append(_rel(oid, "HOSTED_BY", wid, v, "opening_host", thr, fps[oid]))
    return _group_ambiguous(found, lambda r: r.source)


def infer_all(world, v_axis: int, store=None, cfg: InferenceConfig = InferenceConfig()) -> List[InferredRelation]:
    out: List[InferredRelation] = []
    for f in (infer_room_adjacency, infer_wall_room_association, infer_storey_membership, infer_vertical_connectivity, infer_opening_hosts):
        out += f(world, v_axis, store, cfg)
    return out


_STORED = {"ADJACENT_TO": K.ADJACENT_TO, "CONNECTS": K.CONNECTS, "PART_OF": K.PART_OF, "HOSTED_BY": K.PART_OF}


def apply_relations(world, relations: Iterable[InferredRelation], classes=(E.CONFIRMED, E.CANDIDATE), include_ambiguous: bool = False):
    """A COPY of `world` with the selected relations stored (derived relations like BOUNDED_BY are never stored).
    Ambiguous ones are skipped unless asked for; every stored relationship carries its full evidence record."""
    out = copy.deepcopy(world)
    for r in relations:
        kind = _STORED.get(r.relation)
        if kind is None or r.verdict.evidence not in classes or (r.ambiguous and not include_ambiguous):
            continue
        ent = out.entities[r.source]
        if any(x.kind is kind and x.target_id == r.target for x in ent.relationships):
            continue
        from provenance import Provenance

        ent.relationships.append(Relationship(kind, r.target, confidence=None, provenance=Provenance.INFERRED, metadata=r.metadata()))
    return out
