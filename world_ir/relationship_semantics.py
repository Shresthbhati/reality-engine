"""Formal semantics of spatial relationships, evidence classes on stored relationships, and their verification.

The vocabulary the program asked for (CONTAINS, INSIDE, ADJACENT_TO, CONNECTED_TO, INTERSECTS, OVERLAPS, SUPPORTS,
ATTACHED_TO, HOSTED_BY, OPENING_IN, BOUNDED_BY, ABOVE, BELOW, PART_OF, ENCLOSES, CONNECTS) is NOT a second schema.
Every name resolves to exactly one of:

  stored    a `RelationshipKind` already persisted on `Entity.relationships` (`kind`),
  alias     another name for a stored kind, with a type constraint (`OPENING_IN` = PART_OF from an opening to a wall),
  derived   computed from geometry on demand and never stored, because a stored copy would go stale on the next
            correction (ABOVE/BELOW from plan overlap + z order, BOUNDED_BY from a wall touching a room boundary).

Inverse perspectives are DIFFERENT records, not the same one read backwards: `HOSTED_BY` (opening -> wall) and
`HOSTS` (wall -> opening) are separate statements and either may exist without the other; only the stored one is
evidence. Nothing here assumes symmetry unless `symmetric=True` in the spec.

Evidence class on a stored relationship lives in `Relationship.metadata["evidence_class"]` (CONFIRMED / CANDIDATE /
UNKNOWN / REJECTED), with `evidence_basis` and `measured`. A relationship without the key is *unclassified legacy*,
reported as such and never reinterpreted as CONFIRMED.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from world_ir.schema_v1 import EntityType, Relationship, RelationshipKind
from world_ir.spatial_geometry import (
    Footprint, RelationEvidence, RelationVerdict, _ring_boundary_distance, footprint_of, judge_adjacency, judge_containment,
    judge_overlap,
)

K = RelationshipKind


@dataclass(frozen=True)
class RelationSpec:
    name: str
    storage: str                       # "stored" | "alias" | "derived"
    kind: Optional[RelationshipKind]   # the stored kind (None for derived)
    symmetric: bool
    inverse: Optional[str]             # name of the inverse PERSPECTIVE (a separate record)
    required_geometry: str             # what must exist to judge it
    required_evidence: str             # what CONFIRMED needs; anything weaker is CANDIDATE at best
    frame_units: str
    confidence: str
    validation: str
    invalidated_by: Tuple[str, ...]    # which changes make a stored instance stale
    source_types: Tuple[EntityType, ...] = ()
    target_types: Tuple[EntityType, ...] = ()


_FRAME = "same coordinate frame; units equal or unrecorded; metric and relative-scale geometry are never compared"
_CONF = "heuristic unless evidence_class=CONFIRMED; no covariance is implied"
_SPACES = (EntityType.ROOM, EntityType.CORRIDOR)
_OPENINGS = (EntityType.DOOR, EntityType.WINDOW, EntityType.OPENING)
_SURF = (EntityType.WALL, EntityType.FLOOR, EntityType.CEILING)

SPECS: Dict[str, RelationSpec] = {s.name: s for s in (
    RelationSpec("CONTAINS", "stored", K.CONTAINS, False, "INSIDE", "exact plan footprint of the container (+z range)",
                 "container footprint contains >= 98% of the child's footprint", _FRAME, _CONF, "judge_containment",
                 ("geometry of container", "geometry of child")),
    RelationSpec("INSIDE", "stored", K.INSIDE, False, "CONTAINS", "exact plan footprint of the container",
                 "child footprint inside the exact container footprint", _FRAME, _CONF, "judge_containment",
                 ("geometry of container", "geometry of child")),
    RelationSpec("ENCLOSES", "alias", K.CONTAINS, False, "INSIDE", "exact footprint of the enclosing space",
                 "space footprint contains the object", _FRAME, _CONF, "judge_containment",
                 ("geometry of space", "geometry of object"), _SPACES),
    RelationSpec("ADJACENT_TO", "stored", K.ADJACENT_TO, True, None, "exact plan footprints of both",
                 "plan gap <= touch tolerance and no vertical separation", _FRAME, _CONF, "judge_adjacency",
                 ("geometry of either end",)),
    RelationSpec("CONNECTS", "stored", K.CONNECTS, True, None, "an opening entity linking two spaces",
                 "an opening hosted in a wall that bounds both spaces", _FRAME, _CONF, "opening host + adjacency",
                 ("geometry of the opening", "geometry of either space")),
    RelationSpec("CONNECTED_TO", "alias", K.CONNECTS, True, None, "same as CONNECTS", "same as CONNECTS", _FRAME, _CONF,
                 "opening host + adjacency", ("geometry of the opening", "geometry of either space")),
    RelationSpec("OVERLAPS", "stored", K.OVERLAPS, True, None, "exact plan footprints (+z ranges) of both",
                 "exact footprint overlap > 15% of the smaller and >= 0.1 m shared height", _FRAME, _CONF,
                 "judge_overlap", ("geometry of either end",)),
    RelationSpec("INTERSECTS", "alias", K.CROSSES, True, None, "exact footprints or meshes of both",
                 "exact geometric intersection without support", _FRAME, _CONF, "judge_overlap",
                 ("geometry of either end",)),
    RelationSpec("SUPPORTS", "stored", K.SUPPORTS, False, "SUPPORTED_BY", "vertical contact: plan overlap + z gap within tolerance",
                 "exact footprints in plan and a measured contact height", _FRAME, _CONF, "cross_entity_vertical_support",
                 ("geometry of supporter", "geometry of supported")),
    RelationSpec("ATTACHED_TO", "stored", K.ATTACHED_TO, False, None, "footprints within a few centimetres of contact",
                 "contact measured on exact geometry", _FRAME, _CONF, "cross_entity_attachment_disconnected",
                 ("geometry of either end",)),
    RelationSpec("HOSTED_BY", "alias", K.PART_OF, False, "HOSTS", "footprint of the host surface and of the hosted element",
                 "hosted element lies within the host's exact footprint (+ z range)", _FRAME, _CONF,
                 "spatial_opening_not_on_host / spatial_opening_outside_host_bounds", ("geometry of host", "geometry of hosted"),
                 _OPENINGS, _SURF),
    RelationSpec("OPENING_IN", "alias", K.PART_OF, False, "HOSTS", "same as HOSTED_BY, host must be a wall",
                 "same as HOSTED_BY", _FRAME, _CONF, "spatial_opening_not_on_host", ("geometry of wall", "geometry of opening"),
                 _OPENINGS, (EntityType.WALL,)),
    RelationSpec("PART_OF", "stored", K.PART_OF, False, "CONTAINS", "none required for structural membership; footprints when asserted geometrically",
                 "declared membership, or exact containment", _FRAME, _CONF, "relationship_hierarchy_cycle + judge_containment",
                 ("membership of the container", "geometry of either end")),
    RelationSpec("BOUNDED_BY", "derived", None, False, "BOUNDS", "exact room polygon and wall slab footprints",
                 "wall slab within tolerance of the room boundary ring", _FRAME, "derived on demand; never stored",
                 "derive_bounded_by", ("geometry of the room", "geometry of the wall"), _SPACES, (EntityType.WALL,)),
    RelationSpec("ABOVE", "derived", None, False, "BELOW", "plan footprints and z ranges",
                 "plan overlap and lowest point of A >= highest point of B (within tolerance)", _FRAME,
                 "derived on demand; never stored", "derive_above", ("geometry of either end",)),
    RelationSpec("BELOW", "derived", None, False, "ABOVE", "same as ABOVE with arguments swapped", "same as ABOVE", _FRAME,
                 "derived on demand; never stored", "derive_above", ("geometry of either end",)),
)}

STORED_KINDS = frozenset(s.kind for s in SPECS.values() if s.kind is not None)


def spec_for(name: str) -> RelationSpec:
    return SPECS[name.upper()]


# --------------------------------------------------------------------------------------------- evidence on records

def evidence_class(rel: Relationship) -> Optional[RelationEvidence]:
    """The recorded evidence class, or None for an unclassified (legacy) relationship. Never defaulted to CONFIRMED."""
    raw = (rel.metadata or {}).get("evidence_class")
    try:
        return RelationEvidence(raw) if raw else None
    except ValueError:
        return None


def classify_relationship(rel: Relationship, verdict: RelationVerdict) -> Relationship:
    """A copy of `rel` carrying the verdict's evidence class, basis and measurements; `rel` is not modified."""
    out = copy.deepcopy(rel)
    out.metadata = {**(rel.metadata or {}), "evidence_class": verdict.evidence.value, "evidence_basis": verdict.basis,
                    "measured": dict(verdict.measured)}
    return out


# --------------------------------------------------------------------------------------------- derived relations

def derive_above(world, a_id: str, b_id: str, v_axis: int = 1, store=None, tol: float = 0.15) -> RelationVerdict:
    """Is A ABOVE B? Plan footprints must overlap and A must start at or over B's top. Exact footprints confirm;
    bounds can only reject or leave a CANDIDATE."""
    fa, fb = (footprint_of(world, world.entities[x], v_axis, store) for x in (a_id, b_id))
    if fa is None or fb is None:
        return RelationVerdict(RelationEvidence.UNKNOWN, "footprint or z range unavailable")
    if fa.zlo is None or fa.zhi is None or fb.zlo is None or fb.zhi is None:
        return RelationVerdict(RelationEvidence.UNKNOWN, "footprint or z range unavailable")
    plan = judge_overlap(fa, fb, min_fraction=1e-9, ignore_vertical=True)
    if plan.evidence in (RelationEvidence.UNKNOWN, RelationEvidence.REJECTED):
        return RelationVerdict(plan.evidence, f"plan overlap: {plan.basis}", plan.measured)
    if fa.zlo < fb.zhi - tol:
        return RelationVerdict(RelationEvidence.REJECTED, "A starts below the top of B", {"a_zlo": fa.zlo, "b_zhi": fb.zhi})
    return RelationVerdict(plan.evidence, "plan overlap and z order" + ("" if plan.evidence is RelationEvidence.CONFIRMED else " (bounds only)"),
                           {"a_zlo": fa.zlo, "b_zhi": fb.zhi, **plan.measured})


def derive_bounded_by(world, room_id: str, v_axis: int = 1, store=None, tol: float = 0.3) -> List[Tuple[str, RelationVerdict]]:
    """Walls whose slab touches the room's boundary ring, each with its evidence class. Sorted by wall id."""
    room = world.entities[room_id]
    fr = footprint_of(world, room, v_axis, store)
    out: List[Tuple[str, RelationVerdict]] = []
    if fr is None:
        return out
    for wid in sorted(world.entities):
        w = world.entities[wid]
        if w.type is not EntityType.WALL:
            continue
        fw = footprint_of(world, w, v_axis, store)
        if fw is None:
            continue
        gap = min(_ring_boundary_distance(p, fr.polygon) for p in fw.polygon)
        if gap > tol:
            continue
        ev = RelationEvidence.CONFIRMED if fr.exact and fw.exact else RelationEvidence.CANDIDATE
        out.append((wid, RelationVerdict(ev, "wall slab within tolerance of the room boundary" if ev is RelationEvidence.CONFIRMED
                                         else f"bounds only ({fr.basis}/{fw.basis})", {"boundary_gap_m": gap})))
    return out


# --------------------------------------------------------------------------------------------- verification

_JUDGES = {K.ADJACENT_TO: "adj", K.ADJOINS: "adj", K.OVERLAPS: "ovl", K.CROSSES: "ovl", K.INSIDE: "in", K.CONTAINS: "out"}


def _current_verdict(kind: RelationshipKind, fa: Footprint, fb: Footprint, thresholds: Optional[dict] = None) -> RelationVerdict:
    j = _JUDGES.get(kind)
    if j == "adj":
        t = thresholds or {}          # re-judge with the tolerances the relation was RECORDED with, not today's defaults
        return judge_adjacency(fa, fb, float(t.get("touch_tol_m", 0.15)), float(t.get("max_gap_m", 1.0)))
    if j == "ovl":
        return judge_overlap(fa, fb)
    if j == "in":
        return judge_containment(fb, fa)     # a INSIDE b
    if j == "out":
        return judge_containment(fa, fb)     # a CONTAINS b
    return RelationVerdict(RelationEvidence.UNKNOWN, "no geometric judge for this relationship kind")


def verify_relationships(world, v_axis: int = 1, store=None) -> List[dict]:
    """Re-judge every stored geometric relationship against the CURRENT geometry. A relationship recorded as
    CONFIRMED whose current verdict is REJECTED is `contradicted` (stale after a correction, or never true)."""
    out: List[dict] = []
    for eid in sorted(world.entities):
        for r in world.entities[eid].relationships:
            if r.kind not in _JUDGES or r.target_id not in world.entities:
                continue
            fa = footprint_of(world, world.entities[eid], v_axis, store)
            fb = footprint_of(world, world.entities[r.target_id], v_axis, store)
            stored = evidence_class(r)
            if fa is None or fb is None:
                out.append({"source": eid, "target": r.target_id, "kind": r.kind.value, "stored": stored.value if stored else None,
                            "current": "UNKNOWN", "status": "unverifiable", "basis": "no footprint"})
                continue
            cur = _current_verdict(r.kind, fa, fb, (r.metadata or {}).get("thresholds"))
            status = ("contradicted" if stored is RelationEvidence.CONFIRMED and cur.evidence is RelationEvidence.REJECTED
                      else "unverifiable" if cur.evidence is RelationEvidence.UNKNOWN
                      else "consistent")
            out.append({"source": eid, "target": r.target_id, "kind": r.kind.value, "stored": stored.value if stored else None,
                        "current": cur.evidence.value, "status": status, "basis": cur.basis})
    return out


def relationship_findings(world, v_axis: int = 1, store=None) -> List[Tuple[str, str, str]]:
    """(severity, code, message): self references, hierarchy cycles, impossible evidence records, rejected relations
    still present, and CONFIRMED relationships the current geometry rejects."""
    out: List[Tuple[str, str, str]] = []
    parent: Dict[str, List[str]] = {}
    for eid in sorted(world.entities):
        e = world.entities[eid]
        for r in e.relationships:
            if r.target_id == eid:
                out.append(("error", "relationship_self_reference", f"{eid} has a {r.kind.value} relationship to itself"))
                continue
            if r.target_id not in world.entities:
                continue
            if r.kind in (K.PART_OF, K.INSIDE):
                parent.setdefault(eid, []).append(r.target_id)
            elif r.kind is K.CONTAINS:
                parent.setdefault(r.target_id, []).append(eid)
            cls_raw = (r.metadata or {}).get("evidence_class")
            if cls_raw and evidence_class(r) is None:
                out.append(("warning", "relationship_unknown_evidence_class", f"{eid} -> {r.target_id}: unknown evidence_class {cls_raw!r}"))
            cls = evidence_class(r)
            if cls is RelationEvidence.CONFIRMED and not (r.metadata or {}).get("evidence_basis"):
                out.append(("error", "relationship_confirmed_without_basis",
                            f"{eid} {r.kind.value} {r.target_id} is CONFIRMED but records no evidence_basis"))
            if cls is RelationEvidence.REJECTED:
                out.append(("warning", "relationship_rejected_but_present",
                            f"{eid} {r.kind.value} {r.target_id} is recorded REJECTED yet still asserted"))
    # hierarchy cycles: child -> container edges must be acyclic (iterative DFS, colour marking)
    colour: Dict[str, int] = {}
    seen_cycles = set()
    for root in sorted(parent):
        if colour.get(root):
            continue
        stack = [(root, iter(sorted(parent.get(root, ()))))]
        colour[root] = 1
        path = [root]
        while stack:
            node, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                colour[node] = 2
                stack.pop()
                path.pop()
                continue
            if colour.get(nxt) == 1:
                cyc = tuple(sorted(path[path.index(nxt):]))
                if cyc not in seen_cycles:
                    seen_cycles.add(cyc)
                    out.append(("error", "relationship_hierarchy_cycle", f"containment/membership cycle: {' -> '.join(cyc)}"))
            elif not colour.get(nxt):
                colour[nxt] = 1
                path.append(nxt)
                stack.append((nxt, iter(sorted(parent.get(nxt, ())))))
    for c in verify_relationships(world, v_axis, store):
        if c["status"] == "contradicted":
            out.append(("error", "relationship_confirmed_but_geometry_rejects",
                        f"{c['source']} {c['kind']} {c['target']} is recorded CONFIRMED but current geometry rejects it ({c['basis']})"))
    return out
