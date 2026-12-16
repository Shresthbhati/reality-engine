"""Directional, typed, dependency-aware invalidation.

`world_ir.incremental.affected_closure` walks relationship edges in BOTH directions, so one edited room reaches its
storey and from the storey every sibling room: a one-room correction recomputes the building. Dependence is not
symmetric, so the world is first turned into a DIRECTED graph of typed edges (dependency -> dependent):

  geometry_use          geometry  -> every entity that references it
  geometry_derivation   source geometry -> geometry computed from it (`Geometry.derived_from`)
  host                  host entity -> entity hosted by / cut into it (opening in a wall, mounted object)
  derived_from_entity   source entity -> entity derived from it (`custom_properties.derived_from_entity_ids`)
  member_of             child entity -> its container (aggregate: room -> storey -> building)

and a change is propagated by role, never sideways:

  recompute      entities whose derived state is a function of the change: users of the geometry (or of any geometry
                 derived from it), plus everything hosted by / derived from those, transitively.
  aggregates     containers upward from the recompute set: re-aggregated, their OTHER children untouched.
  recheck_edges  spatial relationships (adjacent_to, connects, overlaps, ...) incident to a recompute entity or an
                 aggregate whose state changed: re-validate the edge; the far end is NOT recomputed. Containment
                 edges (part_of/contains/inside) are rechecked only at recompute entities.
  untouched      everything else.

Missing dependency metadata never crashes and never silently passes: a dangling `derived_from`, host or
derived-entity id is listed in `unresolved` (its dependents cannot be proven fresh), and a cycle is reported in
`cycles` (the plan still terminates; the cycle members are ordered by id). Pure: reads a WorldIR, mutates nothing,
so the previous version is preserved by construction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

from world_ir.schema_v1 import EntityType, RelationshipKind

Node = Tuple[str, str]  # ("g", geometry_id) | ("e", entity_id)

GEOMETRY_USE = "geometry_use"
GEOMETRY_DERIVATION = "geometry_derivation"
HOST = "host"
DERIVED_FROM_ENTITY = "derived_from_entity"
MEMBER_OF = "member_of"
_PROPAGATING = {GEOMETRY_USE, GEOMETRY_DERIVATION, HOST, DERIVED_FROM_ENTITY}

_OPENINGS = {EntityType.DOOR, EntityType.WINDOW, EntityType.OPENING}
_HOSTED_BY = {RelationshipKind.MOUNTED_ON, RelationshipKind.EMBEDDED_IN, RelationshipKind.ATTACHED_TO}
_UPWARD = {RelationshipKind.PART_OF, RelationshipKind.INSIDE}  # child -> container
_HIERARCHICAL = {RelationshipKind.PART_OF, RelationshipKind.CONTAINS, RelationshipKind.INSIDE}
_SPATIAL_EDGES = {
    RelationshipKind.ADJACENT_TO, RelationshipKind.ADJOINS, RelationshipKind.CONNECTS, RelationshipKind.OVERLAPS,
    RelationshipKind.CROSSES, RelationshipKind.SUPPORTS, RelationshipKind.SUPPORTED_BY, RelationshipKind.RESTS_ON,
}


@dataclass(frozen=True)
class Dependency:
    source: Node
    dependent: Node
    kind: str


@dataclass
class DependencyGraph:
    edges: List[Dependency] = field(default_factory=list)
    unresolved: List[Tuple[str, str, str]] = field(default_factory=list)  # (entity_or_geometry id, missing id, edge kind)

    def __post_init__(self) -> None:
        self._out: Dict[Node, List[Dependency]] = {}
        for d in self.edges:
            self._out.setdefault(d.source, []).append(d)

    def dependents(self, node: Node, kinds: Iterable[str] = ()) -> List[Dependency]:
        want = set(kinds)
        return [d for d in self._out.get(node, ()) if not want or d.kind in want]

    def find_cycles(self) -> List[Tuple[Node, ...]]:
        """Strongly connected components with more than one node, plus self-loops (iterative Tarjan)."""
        index: Dict[Node, int] = {}
        low: Dict[Node, int] = {}
        on: Set[Node] = set()
        stack: List[Node] = []
        out: List[Tuple[Node, ...]] = []
        counter = 0
        nodes = sorted({d.source for d in self.edges} | {d.dependent for d in self.edges})
        for root in nodes:
            if root in index:
                continue
            work: List[Tuple[Node, int]] = [(root, 0)]
            while work:
                v, i = work.pop()
                if i == 0:
                    index[v] = low[v] = counter
                    counter += 1
                    stack.append(v)
                    on.add(v)
                succ = sorted(d.dependent for d in self._out.get(v, ()))
                recursed = False
                while i < len(succ):
                    w = succ[i]
                    i += 1
                    if w not in index:
                        work.append((v, i))
                        work.append((w, 0))
                        recursed = True
                        break
                    if w in on:
                        low[v] = min(low[v], index[w])
                if recursed:
                    continue
                if low[v] == index[v]:
                    comp = []
                    while True:
                        w = stack.pop()
                        on.discard(w)
                        comp.append(w)
                        if w == v:
                            break
                    if len(comp) > 1 or any(d.dependent == v for d in self._out.get(v, ())):
                        out.append(tuple(sorted(comp)))
                if work:
                    parent = work[-1][0]
                    low[parent] = min(low[parent], low[v])
        return sorted(out)


def _hosts_of(world, eid: str) -> Set[str]:
    e = world.entities[eid]
    props = e.custom_properties if isinstance(e.custom_properties, dict) else {}
    hosts = {r.target_id for r in e.relationships if r.kind in _HOSTED_BY}
    if e.type in _OPENINGS:
        hosts |= {r.target_id for r in e.relationships if r.kind is RelationshipKind.PART_OF}
        if props.get("host_wall_id"):
            hosts.add(props["host_wall_id"])
    return hosts


def build_dependency_graph(world) -> DependencyGraph:
    g = DependencyGraph()
    seen: Set[Dependency] = set()

    def add(src: Node, dep: Node, kind: str) -> None:
        d = Dependency(src, dep, kind)
        if d not in seen:
            seen.add(d)
            g.edges.append(d)

    for gid, geom in sorted(world.geometries.items()):
        if geom.derived_from:
            if geom.derived_from in world.geometries:
                add(("g", geom.derived_from), ("g", gid), GEOMETRY_DERIVATION)
            else:
                g.unresolved.append((gid, geom.derived_from, GEOMETRY_DERIVATION))
    for eid in sorted(world.entities):
        e = world.entities[eid]
        props = e.custom_properties if isinstance(e.custom_properties, dict) else {}
        for gid in e.geometry_ids:
            if gid in world.geometries:
                add(("g", gid), ("e", eid), GEOMETRY_USE)
            else:
                g.unresolved.append((eid, gid, GEOMETRY_USE))
        for host in sorted(_hosts_of(world, eid)):
            if host in world.entities:
                add(("e", host), ("e", eid), HOST)
            else:
                g.unresolved.append((eid, host, HOST))
        for src in props.get("derived_from_entity_ids") or ():
            if src in world.entities:
                add(("e", src), ("e", eid), DERIVED_FROM_ENTITY)
            else:
                g.unresolved.append((eid, src, DERIVED_FROM_ENTITY))
        for r in e.relationships:
            if r.target_id not in world.entities:
                continue
            if r.kind in _UPWARD and r.target_id != eid:
                add(("e", eid), ("e", r.target_id), MEMBER_OF)
            elif r.kind is RelationshipKind.CONTAINS and r.target_id != eid:
                add(("e", r.target_id), ("e", eid), MEMBER_OF)
    g.__post_init__()
    return g


@dataclass(frozen=True)
class InvalidationPlan:
    changed_geometries: FrozenSet[str]
    stale_geometries: FrozenSet[str]        # changed + everything derived_from them
    recompute: FrozenSet[str]
    aggregates: FrozenSet[str]
    recheck_edges: Tuple[Tuple[str, str, str], ...]   # (source, target, kind)
    untouched: FrozenSet[str]
    completeness_stale: bool
    order: Tuple[str, ...] = ()             # deterministic execution order: recompute (dependencies first), then aggregates
    cycles: Tuple[Tuple[str, ...], ...] = ()
    unresolved: Tuple[Tuple[str, str, str], ...] = ()
    changed_entities: FrozenSet[str] = frozenset()

    @property
    def recompute_fraction(self) -> float:
        total = len(self.recompute) + len(self.aggregates) + len(self.untouched)
        return (len(self.recompute) + len(self.aggregates)) / total if total else 0.0


def plan_changes(world, changed_geometry_ids: Iterable[str] = (), changed_entity_ids: Iterable[str] = (), graph: Optional[DependencyGraph] = None) -> InvalidationPlan:
    """Plan for any number of simultaneous geometry and/or entity changes (an entity change is a correction to the
    entity itself: its label, relationships or attributes)."""
    graph = graph if graph is not None else build_dependency_graph(world)   # callers that already built it pass it in
    changed_g = frozenset(x for x in changed_geometry_ids if x in world.geometries)
    changed_e = frozenset(x for x in changed_entity_ids if x in world.entities)

    stale_g: Set[str] = set(changed_g)
    recompute: Set[str] = set(changed_e)
    frontier: List[Node] = [("g", x) for x in changed_g] + [("e", x) for x in changed_e]
    visited: Set[Node] = set(frontier)
    while frontier:
        node = frontier.pop()
        for d in graph.dependents(node, _PROPAGATING):
            if d.dependent in visited:
                continue
            visited.add(d.dependent)
            frontier.append(d.dependent)
            (stale_g if d.dependent[0] == "g" else recompute).add(d.dependent[1])

    aggregates: Set[str] = set()
    frontier = [("e", x) for x in recompute]
    seen_up: Set[Node] = set(frontier)
    while frontier:
        node = frontier.pop()
        for d in graph.dependents(node, (MEMBER_OF,)):
            if d.dependent not in seen_up:
                seen_up.add(d.dependent)
                frontier.append(d.dependent)
                if d.dependent[1] not in recompute:
                    aggregates.add(d.dependent[1])

    edges: List[Tuple[str, str, str]] = []
    for eid in sorted(world.entities):
        for r in world.entities[eid].relationships:
            if r.target_id not in world.entities:
                continue
            hit_hard = eid in recompute or r.target_id in recompute
            hit_soft = eid in aggregates or r.target_id in aggregates
            if hit_hard or (hit_soft and r.kind in _SPATIAL_EDGES and r.kind not in _HIERARCHICAL):
                edges.append((eid, r.target_id, r.kind.value))

    cycles = tuple(tuple(n[1] for n in comp) for comp in graph.find_cycles())
    touched = recompute | aggregates
    return InvalidationPlan(
        changed_geometries=changed_g,
        stale_geometries=frozenset(stale_g),
        recompute=frozenset(recompute),
        aggregates=frozenset(aggregates),
        recheck_edges=tuple(sorted(set(edges))),
        untouched=frozenset(set(world.entities) - touched),
        completeness_stale=bool(touched),
        order=_order(graph, recompute, aggregates),
        cycles=cycles,
        unresolved=tuple(sorted(graph.unresolved)),
        changed_entities=changed_e,
    )


def plan_geometry_change(world, changed_geometry_ids: Iterable[str]) -> InvalidationPlan:
    return plan_changes(world, changed_geometry_ids)


def _order(graph: DependencyGraph, recompute: Set[str], aggregates: Set[str]) -> Tuple[str, ...]:
    """Kahn order over the propagating edges inside the recompute set (ties and cycle members by id), then the
    aggregates deepest-first (children before containers). Deterministic for a given world."""
    indeg = {e: 0 for e in recompute}
    succ: Dict[str, List[str]] = {e: [] for e in recompute}
    for d in graph.edges:
        if d.kind in (HOST, DERIVED_FROM_ENTITY) and d.source[1] in recompute and d.dependent[1] in recompute and d.source[0] == "e":
            succ[d.source[1]].append(d.dependent[1])
            indeg[d.dependent[1]] += 1
    ready = sorted(e for e, n in indeg.items() if n == 0)
    out: List[str] = []
    while ready:
        e = ready.pop(0)
        out.append(e)
        for s in sorted(succ[e]):
            indeg[s] -= 1
            if indeg[s] == 0:
                ready.append(s)
        ready.sort()
    out += sorted(set(recompute) - set(out))  # cycle members: ordered by id, flagged in plan.cycles

    depth: Dict[str, int] = {}

    def height(e: str, guard: Set[str]) -> int:
        if e in depth:
            return depth[e]
        if e in guard:
            return 0
        guard = guard | {e}
        depth[e] = 1 + max((height(d.source[1], guard) for d in graph.edges
                            if d.kind == MEMBER_OF and d.dependent[1] == e and d.source[1] in (aggregates | recompute)), default=0)
        return depth[e]

    return tuple(out) + tuple(sorted(aggregates, key=lambda e: (height(e, set()), e)))


def stale_representations(world) -> List[Tuple[str, str, str]]:
    """(derived geometry id, source geometry id, reason): derived representations older than their source.
    Only decidable when both carry `created_in_version`; a missing stamp is reported as 'unverifiable', never fresh."""
    out: List[Tuple[str, str, str]] = []
    for gid in sorted(world.geometries):
        g = world.geometries[gid]
        src = world.geometries.get(g.derived_from) if g.derived_from else None
        if src is None:
            continue
        if g.created_in_version is None or src.created_in_version is None:
            out.append((gid, src.id, "unverifiable: version stamp missing"))
        elif src.created_in_version > g.created_in_version:
            out.append((gid, src.id, f"stale: source v{src.created_in_version} is newer than derived v{g.created_in_version}"))
    return out
