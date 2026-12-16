"""Per-entity derived state with dirty tracking, early cutoff, equivalence checking and failure recovery.

A `DerivedRule` computes one JSON-able value per applicable entity from that entity's content and the values of the
entities it depends on (hosts / source entities, and member children for aggregates), as found by
`world_ir.invalidation.build_dependency_graph`. The engine then offers:

  build_full      every node, dependencies first (cycles are reported and computed with the cyclic dependency absent)
  rebuild         only what changed: element-hash diffs mark the roots, `plan_changes` expands them, and a node is
                  re-keyed only if it is a candidate or a dependency's value changed. A re-keyed node whose input key
                  equals the previous one is REUSED (early cutoff) -- the over-invalidation the plan could not avoid.
  check_equivalence   incremental result == full build of the same world; any difference is a stale or wrong output.

The plan is an optimisation, never the arbiter: hash-diff roots plus value-change propagation mean an under-reporting
plan cannot leave a stale value behind. A rule that raises keeps its previous value (marked stale), blocks its
dependents (also stale, not recomputed on garbage) and is retried on the next rebuild.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from world_ir.canonical import element_hash, element_hashes
from world_ir.invalidation import DERIVED_FROM_ENTITY, HOST, MEMBER_OF, build_dependency_graph, plan_changes

Key = Tuple[str, str]  # (rule name, entity id)


@dataclass(frozen=True)
class DerivedRule:
    name: str
    applies_to: Callable[[Any], bool]
    compute: Callable[[Any, Any, Dict[str, Any]], Any]     # (world, entity, {dependency entity id: its value}) -> JSON-able
    version: str = "1"                                     # bump when `compute` changes: it is part of every input key


@dataclass
class BuildState:
    values: Dict[Key, Any] = field(default_factory=dict)
    input_keys: Dict[Key, str] = field(default_factory=dict)
    hashes: Dict[str, Dict[str, str]] = field(default_factory=lambda: {"entities": {}, "geometries": {}})
    stale: Set[Key] = field(default_factory=set)
    failed: Dict[Key, str] = field(default_factory=dict)
    cycles: Tuple[Tuple[str, ...], ...] = ()
    rule_versions: Dict[str, str] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def _vh(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str, allow_nan=False).encode()).hexdigest()[:16]


class DerivedStateEngine:
    def __init__(self, rules: Sequence[DerivedRule]):
        self.rules = list(rules)

    # ------------------------------------------------------------------ graph helpers
    @staticmethod
    def _deps(graph) -> Dict[str, List[str]]:
        """entity -> entities whose values it needs. HOST/DERIVED_FROM_ENTITY: the dependent needs its source. MEMBER_OF
        edges run child -> container, and the container (an aggregate) needs its children."""
        deps: Dict[str, Set[str]] = {}
        hosted = {(d.source[1], d.dependent[1]) for d in graph.edges if d.kind == HOST}
        for d in graph.edges:
            if d.kind in (HOST, DERIVED_FROM_ENTITY, MEMBER_OF) and d.source[0] == "e" and d.dependent[0] == "e":
                # a hosted element (door PART_OF its wall) is hosted, not an aggregate member: the wall does not need the
                # door's value, or the pair would form a cycle
                if d.kind == MEMBER_OF and (d.dependent[1], d.source[1]) in hosted:
                    continue
                deps.setdefault(d.dependent[1], set()).add(d.source[1])
        return {k: sorted(v) for k, v in deps.items()}

    @staticmethod
    def _order(world, deps: Dict[str, List[str]]) -> Tuple[List[str], Tuple[Tuple[str, ...], ...]]:
        ids = sorted(world.entities)
        indeg = {e: sum(1 for d in deps.get(e, ()) if d in world.entities and d != e) for e in ids}
        users: Dict[str, List[str]] = {}
        for e in ids:
            for d in deps.get(e, ()):
                if d in world.entities and d != e:
                    users.setdefault(d, []).append(e)
        import heapq

        ready = [e for e in ids if indeg[e] == 0]
        heapq.heapify(ready)                       # smallest id first: deterministic, O(n log n) overall
        out: List[str] = []
        while ready:
            e = heapq.heappop(ready)
            out.append(e)
            for u in users.get(e, ()):
                indeg[u] -= 1
                if indeg[u] == 0:
                    heapq.heappush(ready, u)
        rest = tuple(sorted(set(ids) - set(out)))
        return out + list(rest), ((rest,) if rest else ())

    def _key(self, rule: DerivedRule, world, entity, dep_values: Dict[str, Any]) -> str:
        geoms = [element_hash(world.geometries[g]) for g in entity.geometry_ids if g in world.geometries]
        return _vh([rule.name, rule.version, element_hash(entity), geoms, sorted((k, _vh(v)) for k, v in dep_values.items())])

    # ------------------------------------------------------------------ builds
    def build_full(self, world) -> BuildState:
        return self._run(world, None, full=True)

    def rebuild(self, world, previous: BuildState, plan=None) -> BuildState:
        return self._run(world, previous, full=False, plan=plan)

    def _run(self, world, previous: Optional[BuildState], full: bool, plan=None) -> BuildState:
        t0 = time.perf_counter()
        graph = build_dependency_graph(world)
        deps = self._deps(graph)
        order, cycles = self._order(world, deps)
        state = BuildState(cycles=cycles)
        prev = previous or BuildState()
        state.hashes = element_hashes(world)
        state.rule_versions = {r.name: r.version for r in self.rules}
        changed_rules = {r.name for r in self.rules if prev.rule_versions.get(r.name) != r.version}   # a rule change dirties every node it covers
        changed_e = {k for k, h in state.hashes["entities"].items() if prev.hashes["entities"].get(k) != h}
        changed_g = {k for k, h in state.hashes["geometries"].items() if prev.hashes["geometries"].get(k) != h}
        candidates: Set[str] = set(order)
        if not full:
            expanded = plan_changes(world, changed_g, changed_e, graph=graph)
            candidates = set(expanded.recompute) | set(expanded.aggregates) | changed_e
            if plan is not None:
                candidates |= set(plan.recompute) | set(plan.aggregates)
            candidates |= {e for (_, e) in prev.failed} | {e for (_, e) in prev.stale}
        recomputed: List[Key] = []
        cutoff: List[Key] = []
        reused = 0
        changed_vals: Set[str] = set()
        blocked: Set[str] = set()
        cyclic = {e for c in cycles for e in c}
        for eid in order:
            entity = world.entities[eid]
            dep_ids = [d for d in deps.get(eid, ()) if d in world.entities and d != eid]
            for rule in self.rules:
                if not rule.applies_to(entity):
                    continue
                k = (rule.name, eid)
                dep_vals = {d: state.values.get((rule.name, d)) for d in dep_ids if not (eid in cyclic and d in cyclic)}
                if any(d in blocked for d in dep_ids):
                    blocked.add(eid)
                    state.values[k], state.input_keys[k] = prev.values.get(k), prev.input_keys.get(k, "")
                    state.stale.add(k)
                    continue
                dirty = full or rule.name in changed_rules or eid in candidates or any(d in changed_vals for d in dep_ids) or k not in prev.values
                if not dirty:
                    state.values[k], state.input_keys[k] = prev.values[k], prev.input_keys[k]
                    reused += 1
                    continue
                key = self._key(rule, world, entity, dep_vals)
                if not full and prev.input_keys.get(k) == key and k in prev.values and k not in prev.stale:
                    state.values[k], state.input_keys[k] = prev.values[k], key
                    cutoff.append(k)
                    continue
                try:
                    val = rule.compute(world, entity, dep_vals)
                    _vh(val)  # must be JSON-able and finite
                except Exception as exc:  # noqa: BLE001 -- a failing rule must not take the whole build down
                    state.failed[k] = f"{type(exc).__name__}: {exc}"
                    state.values[k], state.input_keys[k] = prev.values.get(k), prev.input_keys.get(k, "")
                    state.stale.add(k)
                    blocked.add(eid)
                    continue
                state.values[k], state.input_keys[k] = val, key
                recomputed.append(k)
                if k not in prev.values or prev.values[k] != val:
                    changed_vals.add(eid)
        state.diagnostics = {
            "full": full, "nodes": len(state.values), "recomputed": len(recomputed), "recomputed_keys": recomputed,
            "reused_untouched": reused, "early_cutoff": len(cutoff), "failed": dict(state.failed), "blocked_entities": sorted(blocked),
            "cycles": [list(c) for c in cycles], "dirty_roots": sorted(changed_e | changed_g),
            "seconds": round(time.perf_counter() - t0, 6),
        }
        return state

    # ------------------------------------------------------------------ verification
    def check_equivalence(self, world, state: BuildState) -> List[Tuple[Key, str]]:
        """Differences between `state` and a from-scratch build of `world`: stale, missing or extra values."""
        full = self.build_full(world)
        out: List[Tuple[Key, str]] = []
        for k in sorted(set(full.values) | set(state.values)):
            if k not in state.values:
                out.append((k, "missing from the incremental state"))
            elif k not in full.values:
                out.append((k, "present in the incremental state but not derivable from the world"))
            elif full.values[k] != state.values[k]:
                out.append((k, "stale: incremental value differs from the full build"))
        return out


def _extent_rule() -> DerivedRule:
    """Aggregate bounds: an entity's own geometry bounds unioned with the extents of the entities that are members of
    it (room -> storey -> building). A real derived artifact the building-level views depend on."""
    def compute(world, entity, deps):
        lo = hi = None
        for gid in entity.geometry_ids:
            g = world.geometries.get(gid)
            if g is not None and g.bounds_min is not None and g.bounds_max is not None:
                gl, gh = [g.bounds_min.x, g.bounds_min.y, g.bounds_min.z], [g.bounds_max.x, g.bounds_max.y, g.bounds_max.z]
                lo = gl if lo is None else [min(a, b) for a, b in zip(lo, gl)]
                hi = gh if hi is None else [max(a, b) for a, b in zip(hi, gh)]
        for v in deps.values():
            if v:
                lo = list(v[0]) if lo is None else [min(a, b) for a, b in zip(lo, v[0])]
                hi = list(v[1]) if hi is None else [max(a, b) for a, b in zip(hi, v[1])]
        return None if lo is None else [[round(c, 9) for c in lo], [round(c, 9) for c in hi]]

    return DerivedRule("aggregate_extent", lambda e: True, compute)


DEFAULT_RULES: Tuple[DerivedRule, ...] = (_extent_rule(),)
