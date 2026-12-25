"""Incremental invalidation benchmark: one corrected wall in a synthetic multi-storey building.

Compares the legacy undirected `affected_closure` with the directional `plan_geometry_change`. The building is a
deterministic synthetic generator (floors x rooms-per-floor, four walls and one door per room, rooms chained by
ADJACENT_TO): it measures how much of the world each strategy would recompute, not reconstruction accuracy.

    python benchmarks/incremental_invalidation_benchmark.py [--write]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from provenance import Provenance  # noqa: E402
from world_ir.incremental import affected_closure  # noqa: E402
from world_ir.invalidation import plan_geometry_change  # noqa: E402
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType, Relationship, RelationshipKind, Vector3  # noqa: E402
from world_ir.world_v1 import WorldIR  # noqa: E402


def build_building(floors: int, rooms_per_floor: int) -> WorldIR:
    w = WorldIR(id=f"bench-{floors}x{rooms_per_floor}", metadata={"compiled_from": {"up": [0, 0, 1]}})
    rel = lambda kind, target: Relationship(kind, target, 0.6, Provenance.INFERRED)  # noqa: E731

    def add(eid, etype, lo, hi, rels=()):
        gid = f"g-{eid}"
        w.geometries[gid] = Geometry(id=gid, type=GeometryType.BOX, bounds_min=Vector3(*lo), bounds_max=Vector3(*hi),
                                     provenance=Provenance.INFERRED, confidence=0.6)
        w.entities[eid] = Entity(id=eid, type=etype, name=eid, geometry_ids=[gid], relationships=list(rels),
                                 provenance=Provenance.INFERRED, confidence=0.6)

    add("building", EntityType.BUILDING, (0, 0, 0), (5 * rooms_per_floor, 5, 3 * floors))
    for f in range(floors):
        z = 3.0 * f
        add(f"storey-{f}", EntityType.STOREY, (0, 0, z), (5 * rooms_per_floor, 5, z + 3), [rel(RelationshipKind.PART_OF, "building")])
        for r in range(rooms_per_floor):
            x = 5.0 * r
            rid = f"room-{f}-{r}"
            rels = [rel(RelationshipKind.PART_OF, f"storey-{f}")]
            if r:
                rels.append(rel(RelationshipKind.ADJACENT_TO, f"room-{f}-{r - 1}"))
            add(rid, EntityType.ROOM, (x, 0, z), (x + 5, 5, z + 3), rels)
            for k, (lo, hi) in enumerate((((x, 0, z), (x + 5, .2, z + 3)), ((x, 4.8, z), (x + 5, 5, z + 3)),
                                          ((x, 0, z), (x + .2, 5, z + 3)), ((x + 4.8, 0, z), (x + 5, 5, z + 3)))):
                add(f"wall-{f}-{r}-{k}", EntityType.WALL, lo, hi, [rel(RelationshipKind.PART_OF, rid)])
            add(f"door-{f}-{r}", EntityType.DOOR, (x + 1, 0, z), (x + 2, .2, z + 2.1), [rel(RelationshipKind.PART_OF, f"wall-{f}-{r}-0")])
    return w


def derive_state(world) -> tuple:
    """Independent ORACLE: a from-scratch derivation whose data dependencies are written out here, not read from the
    code under test. wall = f(own geometry); door = f(own geometry, host wall state); room = f(own geometry, the
    states of the walls that are part of it); storey = f(own geometry, its rooms); building = f(own geometry, its
    storeys); an ADJACENT_TO edge's validity = f(state of both rooms). Returns (entity states, edge states)."""
    import hashlib

    h = lambda *parts: hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16]  # noqa: E731
    members: dict = {}
    for e in world.entities.values():
        for r in e.relationships:
            if r.kind is RelationshipKind.PART_OF:
                members.setdefault(r.target_id, []).append(e.id)
    memo: dict = {}

    def geom(e):
        return tuple(round(c, 9) for gid in e.geometry_ids for g in [world.geometries[gid]]
                     for c in (*(g.bounds_min.x, g.bounds_min.y, g.bounds_min.z), *(g.bounds_max.x, g.bounds_max.y, g.bounds_max.z)))

    def state(eid):
        if eid in memo:
            return memo[eid]
        e = world.entities[eid]
        deps = []
        if e.type is EntityType.DOOR:
            deps = [state(r.target_id) for r in e.relationships if r.kind is RelationshipKind.PART_OF]
        elif e.type in (EntityType.ROOM, EntityType.STOREY, EntityType.BUILDING):
            deps = [state(m) for m in sorted(members.get(eid, ())) if world.entities[m].type is not EntityType.DOOR]
        memo[eid] = h(eid, geom(e), *deps)
        return memo[eid]

    ents = {eid: state(eid) for eid in sorted(world.entities)}
    edges = {(eid, r.target_id, r.kind.value): h(ents[eid], ents[r.target_id])
             for eid in sorted(world.entities) for r in world.entities[eid].relationships
             if r.kind is RelationshipKind.ADJACENT_TO}
    return ents, edges


def run_oracle(floors: int = 3, rooms: int = 6, singles: int = 150, multis: int = 60, seed: int = 20261211) -> dict:
    """Perturb random geometries, derive before/after from scratch, and compare to the plan. Under-invalidation is
    any entity/edge whose derived state actually changed that the plan did not list."""
    import copy
    import random

    rng = random.Random(seed)
    base = build_building(floors, rooms)
    gids = sorted(base.geometries)
    before_e, before_edges = derive_state(base)
    totals = {"cases": 0, "required_entities": 0, "planned_entities": 0, "missing_entities": 0, "unnecessary_entities": 0,
              "required_edges": 0, "planned_edges": 0, "missing_edges": 0, "reused_entities": 0, "world_entities": len(base.entities)}
    t_plan = 0.0
    failures = []
    cases = [[rng.choice(gids)] for _ in range(singles)] + [rng.sample(gids, rng.randint(2, 5)) for _ in range(multis)]
    for changed in cases:
        w = copy.deepcopy(base)
        for gid in changed:                                    # a real geometric correction: nudge the stored bounds
            g = w.geometries[gid]
            g.bounds_max = Vector3(g.bounds_max.x + 0.37, g.bounds_max.y + 0.11, g.bounds_max.z)
        after_e, after_edges = derive_state(w)
        required = {e for e in after_e if after_e[e] != before_e[e]}
        required_edges = {k for k in after_edges if after_edges[k] != before_edges[k]}
        t0 = time.perf_counter()
        plan = plan_geometry_change(w, changed)
        t_plan += time.perf_counter() - t0
        planned = set(plan.recompute) | set(plan.aggregates)
        missing, extra = required - planned, planned - required
        missing_edges = required_edges - set(plan.recheck_edges)
        totals["cases"] += 1
        totals["required_entities"] += len(required)
        totals["planned_entities"] += len(planned)
        totals["missing_entities"] += len(missing)
        totals["unnecessary_entities"] += len(extra)
        totals["required_edges"] += len(required_edges)
        totals["planned_edges"] += len(plan.recheck_edges)
        totals["missing_edges"] += len(missing_edges)
        totals["reused_entities"] += len(w.entities) - len(planned)
        if missing or missing_edges:
            failures.append({"changed": changed, "missing_entities": sorted(missing), "missing_edges": sorted(missing_edges)})
    totals["plan_seconds_total"] = round(t_plan, 6)
    totals["under_invalidation_failures"] = failures[:5]
    return totals


def run(floors: int, rooms: int) -> dict:
    w = build_building(floors, rooms)
    changed_wall = f"wall-{floors // 2}-{rooms // 2}-0"
    gid = f"g-{changed_wall}"
    t0 = time.perf_counter()
    legacy = affected_closure(w, [changed_wall])
    t1 = time.perf_counter()
    plan = plan_geometry_change(w, [gid])
    t2 = time.perf_counter()
    n = len(w.entities)
    return {
        "building": {"floors": floors, "rooms_per_floor": rooms, "entities": n, "geometries": len(w.geometries)},
        "changed_geometry": gid,
        "undirected_affected": len(legacy),
        "undirected_fraction": round(len(legacy) / n, 4),
        "directional_recompute": sorted(plan.recompute),
        "directional_aggregates": sorted(plan.aggregates),
        "directional_fraction": round(plan.recompute_fraction, 4),
        "recheck_edges": len(plan.recheck_edges),
        "untouched": len(plan.untouched),
        "seconds_undirected": round(t1 - t0, 6),
        "seconds_directional": round(t2 - t1, 6),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write docs/benchmarks/incremental_invalidation_benchmark.json")
    args = ap.parse_args(argv)
    results = [run(f, r) for f, r in ((1, 4), (3, 8), (6, 16))]
    for r in results:
        b = r["building"]
        print(f"{b['floors']}x{b['rooms_per_floor']} ({b['entities']} entities): undirected {r['undirected_affected']} "
              f"({r['undirected_fraction']:.1%}) vs directional recompute {len(r['directional_recompute'])} + "
              f"aggregates {len(r['directional_aggregates'])} ({r['directional_fraction']:.1%})")
    oracle = run_oracle()
    print(f"oracle ({oracle['cases']} perturbations, {oracle['world_entities']} entities): required {oracle['required_entities']}, "
          f"planned {oracle['planned_entities']}, MISSING {oracle['missing_entities']} entities / {oracle['missing_edges']} edges, "
          f"unnecessary {oracle['unnecessary_entities']}, reused {oracle['reused_entities']}")
    if args.write:
        out = REPO / "docs" / "benchmarks" / "incremental_invalidation_benchmark.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"kind": "synthetic_building_invalidation", "results": results, "oracle": oracle}, indent=2, sort_keys=True), encoding="utf-8")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
