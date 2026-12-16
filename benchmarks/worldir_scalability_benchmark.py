"""WorldIR scalability: time and peak memory of the core operations on synthetic buildings of increasing size.

Each (size, operation) runs in its OWN subprocess with a timeout, so a quadratic operation is reported as a timeout
at that size instead of hanging the run, and peak memory belongs to that operation alone.

    python benchmarks/worldir_scalability_benchmark.py --matrix [--sizes 100,1000,10000] [--timeout 120] [--write]
    python benchmarks/worldir_scalability_benchmark.py --one validate --size 1000      # a single measurement (JSON line)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

OPS = ("serialize", "deserialize", "canonical_hash", "validate", "infer_relationships", "invalidate", "provenance_graph", "consistency",
       "derived_full", "derived_incremental", "artifact_lookup")


def make_world(n_entities: int):
    from benchmarks.incremental_invalidation_benchmark import build_building

    rooms_per_floor = 16
    per_room = 6                                   # room + 4 walls + 1 door
    floors = max(1, round(n_entities / (per_room * rooms_per_floor + 2)))
    return build_building(floors, rooms_per_floor)


def peak_mb() -> float:
    try:
        import psutil

        return round(psutil.Process().memory_info().peak_wset / 1e6, 1)      # Windows peak working set
    except Exception:
        try:
            import resource

            return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        except Exception:
            return -1.0


def run_one(op: str, size: int) -> dict:
    w = make_world(size)
    ctx = {}
    if op == "deserialize":
        ctx["text"] = w.to_json()
    if op == "artifact_lookup":
        import tempfile

        from world_ir.artifact_store import FileArtifactStore

        store = FileArtifactStore(tempfile.mkdtemp())
        ctx["uris"] = [store.put(f"blob-{i}".encode())[0] for i in range(len(w.entities))]
        ctx["store"] = store
    t0 = time.perf_counter()
    if op == "serialize":
        w.to_json()
    elif op == "deserialize":
        from world_ir.world_v1 import WorldIR

        WorldIR.from_json(ctx["text"])
    elif op == "canonical_hash":
        from world_ir.canonical import canonical_hash

        canonical_hash(w)
    elif op in ("derived_full", "derived_incremental"):
        from world_ir.derived_state import DEFAULT_RULES, DerivedStateEngine
        from world_ir.schema_v1 import Vector3

        eng = DerivedStateEngine(DEFAULT_RULES)
        if op == "derived_full":
            eng.build_full(w)
        else:
            base = eng.build_full(w)                      # not timed: the previous build already exists
            g = w.geometries["g-wall-0-0-0"]
            g.bounds_max = Vector3(g.bounds_max.x + 1.0, g.bounds_max.y, g.bounds_max.z)
            t0 = time.perf_counter()
            st = eng.rebuild(w, base)
            return {"op": op, "requested_size": size, "entities": len(w.entities), "seconds": round(time.perf_counter() - t0, 4),
                    "peak_mb": peak_mb(), "recomputed": st.diagnostics["recomputed"], "early_cutoff": st.diagnostics["early_cutoff"],
                    "reused_untouched": st.diagnostics["reused_untouched"]}
    elif op == "validate":
        from world_ir.validation import validate_world_ir

        validate_world_ir(w)
    elif op == "infer_relationships":
        from engine.scene_graph.geometric_relationships import infer_geometric_relationships

        infer_geometric_relationships(w)
    elif op == "invalidate":
        from world_ir.invalidation import plan_geometry_change

        plan_geometry_change(w, ["g-wall-0-0-0"])
    elif op == "provenance_graph":
        from world_ir.provenance_graph import build_provenance_graph

        build_provenance_graph(w)
    elif op == "consistency":
        from world_ir.consistency import consistency_findings

        consistency_findings(w)
    elif op == "artifact_lookup":
        for u in ctx["uris"]:
            ctx["store"].get(u)
    else:
        raise SystemExit(f"unknown op {op}")
    return {"op": op, "requested_size": size, "entities": len(w.entities), "seconds": round(time.perf_counter() - t0, 4), "peak_mb": peak_mb()}


def matrix(sizes, timeout: float) -> list:
    rows = []
    for size in sizes:
        for op in OPS:
            try:
                p = subprocess.run([sys.executable, __file__, "--one", op, "--size", str(size)], capture_output=True, text=True, timeout=timeout, cwd=REPO)
                row = json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 and p.stdout.strip() else {
                    "op": op, "requested_size": size, "error": (p.stderr.strip().splitlines() or ["failed"])[-1][:160]}
            except subprocess.TimeoutExpired:
                row = {"op": op, "requested_size": size, "timeout_seconds": timeout}
            rows.append(row)
            print(row, flush=True)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", choices=OPS)
    ap.add_argument("--size", type=int, default=1000)
    ap.add_argument("--matrix", action="store_true")
    ap.add_argument("--sizes", default="100,1000,10000")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--label", default="")
    args = ap.parse_args(argv)
    if args.one:
        print(json.dumps(run_one(args.one, args.size)))
        return 0
    rows = matrix([int(s) for s in args.sizes.split(",")], args.timeout)
    if args.write:
        out = REPO / "docs" / "benchmarks" / f"worldir_scalability{args.label}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"kind": "synthetic_building_scalability", "timeout_seconds": args.timeout, "rows": rows}, indent=2), encoding="utf-8")
        print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
