"""Spatial validation benchmark: oriented footprints vs the box logic they replace, on analytically labelled cases.

Labels never come from the code under test:
  * Rooms are 45-degree squares (diamonds, L1 balls of radius r). Two diamonds overlap with positive area iff the
    L1 distance of their centres is < 2r -- exact, closed form.
  * A door box is on a diagonal wall (y = x, thickness t) iff its distance to the wall line is <= t/2 + slack.

A "legacy" decision asserts overlap/hosting whenever the AABBs say so; the "oriented" decision is what
`validate_world_ir` now does. Counts are over a deterministic grid, not a sample.

    python benchmarks/spatial_validation_benchmark.py [--write]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from provenance import Provenance  # noqa: E402
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType, Relationship, RelationshipKind, Vector3  # noqa: E402
from world_ir.validation import validate_world_ir  # noqa: E402
from world_ir.world_v1 import WorldIR  # noqa: E402

R = 2.0          # diamond radius (m)
OVERLAP_FRACTION = 0.15


def _confusion(pairs):
    tp = sum(1 for t, p in pairs if t and p)
    fp = sum(1 for t, p in pairs if not t and p)
    fn = sum(1 for t, p in pairs if t and not p)
    tn = sum(1 for t, p in pairs if not t and not p)
    return {"cases": len(pairs), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "false_positive_rate": round(fp / (fp + tn), 4) if fp + tn else None,
            "false_negative_rate": round(fn / (fn + tp), 4) if fn + tp else None}


def _room(eid, cx, cy):
    poly = [(cx - R, cy), (cx, cy - R), (cx + R, cy), (cx, cy + R)]
    g = Geometry(id=f"g-{eid}", type=GeometryType.BOX, bounds_min=Vector3(cx - R, cy - R, 0), bounds_max=Vector3(cx + R, cy + R, 3),
                 provenance=Provenance.INFERRED, confidence=0.6)
    e = Entity(id=eid, type=EntityType.ROOM, geometry_ids=[g.id], provenance=Provenance.INFERRED, confidence=0.6)
    e.custom_properties["footprint_polygon_xyz_m"] = [[x, y, 0.0] for x, y in poly]
    return e, g


def rooms_case(dx: float, dy: float):
    w = WorldIR(id="b", metadata={"compiled_from": {"up": [0, 0, 1]}})
    for e, g in (_room("A", 0, 0), _room("B", dx, dy)):
        w.entities[e.id], w.geometries[g.id] = e, g
    # In coordinates rotated by 45 degrees the diamonds are axis-aligned squares of side s = R*sqrt(2), so their
    # intersection is exactly max(0, s-|du|) * max(0, s-|dv|) -- closed form, independent of the code under test.
    s, du, dv = R * math.sqrt(2), (dx + dy) / math.sqrt(2), (dy - dx) / math.sqrt(2)
    truth = max(0.0, s - abs(du)) * max(0.0, s - abs(dv)) / (s * s) > OVERLAP_FRACTION + 1e-9
    ix = max(0.0, 2 * R - abs(dx)) * max(0.0, 2 * R - abs(dy))          # AABB intersection area (squares of side 2R)
    legacy = ix / (2 * R) ** 2 > OVERLAP_FRACTION
    codes = {i.code for i in validate_world_ir(w).issues}
    return truth, legacy, "spatial_rooms_overlap" in codes


def doors_case(x: float, y: float):
    t = 0.2
    w = WorldIR(id="d", metadata={"compiled_from": {"up": [0, 0, 1]}})
    wg = Geometry(id="g-w", type=GeometryType.BOX, bounds_min=Vector3(-t, -t, 0), bounds_max=Vector3(10 + t, 10 + t, 3),
                  provenance=Provenance.INFERRED, confidence=0.6)
    wall = Entity(id="w", type=EntityType.WALL, geometry_ids=["g-w"], provenance=Provenance.INFERRED, confidence=0.6)
    wall.custom_properties["wall_slab"] = {"start_xyz_m": [0, 0, 0], "end_xyz_m": [10, 10, 0], "thickness_m": t}
    dg = Geometry(id="g-d", type=GeometryType.BOX, bounds_min=Vector3(x - .1, y - .1, 0), bounds_max=Vector3(x + .1, y + .1, 2.1),
                  provenance=Provenance.INFERRED, confidence=0.6)
    door = Entity(id="d", type=EntityType.DOOR, geometry_ids=["g-d"], provenance=Provenance.INFERRED, confidence=0.6,
                  relationships=[Relationship(RelationshipKind.PART_OF, "w", 0.6, Provenance.INFERRED)])
    w.entities.update({"w": wall, "d": door})
    w.geometries.update({"g-w": wg, "g-d": dg})
    # truth: the door box is "off host" when even its nearest point is more than the validator's tolerance from the slab
    nearest = max(0.0, abs(x - y) / math.sqrt(2) - t / 2 - (0.1 * math.sqrt(2)))
    truth_off = nearest > 0.5
    legacy_off = False       # the door's box lies inside the wall's box for every grid point: the box test never objects
    flagged = "spatial_opening_not_on_host" in {i.code for i in validate_world_ir(w).errors}
    return truth_off, legacy_off, flagged


def run() -> dict:
    grid = [i * 0.25 for i in range(0, 25)]
    rooms = [rooms_case(dx, dy) for dx in grid for dy in grid]
    doors = [doors_case(x, y) for x in (1, 3, 5, 7, 9) for y in (0.5, 1, 2, 3, 5, 7, 9)]
    return {
        "rooms_overlap": {"label": "diamond rooms; truth = exact overlap area > 15% of the room (closed form in 45-degree coordinates)", "legacy_aabb": _confusion([(t, l) for t, l, _ in rooms]),
                          "oriented": _confusion([(t, o) for t, _, o in rooms])},
        "door_off_host_wall": {"label": "door vs 45-degree wall; truth = nearest distance > 0.5 m", "legacy_aabb": _confusion([(t, l) for t, l, _ in doors]),
                               "oriented": _confusion([(t, o) for t, _, o in doors])},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    res = run()
    for k, v in res.items():
        print(k)
        for name in ("legacy_aabb", "oriented"):
            c = v[name]
            print(f"  {name:<12} cases={c['cases']} tp={c['tp']} fp={c['fp']} fn={c['fn']} tn={c['tn']} fpr={c['false_positive_rate']} fnr={c['false_negative_rate']}")
    if args.write:
        out = REPO / "docs" / "benchmarks" / "spatial_validation_benchmark.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"kind": "analytically_labelled_synthetic", "results": res}, indent=2, sort_keys=True), encoding="utf-8")
        print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
