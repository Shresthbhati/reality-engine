"""The grid index must change cost, never results, and must never become a second source of truth."""

from __future__ import annotations

import math
import random
from types import MappingProxyType

from benchmarks.worldir_scalability_benchmark import make_world
from provenance import Provenance
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType, Vector3
from world_ir.spatial_index import GridIndex, world_boxes
from world_ir.validation import validate_world_ir
from world_ir.world_v1 import WorldIR


def brute(boxes, margin):
    ids = sorted(boxes)
    return {(a, b) for i, a in enumerate(ids) for b in ids[i + 1:]
            if all(boxes[a][0][k] - margin <= boxes[b][1][k] and boxes[b][0][k] - margin <= boxes[a][1][k] for k in range(len(boxes[a][0])))}


def random_boxes(rng, n, dim=3, span=200.0):
    out = {}
    for i in range(n):
        lo = [rng.uniform(0, span) for _ in range(dim)]
        out[f"b{i}"] = (tuple(lo), tuple(c + rng.uniform(0.0, 9.0) for c in lo))      # includes zero-extent boxes
    return out


def test_candidate_pairs_equal_brute_force_for_random_boxes_margins_and_dimensions():
    rng = random.Random(1234)
    for dim in (2, 3):
        boxes = random_boxes(rng, 400, dim)
        boxes["huge"] = (tuple([0.0] * dim), tuple([200.0] * dim))                      # a whole-building box goes to the large list
        boxes["point"] = (tuple([50.0] * dim), tuple([50.0] * dim))
        for margin in (0.0, 0.25, 3.0):
            assert set(GridIndex(boxes).candidate_pairs(margin)) == brute(boxes, margin), (dim, margin)


def test_query_matches_brute_force_and_degenerate_inputs_are_handled():
    rng = random.Random(5)
    boxes = random_boxes(rng, 200)
    idx = GridIndex(boxes)
    q = ((40.0, 40.0, 5.0), (60.0, 60.0, 15.0))
    assert idx.query(q, 1.0) == {k for k, b in boxes.items()
                                 if all(b[0][i] <= q[1][i] + 1.0 and q[0][i] - 1.0 <= b[1][i] for i in range(3))}
    empty = GridIndex({})
    assert empty.candidate_pairs(1.0) == [] and empty.query(q) == set() and empty.verify({}) == []
    bad = GridIndex({"nan": ((math.nan, 0, 0), (1, 1, 1)), "inv": ((2, 2, 2), (1, 1, 1)), "ok": ((0, 0, 0), (1, 1, 1))})
    assert bad.skipped == ["inv", "nan"] and bad.candidate_pairs(0) == []                  # invalid boxes are reported, not indexed


def test_verify_reports_every_way_the_index_can_disagree_with_its_source():
    boxes = random_boxes(random.Random(9), 50)
    idx = GridIndex(boxes)
    assert idx.verify(boxes) == []
    moved = dict(boxes)
    moved["b3"] = ((900.0, 900.0, 900.0), (901.0, 901.0, 901.0))
    del moved["b4"]
    moved["new"] = ((0, 0, 0), (1, 1, 1))
    problems = " | ".join(idx.verify(moved))
    assert "b3: box changed" in problems and "b4: in the index but not in the data" in problems and "new: in the data but not in the index" in problems
    idx._cells.clear()                                                                       # a corrupted index is detected too
    assert any("not registered in cell" in p or "large box missing" in p for p in idx.verify(boxes))


def test_world_boxes_come_from_canonical_geometry_and_skip_invalid_bounds():
    w = make_world(100)
    boxes = world_boxes(w)
    assert set(boxes) == {e for e, ent in w.entities.items() if ent.geometry_ids}
    w.geometries["g-wall-0-0-0"].bounds_min = Vector3(math.nan, 0, 0)
    assert "wall-0-0-0" not in world_boxes(w)


def test_indexed_relationship_inference_and_validation_equal_the_all_pairs_versions():
    import engine.scene_graph.geometric_relationships as G

    rng = random.Random(11)
    w = make_world(100)
    for i in range(60):
        x, y, z = rng.uniform(0, 60), rng.uniform(0, 5), rng.uniform(0, 3)
        g = Geometry(id=f"gx{i}", type=GeometryType.BOX, bounds_min=Vector3(x, y, z),
                     bounds_max=Vector3(x + rng.uniform(.2, 1.5), y + rng.uniform(.2, 1.5), z + rng.uniform(.2, 1.5)), provenance=Provenance.INFERRED)
        w.geometries[g.id] = g
        w.entities[f"x{i}"] = Entity(id=f"x{i}", type=EntityType.FURNITURE, geometry_ids=[g.id], provenance=Provenance.INFERRED)

    class AllPairs:
        def __init__(self, boxes, cell=None):
            self.ids = sorted(boxes)

        def candidate_pairs(self, margin):
            return [(a, b) for i, a in enumerate(self.ids) for b in self.ids[i + 1:]]

    fast = G.infer_geometric_relationships(w)
    real = G.GridIndex
    G.GridIndex = AllPairs
    try:
        slow = G.infer_geometric_relationships(w)
    finally:
        G.GridIndex = real
    assert fast == slow and len(fast) > 100

    import world_ir.validation as V
    fast_report = [str(i) for i in validate_world_ir(w).issues]
    V.GridIndex = AllPairs
    try:
        slow_report = [str(i) for i in validate_world_ir(w).issues]
    finally:
        V.GridIndex = real
    assert fast_report == slow_report


def test_grid_index_accepts_read_only_mapping_and_world_boxes_skips_missing_bounds():
    boxes = {"a": ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), "b": ((0.5, 0.5, 0.5), (2.0, 2.0, 2.0))}
    idx = GridIndex(MappingProxyType(boxes))
    assert idx.candidate_pairs(0.0) == [("a", "b")]
    w = WorldIR(id="w")
    w.entities["ok"] = Entity(id="ok", type=EntityType.STRUCTURE, geometry_ids=["g-ok"])
    w.entities["missing"] = Entity(id="missing", type=EntityType.STRUCTURE, geometry_ids=["g-missing"])
    w.geometries["g-ok"] = Geometry(id="g-ok", type=GeometryType.BOX, bounds_min=Vector3(0, 0, 0),
                                    bounds_max=Vector3(1, 1, 1), provenance=Provenance.INFERRED)
    w.geometries["g-missing"] = Geometry(id="g-missing", type=GeometryType.BOX, provenance=Provenance.INFERRED)
    assert set(world_boxes(w)) == {"ok"}
