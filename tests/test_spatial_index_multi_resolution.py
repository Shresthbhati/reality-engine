"""Tests for multi-resolution spatial indexing, accelerated intersects,
containment queries, and hierarchical aggregation.

Covers engine/scene_graph/spatial_index.py additions:
- SpatialIndex.intersects() (was O(n) full scan in query.py)
- SpatialIndex.contains()
- SpatialIndex.aggregate()
- MultiResolutionSpatialIndex dispatch across resolutions

Correctness is cross-checked against brute-force references at scale.
"""

from __future__ import annotations

import random

from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType, Vector3
from world_ir.world_v1 import WorldIR

from engine.scene_graph.spatial_index import (
    MultiResolutionSpatialIndex,
    SpatialIndex,
)


def _positioned(entity_id, x, y, z, entity_type=EntityType.DEBRIS, **kwargs):
    return Entity(id=entity_id, type=entity_type,
                  transform={"position": {"x": x, "y": y, "z": z}}, **kwargs)


def _with_bounds(entity_id, x, y, z, sx=1.0, sy=1.0, sz=1.0,
                 entity_type=EntityType.WALL, **kwargs):
    """Entity with a real geometry AABB centred at (x,y,z)."""
    geom = Geometry(id=f"g-{entity_id}", type=GeometryType.BOX,
                    bounds_min=Vector3(x - sx, y - sy, z - sz),
                    bounds_max=Vector3(x + sx, y + sy, z + sz))
    ent = Entity(id=entity_id, type=entity_type, geometry_ids=[geom.id], **kwargs)
    return ent, geom


def _world_with(*entities, geometries=()) -> WorldIR:
    world = WorldIR()
    for e in entities:
        world.entities[e.id] = e
    for g in geometries:
        world.geometries[g.id] = g
    return world


# ---- intersects() ----

def test_intersects_returns_entities_whose_aabb_overlaps_region():
    ent_a, g_a = _with_bounds("a", 0.0, 0.0, 0.0, sx=1.0, sy=1.0, sz=1.0)
    ent_b, g_b = _with_bounds("b", 5.0, 0.0, 0.0, sx=1.0, sy=1.0, sz=1.0)
    point_only = _positioned("p", 2.0, 0.0, 0.0)  # no geometry bounds -> never matches
    world = _world_with(ent_a, ent_b, point_only, geometries=[g_a, g_b])
    index = SpatialIndex(world)

    hits = index.intersects((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5))
    assert [e.id for e in hits] == ["a"]

    hits = index.intersects((4.0, -1.0, -1.0), (6.0, 1.0, 1.0))
    assert [e.id for e in hits] == ["b"]

    hits = index.intersects((1.5, -1.0, -1.0), (3.5, 1.0, 1.0))  # gap between a (ends at 1) and b (starts at 4)
    assert hits == []


def test_intersects_transform_only_entity_never_matches():
    point_only = _positioned("p", 0.0, 0.0, 0.0)
    world = _world_with(point_only)
    index = SpatialIndex(world)
    assert index.intersects((-1, -1, -1), (1, 1, 1)) == []


def test_intersects_matches_brute_force_at_scale():
    rng = random.Random(7)
    world = WorldIR()
    geoms = []
    for i in range(500):
        x, y, z = (rng.uniform(-50, 50) for _ in range(3))
        sx, sy, sz = (rng.uniform(0.5, 3.0) for _ in range(3))
        ent, g = _with_bounds(f"e{i}", x, y, z, sx=sx, sy=sy, sz=sz,
                              entity_type=EntityType.WALL if i % 2 else EntityType.DEBRIS)
        world.entities[ent.id] = ent
        geoms.append(g)
        world.geometries[g.id] = g

    index = SpatialIndex(world, chunk_size=10.0)

    q = ((-10.0, -10.0, -5.0), (10.0, 10.0, 5.0))
    got = sorted(e.id for e in index.intersects(q[0], q[1]))

    want = []
    for ent in world.entities.values():
        b = None
        for gid in ent.geometry_ids:
            g = world.geometries.get(gid)
            if g is not None and g.bounds_min is not None and g.bounds_max is not None:
                b = ((g.bounds_min.x, g.bounds_min.y, g.bounds_min.z),
                     (g.bounds_max.x, g.bounds_max.y, g.bounds_max.z))
                break
        if b is not None:
            if all(b[0][i] <= q[1][i] and q[0][i] <= b[1][i] for i in range(3)):
                want.append(ent.id)
    assert sorted(got) == sorted(want)


# ---- contains() ----

def test_contains_position_inside_region():
    a = _positioned("a", 1.0, 1.0, 1.0)
    b = _positioned("b", 10.0, 10.0, 10.0)
    world = _world_with(a, b)
    index = SpatialIndex(world)

    hits = index.contains((0.0, 0.0, 0.0), (5.0, 5.0, 5.0))
    assert [e.id for e in hits] == ["a"]


def test_contains_requires_whole_aabb_inside():
    ent, g = _with_bounds("wall", 0.0, 0.0, 0.0, sx=3.0, sy=1.0, sz=0.2)
    world = _world_with(ent, geometries=[g])
    index = SpatialIndex(world)

    # Region covers the centre but not the full extent -> not contained
    assert index.contains((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)) == []
    # Region covers the whole AABB -> contained
    hits = index.contains((-4.0, -2.0, -1.0), (4.0, 2.0, 1.0))
    assert [e.id for e in hits] == ["wall"]


def test_contains_matches_brute_force_at_scale():
    rng = random.Random(11)
    world = WorldIR()
    geoms = []
    for i in range(300):
        x, y, z = (rng.uniform(-50, 50) for _ in range(3))
        sx, sy, sz = (rng.uniform(0.5, 2.0) for _ in range(3))
        ent, g = _with_bounds(f"e{i}", x, y, z, sx=sx, sy=sy, sz=sz)
        world.entities[ent.id] = ent
        geoms.append(g)
        world.geometries[g.id] = g

    index = SpatialIndex(world, chunk_size=10.0)
    q = ((-20.0, -20.0, -10.0), (20.0, 20.0, 10.0))

    got = sorted(e.id for e in index.contains(q[0], q[1]))
    want = []
    for ent in world.entities.values():
        b = None
        for gid in ent.geometry_ids:
            g = world.geometries.get(gid)
            if g is not None and g.bounds_min is not None and g.bounds_max is not None:
                b = ((g.bounds_min.x, g.bounds_min.y, g.bounds_min.z),
                     (g.bounds_max.x, g.bounds_max.y, g.bounds_max.z))
                break
        p = ent.transform["position"] if ent.transform else None
        if p is None:
            # position comes from geometry centroid
            for gid in ent.geometry_ids:
                g = world.geometries.get(gid)
                if g is not None and g.bounds_min is not None and g.bounds_max is not None:
                    p = ((g.bounds_min.x + g.bounds_max.x) / 2.0,
                         (g.bounds_min.y + g.bounds_max.y) / 2.0,
                         (g.bounds_min.z + g.bounds_max.z) / 2.0)
                    break
        if p is None:
            continue
        pos_inside = all(q[0][i] <= p[i] <= q[1][i] for i in range(3))
        if pos_inside and b is not None:
            aabb_inside = all(b[0][i] >= q[0][i] and b[1][i] <= q[1][i] for i in range(3))
            if aabb_inside:
                want.append(ent.id)
        elif pos_inside and b is None:
            want.append(ent.id)
    assert sorted(got) == sorted(want)


# ---- aggregate() ----

def test_aggregate_returns_count_types_and_union_bounds():
    a = _positioned("a", 0.0, 0.0, 0.0, entity_type=EntityType.WALL)
    b = _positioned("b", 2.0, 0.0, 0.0, entity_type=EntityType.WALL)
    c = _positioned("c", 100.0, 0.0, 0.0, entity_type=EntityType.DEBRIS)
    world = _world_with(a, b, c)
    index = SpatialIndex(world)

    agg = index.aggregate((-1, -1, -1), (5, 5, 5))
    assert agg["count"] == 2
    assert agg["type_counts"] == {EntityType.WALL.value: 2}
    lo, hi = agg["union_bounds"]
    assert lo == (0.0, 0.0, 0.0)
    assert hi == (2.0, 0.0, 0.0)

    agg = index.aggregate((-1, -1, -1), (200, 200, 200))
    assert agg["count"] == 3
    assert agg["type_counts"] == {EntityType.WALL.value: 2, EntityType.DEBRIS.value: 1}


def test_aggregate_empty_region():
    a = _positioned("a", 0.0, 0.0, 0.0)
    world = _world_with(a)
    index = SpatialIndex(world)
    agg = index.aggregate((100, 100, 100), (200, 200, 200))
    assert agg["count"] == 0
    assert agg["type_counts"] == {}
    assert agg["union_bounds"] is None


# ---- MultiResolutionSpatialIndex ----

def test_multi_resolution_builds_all_resolutions():
    world = _world_with(_positioned("a", 1.0, 1.0, 1.0), _positioned("b", 50.0, 50.0, 50.0))
    mri = MultiResolutionSpatialIndex(world, resolutions=[1.0, 10.0, 100.0])
    assert mri.resolutions == [1.0, 10.0, 100.0]
    assert len(mri) == 2
    assert set(mri._indices) == {1.0, 10.0, 100.0}


def test_multi_resolution_nearest_dispatches():
    world = _world_with(
        _positioned("near", 1.0, 0.0, 0.0),
        _positioned("far", 100.0, 0.0, 0.0),
    )
    mri = MultiResolutionSpatialIndex(world, resolutions=[1.0, 100.0])
    res = mri.nearest((0.0, 0.0, 0.0), k=1, resolution=1.0)
    assert [e.id for e, _ in res] == ["near"]
    res = mri.nearest((0.0, 0.0, 0.0), k=1, resolution=100.0)
    assert [e.id for e, _ in res] == ["near"]


def test_multi_resolution_within_region_dispatches():
    world = _world_with(
        _positioned("a", 1.0, 1.0, 1.0),
        _positioned("b", 50.0, 50.0, 50.0),
    )
    mri = MultiResolutionSpatialIndex(world, resolutions=[1.0, 100.0])
    hits = mri.within_region((0, 0, 0), (5, 5, 5), resolution=1.0)
    assert [e.id for e in hits] == ["a"]
    hits = mri.within_region((0, 0, 0), (100, 100, 100), resolution=100.0)
    assert sorted(e.id for e in hits) == ["a", "b"]


def test_multi_resolution_intersects_and_contains():
    ent, g = _with_bounds("wall", 5.0, 5.0, 5.0, sx=2.0, sy=2.0, sz=0.2)
    world = _world_with(ent, geometries=[g])
    mri = MultiResolutionSpatialIndex(world, resolutions=[1.0, 10.0])

    hits = mri.intersects((3.0, 3.0, 4.0), (8.0, 8.0, 6.0))
    assert [e.id for e in hits] == ["wall"]

    hits = mri.contains((0.0, 0.0, 0.0), (20.0, 20.0, 20.0))
    assert [e.id for e in hits] == ["wall"]

    hits = mri.contains((3.0, 3.0, 4.0), (8.0, 8.0, 6.0))
    assert [e.id for e in hits] == ["wall"]

    # Region smaller than the wall's AABB -> not contained
    hits = mri.contains((4.0, 4.0, 4.5), (6.0, 6.0, 5.5))
    assert hits == []


def test_multi_resolution_aggregate():
    world = _world_with(
        _positioned("a", 1.0, 1.0, 1.0, entity_type=EntityType.WALL),
        _positioned("b", 2.0, 1.0, 1.0, entity_type=EntityType.DEBRIS),
    )
    mri = MultiResolutionSpatialIndex(world, resolutions=[1.0, 10.0])
    agg = mri.aggregate((0, 0, 0), (5, 5, 5), resolution=10.0)
    assert agg["count"] == 2
    assert agg["type_counts"] == {EntityType.WALL.value: 1, EntityType.DEBRIS.value: 1}


def test_multi_resolution_auto_picks_resolution():
    world = _world_with(_positioned("a", 1.0, 1.0, 1.0))
    mri = MultiResolutionSpatialIndex(world, resolutions=[1.0, 100.0, 1000.0])
    # Tiny query -> fine resolution
    assert mri._pick_resolution((0, 0, 0), (1, 1, 1)) == 1.0
    # Huge query -> coarse resolution
    assert mri._pick_resolution((0, 0, 0), (5000, 5000, 5000)) == 1000.0


# ---- numerical / boundary correctness ----

def test_intersects_boundary_is_inclusive():
    ent, g = _with_bounds("wall", 0.0, 0.0, 0.0, sx=1.0, sy=1.0, sz=1.0)
    world = _world_with(ent, geometries=[g])
    index = SpatialIndex(world)
    # Region touches the AABB exactly at its face -> overlap
    hits = index.intersects((1.0, -1.0, -1.0), (3.0, 1.0, 1.0))
    assert [e.id for e in hits] == ["wall"]


def test_contains_boundary_is_inclusive():
    ent, g = _with_bounds("wall", 0.0, 0.0, 0.0, sx=1.0, sy=1.0, sz=1.0)
    world = _world_with(ent, geometries=[g])
    index = SpatialIndex(world)
    # Region exactly matches the AABB -> contained
    hits = index.contains((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    assert [e.id for e in hits] == ["wall"]


def test_aggregate_handles_large_world():
    rng = random.Random(99)
    world = WorldIR()
    for i in range(10_000):
        x, y, z = (rng.uniform(-1000, 1000) for _ in range(3))
        ent = _positioned(f"e{i}", x, y, z,
                          entity_type=EntityType.BUILDING if i % 3 == 0 else EntityType.DEBRIS)
        world.entities[ent.id] = ent
    index = SpatialIndex(world, chunk_size=100.0)
    agg = index.aggregate((-100, -100, -50), (100, 100, 50))
    assert agg["count"] > 0
    assert agg["union_bounds"] is not None
    lo, hi = agg["union_bounds"]
    assert all(lo[i] >= -100 and hi[i] <= 100 for i in range(3))
