"""GM05: unclaimed point clusters become columns, arches, domes and towers, or nothing."""
from __future__ import annotations

import math

import numpy as np
import pytest

from perception.architecture.curved_features import cluster_unclaimed, promote_curved_features
from world_ir import Entity, EntityType, WorldIR

Z = (0.0, 0.0, 1.0)


def _noise(p, seed=1, sigma=0.005):
    return p + np.random.default_rng(seed).normal(0.0, sigma, p.shape)


def _dome(r=3.0, n=1500):
    rng = np.random.default_rng(0)
    t, z = rng.uniform(0, 2 * math.pi, n), rng.uniform(0, 1, n)
    q = np.sqrt(1 - z * z)
    return _noise(r * np.c_[q * np.cos(t), q * np.sin(t), z] + (5.0, 2.0, 4.0))


def _shaft(r, h, n=900, sweep=2 * math.pi):
    rng = np.random.default_rng(2)
    t = rng.uniform(0, sweep, n)
    return _noise(np.c_[r * np.cos(t), r * np.sin(t), rng.uniform(0, h, n)])


def _world(state="metric"):
    world = WorldIR()
    if state:
        world.metadata["scale"] = {"state": state}
    return world


def _run(world, *clusters, up=Z, store=None):
    report = promote_curved_features(world, list(clusters), up, artifact_store=store)
    return report, [world.entities[i] for i in report["added"]]


class _Store:
    def put(self, data):
        return "artifact://x", "hash"


@pytest.mark.parametrize("swap", [False, True])
def test_dome_gives_one_entity_with_its_radius_in_any_up_axis(swap):
    pts, up = _dome(), Z
    if swap:
        pts, up = pts[:, [0, 2, 1]], (0.0, 1.0, 0.0)
    report, (dome,) = _run(_world(), pts, up=up, store=_Store())
    assert dome.type == EntityType.DOME
    assert dome.custom_properties["radius_m"] == pytest.approx(3.0, abs=0.03)
    centre = np.array(dome.custom_properties["center_xyz_m"])
    assert centre == pytest.approx([5, 4, 2] if swap else [5, 2, 4], abs=0.05)
    assert report["skipped"] == {}


def test_column_and_tower_are_told_apart_by_radius():
    _, (column, tower) = _run(_world(), _shaft(0.25, 3.0), _shaft(2.0, 8.0))
    assert (column.type, column.custom_properties["kind"]) == (EntityType.COLUMN, "column")
    assert column.custom_properties["radius_m"] == pytest.approx(0.25, abs=0.01)
    assert column.custom_properties["height_m"] == pytest.approx(3.0, abs=0.05)
    assert (tower.type, tower.custom_properties["kind"]) == (EntityType.STRUCTURE, "tower")


def test_arch_in_a_diagonal_wall():
    t = np.random.default_rng(3).uniform(0, math.pi, 600)
    along = 1.2 * np.cos(t) / math.sqrt(2)
    _, (arch,) = _run(_world(), _noise(np.c_[along, along, 2.0 + 1.2 * np.sin(t)]))
    assert arch.type == EntityType.ARCH
    assert arch.custom_properties["radius_m"] == pytest.approx(1.2, abs=0.02)
    assert arch.custom_properties["rise_m"] == pytest.approx(1.2, abs=0.05)


def test_without_metric_scale_no_size_is_stored_in_metres():
    _, (column,) = _run(_world(state=None), _shaft(2.0, 8.0))
    props = column.custom_properties
    assert props["scale_state"] == "relative" and props["radius"] == pytest.approx(2.0, abs=0.02)
    assert not [k for k in props if k.endswith("_m")]
    assert props["kind"] == "column"  # column or tower is a question of size, and the size is unknown


@pytest.mark.parametrize("name", ["flat", "slanted_flat", "straight_edge", "clutter"])
def test_nothing_curved_adds_nothing_and_counts_the_reason(name):
    rng = np.random.default_rng(4)
    a, b = rng.uniform(0, 2, 500), rng.uniform(0, 1, 500)
    pts = {
        "flat": np.c_[a, b, np.zeros(500)],
        "slanted_flat": np.c_[a, b, a],
        "straight_edge": np.c_[a, a, np.full(500, 2.0)],
        "clutter": rng.uniform(0, 1, (500, 3)),
    }[name]
    world = _world()
    report, added = _run(world, _noise(pts))
    assert added == [] and world.entities == {}
    assert sum(report["skipped"].values()) == 1


def test_sparse_and_non_finite_clusters():
    bad = _shaft(0.25, 3.0, n=120)
    bad[:40] = np.nan
    report, added = _run(_world(), _shaft(0.25, 3.0, n=50), bad)
    assert added == [] and report["skipped"] == {"too_few_points": 2}


def test_piece_of_a_curved_wall_is_not_a_second_entity():
    world = _world()
    world.entities["wall-1"] = Entity(id="wall-1", type=EntityType.WALL, custom_properties={"wall_slab": {
        "start_xyz_m": [2, 0, 0], "up": [0, 0, 1], "height_m": 3.0,
        "arc": {"center_xyz_m": [0, 0, 0], "e1": [1, 0, 0], "e2": [0, 1, 0], "radius_m": 2.0,
                "start_angle_rad": 0.0, "sweep_rad": math.pi}}})
    world.entities["wall-2"] = Entity(id="wall-2", type=EntityType.WALL, custom_properties={"wall_slab": {
        "start_xyz_m": [0, 5, 0], "end_xyz_m": [4, 5, 0], "up": [0, 0, 1], "height_m": 3.0}})
    flat = np.random.default_rng(5).uniform(0, 1, (400, 3)) * (4, 0, 3) + (0, 5, 0)
    report, added = _run(world, _shaft(2.0, 3.0, sweep=math.pi), _noise(flat))
    assert added == [] and report["skipped"] == {"part_of_a_wall": 2}
    # the same shaft above the wall is not part of it
    assert _run(world, _shaft(2.0, 3.0) + (0, 0, 4.0))[1]


def test_rerun_replaces_instead_of_stacking():
    world = _world()
    _run(world, _shaft(0.25, 3.0))
    _run(world, _shaft(0.25, 3.0))
    assert len(world.entities) == 1 and len(world.geometries) == 1


def _door_world(state="metric"):
    world = _world(state)
    world.entities["wall-1"] = Entity(id="wall-1", type=EntityType.WALL, custom_properties={"wall_slab": {
        "start_xyz_m": [0, 0, 0], "end_xyz_m": [4, 0, 0], "up": [0, 0, 1], "height_m": 3.0}})
    world.entities["door-1"] = Entity(id="door-1", type=EntityType.DOOR, custom_properties={
        "kind": "door", "host_wall_id": "wall-1", "position": [2.0, 0.0, 1.05],
        "bounds_min": [1.55, 0.0, 0.0], "bounds_max": [2.45, 0.0, 2.1],
        "width_m": 0.9, "height_m": 2.1, "sill_height_m": 0.0})
    return world


def _head(r=0.45, n=600, flat=False):
    t = np.linspace(0, math.pi, n)
    z = np.full(n, 2.1) if flat else 2.1 + r * np.sin(t)
    return _noise(np.c_[2.0 + r * np.cos(t), np.zeros(n), z])


def test_arched_door_head_is_stored_on_the_opening():
    world = _door_world()
    report = promote_curved_features(world, [_head()], Z, artifact_store=None)
    head = world.entities["door-1"].custom_properties["head"]
    assert head["shape"] == "arc"
    assert head["rise_m"] == pytest.approx(0.45, abs=0.02)
    assert report["heads"] == {"door-1": head}


def test_flat_lintel_is_not_given_an_arched_head():
    world = _door_world()
    report = promote_curved_features(world, [_head(flat=True)], Z, artifact_store=None)
    assert "head" not in world.entities["door-1"].custom_properties
    # a straight lintel is refused by the arc-fit gate itself, and the reason is counted
    assert report["heads"] == {} and report["head_skipped"] == {"poor_fit": 1}


def test_arched_head_without_metric_scale_stores_no_metres():
    world = _door_world(state=None)
    promote_curved_features(world, [_head()], Z, artifact_store=None)
    head = world.entities["door-1"].custom_properties["head"]
    assert head["shape"] == "arc" and head["rise"] == pytest.approx(0.45, abs=0.02)
    assert not [k for k in head if k.endswith("_m")]


def test_cluster_unclaimed_drops_small_groups():
    pytest.importorskip("open3d")
    pts = np.vstack([_shaft(0.25, 1.0, n=2000), _shaft(0.25, 1.0, n=2000) + (5, 0, 0), _shaft(0.05, 0.1, n=40) + (10, 0, 0)])
    assert [len(c) for c in cluster_unclaimed(pts)] == [2000, 2000]
    assert cluster_unclaimed(np.empty((0, 3))) == []
