"""Focused tests for wired benchmark extractors in benchmarks/datasets/run_benchmark.py."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from benchmarks.datasets.run_benchmark import (
    extract_predicted_mesh,
    extract_worldir_dimensions,
    extract_worldir_structure,
)


def _vec(x: float, y: float, z: float):
    return SimpleNamespace(x=x, y=y, z=z)


def test_extract_predicted_mesh_handles_tuple_object_and_missing():
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2]])
    res_tuple = SimpleNamespace(mesh=(verts, faces))
    out = extract_predicted_mesh(res_tuple)
    assert out is not None
    assert out[0].shape == (3, 3) and out[1].shape == (1, 3)

    res_obj = SimpleNamespace(mesh=SimpleNamespace(vertices=verts, faces=faces))
    assert extract_predicted_mesh(res_obj) is not None

    assert extract_predicted_mesh(SimpleNamespace(mesh=None)) is None
    bad_verts = np.array([[math.nan, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert extract_predicted_mesh(SimpleNamespace(mesh=(bad_verts, faces))) is None


def test_extract_worldir_structure_walls_and_openings():
    wall = SimpleNamespace(
        type="wall",
        geometry_ids=[],
        custom_properties={
            "wall_slab": {"start_xyz_m": [0.0, 0.0, 0.0], "end_xyz_m": [4.0, 0.0, 0.0], "height_m": 2.8}
        },
    )
    door = SimpleNamespace(
        type="door",
        geometry_ids=["g-door"],
        custom_properties={"width_m": 0.9, "height_m": 2.1},
    )
    geoms = {"g-door": SimpleNamespace(bounds_min=_vec(1.0, -0.05, 0.0), bounds_max=_vec(1.9, 0.05, 2.1))}
    res = SimpleNamespace(world=SimpleNamespace(entities={"wall-1": wall, "door-1": door}, geometries=geoms))

    elems = extract_worldir_structure(res)
    by_id = {e["id"]: e for e in elems}
    assert by_id["wall-1"]["kind"] == "wall"
    assert abs(by_id["wall-1"]["half_u"] - 2.0) < 1e-6
    assert abs(by_id["wall-1"]["half_v"] - 1.4) < 1e-6
    assert by_id["door-1"]["kind"] == "door"
    assert by_id["door-1"]["width_m"] == 0.9
    assert by_id["door-1"]["height_m"] == 2.1


def test_extract_worldir_dimensions_skips_non_metric_bool_and_nan():
    wall = SimpleNamespace(
        type="wall",
        custom_properties={
            "length_m": 4.0,
            "bad_m": True,
            "nan_m": math.nan,
            "dimensions": {
                "height_m": {"value": 2.8, "unit": "m"},
                "unscaled_m": {"value": 5.0, "unit": "model_units"},
            },
        },
    )
    res = SimpleNamespace(world=SimpleNamespace(entities={"wall-1": wall}))
    dims = extract_worldir_dimensions(res)
    assert dims["wall-1.length_m"] == 4.0
    assert dims["wall-1.height_m"] == 2.8
    assert "wall-1.bad_m" not in dims
    assert "wall-1.nan_m" not in dims
    assert "wall-1.unscaled_m" not in dims
