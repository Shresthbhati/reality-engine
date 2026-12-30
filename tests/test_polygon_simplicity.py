"""Simplicity and scale-relative orientation tests for canonical 2-D polygon operations."""

from __future__ import annotations

from world_ir.polygon_ops import ear_clip, is_simple
from world_ir.spatial_geometry import intersection_area


def test_bowtie_is_refused_by_triangulation_and_intersection():
    bowtie = [(0.0, 0.0), (2.0, 2.0), (0.0, 2.0), (2.0, 0.0)]
    square = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
    assert not is_simple(bowtie)
    assert ear_clip(bowtie) == []
    assert intersection_area(bowtie, square) == 0.0
    assert intersection_area(square, bowtie) == 0.0


def test_simple_concave_polygon_still_triangulates():
    # L-shape
    L = [(0.0, 0.0), (3.0, 0.0), (3.0, 1.0), (1.0, 1.0), (1.0, 3.0), (0.0, 3.0)]
    assert is_simple(L)
    tris = ear_clip(L)
    assert len(tris) == 4
    assert intersection_area(L, [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]) == 1.0


def test_large_utm_coordinates_are_not_misclassified():
    ox, oy = 500_000.0, 5_000_000.0
    sq = [(ox, oy), (ox + 2, oy), (ox + 2, oy + 2), (ox, oy + 2)]
    assert is_simple(sq)
    assert len(ear_clip(sq)) == 2
    assert intersection_area(sq, sq) == 4.0
