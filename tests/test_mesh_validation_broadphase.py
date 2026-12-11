"""Mesh validation: the self-intersection scan must finish on a production mesh.

Measured defect: COLMAP's Poisson mesh of the 25-camera South Building dense cloud has 1,463,773 triangles. The
previous validator compared every pair -- ~1.07e12 comparisons in pure Python -- and did not finish. These tests
lock down the grid broadphase: it must return EXACTLY the candidates the all-pairs AABB scan would return on small
meshes, keep the honest truncation flag when the cap is hit, and still find a huge triangle that spans many cells.
"""

from __future__ import annotations

import random

import pytest

from reconstruction.meshing.mesh import MeshData
from reconstruction.meshing.validation import _candidate_pairs, validate_mesh


def _brute_pairs(vertices, faces):
    """The reference semantics: AABB overlap between non-adjacent triangles."""
    def box(t):
        pts = [vertices[i] for i in t]
        lo = tuple(min(p[k] for p in pts) for k in range(3))
        hi = tuple(max(p[k] for p in pts) for k in range(3))
        return lo, hi

    out = []
    boxes = [box(t) for t in faces]
    for i in range(len(faces)):
        vi = set(faces[i])
        for j in range(i + 1, len(faces)):
            if vi & set(faces[j]):
                continue
            (lo1, hi1), (lo2, hi2) = boxes[i], boxes[j]
            if all(lo1[k] <= hi2[k] and lo2[k] <= hi1[k] for k in range(3)):
                out.append((i, j))
    return out


def _random_mesh(n_tri: int, seed: int = 7):
    """Triangles scattered in a box; some overlap, some share vertices, some are apart."""
    rng = random.Random(seed)
    vertices = []
    faces = []
    for _ in range(n_tri):
        base = len(vertices)
        step = rng.choice([0.05, 0.2, 1.0])          # varied sizes: small, medium, and a cell-spanning few
        cx, cy, cz = (rng.uniform(0, 2) for _ in range(3))
        for _k in range(3):
            vertices.append((cx + rng.uniform(-step, step), cy + rng.uniform(-step, step),
                             cz + rng.uniform(-step, step)))
        faces.append((base, base + 1, base + 2))
    # make a few adjacent pairs share a vertex, as a real surface mesh does
    for k in range(0, n_tri - 1, 5):
        a = faces[k]
        faces[k + 1] = (a[1], faces[k + 1][1], faces[k + 1][2])
    return vertices, faces


def test_grid_returns_exactly_the_brute_force_candidates():
    vertices, faces = _random_mesh(120)
    got, truncated = _candidate_pairs(vertices, faces, max_pairs=None)
    assert not truncated
    assert got == _brute_pairs(vertices, faces)


def test_cap_is_reported_so_a_sample_is_never_mistaken_for_the_full_list():
    # 400 triangles all centred on the same place: every non-adjacent pair overlaps
    vertices, faces = [], []
    for i in range(400):
        base = len(vertices)
        vertices += [(0.0 + i * 1e-6, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0)]
        faces.append((base, base + 1, base + 2))
    pairs, truncated = _candidate_pairs(vertices, faces, max_pairs=50)
    assert truncated is True
    assert len(pairs) == 50
    report = validate_mesh(MeshData(vertices=tuple(vertices), faces=tuple(faces)),
                           max_self_intersection_pairs=50)
    assert report.self_intersection_pairs_truncated is True
    assert report.self_intersection_pairs_cap == 50
    assert report.to_dict()["n_candidate_self_intersection_pairs"] == 50


def test_a_triangle_spanning_many_cells_is_still_compared():
    """The grid must not drop a large triangle: it is tested against everything instead."""
    vertices = [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0), (0.0, 100.0, 0.0)]
    faces = [(0, 1, 2)]
    # many small triangles inside the big one's box, none sharing a vertex with it
    for i in range(200):
        base = len(vertices)
        x, y = (i % 20) * 4.0, (i // 20) * 4.0
        vertices += [(x, y, 0.0), (x + 0.5, y, 0.0), (x, y + 0.5, 0.0)]
        faces.append((base, base + 1, base + 2))
    got, truncated = _candidate_pairs(vertices, faces, max_pairs=None)
    assert not truncated
    assert got == _brute_pairs(vertices, faces)
    assert any(0 in pair for pair in got), "the large triangle must appear in the candidate pairs"


def test_validate_mesh_keeps_its_other_measurements_unchanged():
    vertices, faces = _random_mesh(60)
    report = validate_mesh(MeshData(vertices=tuple(vertices), faces=tuple(faces)))
    assert report.n_triangles == 60 == len(faces)
    assert report.n_vertices == len(vertices)
    assert report.self_intersection_pairs_truncated is False


@pytest.mark.parametrize("n_tri", [2000, 20000])
def test_a_production_sized_mesh_completes(n_tri):
    """Before the broadphase this could not finish in any practical time; it must now be seconds, not hours."""
    import time

    vertices, faces = _random_mesh(n_tri, seed=n_tri)
    t0 = time.perf_counter()
    report = validate_mesh(MeshData(vertices=tuple(vertices), faces=tuple(faces)))
    assert time.perf_counter() - t0 < 120.0
    assert report.n_triangles == n_tri
