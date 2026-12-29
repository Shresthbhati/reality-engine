"""Unit tests for mesh-native RANSAC plane fitting (reconstruction/plane_detection.py).

Run on a synthetic box mesh modelled on the fidelity_room fixture
(synthetic/fidelity_room/ground_truth.json): a 5.0 x 4.0 x 2.6 m room, Z up,
SfM gauge units. All lengths here are synthetic/exact, not physical ground
truth -- the point of the fixture is known planes and known room dimensions
that the fitter must recover.

These are CPU-only, dependency-light tests (numpy). No COLMAP, no images, no
neural models.
"""

from __future__ import annotations

import numpy as np
import pytest

from reconstruction.plane_detection import (
    MIN_INLIER_FACES,
    PLANE_DISTANCE_TOLERANCE,
    classify_orientations,
    fit_planes_on_mesh,
    promote_to_worldir,
    room_dimensions_from_planes,
)
from world_ir import WorldIR
from world_ir.schema_v1 import (
    EntityType,
    GeometryType,
    Provenance,
)

ROOM_LENGTH = 5.0
ROOM_WIDTH = 4.0
ROOM_HEIGHT = 2.6


# ----------------------------------------------------------------------------------------------- fixtures

def _quad_grid(origin, u, v, nu, nv, offset, noise=0.0, rng=None):
    """One nu x nv grid sheet of quads (2 triangles each).

    Returns (verts, faces, next_offset) with verts as (x,y,z) tuples and faces
    as (a,b,c) int tuples indexed into a global vertex pool starting at offset.
    """
    ox, oy, oz = origin
    ux, uy, uz = u
    vx, vy, vz = v
    verts = []
    faces = []
    for j in range(nv + 1):
        for i in range(nu + 1):
            x = ox + (i / nu) * ux + (j / nv) * vx
            y = oy + (i / nu) * uy + (j / nv) * vy
            z = oz + (i / nu) * uz + (j / nv) * vz
            if noise and rng is not None:
                x += rng.normal(0.0, noise)
                y += rng.normal(0.0, noise)
                z += rng.normal(0.0, noise)
            verts.append((x, y, z))
    base = offset
    for j in range(nv):
        for i in range(nu):
            a = base + j * (nu + 1) + i
            b = base + j * (nu + 1) + (i + 1)
            c = base + (j + 1) * (nu + 1) + (i + 1)
            d = base + (j + 1) * (nu + 1) + i
            faces.append((a, b, c))
            faces.append((a, c, d))
    return verts, faces, base + (nu + 1) * (nv + 1)


def _box_mesh(length=ROOM_LENGTH, width=ROOM_WIDTH, height=ROOM_HEIGHT,
              noise=0.0, seed=0, grid=4):
    """Closed box room: 6 planar sheets, each a grid x grid set of quads.

    Sheet normals are built outward so opposing walls have anti-parallel
    normals (needed for wall-pair dimension recovery).
    """
    rng = np.random.default_rng(seed) if noise else None
    verts = []
    faces = []
    offset = 0

    # south (y=0): outward -y
    vs, fs, offset = _quad_grid((0.0, 0.0, 0.0), (length, 0.0, 0.0), (0.0, 0.0, height),
                                grid, grid, offset, noise, rng)
    verts += vs
    faces += fs
    # north (y=width): outward +y
    vs, fs, offset = _quad_grid((0.0, width, 0.0), (length, 0.0, 0.0), (0.0, 0.0, -height),
                                grid, grid, offset, noise, rng)
    verts += vs
    faces += fs
    # west (x=0): outward -x
    vs, fs, offset = _quad_grid((0.0, 0.0, 0.0), (0.0, width, 0.0), (0.0, 0.0, -height),
                                grid, grid, offset, noise, rng)
    verts += vs
    faces += fs
    # east (x=length): outward +x
    vs, fs, offset = _quad_grid((length, 0.0, 0.0), (0.0, width, 0.0), (0.0, 0.0, height),
                                grid, grid, offset, noise, rng)
    verts += vs
    faces += fs
    # floor (z=0)
    vs, fs, offset = _quad_grid((0.0, 0.0, 0.0), (length, 0.0, 0.0), (0.0, width, 0.0),
                                grid, grid, offset, noise, rng)
    verts += vs
    faces += fs
    # ceiling (z=height)
    vs, fs, offset = _quad_grid((0.0, 0.0, height), (length, 0.0, 0.0), (0.0, width, 0.0),
                                grid, grid, offset, noise, rng)
    verts += vs
    faces += fs

    return np.asarray(verts, dtype=float), np.asarray(faces, dtype=np.int64)


def _match_to_ground_truth(normal, d, gt_normal, gt_d, tol=0.02):
    """True if (normal, d) represents the same plane as gt (sign-ambiguous)."""
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    g = np.asarray(gt_normal, dtype=float)
    g = g / np.linalg.norm(g)
    if float(n @ g) < 0.0:
        n = -n
        d = -d
    return float(np.linalg.norm(n - g)) < 1e-3 and abs(d - gt_d) < tol


# Ground-truth planes for the box (outward normals, plane: n . p + d = 0).
GT_PLANES = [
    ((0.0, -1.0, 0.0), 0.0),        # south y=0
    ((0.0, 1.0, 0.0), -ROOM_WIDTH), # north y=width
    ((-1.0, 0.0, 0.0), 0.0),        # west x=0
    ((1.0, 0.0, 0.0), -ROOM_LENGTH),# east x=length
    ((0.0, 0.0, 1.0), 0.0),         # floor z=0
    ((0.0, 0.0, 1.0), -ROOM_HEIGHT),# ceiling z=height
]


# ----------------------------------------------------------------------------------------------- tests

class TestPlaneFittingOnBoxMesh:
    def test_clean_box_detects_six_planes(self):
        vertices, faces = _box_mesh(noise=0.0, seed=1)
        result = fit_planes_on_mesh(vertices, faces, seed=7)
        assert len(result.planes) == 6, result.planes
        assert result.unassigned_face_count == 0
        assert result.face_coverage == pytest.approx(1.0, abs=1e-6)
        # Every detected plane matches one ground-truth plane (sign-ambiguous).
        for p in result.planes:
            assert any(_match_to_ground_truth(p.normal, p.d, gn, gd)
                       for gn, gd in GT_PLANES), f"unmatched plane {p.plane_id} n={p.normal} d={p.d}"
            assert p.rms_distance < 1e-6
            assert p.face_inlier_count >= MIN_INLIER_FACES
            assert p.coverage_fraction > 0.15

    def test_recovers_room_dimensions_in_sfm_gauge(self):
        vertices, faces = _box_mesh(noise=0.0, seed=2)
        result = fit_planes_on_mesh(vertices, faces, seed=7)
        dims = {m["kind"]: m["value"] for m in room_dimensions_from_planes(result)}
        assert dims["room_length"] == pytest.approx(ROOM_LENGTH, abs=0.05)
        assert dims["room_width"] == pytest.approx(ROOM_WIDTH, abs=0.05)
        assert dims["room_height"] == pytest.approx(ROOM_HEIGHT, abs=0.05)
        for m in room_dimensions_from_planes(result):
            assert m["unit"] == "sfm_gauge"
            assert m["provenance"] is Provenance.ESTIMATED
            assert m["precision"] is None
            assert m["confidence"] is None

    def test_tolerates_small_vertex_noise(self):
        vertices, faces = _box_mesh(noise=0.005, seed=3)
        result = fit_planes_on_mesh(vertices, faces, seed=7)
        assert len(result.planes) == 6, [ (p.plane_id, p.rms_distance) for p in result.planes ]
        dims = {m["kind"]: m["value"] for m in room_dimensions_from_planes(result)}
        assert dims["room_length"] == pytest.approx(ROOM_LENGTH, abs=0.1)
        assert dims["room_width"] == pytest.approx(ROOM_WIDTH, abs=0.1)
        assert dims["room_height"] == pytest.approx(ROOM_HEIGHT, abs=0.1)
        for p in result.planes:
            assert p.rms_distance < PLANE_DISTANCE_TOLERANCE

    def test_no_fabrication_below_min_inlier_faces(self):
        # One quad per sheet => 2 faces per plane < MIN_INLIER_FACES => no planes.
        vertices, faces = _box_mesh(grid=1, noise=0.0, seed=4)
        result = fit_planes_on_mesh(vertices, faces, seed=7)
        assert len(result.planes) == 0
        assert result.unassigned_face_count == result.total_faces

    def test_deterministic_same_seed(self):
        vertices, faces = _box_mesh(noise=0.003, seed=5)
        a = fit_planes_on_mesh(vertices, faces, seed=11)
        b = fit_planes_on_mesh(vertices, faces, seed=11)
        assert [p.plane_id for p in a.planes] == [p.plane_id for p in b.planes]
        for pa, pb in zip(a.planes, b.planes):
            assert pa.normal == pb.normal
            assert pa.d == pb.d
            assert pa.face_inlier_count == pb.face_inlier_count
            assert pa.inlier_face_ids == pb.inlier_face_ids


class TestClassificationAndPromotion:
    def test_classify_orientations_labels_box_correctly(self):
        vertices, faces = _box_mesh(noise=0.0, seed=6)
        result = fit_planes_on_mesh(vertices, faces, seed=7)
        labels = classify_orientations(result.planes)
        kinds = {p.plane_id: lab for p, lab in zip(result.planes, labels)}
        # 4 walls, 1 floor, 1 ceiling.
        assert list(kinds.values()).count("wall") == 4
        assert list(kinds.values()).count("floor") == 1
        assert list(kinds.values()).count("ceiling") == 1

    def test_promote_to_worldir_provenance_and_types(self):
        vertices, faces = _box_mesh(noise=0.0, seed=6)
        result = fit_planes_on_mesh(vertices, faces, seed=7)
        world = WorldIR(id="world-box")
        entity_ids = promote_to_worldir(world, result, vertices, faces)
        assert len(entity_ids) == 6
        assert set(entity_ids) == {p.plane_id for p in result.planes}
        by_type = {}
        for eid in entity_ids:
            ent = world.entities[eid]
            assert ent.provenance is Provenance.ESTIMATED
            assert ent.confidence is None
            assert len(ent.geometry_ids) == 1
            gid = ent.geometry_ids[0]
            geom = world.geometries[gid]
            assert geom.type is GeometryType.PLANE
            assert geom.provenance is Provenance.ESTIMATED
            assert geom.metric_status == "relative"
            assert ent.custom_properties["scale_state"] == "SFM_GAUGE"
            assert "plane_normal" in ent.custom_properties
            assert "plane_d" in ent.custom_properties
            by_type.setdefault(ent.type, []).append(eid)
        assert set(by_type.keys()) == {EntityType.WALL, EntityType.FLOOR, EntityType.CEILING}
        assert len(by_type[EntityType.WALL]) == 4
        assert len(by_type[EntityType.FLOOR]) == 1
        assert len(by_type[EntityType.CEILING]) == 1
        # World validates cleanly (no dangling references).
        assert world.validate() == []

    def test_entities_have_plane_equation_in_custom_properties(self):
        vertices, faces = _box_mesh(noise=0.0, seed=6)
        result = fit_planes_on_mesh(vertices, faces, seed=7)
        world = WorldIR(id="world-eq")
        promote_to_worldir(world, result, vertices, faces)
        # Find the floor entity (z=0 => plane_d == 0 with normal +z).
        floor = None
        for e in world.entities.values():
            cp = e.custom_properties or {}
            n = cp.get("plane_normal")
            d = cp.get("plane_d")
            if n is not None and abs(n[0]) < 1e-6 and abs(n[1]) < 1e-6 and n[2] > 0 and abs(d) < 1e-6:
                floor = e
        assert floor is not None
        assert floor.type is EntityType.FLOOR
        assert floor.custom_properties["face_inlier_count"] > 0
