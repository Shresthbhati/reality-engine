"""Spatial engine 3.0: validity, holes, multipolygons, tolerance, 3-D predicates and evidence verdicts."""

from __future__ import annotations

import math

from provenance import Provenance
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType, Vector3
from world_ir.spatial_geometry import (
    OBB, Footprint, Region, RelationEvidence as E, comparable, footprint_of, intersection_area, judge_adjacency,
    judge_containment, judge_overlap, mesh_plane_segments, obb_from_points, obb_intersect, point_mesh_distance,
    point_region_distance, polygon_problems, prism_overlap_volume, region_area, region_distance,
    region_intersection_area, region_problems, triangle_closest_point,
)
from world_ir.world_v1 import WorldIR


def sq(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def fp(poly, exact=True, z=(0.0, 3.0), holes=(), **kw):
    return Footprint(tuple(poly), z[0], z[1], "declared_footprint" if exact else "aabb", exact, tuple(tuple(h) for h in holes), **kw)


# ---------------------------------------------------------------- validity and numerical robustness

def test_polygon_problems_catch_degenerate_and_self_intersecting_rings():
    assert polygon_problems(sq(0, 0, 4, 4)) == []
    assert polygon_problems([(0, 0), (4, 4), (4, 0), (0, 4)]) == ["self_intersection"]                  # bowtie
    assert polygon_problems([(0, 0), (1, 0), (2, 0), (3, 0)]) == ["zero_area"]                          # collinear
    assert polygon_problems([(0, 0), (4, 0), (4, 0), (4, 4), (0, 4)]) == ["duplicate_vertices"]
    assert polygon_problems([(0, 0), (1, 1)]) == ["too_few_vertices"]
    assert polygon_problems([(0, 0), (math.nan, 1), (1, 1)]) == ["non_finite"]
    assert polygon_problems([(1e7 + x, 1e7 + y) for x, y in sq(0, 0, 4, 4)]) == []                     # tolerance is relative


def test_intersection_is_accurate_at_large_coordinate_magnitudes():
    off = 1.0e7
    a = [(off + x, off + y) for x, y in sq(0, 0, 4, 4)]
    b = [(off + x, off + y) for x, y in sq(2, 2, 6, 6)]
    assert math.isclose(intersection_area(a, b), 4.0, rel_tol=1e-9)


def test_nearly_coincident_boundaries_do_not_flip_the_verdict():
    a = fp(sq(0, 0, 4, 4))
    touching = fp(sq(4 + 1e-12, 0, 8, 4))
    assert judge_adjacency(a, touching).evidence is E.CONFIRMED and judge_overlap(a, touching).evidence is E.REJECTED


# ---------------------------------------------------------------- holes and multipolygons

def test_region_with_a_hole_has_the_right_area_intersection_and_distance():
    r = Region.of(sq(0, 0, 10, 10), [sq(3, 3, 7, 7)])
    assert math.isclose(region_area(r), 84.0)
    assert math.isclose(region_intersection_area(r, Region.of(sq(4, 4, 6, 6))), 0.0, abs_tol=1e-9)         # inside the hole
    assert math.isclose(region_intersection_area(r, Region.of(sq(0, 0, 2, 2))), 4.0)
    assert math.isclose(region_intersection_area(r, Region.of(sq(2, 2, 4, 4))), 3.0)                       # clips the hole corner
    assert math.isclose(point_region_distance((5, 5), r), 2.0)                                              # centre of the hole
    assert math.isclose(region_distance(r, Region.of(sq(4.5, 4.5, 5.5, 5.5))), 1.5)
    assert region_problems(r) == []
    assert region_problems(Region.of(sq(0, 0, 4, 4), [sq(3, 3, 7, 7)]))                                    # hole sticks out


def test_courtyard_room_does_not_overlap_a_room_placed_in_its_courtyard():
    ring = fp(sq(0, 0, 10, 10), holes=[sq(3, 3, 7, 7)])
    inner = fp(sq(4, 4, 6, 6))
    assert judge_overlap(ring, inner).evidence is E.REJECTED
    assert judge_containment(ring, inner).evidence is E.REJECTED
    assert judge_overlap(ring, fp(sq(0, 0, 2, 2))).evidence is E.CONFIRMED


def test_multipolygon_union_of_parts():
    r = Region(((tuple(sq(0, 0, 2, 2)), ()), (tuple(sq(5, 0, 7, 2)), ())))
    assert math.isclose(region_area(r), 8.0) and math.isclose(region_intersection_area(r, Region.of(sq(1, 0, 6, 2))), 4.0)
    assert math.isclose(region_distance(r, Region.of(sq(3, 0, 4, 2))), 1.0)
    assert region_problems(Region(((tuple(sq(0, 0, 4, 4)), ()), (tuple(sq(2, 2, 6, 6)), ())))) == ["parts 0 and 1 overlap"]


# ---------------------------------------------------------------- 3-D predicates

def test_point_to_surface_distance_and_triangle_closest_point():
    tri = [(0, 0, 0), (4, 0, 0), (0, 4, 0)]
    assert math.isclose(point_mesh_distance((1, 1, 2), tri, [(0, 1, 2)]), 2.0)                   # above the face
    assert math.isclose(point_mesh_distance((-3, -4, 0), tri, [(0, 1, 2)]), 5.0)                 # nearest vertex
    assert triangle_closest_point((2, -1, 0), *tri) == (2.0, 0.0, 0.0)                           # nearest edge point
    assert point_mesh_distance((0, 0, 0), [], []) == math.inf


def test_mesh_plane_section_of_a_cube_has_the_cube_perimeter():
    v = [(x, y, z) for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)]
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    segs = mesh_plane_segments(v, f, (0, 0, 1), 0.5)
    assert math.isclose(sum(math.dist(a, b) for a, b in segs), 4.0)


def test_obb_from_rotated_points_and_separating_axis_test():
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    pts = [(c * x - s * y, s * x + c * y, z) for x in (-2, 2) for y in (-1, 1) for z in (0, 1)] + [(0, 0, 0.5)]
    box = obb_from_points(pts)
    assert box is not None and math.isclose(sorted(box.half_extents)[2], 2.0, rel_tol=1e-6)
    far = OBB((10, 0, 0.5), box.axes, box.half_extents)
    near = OBB((3.0, 0, 0.5), box.axes, box.half_extents)
    assert not obb_intersect(box, far) and obb_intersect(box, near) and obb_intersect(box, box)
    assert obb_from_points([(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)]) is None                 # rank-deficient: no axes


def test_prism_overlap_volume_needs_exact_footprints_and_known_heights():
    a, b = fp(sq(0, 0, 4, 4)), fp(sq(2, 2, 6, 6), z=(1.0, 3.0))
    assert math.isclose(prism_overlap_volume(a, b), 4.0 * 2.0)
    assert prism_overlap_volume(a, fp(sq(2, 2, 6, 6), exact=False)) is None
    assert prism_overlap_volume(a, Footprint(tuple(sq(2, 2, 6, 6)), None, None, "declared_footprint", True)) is None


# ---------------------------------------------------------------- evidence verdicts

def test_bounds_only_evidence_is_a_candidate_never_confirmed():
    a, b = fp(sq(0, 0, 4, 4), exact=False), fp(sq(2, 2, 6, 6), exact=False)
    assert judge_overlap(a, b).evidence is E.CANDIDATE
    assert judge_adjacency(fp(sq(0, 0, 1, 1), exact=False), fp(sq(1, 0, 2, 1), exact=False)).evidence is E.CANDIDATE
    assert judge_containment(fp(sq(0, 0, 10, 10), exact=False), fp(sq(1, 1, 2, 2))).evidence is E.CANDIDATE
    assert judge_overlap(a, fp(sq(9, 9, 12, 12), exact=False)).evidence is E.REJECTED             # a bound CAN reject


def test_exact_evidence_confirms_or_rejects_and_carries_its_measurements():
    v = judge_overlap(fp(sq(0, 0, 4, 4)), fp(sq(2, 2, 6, 6), z=(1.0, 3.0)))
    assert v.evidence is E.CONFIRMED and math.isclose(v.measured["overlap_area"], 4.0) and math.isclose(v.measured["overlap_volume"], 8.0)
    assert judge_overlap(fp(sq(0, 0, 4, 4)), fp(sq(2, 2, 6, 6), z=(3.0, 6.0))).evidence is E.REJECTED   # stacked floors
    assert judge_containment(fp(sq(0, 0, 10, 10)), fp(sq(2, 2, 4, 4))).evidence is E.CONFIRMED
    assert judge_containment(fp(sq(0, 0, 10, 10)), fp(sq(8, 8, 12, 12))).evidence is E.REJECTED
    assert judge_containment(fp(sq(0, 0, 10, 10)), fp(sq(2, 2, 4, 4), exact=False)).evidence is E.CONFIRMED  # inner bound inside exact outer


def test_frame_unit_scale_conflicts_and_invalid_geometry_are_unknown_not_guessed():
    a = fp(sq(0, 0, 4, 4), frame="session-local", units="model_unit", metric_status="relative")
    assert judge_overlap(a, fp(sq(1, 1, 3, 3), frame="world", units="meter", metric_status="metric")).evidence is E.UNKNOWN
    assert comparable(a, fp(sq(1, 1, 3, 3), metric_status="metric")) == "metric and relative-scale geometry are not comparable"
    assert comparable(a, fp(sq(1, 1, 3, 3), metric_status="unknown")) == "scale of one footprint is unknown"
    assert comparable(a, fp(sq(1, 1, 3, 3), frame="mixed")) == "mixed coordinate frames within one entity"
    assert comparable(a, fp(sq(1, 1, 3, 3))) is None                                                # not recorded != mismatch
    bowtie = fp([(0, 0), (4, 4), (4, 0), (0, 4)])
    assert judge_overlap(bowtie, fp(sq(1, 1, 3, 3))).evidence is E.UNKNOWN


def test_footprints_carry_frame_units_scale_and_declared_holes_from_the_world():
    w = WorldIR(id="w", metadata={"compiled_from": {"up": [0, 0, 1]}})
    mk = lambda gid, **kw: Geometry(id=gid, type=GeometryType.BOX, bounds_min=Vector3(0, 0, 0), bounds_max=Vector3(10, 10, 3),
                                    provenance=Provenance.INFERRED, **kw)
    w.geometries["g1"] = mk("g1", frame="session-local", units="model_unit", metric_status="relative")
    w.geometries["g2"] = mk("g2", frame="world", units="model_unit", metric_status="relative")
    e = Entity(id="e", type=EntityType.ROOM, geometry_ids=["g1"], provenance=Provenance.INFERRED)
    e.custom_properties["footprint_polygon_xyz_m"] = [[x, y, 0] for x, y in sq(0, 0, 10, 10)]
    e.custom_properties["footprint_holes_xyz_m"] = [[[x, y, 0] for x, y in sq(3, 3, 7, 7)]]
    w.entities["e"] = e
    f = footprint_of(w, e, 2)
    assert (f.frame, f.units, f.metric_status, len(f.holes)) == ("session-local", "model_unit", "relative", 1)
    e.geometry_ids = ["g1", "g2"]
    assert footprint_of(w, e, 2).frame == "mixed"
