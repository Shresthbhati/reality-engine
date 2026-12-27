"""GM01: find curved walls in the raw room footprint. A curve must earn its place: it is used only when it fits the
measured points clearly better than the straight pieces it replaces. All lengths are metres, plan coordinates (a, b)."""

import math
import re

import numpy as np
import pytest

from perception.architecture.arc_walls import find_arc_runs

NOISE_M = 0.005


def _points_on(chain, n, seed=7):
    """``n`` points spread by length along the open polyline ``chain`` with 5 mm Gaussian noise."""
    chain = np.asarray(chain, float)
    seg = np.diff(chain, axis=0)
    length = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(length)])
    s = (np.arange(n) + 0.5) / n * cum[-1]
    i = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    pts = chain[i] + ((s - cum[i]) / length[i])[:, None] * seg[i]
    return pts + np.random.default_rng(seed).normal(0.0, NOISE_M, pts.shape)


def _circle_points(radius, a0, a1, n, seed=7, centre=(0.0, 0.0)):
    t = a0 + (np.arange(n) + 0.5) / n * (a1 - a0)
    pts = np.stack([centre[0] + radius * np.cos(t), centre[1] + radius * np.sin(t)], axis=1)
    return pts + np.random.default_rng(seed).normal(0.0, NOISE_M, pts.shape)


def _bay(sign=1.0):
    """A 6 x 3 m room whose top wall holds a 2 m half round, 10 edges: outward (sign=1) or inward (sign=-1).

    Returns the CCW polygon and the vertex chain of the curve (polygon vertices 3..13)."""
    curve = [(2 * math.cos(t), sign * 2 * math.sin(t)) for t in np.linspace(0.0, math.pi, 11)]
    return [(-3.0, -3.0), (3.0, -3.0), (3.0, 0.0), *curve, (-3.0, 0.0)], curve


def test_half_round_bay():
    poly, _ = _bay()
    (run,) = find_arc_runs(poly, _circle_points(2.0, 0.0, math.pi, 400))
    assert run.radius_m == pytest.approx(2.0, abs=0.02)
    assert abs(run.sweep_rad) == pytest.approx(math.pi, abs=0.1)
    assert run.sweep_rad > 0
    assert run.center_ab == pytest.approx((0.0, 0.0), abs=0.02)
    assert (run.first_edge, run.last_edge) == (3, 12)
    assert run.start_angle_rad == pytest.approx(0.0, abs=0.02)
    assert run.n_points >= 390
    assert run.rms_m < run.polyline_rms_m / 2


def test_rectangle_has_no_arc():
    rect = [(0.0, 0.0), (5.0, 0.0), (5.0, 4.0), (0.0, 4.0)]
    assert find_arc_runs(rect, _points_on(rect + rect[:1], 600)) == []


def test_real_45_degree_bay_stays_flat():
    face = 1.0
    c = face * math.cos(math.pi / 4)
    faces = [(1.0 + face + 2 * c, 0.0), (1.0 + face + c, c), (1.0 + c, c), (1.0, 0.0)]
    bay = [(0.0, -3.0), (faces[0][0] + 1.0, -3.0), (faces[0][0] + 1.0, 0.0), *faces, (0.0, 0.0)]
    assert find_arc_runs(bay, _points_on(faces, 400)) == []


@pytest.mark.parametrize("angle_deg", [30.0, 45.0, 60.0])
@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("side,front", [(0.5, 1.0), (1.0, 1.0), (1.0, 1.5)])
def test_angled_bay_facets_stay_flat_at_varied_angles_and_lengths(angle_deg, sign, side, front):
    th = math.radians(angle_deg)
    dx, dy = side * math.cos(th), sign * side * math.sin(th)
    p3, p2 = (1.0, 0.0), (1.0 + dx, dy)
    p1, p0 = (1.0 + dx + front, dy), (1.0 + 2 * dx + front, 0.0)
    faces = [p0, p1, p2, p3]
    bay = [(0.0, -3.0), (p0[0] + 1.0, -3.0), (p0[0] + 1.0, 0.0), *faces, (0.0, 0.0)]
    assert find_arc_runs(bay, _points_on(faces, 400, seed=42)) == []


@pytest.mark.parametrize("jitter,seed", [(0.05, 20), (0.08, 16), (0.08, 44)])
def test_real_45_degree_bay_with_noisy_polygon_vertices_stays_flat(jitter, seed):
    """Noisy footprint vertices must not make flat bay facets look worse than a poor circle fit."""
    c = math.cos(math.pi / 4)
    faces = [(2.0 + 2 * c, 0.0), (2.0 + c, c), (1.0 + c, c), (1.0, 0.0)]
    bay = [(0.0, -3.0), (3.0 + 2 * c, -3.0), (3.0 + 2 * c, 0.0), *faces, (0.0, 0.0)]
    rng = np.random.default_rng(seed)
    noisy_bay = [(x + float(rng.normal(0.0, jitter)), y + float(rng.normal(0.0, jitter))) for x, y in bay]
    assert find_arc_runs(noisy_bay, _points_on(faces, 400, seed=seed)) == []


def test_real_45_degree_bay_in_layout_and_slabs_stays_planar():
    """GM01 / §9.6 end-to-end: a 45° bay room becomes flat planar wall slabs, never an arc."""
    from perception.architecture.wall_slabs import promote_room_layout
    from world_ir import Entity, EntityType, WorldIR

    c = math.cos(math.pi / 4)
    faces = [(2.0 + 2 * c, 0.0), (2.0 + c, c), (1.0 + c, c), (1.0, 0.0)]
    bay = [(0.0, -3.0), (3.0 + 2 * c, -3.0), (3.0 + 2 * c, 0.0), *faces, (0.0, 0.0)]
    outer = [faces[-1], (0.0, 0.0), (0.0, -3.0), (3.0 + 2 * c, -3.0), (3.0 + 2 * c, 0.0), faces[0]]
    plan = np.concatenate([_points_on(faces, 400, seed=1), _points_on(outer, 800, seed=2)])
    heights = np.random.default_rng(3).uniform(0.1, 2.4, len(plan))
    e1, e2, up = _basis(UP)

    def xyz(a, b, h):
        return [float(v) for v in a * e1 + b * e2 + h * up]

    class Point:
        def __init__(self, a, b, h):
            self.position = xyz(a, b, h)

    class Result:
        points = [Point(float(a), float(b), float(h)) for (a, b), h in zip(plan, heights)]
        camera_poses = []

    world = WorldIR(id="bay45")
    world.metadata["scale"] = {"state": "metric"}
    footprint = [[round(a, 4), round(b, 4)] for a, b in bay]
    room = Entity(id="room-1", type=EntityType.ROOM, name="Bay Room")
    room.custom_properties.update({
        "footprint_polygon_m": footprint, "footprint_basis": {"e1": e1.tolist(), "e2": e2.tolist(), "up": up.tolist()},
        "floor_height_m": 0.0, "footprint_edge_heights_m": [2.5] * len(bay), "ceiling_height_max_m": 2.5,
    })
    world.entities[room.id] = room
    promote_room_layout(world, Result(), UP, artifact_store=_Store())
    walls = [e for e in world.entities.values() if e.type == EntityType.WALL]
    assert len(walls) == 8
    assert all("arc" not in w.custom_properties["wall_slab"] for w in walls)
    assert sum(1 for w in walls if w.custom_properties.get("canted")) == 2


def test_too_few_points_is_refused():
    poly, _ = _bay()
    assert find_arc_runs(poly, _circle_points(2.0, 0.0, math.pi, 400)[::10]) == []


def test_concave_curve_is_found():
    poly, _ = _bay(sign=-1.0)
    (run,) = find_arc_runs(poly, _circle_points(2.0, 0.0, -math.pi, 400))
    assert run.radius_m == pytest.approx(2.0, abs=0.02)
    assert run.sweep_rad == pytest.approx(-math.pi, abs=0.1)


def test_curve_across_the_polygon_seam_is_one_run():
    poly, _ = _bay()
    k = 8                                            # start the ring in the middle of the curve
    (run,) = find_arc_runs(poly[k:] + poly[:k], _circle_points(2.0, 0.0, math.pi, 400))
    n = len(poly)
    assert (run.first_edge, run.last_edge) == ((3 - k) % n, (12 - k) % n)
    assert run.first_edge > run.last_edge            # wraps
    assert run.sweep_rad == pytest.approx(math.pi, abs=0.1)


def test_observed_straight_side_walls_are_not_swallowed():
    """A U shaped end: two straight walls run tangentially into the curve, so every turn has the same sign."""
    curve = [(2 * math.cos(t), 2 * math.sin(t)) for t in np.linspace(0.0, math.pi, 11)]
    poly = [(-2.0, -3.0), (2.0, -3.0), *curve, ]
    pts = np.concatenate([_circle_points(2.0, 0.0, math.pi, 400),
                          _points_on([(2.0, -3.0), (2.0, 0.0)], 200, seed=8),
                          _points_on([(-2.0, 0.0), (-2.0, -3.0)], 200, seed=9)])
    (run,) = find_arc_runs(poly, pts)
    assert (run.first_edge, run.last_edge) == (2, 11)
    assert run.sweep_rad == pytest.approx(math.pi, abs=0.1)


def test_unobserved_edge_is_not_turned_into_curve():
    """The curve stops where the points stop: a short unobserved end edge is not claimed as part of the arc."""
    poly, _ = _bay()
    seen = _circle_points(2.0, 0.0, math.radians(144), 320)      # edges 3..10 observed, 11 and 12 not
    (run,) = find_arc_runs(poly, seen)
    assert (run.first_edge, run.last_edge) == (3, 10)


def test_round_room_is_split_into_arcs():
    """A full circle has no start and end; it is returned as four arcs that share one circle."""
    poly = [(2 * math.cos(t), 2 * math.sin(t)) for t in np.linspace(0.0, 2 * math.pi, 21)[:-1]]
    runs = find_arc_runs(poly, _circle_points(2.0, 0.0, 2 * math.pi, 800))
    assert len(runs) == 4
    assert sum(r.sweep_rad for r in runs) == pytest.approx(2 * math.pi, abs=0.01)
    assert {(r.radius_m, r.center_ab) for r in runs} == {(runs[0].radius_m, runs[0].center_ab)}
    covered = sorted(e % 20 for r in runs for e in range(r.first_edge, r.first_edge + (r.last_edge - r.first_edge) % 20 + 1))
    assert covered == list(range(20))


def test_no_points_no_arc():
    poly, _ = _bay()
    assert find_arc_runs(poly, None) == []
    assert find_arc_runs(poly, np.zeros((0, 2))) == []


# ---- GM02: curved walls in the layout, the mesh, the world and the exporters ----------------------------------------

from perception.architecture.room_layout import arc_segments, curved_wall_mesh, solve_room_layout  # noqa: E402
from perception.architecture.room_semantics import _basis  # noqa: E402

E1, E2, UP = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
QUARTER = (2.0, 0.0, math.pi / 2)        # radius, start, sweep


def _quarter(openings=(), thickness=0.1):
    return curved_wall_mesh((0.0, 0.0, 0.0), E1, E2, UP, *QUARTER, 2.5, thickness, list(openings))


def test_arc_segments_keeps_chord_error_under_5_mm():
    assert arc_segments(2.0, math.pi) == 23
    assert arc_segments(2.0, -math.pi) == 23


@pytest.mark.parametrize("thickness", [0.1, -0.1])
def test_curved_wall_mesh_volume_and_watertight(thickness):
    trimesh = pytest.importorskip("trimesh")
    mesh = trimesh.Trimesh(*_quarter(thickness=thickness), process=False)
    want = abs((2.0 + thickness) ** 2 - 2.0 ** 2) * math.pi / 4 * 2.5
    assert mesh.is_watertight and mesh.is_winding_consistent
    assert mesh.volume == pytest.approx(want, rel=0.01)


def test_curved_wall_door_removes_its_volume():
    trimesh = pytest.importorskip("trimesh")
    door = {"offset_m": 1.0, "width_m": 0.9, "sill_m": 0.0, "height_m": 2.1}
    cut = trimesh.Trimesh(*_quarter([door]), process=False)
    removed = trimesh.Trimesh(*_quarter(), process=False).volume - cut.volume
    assert cut.is_watertight
    assert removed == pytest.approx((0.9 / 2.0) * (2.1 ** 2 - 2.0 ** 2) / 2 * 2.1, rel=0.02)   # 0.9 m on the inner arc


def test_half_round_layout_has_one_curved_wall():
    poly, _ = _bay()
    pts = np.concatenate([_circle_points(2.0, 0.0, math.pi, 400),
                          _points_on([(-2.0, 0.0), (-3.0, 0.0), (-3.0, -3.0), (3.0, -3.0), (3.0, 0.0), (2.0, 0.0)],
                                     900, seed=3)])
    layout = solve_room_layout(poly, [2.5] * len(poly), pts)
    (wall,) = [w for w in layout.walls if w.arc is not None]
    assert layout.closed
    assert wall.length_m == pytest.approx(2.0 * math.pi, abs=0.06)
    assert wall.observed_fraction > 0.9
    assert math.dist(wall.a, wall.arc.center_ab) == pytest.approx(wall.arc.radius_m, abs=1e-9)
    assert math.dist(wall.b, wall.arc.center_ab) == pytest.approx(wall.arc.radius_m, abs=1e-9)
    assert len(layout.polygon) == len(layout.walls) + arc_segments(wall.arc.radius_m, wall.arc.sweep_rad) - 1


def test_no_wall_points_means_no_curve():
    poly, _ = _bay()
    assert all(w.arc is None for w in solve_room_layout(poly).walls)


# ---- through the world --------------------------------------------------------------------------------------------

def _curved_world(scale=None, door=True):
    """A metric-shaped world with one half-round bay room (plan = x, y; up = z) and a door on the curve."""
    from world_ir import Entity, EntityType, WorldIR

    poly, _ = _bay()
    plan = np.concatenate([_circle_points(2.0, 0.0, math.pi, 1200),
                           _points_on([(-2.0, 0.0), (-3.0, 0.0), (-3.0, -3.0), (3.0, -3.0), (3.0, 0.0), (2.0, 0.0)],
                                      1800, seed=3)])                # every straight wall is observed, shoulders too
    heights = np.random.default_rng(1).uniform(0.1, 2.4, len(plan))

    e1, e2, up = _basis(UP)                 # plan (a, b) as the pipeline defines it; up = z

    def xyz(a, b, h):
        return [float(v) for v in a * e1 + b * e2 + h * up]

    class Point:
        def __init__(self, a, b, h):
            self.position = xyz(a, b, h)

    look = np.array(xyz(1.0, 1.0, 0.0)) / math.sqrt(2.0)          # from the room towards the door on the curve
    axis = np.cross(up, look)

    class Camera:
        position = xyz(-1.0, -1.0, 1.2)
        rotation = (math.cos(math.pi / 4), *(math.sin(math.pi / 4) * axis))     # camera +Z turned onto ``look``

    class Result:
        points = [Point(float(a), float(b), float(h)) for (a, b), h in zip(plan, heights)]
        camera_poses = [Camera()]

    world = WorldIR(id="curved")
    if scale:
        world.metadata["scale"] = {"state": scale}
    footprint = [[round(a, 4), round(b, 4)] for a, b in poly]
    room = Entity(id="room-1", type=EntityType.ROOM, name="Room 1")
    room.custom_properties.update({
        "footprint_polygon_m": footprint, "footprint_basis": {"e1": e1.tolist(), "e2": e2.tolist(), "up": up.tolist()},
        "floor_height_m": 0.0, "footprint_edge_heights_m": [2.5] * len(poly), "ceiling_height_max_m": 2.5,
        "ceiling_layers": [{"role": "ceiling", "height_above_floor_m": 2.5, "plan_coverage_fraction": 1.0,
                            "polygon_m": footprint, "polygon_xyz_m": [xyz(a, b, 2.5) for a, b in footprint]}]})
    world.entities[room.id] = room
    if door:     # 0.9 m wide on the curve, around 45 degrees
        p0, p1 = [xyz(2 * math.cos(t), 2 * math.sin(t), h) for t, h in ((0.55, 0.0), (1.0, 2.1))]
        ent = Entity(id="door-1", type=EntityType.DOOR, name="Door 1")
        ent.custom_properties.update({"bounds_min": [min(p, q) for p, q in zip(p0, p1)],
                                      "bounds_max": [max(p, q) for p, q in zip(p0, p1)]})
        world.entities[ent.id] = ent
    return world, Result()


class _Store:
    def __init__(self):
        self.blobs = {}

    def put(self, data):
        self.blobs[str(len(self.blobs))] = data
        return str(len(self.blobs) - 1), "0" * 64


def _promoted(scale="metric", door=True):
    from perception.architecture.wall_slabs import promote_room_layout

    world, result = _curved_world(scale, door)
    store = _Store()
    report = promote_room_layout(world, result, UP, artifact_store=store)
    walls = [e for e in world.entities.values() if e.custom_properties.get("wall_slab", {}).get("arc")]
    return world, report, walls, store


def test_promoted_curved_wall_carries_its_arc_and_door():
    world, report, (wall,), _ = _promoted()
    slab = wall.custom_properties["wall_slab"]
    assert set(slab["arc"]) == {"center_xyz_m", "e1", "e2", "radius_m", "start_angle_rad", "sweep_rad", "rms_m"}
    assert wall.custom_properties["length_m"] == pytest.approx(2.0 * math.pi, abs=0.06)
    assert slab["arc"]["radius_m"] == pytest.approx(2.0, abs=0.02)
    (door,) = slab["openings"]
    assert door["entity_id"] == "door-1"
    assert 0.9 < door["offset_m"] < 1.2 and door["width_m"] == pytest.approx(0.9, abs=0.15)   # arc 0.55 rad * 2 m
    assert not any("curved wall" in w for w in report["warnings"])


def test_floor_and_ceiling_outlines_follow_the_wall_base():
    from shapely.geometry import LinearRing
    from shapely.geometry import Point as P2

    from world_ir.geometry_data import MeshData

    world, _, (wall,), store = _promoted()
    mesh = MeshData.from_bytes(store.blobs[world.geometries[wall.geometry_ids[0]].data_uri])
    arc = wall.custom_properties["wall_slab"]["arc"]
    base = [v for v in mesh.vertices if abs(v[2]) < 1e-9
            and abs(math.dist(v[:2], arc["center_xyz_m"][:2]) - arc["radius_m"]) < 0.02]
    assert len(base) >= 20              # 24 arc points, less those inside the door, plus its two jambs
    for name in ("floor-slab-room-1", "ceiling-slab-room-1-01"):
        ring = LinearRing([p[:2] for p in world.entities[name].custom_properties["slab"]["polygon_xyz_m"]])
        assert max(ring.distance(P2(v[0], v[1])) for v in base) < 0.001, name


def test_unscaled_world_says_the_metre_thresholds_were_applied_to_model_units():
    _, report, walls, _ = _promoted(scale=None)
    assert walls
    assert any("curved wall" in w and "model units" in w for w in report["warnings"])


def _on_circle(x, y, radius=2.0, tol=0.02):
    return abs(math.hypot(x, y) - radius) < tol


def test_plan_and_dxf_draw_the_curve_as_short_pieces():
    from exporters.floorplan import (
        export_to_floorplan_dxf_with_report,
        export_to_floorplan_svg_with_report,
    )

    world, *_ = _promoted()
    svg, _ = export_to_floorplan_svg_with_report(world)
    bands = [tuple(map(float, m)) for m in re.findall(
        r'<line x1="([-\d.]+)" y1="([-\d.]+)" x2="([-\d.]+)" y2="([-\d.]+)" stroke="#2b2b2b" stroke-width="0.1"', svg)]
    curve = [b for b in bands if _on_circle(b[0], b[1]) and _on_circle(b[2], b[3]) and max(b[1], b[3]) > 0.05]
    assert len(curve) >= 15 and max(math.dist(b[:2], b[2:]) for b in curve) < 0.3

    dxf, _ = export_to_floorplan_dxf_with_report(world)
    rows = dxf.split("\n")
    lines = []
    for i, token in enumerate(rows):
        if token == "LINE" and rows[i + 2] == "WALL":
            v = dict(zip(rows[i + 3:i + 15:2], rows[i + 4:i + 15:2]))
            lines.append((float(v["10"]), float(v["20"]), float(v["11"]), float(v["21"])))
    face = [s for s in lines if _on_circle(s[0], s[1], 2.05, 0.01) and _on_circle(s[2], s[3], 2.05, 0.01)]
    assert len(face) >= 15 and max(math.dist(s[:2], s[2:]) for s in face) < 0.3


def test_ifc_curved_wall_is_not_a_box(tmp_path):
    pytest.importorskip("ifcopenshell")
    import ifcopenshell.geom
    import ifcopenshell.util.unit

    from exporters.ifc_bridge import export_world_to_ifc

    world, _, (wall,), _ = _promoted()
    export_world_to_ifc(world, tmp_path / "curved.ifc")
    model = ifcopenshell.open(str(tmp_path / "curved.ifc"))
    (element,) = [w for w in model.by_type("IfcWall") if w.Name.startswith(wall.id)]
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    verts = np.array(ifcopenshell.geom.create_shape(settings, element).geometry.verts).reshape(-1, 3)
    # ifc_bridge declares millimetres but writes the metre numbers (older than GM02, every wall): compare as written
    verts = verts / ifcopenshell.util.unit.calculate_unit_scale(model)
    radius = np.hypot(verts[:, 0], verts[:, 1])
    assert radius.min() > 1.95 and radius.max() < 2.15          # a box would reach the centre line of the chord
    assert len(element.HasOpenings) == 1


def test_multisheet_pdf_draws_the_curve_and_its_door_along_the_arc():
    """The PDF used to join a curved wall's two ends with one straight line, and put its door on that line."""
    import math
    import re

    from exporters import floorplan

    world, _, (wall,), _ = _promoted()
    data = floorplan.export_to_multisheet_floorplan_pdf_with_report(world)[0].decode("latin1")
    lines = [[tuple(map(float, p)) for p in re.findall(r"([\d.]+) ([\d.]+) [ml]", path)]
             for path in re.findall(r"w 0\.15 G ((?:[\d.]+ [\d.]+ [ml] )+)S", data)]
    walls = floorplan._room_walls(world, world.entities[wall.custom_properties["room_id"]])
    assert len(lines) == len(walls)
    drawn = [sum(math.dist(p, q) for p, q in zip(line, line[1:])) for line in lines]
    k = next(i for i, w in enumerate(walls) if w["id"] == wall.id)
    scale = drawn[k - 1] / walls[k - 1]["length_m"]                  # points per metre, from a straight wall
    assert len(walls[k - 1]["path"]) == 2
    assert drawn[k] == pytest.approx(walls[k]["length_m"] * scale, rel=0.01)   # the arc, not the shorter chord
    door = re.search(r"w 1\.0 G ((?:[\d.]+ [\d.]+ [ml] )+)S", data).group(1)
    near = [min(math.dist(tuple(map(float, p)), q) for q in lines[k]) for p in re.findall(r"([\d.]+) ([\d.]+) [ml]", door)]
    assert max(near) < 0.3 * scale                                             # the gap sits on the curved wall
