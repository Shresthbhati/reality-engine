"""Everything that says where an entity is must agree after it is moved or turned.

What reads a position (checked by grep), and where this file checks it:
  floor plan  room footprint_polygon_m + footprint_basis; wall_slab start/end/arc/openings   -> _room_walls
  IFC         geometry bounds; wall_slab (arc, direction, up, openings); floor_polygon_2d,
              boundary_polygon_2d, footprint; in_wall.wall_id                                -> exported file
  glTF        transform.position; mesh vertices; bounds                                      -> exported file
  elsewhere   footprint_polygon_xyz_m, ceiling_layers, floor_height_m, plan_obb_centre_m,
              custom_properties bounds_min/max and position
"""

from __future__ import annotations

import asyncio
import json
import math
import struct

import pytest

from apps.api.routes_worlds_commands import apply_command
from sdk import reality
from tests.test_reconstruction_lifecycle_semantics import _setup, client  # noqa: F401
from world_ir.artifact_store import FileArtifactStore
from world_ir.geometry_data import MeshData
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType, Relationship, RelationshipKind, Vector3
from world_ir.world_v1 import WorldIR

# up axis -> (e1, e2 = up x e1, up)
FRAMES = {"y": ([1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]), "z": ([1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]),
          "-z": ([1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0])}


def pt(frame, a, b, h=0.0):
    e1, e2, u = FRAMES[frame]
    return [a * e1[i] + b * e2[i] + h * u[i] for i in range(3)]


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("WORLDSTORE_ROOT", str(tmp_path / "ws"))
    return FileArtifactStore(tmp_path / "ws" / "pipeline-artifacts")


def _mesh(world, store, gid, frame, a, b, h):
    corners = [pt(frame, x, y, z) for x in a for y in b for z in h]
    faces = ((0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
             (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3))
    uri, digest = store.put(MeshData(vertices=tuple(map(tuple, corners)), faces=faces).to_bytes())
    lo, hi = (Vector3(*(f(c[i] for c in corners) for i in range(3))) for f in (min, max))
    world.geometries[gid] = Geometry(id=gid, type=GeometryType.MESH, data_uri=uri, data_hash=digest,
                                     bounds_min=lo, bounds_max=hi)
    return gid


def _position(frame, a, b, h):
    return {"position": dict(zip("xyz", pt(frame, a, b, h)))}


def build(store, frame) -> WorldIR:
    """A 4 x 3 room, a wall along its first edge and a door in that wall."""
    e1, e2, u = FRAMES[frame]
    world = WorldIR(id="w")
    world.metadata["compiled_from"] = {"up": u}
    outline = [[0, 0], [4, 0], [4, 3], [0, 3]]
    corners = pt(frame, 0, 0), pt(frame, 4, 3, 2.7)
    world.geometries["g-room"] = Geometry(id="g-room", type=GeometryType.BOX, bounds_min=Vector3(*map(min, *corners)),
                                          bounds_max=Vector3(*map(max, *corners)))
    world.entities["room"] = Entity(
        id="room", name="room", type=EntityType.ROOM, geometry_ids=["g-room"],
        transform=_position(frame, 2, 1.5, 1.35),
        custom_properties={"footprint_polygon_m": outline, "footprint_basis": {"e1": e1, "e2": e2, "up": u},
                           "footprint_polygon_xyz_m": [pt(frame, a, b) for a, b in outline],
                           "floor_area_m2": 12.0, "floor_height_m": 0.0})
    world.entities["wall"] = Entity(
        id="wall", name="wall", type=EntityType.WALL, transform=_position(frame, 2, 0, 1.35),
        geometry_ids=[_mesh(world, store, "g-wall", frame, (0, 4), (-0.2, 0), (0, 2.7))],
        relationships=[Relationship(kind=RelationshipKind.PART_OF, target_id="room")],
        custom_properties={"room_id": "room", "length_m": 4.0, "height_m": 2.7, "thickness_m": 0.2,
                           "wall_slab": {"start_xyz_m": pt(frame, 0, 0), "end_xyz_m": pt(frame, 4, 0),
                                         "direction": e1, "outward": [-v for v in e2], "up": u, "length_m": 4.0,
                                         "height_m": 2.7, "thickness_m": 0.2,
                                         "openings": [{"entity_id": "door", "kind": "door", "offset_m": 1.0,
                                                       "sill_m": 0.0, "width_m": 0.9, "height_m": 2.1}]}})
    world.entities["door"] = Entity(
        id="door", name="door", type=EntityType.DOOR, transform=_position(frame, 1.45, 0, 1.05),
        geometry_ids=[_mesh(world, store, "g-door", frame, (1.0, 1.9), (-0.2, 0), (0, 2.1))],
        relationships=[Relationship(kind=RelationshipKind.PART_OF, target_id="wall")],
        custom_properties={"in_wall": {"wall_id": "wall", "offset_m": 1.0, "width_m": 0.9}})
    return world


def centre(points):
    return [(min(a) + max(a)) / 2 for a in zip(*points)]


def gltf_centres(world, store):
    content, _ = reality.export(world, "glb", store)
    size = struct.unpack_from("<I", content, 12)[0]
    doc, blob = json.loads(content[20:20 + size]), content[20 + size + 8:]
    out = {}
    parent = {child: n for n, node in enumerate(doc["nodes"]) for child in node.get("children", [])}
    for n, node in enumerate(doc["nodes"]):
        if node["name"] not in ("wall", "door"):
            continue
        accessor = doc["accessors"][doc["meshes"][node["mesh"]]["primitives"][0]["attributes"]["POSITION"]]
        view = doc["bufferViews"][accessor["bufferView"]]
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        points = [struct.unpack_from("<fff", blob, start + 12 * i) for i in range(accessor["count"])]
        at, up = centre(points), n
        while up is not None:  # a child node is placed relative to its parent
            frame = doc["nodes"][up]
            at = [c * k + t for c, k, t in zip(at, frame.get("scale", (1, 1, 1)), frame.get("translation", (0, 0, 0)))]
            up = parent.get(up)
        out[node["name"]] = at
    return out


def ifc_centres(world):
    """Centres and volumes of the real kernel solids, openings subtracted, in the world's own axes."""
    ifcopenshell = pytest.importorskip("ifcopenshell")
    import ifcopenshell.geom
    import ifcopenshell.util.unit

    content, _ = reality.export(world, "ifc")
    model = ifcopenshell.file.from_string(content.decode("utf-8"))
    scale = ifcopenshell.util.unit.calculate_unit_scale(model)
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    y_up = world.metadata["compiled_from"]["up"][1] == 1.0  # IFC is z-up: a y-up world is turned on the way out
    out, volume = {}, {}
    names = {"IfcWall": "wall", "IfcDoor": "door", "IfcOpeningElement": "void"}
    for element in [e for kind in names for e in model.by_type(kind)]:
        geometry = ifcopenshell.geom.create_shape(settings, element).geometry
        verts = [v / scale for v in geometry.verts]
        points = [verts[i:i + 3] for i in range(0, len(verts), 3)]
        if y_up:
            points = [[x, z, -y] for x, y, z in points]
        name = names[element.is_a()]
        out[name] = centre(points)
        faces = [geometry.faces[i:i + 3] for i in range(0, len(geometry.faces), 3)]
        volume[name] = sum(  # signed tetrahedra: the solid's volume
            points[a][0] * (points[b][1] * points[c][2] - points[b][2] * points[c][1])
            + points[a][1] * (points[b][2] * points[c][0] - points[b][0] * points[c][2])
            + points[a][2] * (points[b][0] * points[c][1] - points[b][1] * points[c][0]) for a, b, c in faces) / 6.0
    (filling,) = model.by_type("IfcRelFillsElement")
    assert filling.RelatedBuildingElement.is_a("IfcDoor") and not filling.RelatedBuildingElement.Decomposes
    return out, volume


def plan(world):
    """(wall end points, door centre) in plan coordinates, as the floor plan draws them."""
    from exporters.floorplan import _room_walls

    (wall,) = _room_walls(world, world.entities["room"])
    (door,) = wall["openings"]
    t = (door["offset_m"] + door["width_m"] / 2) / wall["length_m"]
    return [wall["a"], wall["b"]], [a + (b - a) * t for a, b in zip(wall["a"], wall["b"])]


def check_everywhere(world, store, frame, ends, door):
    """`ends` and `door` are plan coordinates of the wall line, the inner face of the wall."""
    out = world.entities["wall"].custom_properties["wall_slab"]["outward"]
    want = {name: [c + 0.1 * o for c, o in zip(at, out)] for name, at in
            (("wall", pt(frame, *[(a + b) / 2 for a, b in zip(*ends)], 1.35)), ("door", pt(frame, *door, 1.05)))}
    got_ends, got_door = plan(world)
    assert [v for p in got_ends for v in p] == pytest.approx([v for p in ends for v in p], abs=1e-4)
    assert got_door == pytest.approx(door, abs=1e-4)
    ifc, volume = ifc_centres(world)
    # the wall has the door's hole cut through it, and the door keeps its own solid
    assert volume["wall"] == pytest.approx((4 * 2.7 - 0.9 * 2.1) * 0.2, abs=1e-3)
    assert volume["door"] >= 0.9 * 2.1 * 0.2 - 1e-3
    for name, centres in (("gltf", gltf_centres(world, store)), ("ifc", ifc)):
        for eid in ("wall", "door"):
            assert centres[eid] == pytest.approx(want[eid], abs=1e-3), (name, eid)
        if name == "ifc":
            assert centres["void"] == pytest.approx(want["door"], abs=1e-3)


def _uris(world):
    return [world.geometries[g].data_uri for e in ("wall", "door") for g in world.entities[e].geometry_ids]


@pytest.mark.parametrize("frame", ["y", "z"])
def test_a_moved_wall_takes_its_door_to_every_export(store, frame):
    world = build(store, frame)
    check_everywhere(world, store, frame, [(0, 0), (4, 0)], (1.45, 0))
    old = {uri: store.get(uri) for uri in _uris(world)}
    result = apply_command(world, "move", "wall", {"position": pt(frame, 3, 1, 1.35)})
    check_everywhere(world, store, frame, [(1, 1), (5, 1)], (2.45, 1))
    assert set(result["carried"]) == {"door"}
    assert any("room" in w for w in result["warnings"])
    assert world.entities["room"].custom_properties["footprint_polygon_m"] == [[0, 0], [4, 0], [4, 3], [0, 3]]
    assert world.entities["wall"].custom_properties["length_m"] == 4.0
    # new payloads were written; the old ones are untouched, so older versions and undo keep theirs
    assert not set(_uris(world)) & set(old)
    assert {uri: store.get(uri) for uri in old} == old


@pytest.mark.parametrize("frame", ["y", "z"])
def test_a_turned_wall_takes_its_door_and_turning_back_restores_both(store, frame):
    world = build(store, frame)
    apply_command(world, "rotate", "wall", {"yaw_deg": 90})
    check_everywhere(world, store, frame, [(1.9, -2.1), (1.9, 1.9)], (1.9, -0.65))  # about the box's centre
    apply_command(world, "rotate", "wall", {"yaw_deg": 45})
    apply_command(world, "rotate", "wall", {"yaw_deg": 30})  # off the axes: a turned slab, not its hull box
    check_everywhere(world, store, frame, [(0.217949, -1.013397), (3.682051, 0.986603)], (1.473686, -0.288397))
    apply_command(world, "rotate", "wall", {"yaw_deg": 0})
    check_everywhere(world, store, frame, [(0, 0), (4, 0)], (1.45, 0))


@pytest.mark.parametrize("frame", ["y", "z"])
def test_a_moved_room_moves_its_own_coordinates_and_leaves_its_walls(store, frame):
    world = build(store, frame)
    wall = world.entities["wall"].to_dict()
    result = apply_command(world, "move", "room", {"position": pt(frame, 3, 2.5, 1.85)})
    cp = world.entities["room"].custom_properties
    assert [v for p in cp["footprint_polygon_m"] for v in p] == pytest.approx([1, 1, 5, 1, 5, 4, 1, 4])
    assert cp["footprint_polygon_xyz_m"][0] == pytest.approx(pt(frame, 1, 1, 0.5))
    assert cp["floor_height_m"] == pytest.approx(0.5) and cp["floor_area_m2"] == 12.0
    assert world.entities["wall"].to_dict() == wall and not result["carried"]
    assert any("walls" in w for w in result["warnings"])


async def test_replies_undo_redo_confirm_and_the_changed_entity_rule(client, tmp_path, monkeypatch):  # noqa: F811
    from tests.test_adoption_safety import _commit

    _, wid = await asyncio.to_thread(_setup, client, tmp_path, monkeypatch)
    store = FileArtifactStore(tmp_path / "ws" / "pipeline-artifacts")

    def add(world):
        built = build(store, "y")
        built.entities["lost"] = Entity(id="lost", name="lost", type=EntityType.WALL, geometry_ids=["g-lost"],
                                        transform=_position("y", 0, 5, 0))
        built.geometries["g-lost"] = Geometry(id="g-lost", type=GeometryType.MESH, data_uri="sha256://missing",
                                              bounds_min=Vector3(0, 0, 0), bounds_max=Vector3(1, 1, 1))
        world.entities.update(built.entities)
        world.geometries.update(built.geometries)

    await asyncio.to_thread(_commit, wid, add)

    def state():
        world = client.get(f"/api/worlds/{wid}/worldir").json()
        return {eid: (world["entities"][eid], [world["geometries"][g]["bounds_min"]
                                              for g in world["entities"][eid]["geometry_ids"]])
                for eid in ("wall", "door")}

    def ask(args):
        return client.post(f"/api/worlds/{wid}/assistant/call", json={
            "tool": "propose_edit", "args": {"operation": {"op": "entity_command", **args}}})

    # a payload that cannot be read is not moved, and both kinds of reply say so
    lost = {"command_type": "move", "entity_id": "lost", "params": {"position": [2, 0, -5]}}
    assert any("not moved" in w for w in ask(lost).json()["result"]["warnings"])
    reply = client.post(f"/api/worlds/{wid}/commands", json=lost)
    assert any("not moved" in w for w in reply.json()["warnings"]), reply.text

    before = state()
    args = {"command_type": "move", "entity_id": "wall", "params": {"position": [3, 1.35, -1]}}
    preview = ask(args)
    assert preview.status_code == 200, preview.text
    assert any("room" in w for w in preview.json()["result"]["warnings"])
    assert state() == before
    confirmed = client.post(f"/api/worlds/{wid}/assistant/confirm",
                            json={"plan_id": preview.json()["result"]["plan_id"]})
    assert confirmed.status_code == 200, confirmed.text
    moved = state()
    assert moved["door"] != before["door"] and moved["wall"] != before["wall"]

    assert client.post(f"/api/worlds/{wid}/undo").status_code == 200
    assert state() == before
    assert client.post(f"/api/worlds/{wid}/redo").status_code == 200
    redone = state()
    assert [redone[e][1] for e in redone] == [moved[e][1] for e in moved]
    assert client.post(f"/api/worlds/{wid}/undo").status_code == 200
    reply = client.post(f"/api/worlds/{wid}/commands", json=args)
    assert any("room" in w for w in reply.json()["warnings"])

    # the carried door is gone by the time of undo: nothing is half-undone
    await asyncio.to_thread(_commit, wid, lambda world: world.entities.pop("door"))
    refused = client.post(f"/api/worlds/{wid}/undo")
    assert refused.status_code == 409, refused.text


@pytest.mark.parametrize("frame", ["y", "z"])
def test_the_less_common_coordinates_follow_too(store, frame):
    """Curved wall arc, ceiling layers, plan OBB, 2D polygon and listed bounds: a quarter turn and a move."""
    world = build(store, frame)
    e1, e2, u = FRAMES[frame]
    wall = world.entities["wall"]
    _mesh(world, store, "g-wall", frame, (0, 4), (-0.1, 0.1), (0, 2.7))  # turns about the wall line here
    wall.custom_properties["wall_slab"]["arc"] = {"center_xyz_m": pt(frame, 2, 1), "e1": e1, "e2": e2}
    wall.custom_properties.update({
        "footprint_basis": {"e1": e1, "e2": e2},  # plan coordinates are read in this basis (else world x, y)
        "floor_polygon_2d": [[0, 0], [4, 0]], "plan_obb_centre_m": [3, 0], "plan_obb_angle_deg": 10.0,
        "ceiling_layers": [{"polygon_m": [[0, 0]], "polygon_xyz_m": [pt(frame, 0, 0, 2.7)]}],
        "bounds_min": [min(c) for c in zip(pt(frame, 0, -0.1, 0), pt(frame, 4, 0.1, 2.7))],
        "bounds_max": [max(c) for c in zip(pt(frame, 0, -0.1, 0), pt(frame, 4, 0.1, 2.7))]})
    apply_command(world, "transform", "wall", {"position": pt(frame, 7, 0, 1.35), "yaw_deg": 90})
    cp = wall.custom_properties
    arc = cp["wall_slab"]["arc"]
    assert arc["center_xyz_m"] == pytest.approx(pt(frame, 6, 0)) and arc["e1"] == pytest.approx(e2)
    assert arc["e2"] == pytest.approx([-v for v in e1])
    assert [v for p in cp["floor_polygon_2d"] for v in p] == pytest.approx([7, -2, 7, 2])
    assert cp["plan_obb_centre_m"] == pytest.approx([7, 1]) and cp["plan_obb_angle_deg"] == pytest.approx(100)
    assert cp["ceiling_layers"][0]["polygon_m"][0] == pytest.approx([7, -2])
    assert cp["ceiling_layers"][0]["polygon_xyz_m"][0] == pytest.approx(pt(frame, 7, -2, 2.7))
    ends = pt(frame, 6.9, -2, 0), pt(frame, 7.1, 2, 2.7)
    assert cp["bounds_min"] == pytest.approx([min(c) for c in zip(*ends)])
    assert cp["bounds_max"] == pytest.approx([max(c) for c in zip(*ends)])


@pytest.mark.parametrize("frame", ["y", "z"])
def test_a_turned_wall_reads_back_from_ifc_where_it_was(store, frame, tmp_path):
    from exporters.ifc_bridge import export_world_to_ifc, import_ifc_to_world

    world = build(store, frame)
    apply_command(world, "rotate", "wall", {"yaw_deg": 30})
    export_world_to_ifc(world, tmp_path / "w.ifc")
    back = import_ifc_to_world(tmp_path / "w.ifc")
    (wall,) = [e for e in back.entities.values() if e.type == EntityType.WALL]
    read, meant = back.geometries[wall.geometry_ids[0]], world.geometries[world.entities["wall"].geometry_ids[0]]
    assert [read.bounds_min.x, read.bounds_min.y, read.bounds_min.z] == pytest.approx([meant.bounds_min.x, meant.bounds_min.y, meant.bounds_min.z], abs=1e-4)
    assert [read.bounds_max.x, read.bounds_max.y, read.bounds_max.z] == pytest.approx([meant.bounds_max.x, meant.bounds_max.y, meant.bounds_max.z], abs=1e-4)


_T = 0.1  # a capture leaning 0.1 rad: up is neither y nor z
FRAMES["tilted"] = ([1.0, 0, 0], [0, math.sin(_T), -math.cos(_T)], [0, math.cos(_T), math.sin(_T)])


@pytest.mark.parametrize("frame", ["y", "z", "-z", "tilted"])
def test_floor_wall_door_and_storeys_stand_on_one_up_axis(store, frame):
    ifcopenshell = pytest.importorskip("ifcopenshell")
    import ifcopenshell.geom
    import ifcopenshell.util.unit

    e1, e2, u = FRAMES[frame]
    world = build(store, frame)
    apply_command(world, "rotate", "wall", {"yaw_deg": 30})
    plan_outline = [[0, 0], [4, 0], [4, 3], [0, 3]]

    def box(gid, points):
        lo, hi = (Vector3(*(f(c) for c in zip(*points))) for f in (min, max))
        world.geometries[gid] = Geometry(id=gid, type=GeometryType.BOX, bounds_min=lo, bounds_max=hi)
        return [gid]

    def slab_box(top):
        return [pt(frame, a, b, h) for a, b in plan_outline for h in (top - 0.1, top)]

    # one floor as a plan polygon, the upper one as the slab record the wall solver writes
    world.entities["floor"] = Entity(
        id="floor", name="floor", type=EntityType.FLOOR, geometry_ids=box("g-floor", slab_box(0.0)),
        custom_properties={"floor_polygon_2d": plan_outline, "footprint_basis": {"e1": e1, "e2": e2, "up": u}})
    world.entities["upper"] = Entity(
        id="upper", name="upper", type=EntityType.FLOOR, geometry_ids=box("g-upper", slab_box(3.0)),
        custom_properties={"slab": {"polygon_xyz_m": [pt(frame, a, b, 3.0) for a, b in plan_outline],
                                    "up": u, "thickness_m": 0.1, "direction": -1}})
    # storeys as the building envelope writes them, and one known only by its geometry
    world.entities["s0"] = Entity(id="s0", name="ground", type=EntityType.STOREY,
                                  custom_properties={"floor_elevation_m": 0.0, "height_m": 3.0})
    world.entities["s1"] = Entity(id="s1", name="first", type=EntityType.STOREY,
                                  geometry_ids=box("g-s1", [pt(frame, 0, 0, 3.0)]))

    content, _ = reality.export(world, "ifc")
    model = ifcopenshell.file.from_string(content.decode("utf-8"))
    scale = ifcopenshell.util.unit.calculate_unit_scale(model)
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)

    def heights(element):  # in the file, where z is up
        verts = ifcopenshell.geom.create_shape(settings, element).geometry.verts
        z = [v / scale for v in verts[2::3]]
        return [min(z), max(z)]

    def named(kind, name):
        (element,) = [e for e in model.by_type(kind) if e.Name.startswith(name + " ")]
        return element

    assert sorted(s.Elevation for s in model.by_type("IfcBuildingStorey")) == pytest.approx([0.0, 3.0], abs=1e-4)
    assert heights(named("IfcSlab", "floor"))[1] == pytest.approx(0.0, abs=1e-3)
    assert heights(named("IfcSlab", "floor"))[0] == pytest.approx(-0.1, abs=1e-3)
    assert heights(named("IfcSlab", "upper")) == pytest.approx([2.9, 3.0], abs=1e-3)
    assert heights(named("IfcWall", "wall")) == pytest.approx([0.0, 2.7], abs=1e-3)  # it stands on the floor
    assert heights(named("IfcDoor", "door")) == pytest.approx([0.0, 2.1], abs=1e-3)
    shape = ifcopenshell.geom.create_shape(settings, named("IfcDoor", "door")).geometry
    v = [[c / scale for c in shape.verts[i:i + 3]] for i in range(0, len(shape.verts), 3)]
    faces = [shape.faces[i:i + 3] for i in range(0, len(shape.faces), 3)]
    volume = sum(v[a][0] * (v[b][1] * v[c][2] - v[b][2] * v[c][1]) + v[a][1] * (v[b][2] * v[c][0] - v[b][0] * v[c][2])
                 + v[a][2] * (v[b][0] * v[c][1] - v[b][1] * v[c][0]) for a, b, c in faces) / 6.0
    assert volume == pytest.approx(0.9 * 2.1 * 0.2, abs=1e-3)  # turned with its wall, not the hull of it
