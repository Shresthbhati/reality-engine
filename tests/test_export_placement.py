"""Stored bounds, meshes and points are in world coordinates: no exporter adds transform.position to them.

A scanned object records world bounds AND a position at its centre; a procedural box records world bounds and no
transform. Every format must put both where the bounds say, once. Positions are read back from the exported file."""

from __future__ import annotations

import json
import re
import struct
import xml.etree.ElementTree as ET

import pytest

from engine.math import Vec3
from evidence.promote_objects import promote_object_to_entity
from exporters.floorplan import _entity_footprint_polygon
from perception.instances.object_resolution import MergedObjectCandidate
from provenance import Provenance
from sdk import reality
from world_ir import WorldIR
from world_ir.artifact_store import FileArtifactStore
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType, Vector3

SCANNED = ((2.5, 0.7, 1.8), (3.5, 1.3, 2.2))       # centred at (3, 1, 2)
PROCEDURAL = ((-6.0, -4.0, 0.0), (-4.0, -3.0, 1.0))


class _Hypothesis:
    region_id, evidence_id = "reg-1", "ev-1"

    def __init__(self, points=()):
        self.points = [Vec3(*p) for p in points]


def scanned(store=None, points=()) -> WorldIR:
    world = WorldIR(id="w")
    promote_object_to_entity(MergedObjectCandidate(
        candidate_id="c", label="obj", position=Vec3(3.0, 1.0, 2.0), bounds_min=Vec3(*SCANNED[0]),
        bounds_max=Vec3(*SCANNED[1]), source_hypotheses=(_Hypothesis(points),), confidence=0.8),
        world, "obj", artifact_store=store)
    return world


def procedural() -> WorldIR:
    world = WorldIR(id="w")
    world.geometries["g"] = Geometry(id="g", type=GeometryType.BOX, bounds_min=Vector3(*PROCEDURAL[0]),
                                     bounds_max=Vector3(*PROCEDURAL[1]), provenance=Provenance.GENERATED)
    world.entities["obj"] = Entity(id="obj", name="obj", type=EntityType.WALL, geometry_ids=["g"],
                                   provenance=Provenance.GENERATED)
    return world


def centre_of(points):
    return [(min(a) + max(a)) / 2.0 for a in zip(*points)]


def floats(text):
    return [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", text)]


def triples(text):
    values = floats(text)
    return [values[i:i + 3] for i in range(0, len(values), 3)]


def gltf_centre(doc):
    (node,) = [n for n in doc["nodes"] if "mesh" in n]
    return node["translation"]


def read_centre(fmt, content):
    if fmt == "gltf":
        return gltf_centre(content if isinstance(content, dict) else json.loads(content))
    if fmt == "glb":
        return gltf_centre(json.loads(content[20:20 + struct.unpack_from("<I", content, 12)[0]]))
    if fmt == "habitat":
        return gltf_centre(json.loads(json.loads(content)["scene.gltf"]))
    if fmt == "usda":
        return floats(re.search(r"xformOp:translate = \((.*?)\)", content).group(1))
    if fmt == "usdc":
        import tempfile
        from pathlib import Path

        from pxr import Usd, UsdGeom

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "w.usdc"
            path.write_bytes(content)
            stage = Usd.Stage.Open(str(path))
            prim = next(p for p in stage.Traverse() if p.IsA(UsdGeom.Cube))
            matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            return list(matrix.ExtractTranslation())
    if fmt == "blender":
        return floats(re.search(r"location=\((.*?)\)", content).group(1))
    if fmt == "cityjson":
        doc = json.loads(content) if isinstance(content, str) else content
        t = doc["transform"]
        return centre_of([[v * s + o for v, s, o in zip(p, t["scale"], t["translate"])] for p in doc["vertices"]])
    if fmt == "citygml":
        return centre_of([p for e in ET.fromstring(content).iter() if e.tag.endswith("posList")
                          for p in triples(e.text)])
    if fmt == "ifc":
        import ifcopenshell
        import ifcopenshell.geom
        import ifcopenshell.util.unit

        model = ifcopenshell.file.from_string(content.decode("utf-8"))
        settings = ifcopenshell.geom.settings()
        settings.set("use-world-coords", True)
        (element,) = [e for e in model.by_type("IfcElement") if e.Representation]
        verts = ifcopenshell.geom.create_shape(settings, element).geometry.verts
        # back to the numbers written in the file: whether the declared length unit is right is not placement
        scale = ifcopenshell.util.unit.calculate_unit_scale(model)
        return centre_of([[v / scale for v in verts[i:i + 3]] for i in range(0, len(verts), 3)])
    if fmt == "geojson":
        (feature,) = json.loads(content)["features"]
        x, y = centre_of(feature["geometry"]["coordinates"][0])
        return [x, y, feature["properties"]["base_elevation_m"] + feature["properties"]["height_m"] / 2.0]
    if fmt == "sdf":
        return floats(ET.fromstring(content).find(".//model/pose").text)[:3]
    if fmt == "tscn":
        x, up, back = floats(re.search(r"Transform3D\((.*?)\)", content).group(1))[9:]
        return [x, -back, up]
    if fmt == "unreal":
        x, y, z = floats(re.search(r"\('obj', \((.*?)\)", content).group(1))
        return [x / 100.0, -y / 100.0, z / 100.0]
    if fmt == "obj":
        return centre_of([floats(line) for line in content.splitlines() if line.startswith("v ")])
    if fmt == "dae":
        arrays = [e for e in ET.fromstring(content).iter()
                  if e.tag.endswith("float_array") and "pos" in e.get("id", "").lower()]
        return centre_of([p for a in arrays for p in triples(a.text)])
    if fmt == "stl":
        count = struct.unpack_from("<I", content, 80)[0]
        return centre_of([struct.unpack_from("<fff", content, 84 + i * 50 + 12 + j * 12)
                          for i in range(count) for j in range(3)])
    if fmt == "ply":
        head, body = content.split(b"end_header\n", 1)
        n = int(re.search(rb"element vertex (\d+)", head).group(1))
        if b"format ascii" in head:
            return centre_of([[float(v) for v in line.split()[:3]] for line in body.splitlines()[:n]])
        stride = 12 + sum(1 for _ in re.findall(rb"property uchar", head))
        return centre_of([struct.unpack_from("<fff", body, i * stride) for i in range(n)])
    raise AssertionError(f"no reader for {fmt}")


# sumo writes road networks only; the floor plan and report formats draw rooms (their footprint is tested below)
FORMATS = sorted(f for f in reality._EXPORTERS
                 if f != "sumo" and not f.startswith(("floorplan", "room_", "multisheet")))


@pytest.mark.parametrize("make,bounds", [(scanned, SCANNED), (procedural, PROCEDURAL)], ids=["scanned", "procedural"])
@pytest.mark.parametrize("fmt", FORMATS)
def test_every_format_puts_the_box_where_its_bounds_say(fmt, make, bounds):
    if fmt == "usdc":
        pytest.importorskip("pxr.Usd")
    if fmt == "ifc":
        pytest.importorskip("ifcopenshell")
    content, report = reality.export(make(), fmt)
    assert "obj" in report.entities_exported
    assert read_centre(fmt, content) == pytest.approx(centre_of(bounds), abs=1e-3)


@pytest.mark.parametrize("make,bounds", [(scanned, SCANNED), (procedural, PROCEDURAL)], ids=["scanned", "procedural"])
def test_profiles_and_floorplan_footprint_follow_the_bounds(make, bounds):
    files, _ = reality.export_profile(make(), "godot")
    glb = files["world.glb"]
    doc = json.loads(glb[20:20 + struct.unpack_from("<I", glb, 12)[0]])
    assert gltf_centre(doc) == pytest.approx(centre_of(bounds), abs=1e-3)

    files, _ = reality.export_profile(make(), "3dtiles")
    (glb,) = [v for k, v in files.items() if k.endswith(".glb")]
    x, up, back = gltf_centre(json.loads(glb[20:20 + struct.unpack_from("<I", glb, 12)[0]]))
    assert [x, -back, up] == pytest.approx(centre_of(bounds), abs=1e-3)

    world = make()
    footprint = _entity_footprint_polygon(world, world.entities["obj"])
    assert centre_of(footprint) == pytest.approx(centre_of(bounds)[:2])


POINTS = [(2.6, 0.8, 1.9), (3.4, 1.2, 2.1), (3.0, 1.0, 2.0)]


def test_points_stay_in_world_coordinates(tmp_path):
    store = FileArtifactStore(tmp_path)
    world = scanned(store, POINTS)
    want = pytest.approx(centre_of(POINTS), abs=1e-3)

    blender, _ = reality.export(world, "blender", store)
    origin = floats(re.search(r"obj\.location = \((.*?)\)", blender).group(1))
    local = triples(re.search(r"from_pydata\(\[(.*?)\], \[\]", blender).group(1))
    assert [a + b for a, b in zip(origin, centre_of(local))] == want

    usda, _ = reality.export(world, "usda", store)
    origin = floats(re.search(r"xformOp:translate = \((.*?)\)", usda).group(1))
    local = triples(re.search(r"points = \[(.*?)\]", usda).group(1))
    assert [a + b for a, b in zip(origin, centre_of(local))] == want


def test_usd_children_are_not_offset_by_their_parent():
    world = scanned()
    world.geometries["pg"] = Geometry(id="pg", type=GeometryType.BOX, bounds_min=Vector3(0, 0, 0),
                                      bounds_max=Vector3(8, 4, 3))
    world.entities["room"] = Entity(id="room", name="room", type=EntityType.ROOM, geometry_ids=["pg"],
                                    transform={"position": {"x": 4.0, "y": 2.0, "z": 1.5}})
    world.entities["obj"].parent_id = "room"
    usda, _ = reality.export(world, "usda")
    moves = [floats(m) for m in re.findall(r"xformOp:translate = \((.*?)\)", usda)]
    room, room_box, child = moves                      # Xform, its own cube, the child's cube
    assert [a + b for a, b in zip(room, room_box)] == pytest.approx([4.0, 2.0, 1.5])
    assert [a + b for a, b in zip(room, child)] == pytest.approx([3.0, 1.0, 2.0])
