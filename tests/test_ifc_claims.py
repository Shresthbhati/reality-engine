"""An export states only what the world holds: no invented ratings, structure claims, sizes or confidences."""
from __future__ import annotations

import math

import pytest

from exporters.floorplan import build_multisheet_floorplan_pdf
from exporters.gltf.exporter import export_to_gltf
from exporters.ifc_bridge import export_world_to_ifc
from world_ir import Entity, EntityType, Geometry, GeometryType, Vector3, WorldIR

ifcopenshell = pytest.importorskip("ifcopenshell")
from ifcopenshell.util.element import get_psets  # noqa: E402

INVENTED = {"LoadBearing", "IsExternal", "ExtendToStructure", "FireRating", "AcousticRating", "SecurityRating",
            "NominalVoltage", "NumberOfGangs", "SwitchFunction", "SanitaryTerminalType"}


def _add(world, eid, type_, lo, hi, *, kind=GeometryType.BOX, data_uri="", **cp):
    world.geometries[f"g-{eid}"] = Geometry(id=f"g-{eid}", type=kind, bounds_min=Vector3(*lo), bounds_max=Vector3(*hi),
                                            data_uri=data_uri)
    world.entities[eid] = Entity(id=eid, name=eid, type=type_, geometry_ids=[f"g-{eid}"], custom_properties=cp)


def _psets(world, tmp_path):
    export_world_to_ifc(world, tmp_path / "w.ifc")
    f = ifcopenshell.open(str(tmp_path / "w.ifc"))
    return {p.Name.split(" ")[0]: get_psets(p) for p in f.by_type("IfcElement") + f.by_type("IfcSpace")}


def _common(psets):
    return {k: v for name, p in psets.items() if name.startswith("Pset_") and name != "Pset_RealityEngine"
            for k, v in p.items() if k != "id"}


def test_nothing_unmeasured_is_stated_and_it_is_listed_as_unknown(tmp_path):
    world = WorldIR()
    types = {"wall": EntityType.WALL, "col": EntityType.COLUMN, "beam": EntityType.BEAM, "floor": EntityType.FLOOR,
             "door": EntityType.DOOR, "win": EntityType.WINDOW, "room": EntityType.ROOM}
    for i, (eid, type_) in enumerate(types.items()):
        _add(world, eid, type_, (i * 9, 0, 0), (i * 9 + 3, 0.2, 2.5))
    for i, cls in enumerate(("electrical.socket", "electrical.switch", "plumbing.basin")):
        _add(world, f"fix{i}", EntityType.STRUCTURE, (i, 5, 0), (i + 0.1, 5.1, 0.1), entity_class=cls)
    out = _psets(world, tmp_path)
    for eid, psets in out.items():
        assert not INVENTED & set(_common(psets)), eid
    assert out["wall"]["Pset_RealityEngine"]["UnknownProperties"] == "LoadBearing, IsExternal, ExtendToStructure, FireRating"
    assert out["fix2"]["Pset_RealityEngine"]["UnknownProperties"] == "SanitaryTerminalType"


def test_held_values_are_written(tmp_path):
    world = WorldIR()
    _add(world, "col", EntityType.COLUMN, (0, 0, 0), (0.3, 0.3, 3), load_bearing=False, is_external=False)
    _add(world, "door", EntityType.DOOR, (5, 0, 0), (6, 0.1, 2), acoustic_rating="Rw 32")
    out = _psets(world, tmp_path)
    assert out["col"]["Pset_ColumnCommon"]["LoadBearing"] is False and out["col"]["Pset_ColumnCommon"]["IsExternal"] is False
    assert out["door"]["Pset_DoorCommon"]["AcousticRating"] == "Rw 32"


def test_sizes_of_a_turned_wall_room_and_floor_in_a_y_up_world(tmp_path):
    world = WorldIR()
    world.metadata["compiled_from"] = {"up": [0, 1, 0]}
    c, s = math.cos(math.pi / 6), math.sin(math.pi / 6)
    slab = {"start_xyz_m": [0, 0, 0], "end_xyz_m": [4 * c, 0, 4 * s], "up": [0, 1, 0], "outward": [s, 0, -c],
            "length_m": 4.0, "height_m": 2.5, "thickness_m": 0.2, "openings": []}
    hull = ((0, 0, 0), (4 * c + 0.1, 2.5, 4 * s + 0.2))
    _add(world, "measured", EntityType.WALL, *hull, wall_slab=slab, thickness_basis="measured_both_faces")
    _add(world, "assumed", EntityType.WALL, *hull, wall_slab=slab, thickness_basis="default_unmeasured")
    _add(world, "hull", EntityType.WALL, *hull, data_uri="artifact://points")
    _add(world, "room", EntityType.ROOM, (0, 0, 0), (7, 2.5, 7), footprint_polygon_m=[[0, 0], [4, 0], [4, 3], [0, 3]])
    top = [[0, 0, 0], [4 * c, 0, 4 * s], [4 * c - 3 * s, 0, 4 * s + 3 * c], [-3 * s, 0, 3 * c]]
    _add(world, "floor", EntityType.FLOOR, (-1.5, -0.1, 0), (3.5, 0, 4.6), thickness_basis="default_unmeasured",
         slab={"polygon_xyz_m": top, "up": [0, 1, 0], "thickness_m": 0.1, "direction": -1})
    out = _psets(world, tmp_path)
    wall = out["measured"]["Pset_WallCommon"]
    assert wall["GrossSideArea"] == 10.0 and wall["NominalThickness"] == 0.2
    assert out["assumed"]["Pset_WallCommon"]["GrossSideArea"] == 10.0
    assert "NominalThickness" not in out["assumed"]["Pset_WallCommon"]
    assert not {"GrossSideArea", "NominalThickness"} & set(out["hull"]["Pset_WallCommon"])
    room = out["room"]["Pset_SpaceCommon"]
    assert (room["GrossFloorArea"], room["Height"], room["GrossVolume"]) == (12.0, 2.5, 30.0)
    assert out["floor"]["Pset_SlabCommon"]["GrossArea"] == 12.0 and "Thickness" not in out["floor"]["Pset_SlabCommon"]


def test_an_attribute_without_a_confidence_gets_none(tmp_path):
    world = WorldIR()
    _add(world, "col", EntityType.COLUMN, (0, 0, 0), (0.3, 0.3, 3),
         attributes={"finish": "paint", "material": {"value": "steel", "basis": "visual"},
                     "grade": {"value": "A", "basis": "visual", "p": 0.4}})
    props = _psets(world, tmp_path)["col"]["Pset_RealityEngine"]
    assert "finish_Confidence" not in props and "material_Confidence" not in props and props["grade_Confidence"] == 0.4
    world.entities["col"].transform = {"position": {"x": 0.15, "y": 0.15, "z": 1.5}}
    extras = next(n for n in export_to_gltf(world)["nodes"] if "extras" in n)["extras"]["attributes"]
    assert "confidence" not in extras["finish"] and "confidence" not in extras["material"]
    assert extras["grade"]["confidence"] == 0.4


def test_the_opening_schedules_invent_no_rating_size_or_state():
    world = WorldIR()
    world.entities["r"] = Entity(id="r", type=EntityType.ROOM, name="Room", custom_properties={
        "footprint_polygon_m": [[0, 0], [4, 0], [4, 3], [0, 3]], "footprint_basis": {"e1": [1, 0, 0], "e2": [0, 1, 0]}})
    world.entities["w"] = Entity(id="w", type=EntityType.WALL, custom_properties={"room_id": "r", "wall_slab": {
        "start_xyz_m": [0, 0, 0], "end_xyz_m": [4, 0, 0], "openings": [{"kind": "door"}, {"kind": "window"}]}})
    pdf = build_multisheet_floorplan_pdf(world)
    for claim in (b"FR-30", b"UNRATED", b"SINGLE SWING", b"GLAZED", b"(0.90)", b"(2.10)", b"(2.60)", b"(MEASURED)"):
        assert claim not in pdf, claim
