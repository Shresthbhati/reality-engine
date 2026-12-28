"""Tests for BUILD_SPEC B19: glTF exports carry parts as child nodes and attributes as extras,
with unknown attributes absent (Basis = "unknown") and never defaulted."""

from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType
from world_ir.world_v1 import WorldIR
from world_ir.schema_v1 import Relationship, RelationshipKind
from exporters.gltf.exporter import export_to_gltf


def _part_world() -> WorldIR:
    world = WorldIR()
    g_room = Geometry(id="g_room", type=GeometryType.BOX)
    g_wall = Geometry(id="g_wall", type=GeometryType.BOX)
    world.geometries["g_room"] = g_room
    world.geometries["g_wall"] = g_wall

    e_room = Entity(
        id="room-1",
        name="Conference Room",
        type=EntityType.ROOM,
        transform={"position": {"x": 0.0, "y": 0.0, "z": 0.0}},
        geometry_ids=["g_room"],
        custom_properties={
            "attributes": {
                "wall_finish": {"value": "plaster", "basis": "visual", "p": 0.9},
                "paint_brand": {"value": None, "basis": "unknown"},
            }
        },
    )
    e_wall = Entity(
        id="wall-1",
        name="North Wall",
        type=EntityType.WALL,
        transform={"position": {"x": 2.0, "y": 1.0, "z": 0.0}},
        geometry_ids=["g_wall"],
        relationships=[Relationship(kind=RelationshipKind.PART_OF, target_id="room-1")],
        custom_properties={
            "attributes": {
                "material": {"value": "gypsum", "basis": "visual"},
            }
        },
    )
    world.entities["room-1"] = e_room
    world.entities["wall-1"] = e_wall
    return world


def test_parts_export_as_glTF_child_nodes():
    """Part_of relationships become glTF node children; the whole stays a scene root."""
    world = _part_world()
    gltf = export_to_gltf(world)
    assert len(gltf["nodes"]) == 2

    room_idx = [i for i, n in enumerate(gltf["nodes"]) if n["name"] == "Conference Room"][0]
    wall_idx = [i for i, n in enumerate(gltf["nodes"]) if n["name"] == "North Wall"][0]

    assert gltf["scenes"][0]["nodes"] == [room_idx]
    assert wall_idx in gltf["nodes"][room_idx]["children"]
    assert "parent_entity_id" not in gltf["nodes"][wall_idx]


def test_attributes_export_as_glTF_extras():
    """Observed attributes write value+basis(+confidence) into node extras.attributes."""
    world = _part_world()
    gltf = export_to_gltf(world)

    wall_idx = [i for i, n in enumerate(gltf["nodes"]) if n["name"] == "North Wall"][0]
    attrs = gltf["nodes"][wall_idx]["extras"]["attributes"]
    assert attrs["material"] == {"value": "gypsum", "basis": "visual"}

    room_idx = [i for i, n in enumerate(gltf["nodes"]) if n["name"] == "Conference Room"][0]
    room_attrs = gltf["nodes"][room_idx]["extras"]["attributes"]
    assert room_attrs["wall_finish"] == {"value": "plaster", "basis": "visual", "confidence": 0.9}


def test_unknown_attribute_absent_with_basis_unknown_never_a_default():
    """An unobserved attribute exports without a value key, Basis = "unknown", never a default value."""
    world = _part_world()
    gltf = export_to_gltf(world)

    room_idx = [i for i, n in enumerate(gltf["nodes"]) if n["name"] == "Conference Room"][0]
    attrs = gltf["nodes"][room_idx]["extras"]["attributes"]

    assert "paint_brand" in attrs, "unknown attribute must still be declared"
    assert attrs["paint_brand"] == {"basis": "unknown"}
    assert "value" not in attrs["paint_brand"], "an unknown attribute must not carry an invented value"


def test_entity_without_attributes_has_no_attributes_extra():
    """No attributes means no attributes key is fabricated in extras."""
    world = WorldIR()
    g = Geometry(id="g_plain", type=GeometryType.BOX)
    world.geometries["g_plain"] = g
    world.entities["plain"] = Entity(
        id="plain", name="Plain", type=EntityType.WALL,
        transform={"position": {"x": 0.0, "y": 0.0, "z": 0.0}},
        geometry_ids=["g_plain"],
    )
    gltf = export_to_gltf(world)
    node = gltf["nodes"][0]
    assert "attributes" not in (node.get("extras") or {})
