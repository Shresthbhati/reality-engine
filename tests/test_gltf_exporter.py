import json
"""Tests for the minimal glTF 2.0 exporter (exporters/gltf/exporter.py)."""

import base64
import struct

from world_ir.artifact_store import MemoryArtifactStore
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType
from world_ir.world_v1 import WorldIR
from world_ir.schema_v1 import Material, Relationship, RelationshipKind
from exporters.gltf.exporter import export_to_gltf, export_to_glb


def _build_world() -> WorldIR:
    world = WorldIR()

    # 1. Has transform + BOX geometry -> should export.
    box_geom = Geometry(id="geom-box", type=GeometryType.BOX)
    box_entity = Entity(
        id="ent-box",
        name="Crate",
        type=EntityType.DEBRIS,
        transform={"position": {"x": 1.0, "y": 2.0, "z": 3.0}},
        geometry_ids=["geom-box"],
    )

    # 2. Has transform but POINTCLOUD geometry -> should be skipped
    #    (no real vertex data to export, not fabricated).
    pc_geom = Geometry(id="geom-pc", type=GeometryType.POINTCLOUD, vertex_count=1000)
    pc_entity = Entity(
        id="ent-pc",
        name="Scan",
        type=EntityType.UNKNOWN,
        transform={"position": {"x": 5.0, "y": 5.0, "z": 5.0}},
        geometry_ids=["geom-pc"],
    )

    # 3. Has BOX geometry but no transform -> should be skipped
    #    (nothing to place the node at).
    box_geom2 = Geometry(id="geom-box2", type=GeometryType.BOX)
    no_transform_entity = Entity(
        id="ent-no-transform",
        name="Untethered",
        type=EntityType.DEBRIS,
        transform=None,
        geometry_ids=["geom-box2"],
    )

    world.geometries[box_geom.id] = box_geom
    world.geometries[pc_geom.id] = pc_geom
    world.geometries[box_geom2.id] = box_geom2
    world.entities[box_entity.id] = box_entity
    world.entities[pc_entity.id] = pc_entity
    world.entities[no_transform_entity.id] = no_transform_entity

    return world


def test_only_valid_entity_exported():
    world = _build_world()
    gltf = export_to_gltf(world)

    assert len(gltf["nodes"]) == 1
    assert gltf["asset"]["version"] == "2.0"
    node = gltf["nodes"][0]
    assert node["translation"] == [1.0, 2.0, 3.0]
    assert node["mesh"] == 0
    assert gltf["scenes"][gltf["scene"]]["nodes"] == [0]


def test_accessor_and_buffer_correctness():
    world = _build_world()
    gltf = export_to_gltf(world)

    position_accessor = gltf["accessors"][0]
    assert position_accessor["count"] == 8  # unit cube has 8 vertices
    assert position_accessor["componentType"] == 5126  # FLOAT
    assert position_accessor["type"] == "VEC3"

    index_accessor = gltf["accessors"][1]
    assert index_accessor["componentType"] == 5123  # UNSIGNED_SHORT
    assert index_accessor["count"] == 36  # 12 triangles * 3

    buffer = gltf["buffers"][0]
    uri = buffer["uri"]
    assert uri.startswith("data:application/octet-stream;base64,")
    raw = base64.b64decode(uri.split(",", 1)[1])
    assert len(raw) == buffer["byteLength"]

    # Position bufferView must decode to exactly 8 float32 xyz triples.
    pos_view = gltf["bufferViews"][position_accessor["bufferView"]]
    pos_bytes = raw[pos_view["byteOffset"]: pos_view["byteOffset"] + pos_view["byteLength"]]
    assert len(pos_bytes) == 8 * 3 * struct.calcsize("<f")
    floats = struct.unpack(f"<{8 * 3}f", pos_bytes)
    assert len(floats) == 24


def test_gltf_minimum_required_top_level_shape():
    """Lightweight structural check against glTF 2.0's minimum requirements
    (no schema-validation dependency — just presence/type of required keys)."""
    world = _build_world()
    gltf = export_to_gltf(world)

    assert isinstance(gltf["asset"], dict) and isinstance(gltf["asset"]["version"], str)
    assert isinstance(gltf["scenes"], list) and all(isinstance(s, dict) for s in gltf["scenes"])
    assert isinstance(gltf["scene"], int)
    assert isinstance(gltf["nodes"], list) and all(isinstance(n, dict) for n in gltf["nodes"])
    assert isinstance(gltf["meshes"], list) and all(isinstance(m, dict) for m in gltf["meshes"])
    for mesh in gltf["meshes"]:
        assert isinstance(mesh["primitives"], list)
        for prim in mesh["primitives"]:
            assert "POSITION" in prim["attributes"]
    assert isinstance(gltf["accessors"], list)
    for accessor in gltf["accessors"]:
        assert "componentType" in accessor and "count" in accessor and "type" in accessor
    assert isinstance(gltf["bufferViews"], list)
    for bv in gltf["bufferViews"]:
        assert "buffer" in bv and "byteLength" in bv
    assert isinstance(gltf["buffers"], list)
    for buf in gltf["buffers"]:
        assert "byteLength" in buf


# ---------------------------------------------------------------- real geometry (TRIANGLES mesh)


def _entity_with_real_mesh(entity_id: str, geom_id: str, vertices, faces, origin, store):
    from reconstruction.meshing.mesh import MeshData

    payload = MeshData(vertices=tuple(vertices), faces=tuple(faces)).to_bytes()
    uri, digest = store.put(payload)
    geom = Geometry(id=geom_id, type=GeometryType.MESH, data_uri=uri, data_hash=digest)
    entity = Entity(
        id=entity_id,
        name="Meshed",
        type=EntityType.DEBRIS,
        transform={"position": {"x": origin[0], "y": origin[1], "z": origin[2]}},
        geometry_ids=[geom_id],
    )
    return geom, entity


def test_resolvable_mesh_geometry_emits_a_real_triangles_mesh_not_the_cube():
    store = MemoryArtifactStore()
    world = WorldIR()
    origin = (1.0, 0.0, 0.0)
    vertices = [(1.0, 0.0, 0.0), (2.0, 1.0, 0.0), (1.0, 1.0, 1.0)]
    faces = [(0, 1, 2)]
    geom, entity = _entity_with_real_mesh("ent-mesh", "geom-mesh", vertices, faces, origin, store)
    world.geometries[geom.id] = geom
    world.entities[entity.id] = entity

    gltf = export_to_gltf(world, artifact_store=store)

    # The node's mesh is NOT the shared placeholder cube (index 0).
    node = gltf["nodes"][0]
    assert node["mesh"] == 1
    assert node["translation"] == [1.0, 0.0, 0.0]

    prim = gltf["meshes"][node["mesh"]]["primitives"][0]
    assert prim["mode"] == 4  # TRIANGLES
    assert "indices" in prim

    pos_acc = gltf["accessors"][prim["attributes"]["POSITION"]]
    assert pos_acc["componentType"] == 5126  # FLOAT
    assert pos_acc["count"] == 3
    assert pos_acc["type"] == "VEC3"
    # local-space translation: vertices relative to entity origin (1,0,0)
    assert pos_acc["min"] == [0.0, 0.0, 0.0]
    assert pos_acc["max"] == [1.0, 1.0, 1.0]

    idx_acc = gltf["accessors"][prim["indices"]]
    assert idx_acc["componentType"] == 5123  # UNSIGNED_SHORT (3 vertices)
    assert idx_acc["count"] == 3

    # Decode the real vertex bytes out of the buffer and verify them.
    raw = base64.b64decode(gltf["buffers"][0]["uri"].split(",", 1)[1])
    pos_view = gltf["bufferViews"][pos_acc["bufferView"]]
    pos_bytes = raw[pos_view["byteOffset"]: pos_view["byteOffset"] + pos_view["byteLength"]]
    floats = struct.unpack("<9f", pos_bytes)
    assert floats == (0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0)


def test_mesh_geometry_with_unresolvable_payload_is_skipped_and_named_not_drawn_as_a_cube():
    """A MESH geometry whose data_uri names a payload the store cannot resolve must not be drawn as a fabricated
    placeholder cube (that would put a box where the reconstructed surface belongs). The entity is skipped and the
    unresolved payload is named. (A geometry with NO data_uri -- an abstract BOX/PLANE -- still gets the cube proxy.)"""
    store = MemoryArtifactStore()  # empty store: data_uri won't resolve
    world = WorldIR()
    geom = Geometry(id="geom-mesh", type=GeometryType.MESH, data_uri="artifact://" + "0" * 64)
    entity = Entity(
        id="ent-mesh",
        name="Meshed",
        type=EntityType.DEBRIS,
        transform={"position": {"x": 0.0, "y": 0.0, "z": 0.0}},
        geometry_ids=["geom-mesh"],
    )
    world.geometries[geom.id] = geom
    world.entities[entity.id] = entity

    unresolved: list = []
    gltf = export_to_gltf(world, artifact_store=store, _unresolved=unresolved)
    assert gltf["nodes"] == [], "an unresolvable payload must not become a fabricated placeholder node"
    assert gltf["scenes"][0]["nodes"] == []
    assert len(unresolved) == 1
    assert unresolved[0]["entity_id"] == "ent-mesh" and unresolved[0]["geometry_id"] == "geom-mesh"
    assert "could not be resolved" in unresolved[0]["reason"]


def test_gltf_hierarchy_preservation():
    """Parent-child relationships in WorldIR must be reflected as glTF node children."""
    world = WorldIR()
    g_room = Geometry(id="g_room", type=GeometryType.BOX)
    g_chair = Geometry(id="g_chair", type=GeometryType.BOX)
    world.geometries["g_room"] = g_room
    world.geometries["g_chair"] = g_chair

    e_room = Entity(
        id="room-1",
        name="Conference Room",
        type=EntityType.ROOM,
        transform={"position": {"x": 0.0, "y": 0.0, "z": 0.0}},
        geometry_ids=["g_room"],
    )
    e_chair = Entity(
        id="chair-1",
        name="Office Chair",
        type=EntityType.STRUCTURE,
        transform={"position": {"x": 2.0, "y": 1.0, "z": 0.5}},
        geometry_ids=["g_chair"],
        relationships=[Relationship(kind=RelationshipKind.PART_OF, target_id="room-1")],
    )
    world.entities["room-1"] = e_room
    world.entities["chair-1"] = e_chair

    gltf = export_to_gltf(world)
    assert len(gltf["nodes"]) == 2

    # Room is root in scene
    room_idx = [i for i, n in enumerate(gltf["nodes"]) if n["name"] == "Conference Room"][0]
    chair_idx = [i for i, n in enumerate(gltf["nodes"]) if n["name"] == "Office Chair"][0]

    assert gltf["scenes"][0]["nodes"] == [room_idx]
    assert chair_idx in gltf["nodes"][room_idx]["children"]


def _parent_child_world(parent_transform: dict) -> WorldIR:
    world = WorldIR()
    for gid in ("g_parent", "g_child"):
        world.geometries[gid] = Geometry(id=gid, type=GeometryType.BOX)
    world.entities["p"] = Entity(id="p", name="Parent", type=EntityType.ROOM, transform=parent_transform,
                                 geometry_ids=["g_parent"])
    world.entities["c"] = Entity(
        id="c", name="Child", type=EntityType.STRUCTURE, transform={"position": {"x": 12.0, "y": 2.0, "z": 1.0}},
        geometry_ids=["g_child"], relationships=[Relationship(kind=RelationshipKind.PART_OF, target_id="p")])
    return world


def test_gltf_nesting_under_a_moved_scaled_parent_does_not_move_the_child():
    """glTF reads a child's TRS relative to its parent, the exporter writes world TRS: the child is re-expressed in the
    parent's frame, so its composed world placement is still (12, 2, 1) at unit scale."""
    from tests.gltf_validation import node_world_trs

    gltf = export_to_gltf(_parent_child_world(
        {"position": {"x": 10.0, "y": 0.0, "z": 0.0}, "scale": {"x": 2.0, "y": 2.0, "z": 2.0}}))
    child_idx = [i for i, n in enumerate(gltf["nodes"]) if n["name"] == "Child"][0]
    parent_idx = [i for i, n in enumerate(gltf["nodes"]) if n["name"] == "Parent"][0]
    assert child_idx in gltf["nodes"][parent_idx]["children"]
    t, s = node_world_trs(gltf, child_idx)
    assert all(abs(a - b) < 1e-9 for a, b in zip(t, [12.0, 2.0, 1.0]))
    assert all(abs(a - 1.0) < 1e-9 for a in s)


def test_gltf_child_of_a_rotated_parent_stays_at_the_root_and_names_its_parent():
    """A parent frame that cannot express the child exactly (rotated) never silently moves it."""
    gltf = export_to_gltf(_parent_child_world(
        {"position": {"x": 10.0, "y": 0.0, "z": 0.0}, "rotation": {"x": 0.0, "y": 0.0, "z": 0.70710678, "w": 0.70710678}}))
    child_idx = [i for i, n in enumerate(gltf["nodes"]) if n["name"] == "Child"][0]
    assert child_idx in gltf["scenes"][0]["nodes"]
    assert not any("children" in n for n in gltf["nodes"])
    assert gltf["nodes"][child_idx]["translation"] == [12.0, 2.0, 1.0]
    assert gltf["nodes"][child_idx]["extras"]["parent_entity_id"] == "p"


def test_gltf_material_preservation():
    """Entities with assigned materials export PBR metallic roughness materials."""
    world = WorldIR()
    geom = Geometry(id="g_wood", type=GeometryType.BOX)
    world.geometries["g_wood"] = geom

    mat = Material(
        id="mat_wood",
        name="Oak Wood",
        color_rgb=[180, 120, 60],
        properties={"metallic": 0.05, "roughness": 0.65},
    )
    world.materials["mat_wood"] = mat

    entity = Entity(
        id="e_desk",
        name="Wooden Desk",
        type=EntityType.STRUCTURE,
        transform={"position": {"x": 1.0, "y": 1.0, "z": 0.0}},
        geometry_ids=["g_wood"],
        custom_properties={"material_id": "mat_wood"},
    )
    world.entities["e_desk"] = entity

    gltf = export_to_gltf(world)
    assert "materials" in gltf
    assert len(gltf["materials"]) == 1
    m = gltf["materials"][0]
    assert m["name"] == "Oak Wood"
    pbr = m["pbrMetallicRoughness"]
    assert len(pbr["baseColorFactor"]) == 4
    # RGB normalized from 0..255
    assert abs(pbr["baseColorFactor"][0] - 180 / 255.0) < 1e-3
    assert pbr["metallicFactor"] == 0.05
    assert pbr["roughnessFactor"] == 0.65


def test_glb_export_binary_container():
    """export_to_glb produces valid binary container with magic, version, and chunks."""
    world = _build_world()
    glb_bytes = export_to_glb(world)

    assert len(glb_bytes) >= 20
    magic, version, total_len = struct.unpack("<4sII", glb_bytes[:12])
    assert magic == b"glTF"
    assert version == 2
    assert total_len == len(glb_bytes)

    # Chunk 0 (JSON)
    json_len, chunk0_type = struct.unpack("<II", glb_bytes[12:20])
    assert chunk0_type == 0x4E4F534A
    json_data = glb_bytes[20:20 + json_len].decode("utf-8").strip()
    parsed_json = json.loads(json_data)
    assert "asset" in parsed_json

    # Chunk 1 (BIN)
    chunk1_offset = 20 + json_len
    bin_len, chunk1_type = struct.unpack("<II", glb_bytes[chunk1_offset:chunk1_offset + 8])
    assert chunk1_type == 0x004E4942
    assert chunk1_offset + 8 + bin_len == total_len


def test_gltf_lighting_extension_exported():
    """Captured/estimated lighting from world.environment.lighting is exported as KHR_lights_punctual."""
    world = WorldIR()
    geom = Geometry(id="g_box", type=GeometryType.BOX)
    world.geometries["g_box"] = geom
    entity = Entity(
        id="e_box",
        name="Box",
        type=EntityType.STRUCTURE,
        transform={"position": {"x": 0.0, "y": 0.0, "z": 0.0}},
        geometry_ids=["g_box"],
    )
    world.entities["e_box"] = entity

    world.environment = {
        "lighting": {
            "ambient_irradiance_rgb": [0.2, 0.3, 0.4],
            "dominant_light_direction": [1.0, 0.0, 0.0],
            "directional_intensity_rgb": [0.8, 0.6, 0.4],
        }
    }

    gltf = export_to_gltf(world)
    assert "extensions_used" in gltf
    assert "KHR_lights_punctual" in gltf["extensions_used"]
    assert "extensions_required" in gltf
    assert "KHR_lights_punctual" in gltf["extensions_required"]

    ext = gltf["extensions"]["KHR_lights_punctual"]
    assert "lights" in ext
    lights = ext["lights"]
    assert len(lights) == 2

    # Directional light from dominant_light_direction + directional_intensity_rgb
    dl = next(l for l in lights if l["name"] == "captured_dominant_light")
    assert dl["type"] == "directional"
    assert dl["directional"]["color"] == [0.8, 0.6, 0.4]
    assert abs(dl["directional"]["intensity"] - 0.6) < 1e-6
    assert dl["direction"] == [1.0, 0.0, 0.0]

    # Ambient light (carried as directional with extras noting it is ambient)
    al = next(l for l in lights if l["name"] == "captured_ambient_light")
    assert al["type"] == "directional"
    assert al["directional"]["color"] == [0.2, 0.3, 0.4]
    assert al["extras"]["kind"] == "ambient_irradiance"
