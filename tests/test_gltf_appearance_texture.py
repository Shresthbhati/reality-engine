"""TX05: the exported model carries the photo atlas referenced by custom_properties["appearance"]["texture"]."""

import base64
import io
import struct

import pytest
from PIL import Image

from exporters.gltf.exporter import export_to_glb, export_to_gltf, export_to_gltf_with_report
from tests.gltf_validation import parse_glb, validate_glb
from world_ir.artifact_store import MemoryArtifactStore
from world_ir.geometry_data import MeshData
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType, Material
from world_ir.world_v1 import WorldIR


def _png(mode="RGBA"):
    buf = io.BytesIO()
    Image.new(mode, (4, 2), (200, 30, 30, 255)).save(buf, format="PNG")
    return buf.getvalue()


def _appearance(uri, x0=1.0, u_range=(0.0, 2.0)):
    """A 2 m x 2.5 m wall in the y=0 plane starting at x0; top-left of its atlas is (x0, 0, 2.5)."""
    return {"color_rgb": [200, 30, 30], "color_state": "measured_approximate",
            "texture": {"uri": uri, "frame": {"origin": [x0, 0.0, 0.0], "u_axis": [1.0, 0.0, 0.0],
                                              "v_axis": [0.0, 0.0, 1.0], "u_range_m": list(u_range),
                                              "v_range_m": [0.0, 2.5]}}}


def _add_wall(world, store, eid, appearance=None, x0=1.0, mesh=True, **kwargs):
    geom = Geometry(id=f"g-{eid}", type=GeometryType.BOX)
    if mesh:
        verts = ((x0, 0.0, 2.5), (x0 + 2, 0.0, 2.5), (x0 + 2, 0.0, 0.0), (x0, 0.0, 0.0))  # TL, TR, BR, BL
        geom.type = GeometryType.MESH
        geom.data_uri, geom.data_hash = store.put(MeshData(vertices=verts, faces=((0, 1, 2), (0, 2, 3))).to_bytes())
    world.geometries[geom.id] = geom
    cp = {"appearance": appearance} if appearance is not None else {}
    world.entities[eid] = Entity(id=eid, name=eid, type=EntityType.WALL, geometry_ids=[geom.id], custom_properties=cp,
                                 transform={"position": {"x": x0 + 1, "y": 0.0, "z": 1.25}}, **kwargs)


def _node(gltf, name):
    return next(n for n in gltf["nodes"] if n["name"] == name)


def _prim(gltf, name):
    return gltf["meshes"][_node(gltf, name)["mesh"]]["primitives"][0]


def _material(gltf, name):
    return gltf["materials"][_prim(gltf, name)["material"]]


def _uvs(gltf, binary, name):
    acc = gltf["accessors"][_prim(gltf, name)["attributes"]["TEXCOORD_0"]]
    off = gltf["bufferViews"][acc["bufferView"]]["byteOffset"]
    flat = struct.unpack(f"<{acc['count'] * 2}f", binary[off:off + acc["count"] * 8])
    return list(zip(flat[::2], flat[1::2]))


def test_one_wall_carries_its_photo_upright():
    store, world, png = MemoryArtifactStore(), WorldIR(), _png()
    uri, _ = store.put(png)
    _add_wall(world, store, "w", _appearance(uri))
    glb = export_to_glb(world, store)
    validate_glb(glb)
    gltf, binary = parse_glb(glb)

    assert len(gltf["images"]) == 1 and gltf["images"][0]["mimeType"] == "image/png"
    view = gltf["bufferViews"][gltf["images"][0]["bufferView"]]
    assert binary[view["byteOffset"]:view["byteOffset"] + view["byteLength"]] == png
    material = _material(gltf, "w")
    assert material["alphaMode"] == "MASK"
    assert material["pbrMetallicRoughness"]["baseColorFactor"] == [1.0, 1.0, 1.0, 1.0]  # no tint on the photo
    texture = gltf["textures"][material["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
    sampler = gltf["samplers"][texture["sampler"]]
    assert (sampler["wrapS"], sampler["wrapT"]) == (33071, 33071)  # an atlas must not wrap around
    # glTF UV (0,0) is the image's top-left texel; atlas row 0 is the top of the wall. Computed from WORLD positions
    # (the stored vertices are relative to the node, which sits at the wall's centre).
    assert _uvs(gltf, binary, "w") == [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]


def test_two_walls_share_one_image():
    store, world = MemoryArtifactStore(), WorldIR()
    uri, _ = store.put(_png())
    _add_wall(world, store, "a", _appearance(uri))
    _add_wall(world, store, "b", _appearance(uri, x0=5.0), x0=5.0)
    gltf, binary = parse_glb(export_to_glb(world, store))

    assert len(gltf["images"]) == 1 and len(gltf["textures"]) == 1
    assert _material(gltf, "a") == _material(gltf, "b")
    assert _uvs(gltf, binary, "a") == _uvs(gltf, binary, "b")


@pytest.mark.parametrize("appearance", [None, {"color_rgb": None, "color_state": "not_measured", "texture": None}])
def test_unphotographed_wall_says_not_measured(appearance):
    store, world = MemoryArtifactStore(), WorldIR()
    _add_wall(world, store, "w", appearance)
    gltf = export_to_gltf(world, store)

    assert "images" not in gltf and "textures" not in gltf
    assert _material(gltf, "w")["name"] == "surface_wall"
    assert _node(gltf, "w")["extras"]["color_state"] == "not_measured"


@pytest.mark.parametrize("case", ["missing", "corrupt", "truncated", "bad_uri", "zero_range", "no_frame", "no_mesh"])
def test_unusable_photo_keeps_the_flat_colour_and_warns(case):
    store, world = MemoryArtifactStore(), WorldIR()
    data = {"corrupt": b"not a png", "truncated": _png()[:40]}.get(case, _png())
    uri, _ = store.put(data)
    if case == "missing":
        uri = "artifact://" + "0" * 64
    if case == "bad_uri":
        uri = "artifact://../../secret"
    app = _appearance(uri, u_range=(1.0, 1.0) if case == "zero_range" else (0.0, 2.0))
    if case == "no_frame":
        del app["texture"]["frame"]
    _add_wall(world, store, "w", app, mesh=case != "no_mesh")
    gltf, report = export_to_gltf_with_report(world, store)

    assert report.entities_exported == ("w",)
    assert "images" not in gltf
    assert "TEXCOORD_0" not in _prim(gltf, "w")["attributes"]
    assert _material(gltf, "w")["name"] == "Material_w"
    assert len(report.warnings) == 1 and report.warnings[0].startswith("w: ")
    assert report.to_dict()["warnings"] == list(report.warnings)


def test_authored_material_wins_and_keeps_its_own_sampler():
    store, world = MemoryArtifactStore(), WorldIR()
    uri, _ = store.put(_png())
    brick = base64.b64encode(_png("RGB")).decode()
    world.materials["m"] = Material(id="m", name="brick", color_rgb=[0.5, 0.2, 0.1],
                                    properties={"texture_base64": brick})
    _add_wall(world, store, "photo", _appearance(uri))  # first, so its sampler is created first
    _add_wall(world, store, "authored", _appearance(uri, x0=5.0), x0=5.0, material_ids=["m"])
    gltf, report = export_to_gltf_with_report(world, store)

    material = _material(gltf, "authored")
    assert material["name"] == "brick" and "alphaMode" not in material
    texture = gltf["textures"][material["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
    assert gltf["samplers"][texture["sampler"]]["wrapS"] == 10497
    assert "TEXCOORD_0" not in _prim(gltf, "authored")["attributes"]  # atlas UVs belong to the atlas only
    assert report.warnings == ()
