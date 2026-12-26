"""Lane L9: material class per surface from segmentation labels. The label maps here are hand-made; no model runs."""

import numpy as np

from engine.math import Quat, Vec3
from exporters.gltf.exporter import export_to_gltf
from perception.materials.material_hypotheses import hypothesize_materials
from perception.materials.segment_material import attach_surface_material, label_surface
from perception.materials.surface_appearance import PlanarSurface, SurfaceView
from world_ir.camera import CameraExtrinsics, CameraIntrinsics, PinholeCamera
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType
from world_ir.world_v1 import WorldIR


def _view(view_id="a"):
    cam = PinholeCamera(CameraIntrinsics(fx=100, fy=100, cx=50, cy=50, width=100, height=100),
                        CameraExtrinsics(Vec3(0, 0, 0), Quat(1, 0, 0, 0)))
    return SurfaceView(view_id, cam, np.zeros((100, 100, 3), np.uint8))


def _surface(x0=-0.8, x1=0.8):
    quad = np.array([[x0, -0.8, 2], [x1, -0.8, 2], [x1, 0.8, 2], [x0, 0.8, 2]], float)
    return PlanarSurface("s", quad, interior_point=(0, 0, 0), up=(0, -1, 0))


def _maps(left="grass", right="wall, brick"):
    seg = np.zeros((100, 100), int)
    seg[:, 50:] = 1
    return {"a": (seg, {0: left, 1: right})}


def test_labels_follow_the_projection():
    assert label_surface(_surface(-0.8, 0.0), [_view()], _maps())["semantic_class"] == "grass"
    right = label_surface(_surface(0.0, 0.8), [_view()], _maps())
    assert right["semantic_class"] == "wall" and right["agreement"] > 0.95 and right["views"] == ["a"]


def test_unseen_surface_has_no_label():
    assert label_surface(_surface(), [_view()], {}) is None


def test_only_a_class_that_names_a_material_becomes_one():
    wall, lawn = Entity(id="w", type=EntityType.WALL), Entity(id="g", type=EntityType.FLOOR)
    attach_surface_material(wall, {"semantic_class": "wall", "agreement": 1.0}, source="m@r", occlusion_tested=False)
    attach_surface_material(lawn, {"semantic_class": "grass", "agreement": 0.9}, source="m@r", occlusion_tested=False)
    assert wall.extra_fields["attributes"]["material"]["value"] is None
    material = lawn.extra_fields["attributes"]["material"]
    assert material["value"] == "vegetation" and material["basis"] == "predicted" and "confidence" not in material
    assert lawn.extra_fields["attributes"]["roughness"] == {"value": None, "basis": "unknown"}


def test_no_outright_winner_means_unknown_and_a_stated_material_stays():
    e = Entity(id="x", type=EntityType.WALL)
    got = attach_surface_material(e, {"semantic_class": "grass", "agreement": 0.5}, source="m", occlusion_tested=True)
    assert got["value"] is None
    e.extra_fields = {"attributes": {"material": {"value": "brick", "basis": "user_stated"}}}
    got = attach_surface_material(e, {"semantic_class": "grass", "agreement": 1.0}, source="m", occlusion_tested=True)
    assert got["value"] == "brick"


def test_glb_export_carries_the_material_and_the_unknowns():
    world = WorldIR(id="w")
    e = Entity(id="g", type=EntityType.FLOOR, transform={"position": {"x": 0, "y": 0, "z": 0}}, geometry_ids=["b"])
    world.geometries["b"] = Geometry(id="b", type=GeometryType.BOX)
    world.entities[e.id] = e
    attach_surface_material(e, {"semantic_class": "water", "agreement": 1.0}, source="m@r", occlusion_tested=False)
    world = WorldIR.from_dict(world.to_dict())                      # survives persistence
    attrs = export_to_gltf(world)["nodes"][0]["extras"]["attributes"]
    assert attrs["material"] == {"value": "water", "basis": "predicted"}
    assert attrs["roughness"] == {"basis": "unknown"}


def test_hypotheses_carry_no_default_physical_parameters():
    hyps = hypothesize_materials((150, 110, 70), "floor", spread_delta_e=3.0)
    assert hyps and all("pbr_parameters" not in h for h in hyps)


def test_photo_and_fallback_materials_mark_roughness_and_metallic_unknown():
    import io

    from PIL import Image

    from world_ir.artifact_store import MemoryArtifactStore
    from world_ir.geometry_data import MeshData

    store = MemoryArtifactStore()
    buf = io.BytesIO()
    Image.new("RGBA", (4, 2), (200, 30, 30, 255)).save(buf, format="PNG")
    uri, _ = store.put(buf.getvalue())
    world = WorldIR(id="w")
    verts = ((1.0, 0.0, 2.5), (3.0, 0.0, 2.5), (3.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    geom = Geometry(id="g-photo", type=GeometryType.MESH)
    geom.data_uri, geom.data_hash = store.put(MeshData(vertices=verts, faces=((0, 1, 2), (0, 2, 3))).to_bytes())
    world.geometries[geom.id] = geom
    appearance = {"color_rgb": [200, 30, 30], "color_state": "measured_approximate", "texture": {
        "uri": uri, "frame": {"origin": [1.0, 0.0, 0.0], "u_axis": [1.0, 0.0, 0.0], "v_axis": [0.0, 0.0, 1.0],
                           "u_range_m": [0.0, 2.0], "v_range_m": [0.0, 2.5]}}}
    world.entities["photo"] = Entity(id="photo", type=EntityType.WALL, geometry_ids=[geom.id], custom_properties={
        "appearance": appearance}, transform={"position": {"x": 2.0, "y": 0.0, "z": 1.25}})
    # a wall nobody photographed uses the neutral surface material
    box = Geometry(id="g-plain", type=GeometryType.BOX)
    world.geometries[box.id] = box
    world.entities["plain"] = Entity(id="plain", type=EntityType.WALL, geometry_ids=[box.id],
                                     transform={"position": {"x": 8.0, "y": 0.0, "z": 1.25}})
    gltf = export_to_gltf(world, store)
    mats = {m["name"]: m for m in gltf["materials"]}
    photo = next(m for name, m in mats.items() if name.startswith("photo_"))
    fallback = mats["surface_wall"]
    for mat in (photo, fallback):
        assert mat["extras"]["roughness"] == {"value": None, "basis": "unknown"}
        assert mat["extras"]["metallic"] == {"value": None, "basis": "unknown"}
