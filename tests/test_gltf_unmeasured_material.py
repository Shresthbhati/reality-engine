"""glTF roughness/metallic nobody measured are named in the material's extras; the values themselves are unchanged."""

from exporters.gltf.exporter import export_to_gltf
from provenance import Provenance
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType, Vector3
from world_ir.world_v1 import WorldIR


def test_fallback_materials_are_marked_unmeasured():
    world = WorldIR()
    world.geometries["g"] = Geometry(id="g", type=GeometryType.BOX, bounds_min=Vector3(0, 0, 0),
                                     bounds_max=Vector3(1, 1, 1), provenance=Provenance.OBSERVED)
    for eid, kind, props in (("wall", EntityType.WALL, {}),
                             ("sofa", EntityType.FURNITURE, {"appearance": {"color_rgb": [1, 0, 0]}})):
        world.entities[eid] = Entity(id=eid, type=kind, geometry_ids=["g"], provenance=Provenance.OBSERVED,
                                     custom_properties=props)
    materials = export_to_gltf(world)["materials"]
    assert len(materials) == 2
    for m in materials:
        assert m["extras"] == {"unmeasured": ["metallicFactor", "roughnessFactor"]}
        assert m["pbrMetallicRoughness"]["metallicFactor"] == 0.0
