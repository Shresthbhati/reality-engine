"""A dense or fused cloud must have an owner, or every job that makes one is graded partial."""

from engine.pipeline.vertical_slice import _own_point_clouds
from world_ir import Geometry, GeometryType, WorldIR
from world_ir.validation import validate_world_ir


def test_an_unowned_cloud_gets_one_owner_entity():
    world = WorldIR()
    world.geometries["geom-dense"] = Geometry(id="geom-dense", type=GeometryType.POINTCLOUD)
    _own_point_clouds(world)
    _own_point_clouds(world)
    assert world.entities["entity-point-clouds"].geometry_ids == ["geom-dense"]
    assert not [i for i in validate_world_ir(world).warnings if i.code == "geometry_orphan"]
