"""A room is not a rectangle: columns take floor and volume, beams and bulkheads take volume."""

import json
from types import SimpleNamespace

import pytest

from perception.architecture.room_solids import add_projection, apply_room_net_measures
from provenance import Provenance
from world_ir import Entity, EntityType, WorldIR
from world_ir.artifact_store import FileArtifactStore

ROOM = [[0, 0], [4.5, 0], [4.5, 3], [0, 3]]
COLUMN = [[2.0, 0], [2.45, 0], [2.45, 0.25], [2.0, 0.25]]      # 0.45 x 0.25 m on the 4.5 m wall
BEAM = [[0, 1.0], [4.5, 1.0], [4.5, 1.3], [0, 1.3]]            # 0.3 m wide, hangs 0.25 m
BASIS = {"e1": [1, 0, 0], "e2": [0, 1, 0], "up": [0, 0, 1]}


def _world(poly=ROOM, height=2.7):
    world = WorldIR(id="w")
    room = Entity(id="room-1", type=EntityType.ROOM, name="Room", provenance=Provenance.INFERRED, confidence=0.8)
    room.custom_properties.update({"footprint_polygon_m": poly, "footprint_basis": BASIS, "floor_height_m": 0.0})
    if height is not None:
        room.custom_properties["ceiling_height_max_m"] = height
    world.entities[room.id] = room
    return world


def _cp(world):
    return world.entities["room-1"].custom_properties


def test_column_on_a_4_5m_wall_takes_floor_area_and_volume():
    world = _world()
    add_projection(world, "room-1", "column", COLUMN, 0.0, 2.7)
    apply_room_net_measures(world, "room-1")
    cp = _cp(world)
    assert cp["net_floor_area_m2"] == pytest.approx(13.5 - 0.1125, abs=1e-4)
    assert cp["gross_volume_m3"] == pytest.approx(13.5 * 2.7)
    assert cp["net_volume_m3"] == pytest.approx((13.5 - 0.1125) * 2.7, abs=1e-4)


def test_footprint_already_notched_around_the_column_is_not_deducted_twice():
    notched = [[0, 0], [2.0, 0], [2.0, 0.25], [2.45, 0.25], [2.45, 0], [4.5, 0], [4.5, 3], [0, 3]]
    world = _world(notched)
    add_projection(world, "room-1", "column", COLUMN, 0.0, 2.7)
    apply_room_net_measures(world, "room-1")
    assert _cp(world)["net_floor_area_m2"] == pytest.approx(13.3875, abs=1e-4)
    assert _cp(world)["net_volume_m3"] == pytest.approx(13.3875 * 2.7, abs=1e-4)


def test_ceiling_beam_takes_volume_not_floor_area_and_overlap_counts_once():
    world = _world()
    beam = add_projection(world, "room-1", "beam", BEAM, 2.45, 2.7)
    apply_room_net_measures(world, "room-1")
    assert beam.type == EntityType.BEAM and beam.custom_properties["structural"] == "unknown"
    assert _cp(world)["net_floor_area_m2"] == pytest.approx(13.5)
    assert _cp(world)["net_volume_m3"] == pytest.approx(13.5 * 2.7 - 4.5 * 0.3 * 0.25, abs=1e-4)

    add_projection(world, "room-1", "column", [[2, 1.0], [2.3, 1.0], [2.3, 1.3], [2, 1.3]], 0.0, 2.7)
    apply_room_net_measures(world, "room-1")
    assert _cp(world)["net_volume_m3"] == pytest.approx(13.5 * 2.7 - 0.3375 - 0.09 * 2.45, abs=1e-4)


def test_unknown_stays_unknown():
    world = _world(height=None)
    apply_room_net_measures(world, "room-1")
    assert _cp(world)["net_floor_area_m2"] == pytest.approx(13.5)
    assert "net_volume_m3" not in _cp(world) and "gross_volume_m3" not in _cp(world)

    world = _world()
    add_projection(world, "room-1", "beam", BEAM, None, 2.7)      # depth never observed
    apply_room_net_measures(world, "room-1")
    assert "net_volume_m3" not in _cp(world) and _cp(world)["net_floor_area_m2"] == pytest.approx(13.5)

    world = _world()
    add_projection(world, "room-1", "column", None, 0.0, 2.7)     # seen, footprint never measured
    apply_room_net_measures(world, "room-1")
    assert "net_volume_m3" not in _cp(world) and "net_floor_area_m2" not in _cp(world)
    assert _cp(world)["net_measures_unknown"]


def test_lowered_ceiling_layer_becomes_a_bulkhead_element_once():
    world = _world()
    _cp(world)["ceiling_layers"] = [
        {"role": "false_ceiling", "height_above_floor_m": 2.4, "polygon_m": [[0, 0], [4.5, 0], [4.5, 0.5], [0, 0.5]]},
        {"role": "structural_ceiling", "height_above_floor_m": 2.7, "polygon_m": ROOM}]
    for _ in range(2):
        apply_room_net_measures(world, "room-1")
    bulkheads = [e for e in world.entities.values() if "bulkhead" in e.semantic_labels]
    assert len(bulkheads) == 1 and bulkheads[0].custom_properties["structural"] == "unknown"
    assert _cp(world)["net_volume_m3"] == pytest.approx(13.5 * 2.7 - 4.5 * 0.5 * 0.3, abs=1e-4)


def test_layout_promotion_writes_net_measures():
    from perception.architecture.wall_slabs import promote_room_layout

    world = _world()
    add_projection(world, "room-1", "column", COLUMN, 0.0, 2.7)
    result = SimpleNamespace(points=[SimpleNamespace(position=(x, 0.0, 1.0)) for x in (0.5, 1.0, 1.5)])
    report = promote_room_layout(world, result, (0, 0, 1))
    assert not [w for w in report["warnings"] if "Error" in w]
    assert _cp(world)["net_floor_area_m2"] == pytest.approx(13.3875, abs=1e-4)


def test_column_and_beam_export_to_glb_and_ifc(tmp_path):
    ifc = pytest.importorskip("ifcopenshell")
    from exporters.gltf.exporter import export_to_glb
    from exporters.ifc_bridge import export_world_to_ifc

    world = _world()
    store = FileArtifactStore(tmp_path / "artifacts")
    add_projection(world, "room-1", "column", COLUMN, 0.0, 2.7, artifact_store=store, entity_id="col-1")
    add_projection(world, "room-1", "beam", BEAM, 2.45, 2.7, artifact_store=store, entity_id="beam-1")
    apply_room_net_measures(world, "room-1", artifact_store=store)

    glb = export_to_glb(world, store)
    doc = json.loads(glb[20:20 + int.from_bytes(glb[12:16], "little")])
    names = json.dumps(doc["nodes"])
    assert "column 1" in names and "beam 1" in names     # one mesh node each

    path = tmp_path / "w.ifc"
    export_world_to_ifc(world, path)
    model = ifc.open(str(path))
    assert len(model.by_type("IfcColumn")) == 1 and len(model.by_type("IfcBeam")) == 1
