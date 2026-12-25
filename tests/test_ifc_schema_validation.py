"""Both IFC exporters must write files that pass IFC schema validation, EXPRESS rules included."""

from __future__ import annotations

import pytest

ifcopenshell = pytest.importorskip("ifcopenshell")

import numpy as np
from ifcopenshell import validate
from ifcopenshell.util.element import get_psets
from ifcopenshell.util.placement import get_local_placement

from engine.pipeline.mep_topology import detect_mep_elements_from_world, export_mep_to_ifc4x3
from exporters.ifc_bridge import export_world_to_ifc
from tests.test_mep_topology import _build_test_world
from world_ir.schema_v1 import (
    Entity,
    EntityType,
    Geometry,
    GeometryType,
    Relationship,
    RelationshipKind,
    Vector3,
)
from world_ir.world_v1 import WorldIR


def _schema_errors(model) -> list[str]:
    log = validate.json_logger()
    validate.validate(model, log, express_rules=True)
    return [f"{s.get('attribute')} | {str(s.get('instance'))[:90]}" for s in log.statements]


def _every_class_world() -> WorldIR:
    """One of everything the architectural exporter treats differently."""
    world = WorldIR(id="every-class")

    def add(entity_id, entity_type, low, high, **props):
        world.geometries[f"g-{entity_id}"] = Geometry(
            id=f"g-{entity_id}", type=GeometryType.BOX, bounds_min=Vector3(*low), bounds_max=Vector3(*high))
        world.entities[entity_id] = Entity(
            id=entity_id, name=entity_id, type=entity_type, geometry_ids=[f"g-{entity_id}"], custom_properties=props)
        return world.entities[entity_id]

    for storey_id, z in (("storey-0", 0.0), ("storey-1", 3.0)):
        world.entities[storey_id] = Entity(
            id=storey_id, name=storey_id, type=EntityType.STOREY, custom_properties={"elevation_m": z})
    slab = {"start_xyz_m": [0, 0, 0], "direction": [1, 0, 0], "up": [0, 0, 1], "openings": [
        {"entity_id": "door-1", "offset_m": 0.5, "sill_m": 0.0, "width_m": 0.9, "height_m": 2.1},
        {"offset_m": 4.0, "sill_m": 0.9, "width_m": 1.0, "height_m": 1.0}]}
    add("wall-1", EntityType.WALL, (0, 0, 0), (6, 0.2, 2.5), wall_slab=slab)
    in_wall = {"wall_id": "wall-1"}
    add("door-1", EntityType.DOOR, (0.5, 0.07, 0), (1.4, 0.13, 2.1), in_wall=in_wall)
    add("window-1", EntityType.WINDOW, (2, 0.06, 0.9), (3.5, 0.14, 2.1), in_wall=in_wall)
    add("opening-1", EntityType.OPENING, (5.2, 0, 0.5), (5.6, 0.2, 1.5), in_wall=in_wall)
    add("opening-lost", EntityType.OPENING, (20, 20, 0), (21, 20.2, 2))
    add("floor-1", EntityType.FLOOR, (0, 0, -0.1), (6, 4, 0))
    add("roof-1", EntityType.ROOF, (0, 0, 5.5), (6, 4, 5.8))
    add("column-1", EntityType.COLUMN, (1, 1, 0), (1.2, 1.2, 2.5))
    add("beam-1", EntityType.BEAM, (1, 1, 2.3), (4, 1.2, 2.5))
    add("stairs-1", EntityType.STAIRS, (4, 2, 0), (5, 4, 3))
    add("room-1", EntityType.ROOM, (0, 0.2, 0), (6, 4, 2.5))
    add("sofa-1", EntityType.FURNITURE, (2, 2, 0), (3, 3, 0.8))
    add("leg-1", EntityType.FURNITURE, (2, 2, 0), (2.1, 2.1, 0.1)).relationships.append(
        Relationship(kind=RelationshipKind.PART_OF, target_id="sofa-1"))
    for entity_id, entity_class in (("socket-1", "electrical.socket"), ("switch-1", "electrical.switch"),
                                    ("light-1", "electrical.light"), ("sink-1", "plumbing.sink")):
        add(entity_id, EntityType.STRUCTURE, (1, 0.2, 1), (1.1, 0.25, 1.1), entity_class=entity_class)
    add("board-1", "electrical/distribution_board", (0.2, 0.2, 1), (0.6, 0.3, 1.6))
    add("thing-1", EntityType.STRUCTURE, (3, 3, 0), (3.2, 3.2, 0.2))
    return world


@pytest.mark.parametrize("schema", ["IFC4", "IFC2X3"])
def test_architectural_export_passes_schema_validation(tmp_path, schema):
    out = tmp_path / "world.ifc"

    report = export_world_to_ifc(_every_class_world(), out, schema=schema)
    model = ifcopenshell.open(str(out))

    assert _schema_errors(model) == []
    # an opening with no wall to cut cannot be written; say so instead
    assert report["skipped"]["opening-lost"] == "opening has no host wall to cut"
    assert "opening-lost" not in report["written"]
    # solids carry world coordinates, so the placements IFC requires must not move them
    assert all(np.allclose(get_local_placement(e.ObjectPlacement), np.eye(4))
               for e in model.by_type("IfcProduct") if e.ObjectPlacement)
    # classes IFC2X3 lacks keep their property sets
    psets = [name for e in model.by_type("IfcElement") if e.Name.startswith("socket-1") for name in get_psets(e)]
    assert "Pset_OutletCommon" in psets


def test_mep_export_passes_schema_validation():
    topology = detect_mep_elements_from_world(_build_test_world())

    model = ifcopenshell.file.from_string(export_mep_to_ifc4x3(topology))

    assert _schema_errors(model) == []
