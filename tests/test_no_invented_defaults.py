"""FX04 - invented numbers (docs/integrity/INTEGRITY_GAP_REGISTER.md).

One test per register row: a field that has no measured value must be None
(unknown), never a plausible-looking constant. Each assertion is the row's
own assertion, written before the default was changed.
"""

from __future__ import annotations

from world_ir.schema_v1 import Measurement


def test_measurement_precision_is_unknown_when_not_measured():
    """IG-A3: Measurement.precision defaulted to 0.01 -- a manufactured precision."""
    assert Measurement(value=1, unit="meter").precision is None


def test_world_confidence_is_unknown_for_new_worlds_and_legacy_files_keep_loading():
    """IG-A2: a new world has no measured global confidence; a file written before the field
    existed still loads as 0.5 (legacy contract, not a measurement)."""
    from world_ir.world_v1 import WorldIR

    assert WorldIR().global_confidence is None
    legacy = WorldIR().to_dict()
    legacy.pop("global_confidence")
    assert WorldIR.from_dict(legacy).global_confidence == 0.5
    # An explicit null written by a new world stays unknown on reload.
    assert WorldIR.from_dict(WorldIR().to_dict()).global_confidence is None


def test_optical_color_material_has_no_confidence():
    """IG-A10: the colour-derived material got 0.50 -- no material classifier scored it."""
    from perception.entities.attributes import infer_entity_attributes

    attr = infer_entity_attributes(class_id="furniture.table", color_rgb=(140.0, 90.0, 45.0))
    assert attr.material_label == "wood"
    assert attr.material_confidence is None


def test_composed_containers_and_links_have_no_confidence():
    """IG-A6: compose gave its organisational containers and links 0.5 -- nothing measured them."""
    from tests.test_compose_worlds import y_room
    from world_ir.compose import compose_worlds

    out = compose_worlds([("wA", "A", y_room(), 0.0, 0.0, 0.0, 1.0)], name="H", kind="house")
    made = [e for e in out.entities.values() if e.custom_properties.get("composed_by") == "compose"]
    assert made and all(e.confidence is None for e in made)
    links = [r for e in out.entities.values() for r in e.relationships if (r.metadata or {}).get("derived_from") == "compose"]
    assert links and all(r.confidence is None for r in links)


def test_room_box_from_the_semantics_pass_has_no_confidence():
    """IG-A8: the room's bounding box was given 0.5 -- no support score exists for it."""
    from perception.architecture.scene import assemble_interior_scene
    from tests.test_room_semantics import build_points, result_of

    world = assemble_interior_scene(result_of(build_points()), up=(0, 0, 1)).world
    room = next(e for e in world.entities.values() if e.type.value == "room")
    assert world.geometries[room.geometry_ids[0]].confidence is None


def test_composed_world_confidence_is_the_minimum_of_the_known_values():
    """IG-A11: compose took min() over every source, so an unmeasured one either broke it or counted as 0.5."""
    from tests.test_compose_worlds import y_room
    from world_ir.compose import compose_worlds

    known, unknown = y_room(), y_room()
    known.global_confidence, unknown.global_confidence = 0.7, None
    two = compose_worlds([("wA", "A", known, 0.0, 0.0, 0.0, 1.0), ("wB", "B", unknown, 20.0, 0.0, 0.0, 1.0)],
                         name="N", kind="neighbourhood")
    assert two.global_confidence == 0.7
    assert compose_worlds([("wB", "B", unknown, 0.0, 0.0, 0.0, 1.0)], name="H", kind="house").global_confidence is None
