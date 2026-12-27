"""FX04 - invented numbers (docs/integrity/INTEGRITY_GAP_REGISTER.md).

One test per register row: a field that has no measured value must be None
(unknown), never a plausible-looking constant. Each assertion is the row's
own assertion, written before the default was changed.
"""

from __future__ import annotations

import pytest

from tests.test_assistant_tools import _head, _shell_world, client  # noqa: F401  (client is a fixture)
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


@pytest.mark.parametrize("op, body", [
    ("reclassify", {"entity_id": "wall-n", "new_class": "column"}),
    ("split", {"entity_id": "wall-n"}),
    ("merge", {"primary_entity_id": "wall-n", "secondary_entity_ids": ["floor"]}),
])
def test_a_correction_without_a_note_is_saved_with_no_note(client, op, body):
    """CT05: the route forwards note=None, which crashed on .strip() -- a 500, and the correction was lost."""
    wid = _shell_world(client)
    head = _head(client, wid)
    res = client.post(f"/api/worlds/{wid}/corrections/{op}", json={**body, "parent_version_id": head})
    assert res.status_code == 200, res.text
    assert _head(client, wid) != head
    assert client.get(f"/api/worlds/{wid}/worldir").json()["metadata"]["user_decisions"][-1]["note"] is None


@pytest.mark.parametrize("note, expected_note, expected_basis", [
    (None, None, "user-entered"),
    ("", None, "user-entered"),
    ("   ", None, "user-entered"),
    ("measured", "measured", "user-entered (measured)"),
])
def test_make_correction_handles_null_and_blank_notes(note, expected_note, expected_basis):
    """CT05: make_correction accepts None/blank notes without AttributeError or storing empty strings."""
    from world_ir.corrections import make_correction
    from world_ir.schema_v1 import Entity, EntityType
    from world_ir.world_v1 import WorldIR

    world = WorldIR(metadata={"scale": {"state": "metric", "meters_per_unit": 1.0}})
    world.entities["wall-1"] = Entity(id="wall-1", type=EntityType.WALL, name="Wall 1")
    rec = make_correction(world, "wall-1", "length_m", 4.2, note=note)
    assert rec["note"] == expected_note
    assert rec["dimension"]["basis"] == expected_basis
    assert rec["dimension"]["state"] == "VERIFIED"


def test_transform_with_no_stated_confidence_is_unknown():
    """IG-A4: an unstated transform confidence is None, and stays None through reload, inversion and chaining."""
    from provenance import Uncertainty
    from world_ir.coordinates import Frame, Transform, make_rigid_transform
    from world_ir.frame_graph import compose_uncertainties

    unknown = make_rigid_transform(Frame.CAMERA, Frame.SESSION_LOCAL)
    assert unknown.uncertainty.confidence is None
    assert Transform(Frame.CAMERA, Frame.SESSION_LOCAL).uncertainty.confidence is None
    assert unknown.inverse().uncertainty.confidence is None
    assert Transform.from_dict(unknown.to_dict()).uncertainty.confidence is None
    bare = unknown.to_dict()
    del bare["uncertainty"]
    assert Transform.from_dict(bare).uncertainty.confidence is None

    # one unknown leg makes the whole chain unknown, never as certain as the known leg
    known = make_rigid_transform(Frame.SESSION_LOCAL, Frame.WORLD, uncertainty=Uncertainty(confidence=0.9))
    assert unknown.then(known).uncertainty.confidence is None
    assert Transform.identity(Frame.CAMERA).then(unknown).uncertainty.confidence is None
    assert compose_uncertainties(unknown.uncertainty, known.uncertainty).confidence is None
    assert compose_uncertainties(known.uncertainty, unknown.uncertainty).confidence is None
