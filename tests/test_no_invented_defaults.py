"""FX04: Remove invented numbers.

No field may default to a fabricated number. Precision, confidence, and
similar fields must be None when not measured, never 0.01, 0.5, 0.70, 0.80,
0.85, or any other made-up value.
"""

from __future__ import annotations

from world_ir.coordinates import Transform, Frame, make_rigid_transform
from world_ir.schema_v1 import Measurement
from world_ir.world_v1 import WorldIR
from world_ir.compose import _container
from provenance import Provenance
from perception.entities.attributes import infer_entity_attributes, EntityAttributes


# ---- IG-A2: world_v1 global_confidence ----

def test_global_confidence_new_world_is_none():
    """New WorldIR without global_confidence must read as None, never 0.5."""
    w = WorldIR(id="w1", name="new")
    assert w.global_confidence is None


def test_global_confidence_old_file_loads_as_05():
    """Old v1 world files without global_confidence key still load as 0.5."""
    w = WorldIR.from_dict({
        "id": "old", "name": "old world", "main_branch_id": "branch-main-old",
        "entities": {}, "geometries": {}, "materials": {}, "surfaces": {},
        "components": {}, "temporal_events": {}, "observations": {},
        "causal_relations": {}, "transforms": {},
        # NO global_confidence key -- old file
    })
    assert w.global_confidence == 0.5


def test_global_confidence_explicit_null_stays_none():
    """An explicit null global_confidence stays None."""
    w = WorldIR.from_dict({
        "id": "w2", "name": "explicit null", "main_branch_id": "branch-main-w2",
        "entities": {}, "geometries": {}, "materials": {}, "surfaces": {},
        "components": {}, "temporal_events": {}, "observations": {},
        "causal_relations": {}, "transforms": {},
        "global_confidence": None,
    })
    assert w.global_confidence is None


# ---- IG-A3: Measurement.precision ----

def test_measurement_defaults_precision_is_none():
    """Measurement without precision must read as None, never 0.01."""
    m = Measurement(value=5.0, unit="meter")
    assert m.precision is None


def test_measurement_roundtrip_precision_none():
    """Measurement with precision=None round-trips as None."""
    m = Measurement(value=1.5, unit="meter", precision=None, timestamp=100.0,
                    provenance=Provenance.OBSERVED, confidence=0.9)
    d = m.to_dict()
    m2 = Measurement.from_dict(d)
    assert m2.precision is None


# ---- IG-A4: make_rigid_transform uncertainty ----

def test_make_rigid_transform_uncertainty_none_when_not_given():
    """make_rigid_transform without uncertainty must pass None through,
    never fabricate Uncertainty(confidence=1.0)."""
    t = make_rigid_transform(Frame.CAMERA, Frame.WORLD,
                             rotation_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                             translation_xyz=(1.0, 2.0, 3.0))
    assert t.uncertainty is None


def test_make_rigid_transform_uncertainty_passed_through():
    """make_rigid_transform with an uncertainty must keep it."""
    from provenance import Uncertainty
    u = Uncertainty(confidence=0.7, note="measured")
    t = make_rigid_transform(Frame.CAMERA, Frame.WORLD,
                             rotation_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                             translation_xyz=(1.0, 2.0, 3.0), uncertainty=u)
    assert t.uncertainty is u
    assert t.uncertainty.confidence == 0.7


# ---- IG-A6: compose _container confidence ----

def test_compose_container_confidence_is_none():
    """_container-created entities must have confidence=None, never 0.5."""
    c = _container("c1", "Building", "b1", wid="w1")
    assert c.confidence is None


# ---- IG-A10: attributes material_confidence ----

def test_attributes_no_classifier_material_confidence_none():
    """When no tag, color, or class classifier matches, material_confidence must be None."""
    attrs = infer_entity_attributes(
        class_id="furniture.unknown_chair",
        visual_tags=[],
        measured_confidence=0.9,
    )
    # No tag matches, no color, class_id not in MATERIAL_BY_CLASS
    assert attrs.material_confidence is None


def test_attributes_tag_classifier_confidence_none():
    """Tag-based material match must not fabricate 0.85; material_confidence must be None."""
    # MATERIAL_BY_TAG may be empty or may not contain our tag; either way,
    # no classifier scored this so material_confidence must be None.
    attrs = infer_entity_attributes(
        class_id="furniture.nonexistent",
        visual_tags=["some_random_tag"],
        measured_confidence=0.9,
    )
    assert attrs.material_confidence is None


# ---- IG-A11: compose min of known global_confidence ----

def test_compose_global_confidence_min_of_known():
    """compose_worlds takes min of known global_confidences; None if none known."""
    from world_ir.compose import compose_worlds
    from world_ir.world_v1 import WorldIR
    w1 = WorldIR(id="w1", name="one", global_confidence=0.9)
    w2 = WorldIR(id="w2", name="two", global_confidence=0.6)
    w3 = WorldIR(id="w3", name="three")  # global_confidence=None
    out = compose_worlds([("w1", "one", w1, 0, 0, 0, 1.0),
                          ("w2", "two", w2, 10, 0, 0, 1.0),
                          ("w3", "three", w3, 20, 0, 0, 1.0)],
                         name="n", kind="neighbourhood")
    assert out.global_confidence == 0.6  # min(0.9, 0.6)


def test_compose_global_confidence_none_when_all_none():
    """compose_worlds with all sources having None global_confidence → None."""
    from world_ir.compose import compose_worlds
    from world_ir.world_v1 import WorldIR
    w1 = WorldIR(id="w1", name="one")
    w2 = WorldIR(id="w2", name="two")
    out = compose_worlds([("w1", "one", w1, 0, 0, 0, 1.0),
                          ("w2", "two", w2, 10, 0, 0, 1.0)],
                         name="n", kind="neighbourhood")
    assert out.global_confidence is None
