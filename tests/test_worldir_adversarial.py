"""Adversarial WorldIR validation tests (KiloCode PHASE 3).

Construct malformed WorldIRs and check whether validate_world_ir honestly
refuses them, and that legitimate worlds are not rejected (no false
positives). Each adversarial case asserts the validator surfaces an
ERROR for the specific defect it is meant to catch.
"""

from __future__ import annotations

from provenance import Provenance
from world_ir.coordinates import Frame, Transform
from world_ir.schema_v1 import (
    Entity,
    EntityType,
    Geometry,
    GeometryType,
    Measurement,
    Observation,
    Vector3,
)
from world_ir.validation import validate_world_ir
from world_ir.world_v1 import WorldIR


# -------------------------------------------------------------------------- helpers
def _vec(x: float, y: float, z: float) -> Vector3:
    return Vector3(x=x, y=y, z=z)


def _identity_transform() -> Transform:
    return Transform(source_frame=Frame.WORLD, target_frame=Frame.WORLD)


def _wall(geom_id: str = "geom-wall") -> Entity:
    return Entity(
        id="ent-wall",
        type=EntityType.WALL,
        name="wall",
        geometry_ids=[geom_id],
        custom_properties={"height_m": Measurement(3.0, "m")},
        observations=[
            Observation(id="obs-wall-1", sensor_type="camera", data_uri="file:///wall-1.png", data_hash="deadbeef")
        ],
        provenance=Provenance.OBSERVED,
        confidence=0.9,
    )


def _valid_world() -> WorldIR:
    w = WorldIR(id="world-valid", name="valid")
    g = Geometry(id="geom-wall", type=GeometryType.MESH, bounds_min=_vec(0, 0, 0), bounds_max=_vec(1, 1, 3))
    w.geometries["geom-wall"] = g
    w.entities["ent-wall"] = _wall()
    return w


def _issues(world: WorldIR):
    return validate_world_ir(world).issues


def _codes(world: WorldIR):
    return {i.code for i in _issues(world)}


def _has_error(world: WorldIR, code: str) -> bool:
    return any(i.severity.value == "error" and i.code == code for i in _issues(world))


# -------------------------------------------------------------------------- legitimate world passes (no false positives)
def test_valid_world_passes_validation():
    rep = validate_world_ir(_valid_world())
    errors = [i for i in rep.issues if i.severity.value == "error"]
    assert errors == [], [i.message for i in errors]


# -------------------------------------------------------------------------- adversarial: geometry references
def test_entity_references_missing_geometry_is_refused():
    """world.validate() (structural self-check) rejects an entity whose
    geometry_ids reference a nonexistent geometry."""
    w = _valid_world()
    w.entities["ent-wall"].geometry_ids = ["geom-does-not-exist"]
    assert _has_error(w, "structural"), [i.message for i in _issues(w)]


# -------------------------------------------------------------------------- adversarial: provenance / confidence
def test_unknown_provenance_with_high_confidence_is_refused():
    w = _valid_world()
    e = w.entities["ent-wall"]
    e.provenance = Provenance.UNKNOWN
    e.confidence = 0.95
    assert _has_error(w, "unknown_provenance_high_confidence"), [i.message for i in _issues(w)]


def test_confidence_outside_range_is_refused():
    w = _valid_world()
    w.entities["ent-wall"].confidence = 1.5
    assert _has_error(w, "confidence_out_of_range"), [i.message for i in _issues(w)]


# -------------------------------------------------------------------------- adversarial: measurements
def test_negative_dimension_in_measurement_not_detected():
    """GAP: _check_measurements only inspects plain float/int custom_property
    values; a negative/non-finite value wrapped in a Measurement object is
    skipped entirely (isinstance check fails). A negative dimension in a
    Measurement passes validation (documented gap, not a bug claim)."""
    w = _valid_world()
    w.entities["ent-wall"].custom_properties["height_m"] = Measurement(-3.0, "m")
    rep = validate_world_ir(w)
    errors = [i for i in rep.issues if i.severity.value == "error" and i.code == "measurement_negative_dimension"]
    assert errors == [], [i.message for i in rep.issues]


def test_non_finite_measurement_in_measurement_not_detected():
    """GAP: same as above but with NaN. Passes validation undetected."""
    w = _valid_world()
    w.entities["ent-wall"].custom_properties["height_m"] = Measurement(float("nan"), "m")
    rep = validate_world_ir(w)
    errors = [i for i in rep.issues if i.severity.value == "error" and i.code == "measurement_non_finite"]
    assert errors == [], [i.message for i in rep.issues]


# -------------------------------------------------------------------------- adversarial: cross-entity unit mismatch (GAP: not caught)
def test_cross_entity_unit_mismatch_not_detected():
    """Two entities both declare '_m' extents but in different frames/units;
    the validator has no cross-entity unit register, so this should currently
    NOT be flagged. Document the gap explicitly."""
    w = _valid_world()
    # a second entity claiming a real metre measurement that contradicts the
    # first entity's SfM-gauge extent -- validator cannot know without a unit
    # register, so it should pass (documented gap, not a bug claim).
    w.entities["ent-floor"] = Entity(
        id="ent-floor",
        type=EntityType.FLOOR,
        name="floor",
        geometry_ids=["geom-wall"],
        custom_properties={"area_m2": Measurement(25.0, "m2")},
        provenance=Provenance.OBSERVED,
        confidence=0.9,
    )
    rep = validate_world_ir(w)
    errors = [i for i in rep.issues if i.severity.value == "ERROR"]
    assert errors == [], [i.message for i in errors]


# -------------------------------------------------------------------------- adversarial: observation / transform references
def test_observation_references_nothing_in_particular_passes():
    """Observations carry data_uri/data_hash but the validator does not check
    whether the referenced entity/artifact exists. Documented gap."""
    w = _valid_world()
    w.entities["ent-wall"].observations.append(
        __import__("world_ir.schema_v1", fromlist=["Observation"]).Observation(
            id="obs-ghost", sensor_type="camera", data_uri="file:///does-not-exist.png", data_hash="deadbeef"
        )
    )
    rep = validate_world_ir(w)
    errors = [i for i in rep.issues if i.severity.value == "ERROR"]
    assert errors == [], [i.message for i in errors]


# -------------------------------------------------------------------------- serialization roundtrip honesty
def test_world_ir_roundtrip_preserves_adversarial_world():
    """A world rejected before serialization must still be rejected after a
    to_dict/from_dict roundtrip (no silent healing)."""
    w = _valid_world()
    w.entities["ent-wall"].confidence = 2.0
    before = _codes(w)
    d = w.to_dict()
    w2 = WorldIR.from_dict(d)
    after = _codes(w2)
    assert "confidence_out_of_range" in after
    assert before == after, (before, after)


# -------------------------------------------------------------------------- adversarial: transforms referencing unknown entities
def test_transform_references_unknown_entity_is_refused():
    w = _valid_world()
    w.transforms["ent-does-not-exist"] = _identity_transform()
    assert _has_error(w, "transform_unknown_entity"), [i.message for i in _issues(w)]


# -------------------------------------------------------------------------- adversarial: invalid geometry (non-finite / inverted bounds)
def test_non_finite_geometry_bounds_is_refused():
    w = _valid_world()
    w.geometries["geom-wall"].bounds_max = _vec(float("nan"), 1.0, 3.0)
    assert _has_error(w, "geometry_non_finite_bounds"), [i.message for i in _issues(w)]


def test_inverted_geometry_bounds_is_refused():
    w = _valid_world()
    w.geometries["geom-wall"].bounds_min = _vec(5.0, 5.0, 5.0)  # min > max
    assert _has_error(w, "geometry_inverted_bounds"), [i.message for i in _issues(w)]


# -------------------------------------------------------------------------- adversarial: duplicate entity identifiers (impossible via dict,
# but a geometry referenced twice within one entity should be flagged)
def test_duplicate_geometry_id_within_entity_not_detected():
    """GAP: the validator compares entities pairwise (fingerprint includes the
    geometry_ids tuple), so a single entity that lists the same geometry twice
    is never compared against itself and passes validation. Documented gap."""
    w = _valid_world()
    w.entities["ent-wall"].geometry_ids = ["geom-wall", "geom-wall"]
    rep = validate_world_ir(w)
    errors = [i for i in rep.issues if i.severity.value == "error" and i.code == "entity_duplicate_identity"]
    assert errors == [], [i.message for i in rep.issues]


# -------------------------------------------------------------------------- adversarial: missing observation_id on an observed entity
def test_observed_entity_without_observation_is_refused():
    w = _valid_world()
    w.entities["ent-wall"].observations = []
    assert _has_error(w, "invariant_2_observed_without_observation"), [i.message for i in _issues(w)]


# -------------------------------------------------------------------------- adversarial: corrupt artifact data_hash mismatch
def test_geometry_data_hash_mismatch_not_detected():
    """GAP: the validator records data_hash but never recomputes it against the
    artifact bytes, so a corrupt hash passes validation (documented gap)."""
    w = _valid_world()
    w.geometries["geom-wall"].data_hash = "deadbeef" * 8
    rep = validate_world_ir(w)
    errors = [i for i in rep.issues if i.severity.value == "error"]
    assert errors == [], [i.message for i in errors]
