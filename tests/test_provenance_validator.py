"""Tests for the provenance validator and uncertainty tracker.

Covers:
- Provenance validation on valid and invalid worlds
- Confidence honesty (None when unmeasured, no fabricated 0.5/1.0)
- Output validation on valid and invalid worlds
- Uncertainty tracking storage and retrieval
"""

from __future__ import annotations

import pytest

from engine.multiengine.output_validator import validate_reconstruction_output
from engine.multiengine.provenance_validator import (
    UncertaintyRecord,
    aggregate_uncertainty_by_domain,
    clear_uncertainty_store,
    get_uncertainty_records,
    track_uncertainty,
    validate_provenance,
)
from provenance import Provenance
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType, Material
from world_ir.world_v1 import WorldIR

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_entity(
    entity_id: str,
    entity_type: EntityType = EntityType.BUILDING,
    provenance: Provenance = Provenance.OBSERVED,
    confidence: float | None = None,
    geometry_ids: list[str] | None = None,
    material_ids: list[str] | None = None,
) -> Entity:
    return Entity(
        id=entity_id,
        type=entity_type,
        name=f"test-{entity_id}",
        provenance=provenance,
        confidence=confidence,
        geometry_ids=geometry_ids or [],
        material_ids=material_ids or [],
    )


def _make_geometry(
    geom_id: str,
    provenance: Provenance = Provenance.OBSERVED,
    confidence: float | None = None,
    bounds_min=None,
    bounds_max=None,
) -> Geometry:
    from world_ir.schema_v1 import Vector3
    if bounds_min is None:
        bounds_min = Vector3(x=0.0, y=0.0, z=0.0)
    if bounds_max is None:
        bounds_max = Vector3(x=1.0, y=1.0, z=1.0)
    return Geometry(
        id=geom_id,
        type=GeometryType.MESH,
        provenance=provenance,
        confidence=confidence,
        bounds_min=bounds_min,
        bounds_max=bounds_max,
    )


def _make_material(
    mat_id: str,
    provenance: Provenance = Provenance.OBSERVED,
    confidence: float | None = None,
) -> Material:
    return Material(
        id=mat_id,
        name=f"mat-{mat_id}",
        provenance=provenance,
        confidence=confidence,
    )


def _make_world() -> WorldIR:
    world = WorldIR()
    world.entities["ent-a"] = _make_entity("ent-a", EntityType.BUILDING, Provenance.OBSERVED, 0.8)
    world.entities["ent-b"] = _make_entity("ent-b", EntityType.WALL, Provenance.RECONSTRUCTED, 0.6)
    world.geometries["geom-a"] = _make_geometry("geom-a", Provenance.OBSERVED, 0.8)
    world.geometries["geom-b"] = _make_geometry("geom-b", Provenance.RECONSTRUCTED, 0.6)
    world.materials["mat-a"] = _make_material("mat-a", Provenance.OBSERVED, 0.7)
    world.entities["ent-a"].geometry_ids = ["geom-a"]
    world.entities["ent-a"].material_ids = ["mat-a"]
    world.entities["ent-b"].geometry_ids = ["geom-b"]
    return world


# ---------------------------------------------------------------------------
# Provenance validation tests
# ---------------------------------------------------------------------------

def test_provenance_validation_valid_world() -> None:
    """A fully provenanced world validates as valid."""
    clear_uncertainty_store()
    world = _make_world()
    report = validate_provenance(world)
    assert report.valid is True
    assert report.entities_without_provenance == []
    assert report.entities_with_fake_confidence == []


def test_provenance_validation_entity_without_provenance() -> None:
    """An entity with UNKNOWN provenance makes the report invalid."""
    clear_uncertainty_store()
    world = WorldIR()
    world.entities["ent-unknown"] = _make_entity("ent-unknown", EntityType.BUILDING, Provenance.UNKNOWN)
    report = validate_provenance(world)
    assert report.valid is False
    assert "ent-unknown" in report.entities_without_provenance


def test_confidence_unknown_is_none() -> None:
    """An entity with no measured confidence has confidence=None, never 0.5 or 1.0."""
    clear_uncertainty_store()
    world = WorldIR()
    ent = _make_entity("ent-none", EntityType.BUILDING, Provenance.ESTIMATED, confidence=None)
    world.entities["ent-none"] = ent
    assert ent.confidence is None
    assert ent.confidence != 0.5
    assert ent.confidence != 1.0

    report = validate_provenance(world)
    assert report.valid is True
    assert "ent-none" in report.entities_without_confidence


def test_confidence_fake_05_with_unknown_provenance() -> None:
    """Confidence 0.5 with UNKNOWN provenance is flagged as fabricated."""
    clear_uncertainty_store()
    world = WorldIR()
    world.entities["ent-fake"] = _make_entity("ent-fake", EntityType.BUILDING, Provenance.UNKNOWN, confidence=0.5)
    report = validate_provenance(world)
    assert report.valid is False
    assert "entity:ent-fake" in report.entities_with_fake_confidence


def test_confidence_fake_10_with_generated_provenance() -> None:
    """Confidence 1.0 with GENERATED provenance is flagged as fabricated."""
    clear_uncertainty_store()
    world = WorldIR()
    world.entities["ent-fake"] = _make_entity("ent-fake", EntityType.BUILDING, Provenance.GENERATED, confidence=1.0)
    report = validate_provenance(world)
    assert report.valid is False
    assert "entity:ent-fake" in report.entities_with_fake_confidence


def test_confidence_valid_with_observed_provenance() -> None:
    """Confidence 0.8 with OBSERVED provenance is valid, not flagged."""
    clear_uncertainty_store()
    world = WorldIR()
    world.entities["ent-ok"] = _make_entity("ent-ok", EntityType.BUILDING, Provenance.OBSERVED, confidence=0.8)
    report = validate_provenance(world)
    assert report.valid is True
    assert "entity:ent-ok" not in report.entities_with_fake_confidence


def test_provenance_stats_counted() -> None:
    """Provenance stats count each provenance value across entities, geometries, materials."""
    clear_uncertainty_store()
    world = _make_world()
    report = validate_provenance(world)
    stats = report.provenance_stats
    assert stats["OBSERVED"] >= 1
    assert stats["RECONSTRUCTED"] >= 1


def test_validate_provenance_raises_on_non_worldir() -> None:
    """Passing a non-WorldIR raises ValueError."""
    with pytest.raises(ValueError):
        validate_provenance(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Output validation tests
# ---------------------------------------------------------------------------

def test_output_validation_valid_world() -> None:
    """A world with valid geometry and resolving references validates as valid."""
    world = _make_world()
    report = validate_reconstruction_output(world)
    assert report.valid is True
    assert report.missing_entities == []
    assert report.invalid_geometries == []
    assert report.inconsistent_coordinates == []


def test_output_validation_missing_geometry() -> None:
    """An entity with no geometry references is reported as missing."""
    world = WorldIR()
    world.entities["ent-no-geom"] = _make_entity("ent-no-geom", EntityType.BUILDING, Provenance.OBSERVED)
    report = validate_reconstruction_output(world)
    assert report.valid is False
    assert "ent-no-geom" in report.missing_entities


def test_output_validation_invalid_geometry() -> None:
    """An entity referencing a dangling geometry is reported as missing."""
    world = WorldIR()
    world.entities["ent-dangling"] = _make_entity("ent-dangling", EntityType.BUILDING, Provenance.OBSERVED, geometry_ids=["geom-nonexistent"])
    report = validate_reconstruction_output(world)
    assert report.valid is False
    assert any("ent-dangling:geometry:geom-nonexistent" in m for m in report.missing_entities)


def test_output_validation_inverted_bounds() -> None:
    """A geometry with inverted bounds is reported as invalid."""
    from world_ir.schema_v1 import Vector3
    world = WorldIR()
    bad_geom = Geometry(
        id="geom-bad",
        type=GeometryType.MESH,
        provenance=Provenance.OBSERVED,
        bounds_min=Vector3(x=10.0, y=10.0, z=10.0),
        bounds_max=Vector3(x=0.0, y=0.0, z=0.0),
    )
    world.geometries["geom-bad"] = bad_geom
    world.entities["ent-bad"] = _make_entity("ent-bad", EntityType.BUILDING, Provenance.OBSERVED, geometry_ids=["geom-bad"])
    report = validate_reconstruction_output(world)
    assert report.valid is False
    assert "geom-bad" in report.invalid_geometries


def test_output_validation_non_finite_coordinates() -> None:
    """A geometry with non-finite coordinates is reported as inconsistent."""
    from world_ir.schema_v1 import Vector3
    world = WorldIR()
    bad_geom = Geometry(
        id="geom-nan",
        type=GeometryType.MESH,
        provenance=Provenance.OBSERVED,
        bounds_min=Vector3(x=float("nan"), y=0.0, z=0.0),
        bounds_max=Vector3(x=1.0, y=1.0, z=1.0),
    )
    world.geometries["geom-nan"] = bad_geom
    world.entities["ent-nan"] = _make_entity("ent-nan", EntityType.BUILDING, Provenance.OBSERVED, geometry_ids=["geom-nan"])
    report = validate_reconstruction_output(world)
    assert report.valid is False
    assert any("geom-nan:bounds_min" in c for c in report.inconsistent_coordinates)


def test_output_validation_dangling_material_reference() -> None:
    """An entity referencing a dangling material is reported as missing."""
    world = WorldIR()
    world.entities["ent-dangling-mat"] = _make_entity(
        "ent-dangling-mat", EntityType.BUILDING, Provenance.OBSERVED,
        geometry_ids=[], material_ids=["mat-nonexistent"]
    )
    report = validate_reconstruction_output(world)
    assert report.valid is False
    assert any("ent-dangling-mat:material:mat-nonexistent" in m for m in report.missing_entities)


def test_validate_output_raises_on_non_worldir() -> None:
    """Passing a non-WorldIR raises ValueError."""
    with pytest.raises(ValueError):
        validate_reconstruction_output(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Uncertainty tracking tests
# ---------------------------------------------------------------------------

def test_uncertainty_tracking_stored_correctly() -> None:
    """A tracked uncertainty value is stored and retrievable."""
    clear_uncertainty_store()
    world = WorldIR()
    ent = _make_entity("ent-unc", EntityType.BUILDING, Provenance.OBSERVED)
    world.entities["ent-unc"] = ent

    record = track_uncertainty(ent, 0.3, "lidar_scan")
    assert isinstance(record, UncertaintyRecord)
    assert record.entity_id == "ent-unc"
    assert record.uncertainty_value == 0.3
    assert record.source == "lidar_scan"
    assert isinstance(record.timestamp, float)

    records = get_uncertainty_records("ent-unc")
    assert len(records) == 1
    assert records[0].uncertainty_value == 0.3


def test_uncertainty_unknown_is_none() -> None:
    """Unknown uncertainty is stored as None, never fabricated."""
    clear_uncertainty_store()
    world = WorldIR()
    ent = _make_entity("ent-unknown-unc", EntityType.BUILDING, Provenance.UNKNOWN)
    world.entities["ent-unknown-unc"] = ent

    record = track_uncertainty(ent, None, "no_measurement")
    assert record.uncertainty_value is None

    records = get_uncertainty_records("ent-unknown-unc")
    assert len(records) == 1
    assert records[0].uncertainty_value is None


def test_uncertainty_aggregates_by_domain() -> None:
    """Uncertainty records aggregate per entity type domain."""
    clear_uncertainty_store()
    world = WorldIR()
    ent1 = _make_entity("ent-building", EntityType.BUILDING, Provenance.OBSERVED)
    ent2 = _make_entity("ent-wall", EntityType.WALL, Provenance.OBSERVED)
    world.entities["ent-building"] = ent1
    world.entities["ent-wall"] = ent2

    track_uncertainty(ent1, 0.2, "photogrammetry")
    track_uncertainty(ent2, 0.4, "lidar")

    aggregated = aggregate_uncertainty_by_domain(world)
    assert "building" in aggregated
    assert "wall" in aggregated
    assert len(aggregated["building"]) == 1
    assert len(aggregated["wall"]) == 1
    assert aggregated["building"][0].uncertainty_value == 0.2
    assert aggregated["wall"][0].uncertainty_value == 0.4


def test_uncertainty_multiple_records_per_entity() -> None:
    """Multiple uncertainty values can be tracked for the same entity."""
    clear_uncertainty_store()
    world = WorldIR()
    ent = _make_entity("ent-multi", EntityType.BUILDING, Provenance.OBSERVED)
    world.entities["ent-multi"] = ent

    track_uncertainty(ent, 0.1, "source_a")
    track_uncertainty(ent, 0.2, "source_b")
    track_uncertainty(ent, None, "source_c")

    records = get_uncertainty_records("ent-multi")
    assert len(records) == 3
    assert records[0].uncertainty_value == 0.1
    assert records[1].uncertainty_value == 0.2
    assert records[2].uncertainty_value is None


def test_track_uncertainty_raises_on_invalid_entity() -> None:
    """Passing a non-Entity raises ValueError."""
    clear_uncertainty_store()
    with pytest.raises(ValueError):
        track_uncertainty("not_an_entity", 0.5, "source")  # type: ignore[arg-type]


def test_track_uncertainty_raises_on_invalid_value() -> None:
    """Passing an out-of-range uncertainty value raises ValueError."""
    clear_uncertainty_store()
    world = WorldIR()
    ent = _make_entity("ent-bad", EntityType.BUILDING, Provenance.OBSERVED)
    world.entities["ent-bad"] = ent

    with pytest.raises(ValueError):
        track_uncertainty(ent, 1.5, "source")
    with pytest.raises(ValueError):
        track_uncertainty(ent, -0.1, "source")


def test_track_uncertainty_raises_on_empty_source() -> None:
    """Passing an empty source raises ValueError."""
    clear_uncertainty_store()
    world = WorldIR()
    ent = _make_entity("ent-src", EntityType.BUILDING, Provenance.OBSERVED)
    world.entities["ent-src"] = ent

    with pytest.raises(ValueError):
        track_uncertainty(ent, 0.5, "")
    with pytest.raises(ValueError):
        track_uncertainty(ent, 0.5, None)  # type: ignore[arg-type]
