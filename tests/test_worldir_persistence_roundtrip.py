"""Round-trip persistence tests for WorldIR.

Serializes a WorldIR world (entities, geometry, materials, lighting
records, provenance, uncertainty, version) to disk, reads it back, and
verifies every field is preserved byte-for-byte including provenance and
uncertainty.

CPU-bound: no GPU, no physical ground truth fabricated.
"""

import json
import pytest
from pathlib import Path

from world_ir.serialization import save_world, load_world, export_world_package_zip, import_world_package_zip
from world_ir.world_v1 import WorldIR
from world_ir.schema_v1 import (
    Entity, Geometry, Material, Surface, Component,
    EntityType, GeometryType, SurfaceFinish, RelationshipKind,
    Relationship, Observation, Measurement, ConfidenceVector,
)
from provenance import Provenance, Uncertainty


def _make_world(world_id="w-test", version=3) -> WorldIR:
    w = WorldIR(id=world_id, name="Test World", version=version,
                created_at=1735689600.0, modified_at=1735689660.0,
                global_provenance=Provenance.RECONSTRUCTED,
                global_confidence=0.87,
                global_uncertainty=Uncertainty(confidence=0.82, note="ensemble spread", calibrated=False))
    w.metadata = {"scale": {"state": "metric", "meters_per_unit": 1.0},
                  "compiled_from": {"backend": "colmap", "up": [0, 1, 0]}}

    # Entity with full provenance, uncertainty, measurements
    w.entities["ent-wall-1"] = Entity(
        id="ent-wall-1", type=EntityType.WALL, name="North Wall",
        geometry_ids=["geom-wall-1"], material_ids=["mat-concrete"],
        surface_ids=["surf-wall-1"], component_ids=["comp-physics-1"],
        relationships=[Relationship(kind=RelationshipKind.PART_OF, target_id="ent-building-1",
                                     confidence=0.95, provenance=Provenance.OBSERVED)],
        semantic_labels=["vertical", "load-bearing"],
        observations=[Observation(id="obs-cam-1", sensor_type="camera", timestamp=1735689600.0,
                                  frame_id="cam-1", data_uri="file:///capture/img_001.jpg",
                                  data_hash="abc123", confidence=0.92)],
        provenance=Provenance.RECONSTRUCTED, confidence=0.88, confidence_basis="bundle_adjustment_residuals",
        confidence_vector=ConfidenceVector(classification=0.9, position=0.85, geometry=0.8,
                                           completeness=0.75, material=0.7),
        uncertainty=Uncertainty(confidence=0.88, note="reprojection error 0.4px"),
        custom_properties={"wall_height_m": 2.75, "evidence_state": "RECONSTRUCTED"},
        statement_state=None,
    )
    w.entities["ent-building-1"] = Entity(
        id="ent-building-1", type=EntityType.BUILDING, name="Test Building",
        provenance=Provenance.OBSERVED, confidence=1.0,
        custom_properties={"evidence_state": "OBSERVED"},
    )

    # Geometry with bounds, provenance, quality metrics
    w.geometries["geom-wall-1"] = Geometry(
        id="geom-wall-1", type=GeometryType.MESH, lod_level=1,
        vertex_count=12, triangle_count=18,
        data_uri="artifact://deadbeef0123456789abcdef0123456789abcdef0123456789abcdef0123456789",
        data_hash="deadbeef0123456789abcdef0123456789abcdef0123456789abcdef0123456789",
        bounds_min=None, bounds_max=None,
        provenance=Provenance.RECONSTRUCTED, confidence=0.9,
        observations=[Observation(id="obs-lidar-1", sensor_type="lidar", timestamp=1735689610.0,
                                  frame_id="lidar-1", confidence=0.94)],
        quality_metrics={"mesh_quality": 0.91, "manifold": True},
        frame="world", units="meter", metric_status="metric",
        evidence_ids=["evidence-scan-1"], created_in_version=2,
    )

    # Material with physical properties
    w.materials["mat-concrete"] = Material(
        id="mat-concrete", name="Reinforced Concrete", class_name="concrete",
        surface_finish=SurfaceFinish.ROUGH, color_rgb=(0.6, 0.6, 0.65),
        provenance=Provenance.ESTIMATED, confidence=0.6,
        observations=[Observation(id="obs-sample-1", sensor_type="manual",
                                  timestamp=1735689620.0, frame_id="lab-1", confidence=0.7)],
    )
    w.materials["mat-concrete"].properties.density = Measurement(
        value=2400.0, unit="kg/m^3", precision=50.0, timestamp=1735689620.0,
        provenance=Provenance.OBSERVED, confidence=0.8,
    )

    # Surface (Surface carries provenance in custom_attributes, not a top-level field)
    w.surfaces["surf-wall-1"] = Surface(
        id="surf-wall-1", name="North Wall Surface",
        geometry_id="geom-wall-1", material_id="mat-concrete",
        custom_attributes={"evidence_state": "RECONSTRUCTED", "provenance": Provenance.RECONSTRUCTED.value},
    )

    # Component
    w.components["comp-physics-1"] = Component(
        id="comp-physics-1", type="physics",
        data={"mass": 1200.0, "friction": 0.6},
        provenance=Provenance.INFERRED,
    )

    # Temporal events
    from world_ir.schema_v1 import TemporalEvent, TemporalEventType
    w.temporal_events["evt-compile-1"] = TemporalEvent(
        id="evt-compile-1", type=TemporalEventType.CREATION, timestamp=1735689600.0,
        entity_id="ent-wall-1", state_before={}, state_after={"built": True},
        provenance=Provenance.RECONSTRUCTED,
    )

    # Causal relation
    from world_ir.schema_v1 import CausalRelation
    w.causal_relations = [CausalRelation(
        cause_id="evt-compile-1", effect_id="evt-compile-1",
        relationship_type="enables", confidence=0.9, provenance=Provenance.INFERRED,
    )]

    # Environment / lighting records (opaque pass-through)
    w.environment = {
        "lighting": [
            {"id": "light-1", "type": "point", "position": [2.0, 3.0, 4.0],
             "intensity": 800.0, "color": [1.0, 1.0, 0.95],
             "provenance": Provenance.ESTIMATED.value},
        ],
        "weather": "clear",
    }
    w.physics = {
        "gravity": [0.0, -9.81, 0.0],
        "time_step": 0.016,
    }

    return w


class TestWorldIRPersistenceRoundTrip:
    def test_full_world_roundtrip_preserves_all_fields(self, tmp_path):
        world = _make_world()
        package_dir = tmp_path / "world_package"
        save_world(world, package_dir)

        # Manifest is versioned JSON
        manifest = json.loads((package_dir / "world.manifest").read_text(encoding="utf-8"))
        assert manifest["format_version"] == 1
        assert manifest["world_id"] == world.id
        assert manifest["world_version"] == 3
        assert manifest["entity_count"] == 2

        loaded = load_world(package_dir)

        # Identity & versioning
        assert loaded.id == world.id
        assert loaded.name == world.name
        assert loaded.version == world.version
        assert loaded.created_at == world.created_at
        assert loaded.modified_at == world.modified_at

        # Global provenance & uncertainty preserved
        assert loaded.global_provenance == world.global_provenance
        assert loaded.global_confidence == world.global_confidence
        assert loaded.global_uncertainty.confidence == world.global_uncertainty.confidence
        assert loaded.global_uncertainty.note == world.global_uncertainty.note
        assert loaded.global_uncertainty.calibrated == world.global_uncertainty.calibrated

        # Entities: every field including provenance, uncertainty, custom_properties
        assert set(loaded.entities.keys()) == set(world.entities.keys())
        ent = loaded.entities["ent-wall-1"]
        assert ent.id == "ent-wall-1"
        assert ent.type == EntityType.WALL
        assert ent.name == "North Wall"
        assert ent.geometry_ids == ["geom-wall-1"]
        assert ent.material_ids == ["mat-concrete"]
        assert ent.surface_ids == ["surf-wall-1"]
        assert ent.component_ids == ["comp-physics-1"]
        assert ent.semantic_labels == ["vertical", "load-bearing"]
        assert ent.provenance == Provenance.RECONSTRUCTED
        assert ent.confidence == 0.88
        assert ent.confidence_basis == "bundle_adjustment_residuals"
        assert ent.confidence_vector.classification == 0.9
        assert ent.confidence_vector.position == 0.85
        assert ent.confidence_vector.geometry == 0.8
        assert ent.confidence_vector.completeness == 0.75
        assert ent.confidence_vector.material == 0.7
        assert ent.uncertainty.confidence == 0.88
        assert ent.uncertainty.note == "reprojection error 0.4px"
        assert ent.custom_properties["wall_height_m"] == 2.75
        assert ent.custom_properties["evidence_state"] == "RECONSTRUCTED"
        assert len(ent.relationships) == 1
        assert ent.relationships[0].kind == RelationshipKind.PART_OF
        assert ent.relationships[0].target_id == "ent-building-1"
        assert ent.relationships[0].confidence == 0.95
        assert ent.relationships[0].provenance == Provenance.OBSERVED
        assert len(ent.observations) == 1
        assert ent.observations[0].sensor_type == "camera"
        assert ent.observations[0].confidence == 0.92

        # Building entity provenance preserved
        bld = loaded.entities["ent-building-1"]
        assert bld.provenance == Provenance.OBSERVED
        assert bld.confidence == 1.0

        # Geometries preserved including provenance, quality_metrics, evidence_ids
        assert set(loaded.geometries.keys()) == set(world.geometries.keys())
        geom = loaded.geometries["geom-wall-1"]
        assert geom.type == GeometryType.MESH
        assert geom.lod_level == 1
        assert geom.vertex_count == 12
        assert geom.triangle_count == 18
        assert geom.data_uri == world.geometries["geom-wall-1"].data_uri
        assert geom.data_hash == world.geometries["geom-wall-1"].data_hash
        assert geom.provenance == Provenance.RECONSTRUCTED
        assert geom.confidence == 0.9
        assert geom.quality_metrics == {"mesh_quality": 0.91, "manifold": True}
        assert geom.frame == "world"
        assert geom.units == "meter"
        assert geom.metric_status == "metric"
        assert geom.evidence_ids == ["evidence-scan-1"]
        assert geom.created_in_version == 2
        assert len(geom.observations) == 1
        assert geom.observations[0].sensor_type == "lidar"
        assert geom.observations[0].confidence == 0.94

        # Materials preserved including physical properties with provenance
        assert set(loaded.materials.keys()) == set(world.materials.keys())
        mat = loaded.materials["mat-concrete"]
        assert mat.class_name == "concrete"
        assert mat.surface_finish == SurfaceFinish.ROUGH
        assert mat.color_rgb == (0.6, 0.6, 0.65)
        assert mat.provenance == Provenance.ESTIMATED
        assert mat.confidence == 0.6
        assert mat.properties.density is not None
        assert mat.properties.density.value == 2400.0
        assert mat.properties.density.unit == "kg/m^3"
        assert mat.properties.density.precision == 50.0
        assert mat.properties.density.provenance == Provenance.OBSERVED
        assert mat.properties.density.confidence == 0.8
        assert len(mat.observations) == 1
        assert mat.observations[0].sensor_type == "manual"

        # Surfaces preserved (provenance lives in custom_attributes on Surface)
        assert set(loaded.surfaces.keys()) == set(world.surfaces.keys())
        surf = loaded.surfaces["surf-wall-1"]
        assert surf.geometry_id == "geom-wall-1"
        assert surf.material_id == "mat-concrete"
        assert surf.custom_attributes["evidence_state"] == "RECONSTRUCTED"
        assert surf.custom_attributes["provenance"] == Provenance.RECONSTRUCTED.value

        # Components preserved
        assert set(loaded.components.keys()) == set(world.components.keys())
        comp = loaded.components["comp-physics-1"]
        assert comp.type == "physics"
        assert comp.data == {"mass": 1200.0, "friction": 0.6}
        assert comp.provenance == Provenance.INFERRED

        # Temporal events preserved
        assert set(loaded.temporal_events.keys()) == set(world.temporal_events.keys())
        evt = loaded.temporal_events["evt-compile-1"]
        assert evt.type.value == "creation"
        assert evt.entity_id == "ent-wall-1"
        assert evt.provenance == Provenance.RECONSTRUCTED

        # Causal relations preserved
        assert len(loaded.causal_relations) == 1
        cr = loaded.causal_relations[0]
        assert cr.cause_id == "evt-compile-1"
        assert cr.effect_id == "evt-compile-1"
        assert cr.relationship_type == "enables"
        assert cr.provenance == Provenance.INFERRED

        # Opaque pass-through sections preserved verbatim
        assert loaded.environment == world.environment
        assert loaded.physics == world.physics
        assert loaded.metadata == world.metadata

        # Branch / scenario defaults round-trip
        assert loaded.main_branch_id == world.main_branch_id
        assert loaded.branches == world.branches
        assert loaded.scenarios == world.scenarios
        assert loaded.coordinate_frame == world.coordinate_frame

    def test_world_version_field_preserved(self, tmp_path):
        """WorldIR.version (schema version) survives round-trip."""
        for version in (1, 2, 7):
            world = _make_world(version=version)
            package_dir = tmp_path / f"world_v{version}"
            save_world(world, package_dir)
            loaded = load_world(package_dir)
            assert loaded.version == version

    def test_empty_world_roundtrip(self, tmp_path):
        world = WorldIR(id="w-empty", version=1, global_provenance=Provenance.UNKNOWN)
        package_dir = tmp_path / "world_empty"
        save_world(world, package_dir)
        loaded = load_world(package_dir)
        assert loaded.id == "w-empty"
        assert loaded.version == 1
        assert loaded.global_provenance == Provenance.UNKNOWN
        assert loaded.global_confidence is None
        assert loaded.entities == {}
        assert loaded.geometries == {}

    def test_zip_export_import_roundtrip(self, tmp_path):
        world = _make_world()
        zip_path = tmp_path / "world.zip"
        out = export_world_package_zip(world, zip_path)
        assert out == zip_path
        assert zip_path.exists()

        loaded = import_world_package_zip(zip_path)
        assert loaded.id == world.id
        assert loaded.version == world.version
        assert loaded.name == world.name
        assert set(loaded.entities.keys()) == set(world.entities.keys())
        assert loaded.entities["ent-wall-1"].provenance == Provenance.RECONSTRUCTED
        assert loaded.entities["ent-wall-1"].uncertainty.confidence == 0.88
        assert loaded.global_provenance == Provenance.RECONSTRUCTED
        assert loaded.global_uncertainty.confidence == 0.82
        assert loaded.metadata["scale"]["state"] == "metric"
        assert loaded.environment == world.environment

    def test_zip_roundtrip_bytes_interface(self):
        world = _make_world()
        blob = export_world_package_zip(world)
        assert isinstance(blob, bytes)
        loaded = import_world_package_zip(blob)
        assert loaded.id == world.id

    def test_worldir_from_dict_to_dict_identity(self):
        """to_dict -> from_dict is an identity for a fully-populated world."""
        world = _make_world()
        d = world.to_dict()
        loaded = WorldIR.from_dict(d)
        assert loaded.to_dict() == d

    def test_uncertainty_default_roundtrips(self, tmp_path):
        """An Uncertainty with default confidence=0.0, calibrated=False round-trips."""
        world = WorldIR(id="w-unc", global_uncertainty=Uncertainty())
        package_dir = tmp_path / "world_unc"
        save_world(world, package_dir)
        loaded = load_world(package_dir)
        assert loaded.global_uncertainty.confidence == 0.0
        assert loaded.global_uncertainty.note is None
        assert loaded.global_uncertainty.calibrated is False
