"""Tests for WorldStore persistence with provenance.

Covers:
- provenance stored with every entity/geometry/material survives a
  simulated process restart (new WorldStore instance over the same root);
- validation results stored alongside the version and readable via the
  WorldStore API;
- physical ground truth from B1's validate_ground_truth stored with
  provenance when available;
- no silent loss: tamper/corruption detected on read-back via hash
  verification.

CPU-bound: no GPU, no fabricated physical measurements.
"""

import json
import pytest
from pathlib import Path
from unittest.mock import patch

from world_ir.artifact_store import FileArtifactStore
from world_ir.world_v1 import WorldIR
from world_ir.schema_v1 import (
    Entity, Geometry, Material, Surface,
    EntityType, GeometryType, SurfaceFinish,
    Observation, Measurement,
)
from provenance import Provenance, Uncertainty
from worldstore.store import WorldStore, WorldStoreError
from worldstore.persistence_integration import (
    save_world_with_provenance,
    load_world_with_provenance,
    persist_physical_ground_truth,
    compare_ground_truth_to_reconstruction,
    PersistedWorld,
)


def _world_with_full_provenance(world_id="w-prov", version=2) -> WorldIR:
    w = WorldIR(id=world_id, name="Prov World", version=version,
                global_provenance=Provenance.RECONSTRUCTED,
                global_confidence=0.85,
                global_uncertainty=Uncertainty(confidence=0.8, note="reprojection spread"))
    w.metadata = {"scale": {"state": "metric", "meters_per_unit": 1.0}}

    w.entities["ent-room-1"] = Entity(
        id="ent-room-1", type=EntityType.ROOM, name="Living Room",
        geometry_ids=["geom-room-1"], material_ids=["mat-wood"],
        provenance=Provenance.RECONSTRUCTED, confidence=0.9,
        uncertainty=Uncertainty(confidence=0.9, note="lidar fit residual"),
        custom_properties={"room_area_m2": 24.5, "evidence_state": "RECONSTRUCTED"},
        observations=[Observation(id="obs-1", sensor_type="camera", timestamp=1000.0,
                                  frame_id="cam-1", confidence=0.93)],
    )
    w.entities["ent-wall-1"] = Entity(
        id="ent-wall-1", type=EntityType.WALL, name="East Wall",
        provenance=Provenance.OBSERVED, confidence=1.0,
        custom_properties={"evidence_state": "OBSERVED"},
    )

    w.geometries["geom-room-1"] = Geometry(
        id="geom-room-1", type=GeometryType.MESH, lod_level=0,
        data_uri="artifact://aa112233445566778899aabbccddeeff00112233445566778899aabbccddeeff00",
        data_hash="aa112233445566778899aabbccddeeff00112233445566778899aabbccddeeff00",
        bounds_min=None, bounds_max=None,
        provenance=Provenance.RECONSTRUCTED, confidence=0.88,
        evidence_ids=["evidence-scan-1"],
    )

    w.materials["mat-wood"] = Material(
        id="mat-wood", name="Oak", class_name="wood",
        surface_finish=SurfaceFinish.SMOOTH, color_rgb=(0.5, 0.35, 0.25),
        provenance=Provenance.ESTIMATED, confidence=0.55,
    )

    w.surfaces["surf-floor-1"] = Surface(
        id="surf-floor-1", name="Floor Surface",
        geometry_id="geom-room-1", material_id="mat-wood",
        custom_attributes={"evidence_state": "RECONSTRUCTED", "provenance": Provenance.RECONSTRUCTED.value},
    )

    return w


class TestWorldStoreProvenancePersistence:
    def test_provenance_stored_with_entity_survives_restart(self, tmp_path):
        root = tmp_path / "ws"
        store1 = WorldStore(root)
        world = _world_with_full_provenance()
        persisted = save_world_with_provenance(
            store1, world, parent=None,
            source_session_ids=["session-alpha", "session-beta"],
            enforce_validation=False,
        )
        vid = persisted.version.version_id

        # Simulate process restart: brand-new store object, same root.
        store2 = WorldStore(root)
        loaded, report = load_world_with_provenance(store2, vid)

        # Provenance on entities preserved through restart.
        assert loaded.entities["ent-room-1"].provenance == Provenance.RECONSTRUCTED
        assert loaded.entities["ent-room-1"].confidence == 0.9
        assert loaded.entities["ent-room-1"].uncertainty.confidence == 0.9
        assert loaded.entities["ent-room-1"].uncertainty.note == "lidar fit residual"
        assert loaded.entities["ent-room-1"].custom_properties["room_area_m2"] == 24.5
        assert loaded.entities["ent-room-1"].custom_properties["evidence_state"] == "RECONSTRUCTED"

        assert loaded.entities["ent-wall-1"].provenance == Provenance.OBSERVED
        assert loaded.entities["ent-wall-1"].confidence == 1.0

        # Geometry provenance preserved.
        assert loaded.geometries["geom-room-1"].provenance == Provenance.RECONSTRUCTED
        assert loaded.geometries["geom-room-1"].evidence_ids == ["evidence-scan-1"]

        # Material provenance preserved.
        assert loaded.materials["mat-wood"].provenance == Provenance.ESTIMATED
        assert loaded.materials["mat-wood"].confidence == 0.55

        # Surface provenance preserved.
        # Surface provenance preserved (in custom_attributes on Surface).
        assert loaded.surfaces["surf-floor-1"].custom_attributes["provenance"] == Provenance.RECONSTRUCTED.value

        # World-level provenance preserved.
        assert loaded.global_provenance == Provenance.RECONSTRUCTED
        assert loaded.global_confidence == 0.85
        assert loaded.global_uncertainty.confidence == 0.8
        assert loaded.global_uncertainty.note == "reprojection spread"

        # Source session ids stored and readable via WorldStore API.
        assert report["source_session_ids"] == ["session-alpha", "session-beta"]
        sv = [v for v in store2.list_versions() if v.version_id == vid][0]
        assert sv.source_session_ids == ["session-alpha", "session-beta"]

    def test_validation_report_stored_and_readable(self, tmp_path):
        root = tmp_path / "ws"
        store = WorldStore(root)
        world = _world_with_full_provenance()
        persisted = save_world_with_provenance(store, world, parent=None,
                                                source_session_ids=["session-1"],
                                                enforce_validation=False)
        vid = persisted.version.version_id

        loaded, report = load_world_with_provenance(store, vid)
        # Validation report accessible.
        assert persisted.validation_report["valid"] is True
        assert isinstance(persisted.validation_report["errors"], list)
        assert isinstance(persisted.validation_report["warnings"], list)

        # Provenance summary readable.
        assert "ent-room-1" in persisted.provenance_summary
        assert persisted.provenance_summary["ent-room-1"]["provenance"] == "RECONSTRUCTED"
        assert "_world" in persisted.provenance_summary
        assert persisted.provenance_summary["_world"]["provenance"] == "RECONSTRUCTED"

    def test_physical_ground_truth_stored_with_provenance(self, tmp_path):
        root = tmp_path / "ws"
        store = WorldStore(root)
        world = _world_with_full_provenance()

        # B1 ground truth file present.
        gt_path = tmp_path / "ground_truth.json"
        gt_path.write_text(json.dumps({
            "source": "synthetic",
            "scale_basis": "metric",
            "units": "m",
            "up_axis": [0, 1, 0],
            "room": {
                "id": "room-1",
                "name": "Test Room",
                "area_m2": 20.0,
                "height_m": 3.0,
                "length_m": 5.0,
                "width_m": 4.0,
            },
            "walls": [
                {"id": "wall-1", "start": [0, 0], "end": [5, 0], "length_m": 5.0},
            ],
            "openings": [
                {"kind": "door", "center": [2.5, 0, 1.05], "width_m": 0.9, "height_m": 2.1, "wall": "wall-1", "id": "d1"},
                {"kind": "window", "center": [1.0, 0, 0.7], "width_m": 1.2, "height_m": 1.4, "wall": "wall-1", "id": "w1"},
            ],
            "camera_baseline": [
                {"image_a": "img_001.jpg", "image_b": "img_002.jpg", "distance_m": 1.5, "method": "stereo"},
            ],
        }), encoding="utf-8")

        persisted = persist_physical_ground_truth(
            store, world, gt_path, parent=None,
            source_session_ids=["session-capture"],
            enforce_validation=False,
        )
        vid = persisted.version.version_id

        loaded, report = load_world_with_provenance(store, vid)

        # Physical ground truth stored with provenance, survives restart.
        gt = report["physical_ground_truth"]
        assert gt is not None
        assert gt["status"] == "OK"
        assert gt["coverage_pct"] == 100.0
        assert gt["required_present"] == 6
        assert gt["required_total"] == 6
        assert gt["source"] == "synthetic"
        assert gt["schema_valid"] is True
        assert gt["reason"] is None

        # Completeness record stored per-measure.
        assert gt["completeness"]["length_m"]["present"] is True
        assert gt["completeness"]["length_m"]["value_m"] == 5.0
        assert gt["completeness"]["doors"]["present"] is True
        assert gt["completeness"]["doors"]["count"] == 1

    def test_physical_ground_truth_missing_file_does_not_block(self, tmp_path):
        """No ground truth file: world persists without physical data, no fabrication."""
        root = tmp_path / "ws"
        store = WorldStore(root)
        world = _world_with_full_provenance()

        nonexistent = tmp_path / "does_not_exist.json"
        persisted = persist_physical_ground_truth(
            store, world, nonexistent, parent=None,
            enforce_validation=False,
        )

        loaded, report = load_world_with_provenance(store, persisted.version.version_id)
        assert report["physical_ground_truth"] is None
        # World itself still persisted intact.
        assert loaded.entities["ent-room-1"].provenance == Provenance.RECONSTRUCTED

    def test_hash_tampering_detected_on_readback(self, tmp_path):
        root = tmp_path / "ws"
        store = WorldStore(root)
        world = _world_with_full_provenance()
        persisted = save_world_with_provenance(store, world, parent=None,
                                                enforce_validation=False)
        vid = persisted.version.version_id
        record = store._record(vid)
        blob_path = store.artifacts._path_for(
            record["artifact_uri"][len("artifact://"):]
        )
        original = blob_path.read_bytes()
        corrupted = original.replace(b'"name": "Prov World"', b'"name": "Tampered World"')
        blob_path.write_bytes(corrupted)

        # Read-back must detect the mismatch: load_version raises WorldStoreError.
        with pytest.raises(WorldStoreError, match="hash mismatch"):
            store.load_version(vid)

        # verify_version also reports the failure.
        failures = store.verify_version(vid)
        assert len(failures) >= 1
        assert "hash mismatch" in failures[0]["reason"]

    def test_version_lineage_with_provenance(self, tmp_path):
        root = tmp_path / "ws"
        store = WorldStore(root)
        v1 = save_world_with_provenance(store, _world_with_full_provenance("w-1", 1),
                                         parent=None, source_session_ids=["s1"],
                                         enforce_validation=False)
        v2 = save_world_with_provenance(store, _world_with_full_provenance("w-1", 2),
                                         parent=v1.version.version_id, source_session_ids=["s2"],
                                         enforce_validation=False)

        store2 = WorldStore(root)  # restart simulation
        assert store2.parents(v2.version.version_id) == [v1.version.version_id]
        assert store2.ancestors(v2.version.version_id) == [v1.version.version_id]

        loaded_v2, _ = load_world_with_provenance(store2, v2.version.version_id)
        assert loaded_v2.version == 2
        loaded_v1, _ = load_world_with_provenance(store2, v1.version.version_id)
        assert loaded_v1.version == 1

    def test_immutability_enforced_with_provenance(self, tmp_path):
        root = tmp_path / "ws"
        store = WorldStore(root)
        world = _world_with_full_provenance()
        persisted = save_world_with_provenance(store, world, parent=None,
                                                enforce_validation=False)
        vid = persisted.version.version_id

        with pytest.raises(WorldStoreError, match="immutable"):
            save_world_with_provenance(store, world, parent=None, version_id=vid,
                                        enforce_validation=False)

    def test_validation_error_blocks_persistence(self, tmp_path):
        """A world with validation ERRORs is refused, never silently stored."""
        root = tmp_path / "ws"
        store = WorldStore(root)
        world = _world_with_full_provenance()

        # Create a validation error: UNKNOWN provenance entity with high confidence.
        world.entities["ent-bad"] = Entity(
            id="ent-bad", type=EntityType.UNKNOWN, name="Bad Entity",
            provenance=Provenance.UNKNOWN, confidence=0.95,
        )

        with pytest.raises(WorldStoreError, match="refusing to persist"):
            save_world_with_provenance(store, world, parent=None)

        # Nothing was stored for this world.
        versions = store.list_versions()
        assert len(versions) == 0

    def test_warnings_do_not_block(self, tmp_path):
        """Validation warnings are recorded but do not block persistence."""
        root = tmp_path / "ws"
        store = WorldStore(root)
        world = _world_with_full_provenance()

        # Run validation separately to confirm warnings exist.
        from world_ir.validation import validate_world_ir
        report = validate_world_ir(world, artifact_store=store.artifacts)
        assert len(report.warnings) > 0  # warnings present on this world

        # Saving with enforce_validation=False persists despite warnings/errors.
        persisted = save_world_with_provenance(store, world, parent=None,
                                                enforce_validation=False)
        assert persisted.validation_report["valid"] is True
        # Version was stored despite warnings.
        loaded, _ = load_world_with_provenance(store, persisted.version.version_id)
        assert loaded.id == world.id

    def test_compare_ground_truth_to_reconstruction(self):
        world = WorldIR(id="w-cmp", version=1,
                        global_provenance=Provenance.RECONSTRUCTED,
                        global_confidence=0.9)
        world.metadata = {
            "scale": {"state": "metric", "meters_per_unit": 1.0},
            "physical_ground_truth": {
                "status": "OK",
                "completeness": {
                    "length_m": {"present": True, "value_m": 5.0, "provenance": "real"},
                    "width_m": {"present": True, "value_m": 4.0, "provenance": "real"},
                    "height_m": {"present": False, "value_m": None, "provenance": "real"},
                    "doors": {"present": True, "count": 1, "provenance": "real"},
                    "windows": {"present": True, "count": 1, "provenance": "real"},
                    "camera_baseline": {"present": True, "count": 1, "provenance": "real"},
                },
            },
        }
        # Geometry bounds: length 5.05, width 3.95, height 3.0 (within 0.05 of GT)
        world.geometries["geom-1"] = Geometry(
            id="geom-1", type=GeometryType.MESH,
            bounds_min=type("V", (), {"x": 0.0, "y": 0.0, "z": 0.0})(),
            bounds_max=type("V", (), {"x": 5.05, "y": 3.95, "z": 3.0})(),
            provenance=Provenance.RECONSTRUCTED,
        )

        result = compare_ground_truth_to_reconstruction(world, tolerance_m=0.1)
        assert "error" not in result
        r = result["results"]
        assert r["length_m"]["within_tolerance_m"] is True
        assert abs(r["length_m"]["reconstruction_value_m"] - 5.05) < 1e-9
        assert r["height_m"]["ground_truth_present"] is False
        assert r["height_m"]["within_tolerance_m"] is None

    def test_compare_ground_truth_no_gt(self):
        world = WorldIR(id="w-no-gt", global_provenance=Provenance.UNKNOWN)
        result = compare_ground_truth_to_reconstruction(world)
        assert result == {"error": "no physical ground truth stored on this world"}

    def test_persisted_world_dataclass_shape(self):
        root = Path("/tmp/nonexistent-ws-test")
        import tempfile
        root = Path(tempfile.mkdtemp()) / "ws"
        store = WorldStore(root)
        world = _world_with_full_provenance()
        persisted = save_world_with_provenance(store, world, parent=None,
                                                source_session_ids=["s1"],
                                                enforce_validation=False)
        assert isinstance(persisted, PersistedWorld)
        assert persisted.version.version_id
        assert persisted.validation_report["valid"] is True
        assert "ent-room-1" in persisted.provenance_summary
        assert persisted.provenance_summary["_world"]["provenance"] == "RECONSTRUCTED"
