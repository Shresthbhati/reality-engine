"""The real South Building WorldIR: what it claims, what it refuses to claim, and that it survives reload/correction."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from world_ir.artifact_store import FileArtifactStore, MemoryArtifactStore
from world_ir.building_stages import building_stage_report
from world_ir.completeness import assess_world_completeness
from world_ir.geometry_data import PointCloudData
from world_ir.invalidation import plan_geometry_change
from world_ir.validation import validate_world_ir
from world_ir.validation_policy import may_export, may_persist
from world_ir.world_v1 import WorldIR

OUT = Path(__file__).resolve().parent.parent / "datasets" / "south_building" / "runs" / "worldir"
GEOM = "geom-south-building-sparse-cloud"

pytestmark = pytest.mark.skipif(not (OUT / "world.json").is_file(), reason="run scripts/build_south_building_worldir.py --build")


@pytest.fixture(scope="module")
def loaded():
    text = (OUT / "world.json").read_text(encoding="utf-8")
    return text, WorldIR.from_json(text), FileArtifactStore(OUT / "artifacts")


def test_reload_is_byte_identical_and_payload_matches_its_recorded_hash(loaded):
    text, w, store = loaded
    assert w.to_json() == text
    g = w.geometries[GEOM]
    data = store.get(g.data_uri)
    assert hashlib.sha256(data).hexdigest() == g.data_hash
    assert len(PointCloudData.from_bytes(data).points) == g.vertex_count == 20242


def test_geometry_semantics_survive_reload(loaded):
    _, w, _ = loaded
    g = w.geometries[GEOM]
    assert (g.frame, g.units, g.metric_status, g.created_in_version) == ("session-local", "model_unit", "relative", 1)
    assert len(g.evidence_ids) == 32 and g.derived_from == "" and g.type.value == "pointcloud"
    assert w.metadata["scale"]["state"] == "relative" and "metric scale" in w.metadata["not_claimed"]
    assert w.entities["south-building-sparse-reconstruction"].custom_properties["reconstruction"]["session_id"]


def test_world_validates_and_both_gates_pass_with_payload_checks(loaded):
    _, w, store = loaded
    rep = validate_world_ir(w, artifact_store=store)
    assert rep.is_valid() and not rep.warnings
    assert may_persist(rep) and may_export(rep)


def test_no_building_structure_is_claimed_and_unobserved_regions_are_explicit(loaded):
    _, w, _ = loaded
    stages = building_stage_report(w)
    assert all(s.status == "not_derived" for s in stages.stages)
    assert set(stages.unknown_regions) == {"unobserved-interior", "unobserved-facades-and-roof", "unobserved-building-structure"}
    comp = assess_world_completeness(w)
    assert comp.surface_completeness == 0.0 and comp.topological_completeness == 0.0
    assert any("unobserved-interior" in g for g in comp.unknown_gaps)
    assert not [e for e in w.entities.values() if e.type.value in ("room", "wall", "storey", "door", "window", "building")]


def test_every_camera_carries_pose_image_hash_and_intrinsics(loaded):
    _, w, _ = loaded
    cams = [e for e in w.entities.values() if e.type.value == "sensor"]
    assert len(cams) == 32
    for c in cams:
        p = c.custom_properties
        assert p["frame"] == "session-local" and p["pose"]["convention"] and len(p["pose"]["R"]) == 3
        assert len(c.observations[0].data_hash) == 64 and p["intrinsics"]["image_resolution"] == [1024, 768]


def test_correcting_the_cloud_recomputes_only_the_reconstruction_entity(loaded):
    _, w, _ = loaded
    plan = plan_geometry_change(w, [GEOM])
    assert plan.recompute == {"south-building-sparse-reconstruction"} and not plan.aggregates
    assert len(plan.untouched) == len(w.entities) - 1                       # 32 cameras and 3 unknown regions untouched


def test_a_corrupted_artifact_is_caught_and_blocks_persistence(loaded):
    from world_ir.validation_policy import blocking_issues

    _, w, real = loaded
    g = w.geometries[GEOM]
    data = bytearray(real.get(g.data_uri))
    data[100] ^= 0xFF
    bad = MemoryArtifactStore()
    bad_uri, _ = bad.put(bytes(data))
    w2 = WorldIR.from_json(w.to_json())
    w2.geometries[GEOM].data_uri = bad_uri                                  # bytes no longer match data_hash
    rep = validate_world_ir(w2, artifact_store=bad)
    assert not may_persist(rep)
    assert "geometry_payload_hash_mismatch" in {i.code for i in blocking_issues(rep, "persist")}
