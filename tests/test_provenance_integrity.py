"""Provenance integrity tests (Swarm-2-Lead).

Covers the full fact-traceability requirement: every reconstructed fact must be
traceable to its source evidence.

  * artifact identity & content hashing (deterministic, dedup by content)
  * transformation history (pipeline step, algorithm, model version, timestamp,
    processing metadata, confidence provenance -- nothing invented)
  * source -> derived-artifact relationships
  * timestamps + processing metadata preserved
  * algorithm + model versions tracked
  * confidence / uncertainty provenance (never invented; "none" when unmeasured)
  * provenance survives WorldIR serialization (version creation) and restart
  * provenance survives export: artifact integrity / tamper detection
"""

from __future__ import annotations

import hashlib

import pytest

from provenance import Provenance
from world_ir.artifact_store import MemoryArtifactStore
from world_ir.provenance_graph import (
    ArtifactRef,
    ProvenanceArtifactRegistry,
    TransformationRecord,
    artifact_ref_for_bytes,
    attach_artifacts_to_graph,
    build_artifact_registry,
    persist_registry_to_world,
    restore_registry_from_world,
    verify_artifact_integrity,
)
from world_ir.schema_v1 import Geometry, GeometryType, Observation
from world_ir.world_v1 import WorldIR

# --------------------------------------------------------------------------- helpers


def _geom(
    gid: str, data_uri: str, data_hash: str, kind: str = "mesh", created_in_version=None
) -> Geometry:
    return Geometry(
        id=gid,
        type=GeometryType.MESH if kind == "mesh" else GeometryType.POINT_CLOUD,
        data_uri=data_uri,
        data_hash=data_hash,
        provenance=Provenance.RECONSTRUCTED,
        evidence_ids=[f"ev-{gid}"],
        created_in_version=created_in_version,
    )


def _obs(oid: str, data_uri: str, data_hash: str, timestamp: float = 100.0) -> Observation:
    return Observation(
        id=oid,
        sensor_type="camera",
        timestamp=timestamp,
        data_uri=data_uri,
        data_hash=data_hash,
        confidence=0.9,
    )


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- artifact identity & content hashing


def test_artifact_ref_is_content_addressed_and_deterministic():
    a = artifact_ref_for_bytes(b"same-bytes", "image", "src/img1.jpg")
    b = artifact_ref_for_bytes(b"same-bytes", "image", "src/img2.jpg")
    assert a.sha256 == b.sha256
    assert a.uri == f"artifact://{a.sha256}"
    assert a.content_key() == a.sha256


def test_artifact_ref_different_bytes_different_digest():
    a = artifact_ref_for_bytes(b"alpha", "image")
    b = artifact_ref_for_bytes(b"beta", "image")
    assert a.sha256 != b.sha256


def test_artifact_ref_validates_digest_and_size():
    with pytest.raises(ValueError):
        ArtifactRef(kind="image", sha256="not-a-digest", size_bytes=1)
    with pytest.raises(ValueError):
        ArtifactRef(kind="image", sha256=_digest("x"), size_bytes=-1)
    with pytest.raises(ValueError):
        ArtifactRef(kind="not_a_kind", sha256=_digest("x"), size_bytes=1)


def test_registry_dedup_by_content():
    reg = ProvenanceArtifactRegistry()
    ref = artifact_ref_for_bytes(b"payload", "point_cloud")
    k1 = reg.register_artifact(ref)
    k2 = reg.register_artifact(artifact_ref_for_bytes(b"payload", "point_cloud"))
    assert k1 == k2 == ref.sha256
    assert len(reg.all_artifacts()) == 1


def test_registry_all_artifacts_deterministic_order():
    reg = ProvenanceArtifactRegistry()
    reg.register_artifact(artifact_ref_for_bytes(b"b", "image"))
    reg.register_artifact(artifact_ref_for_bytes(b"a", "video"))
    ids = [a.sha256 for a in reg.all_artifacts()]
    assert ids == sorted(ids)


# --------------------------------------------------------------------------- transformation history


def test_transformation_record_tracks_step_algorithm_version():
    ref = artifact_ref_for_bytes(b"mesh-bytes", "mesh")
    rec = TransformationRecord(
        transformation_id="xform-1",
        pipeline_step="reconstruction",
        algorithm="colmap_sfm",
        model_version="colmap/3.9",
        source_artifact_refs=(),
        derived_artifact_ref=ref,
        timestamp=1_700_000_000.0,
        processing_metadata={"downscale": 2, "eps": 1e-4},
        confidence_provenance="propagated",
    )
    assert rec.pipeline_step == "reconstruction"
    assert rec.algorithm == "colmap_sfm"
    assert rec.model_version == "colmap/3.9"
    assert rec.timestamp == 1_700_000_000.0
    assert rec.processing_metadata == {"downscale": 2, "eps": 1e-4}
    assert rec.confidence_provenance == "propagated"


def test_transformation_record_round_trips():
    ref = artifact_ref_for_bytes(b"mesh-bytes", "mesh")
    rec = TransformationRecord(
        transformation_id="xform-1",
        pipeline_step="export",
        algorithm="usd_exporter",
        model_version="usd/v1",
        source_artifact_refs=(ref,),
        derived_artifact_ref=artifact_ref_for_bytes(b"usd", "export"),
        timestamp=0.0,
        processing_metadata={"stage": "final"},
        confidence_provenance="none",
    )
    restored = TransformationRecord.from_dict(rec.to_dict())
    assert restored == rec


def test_transformation_rejects_invalid_step_and_confidence_provenance():
    ref = artifact_ref_for_bytes(b"x", "image")
    with pytest.raises(ValueError):
        TransformationRecord(
            transformation_id="t",
            pipeline_step="not_a_step",
            algorithm="a",
            model_version="v",
            source_artifact_refs=(),
            derived_artifact_ref=ref,
        )
    with pytest.raises(ValueError):
        TransformationRecord(
            transformation_id="t",
            pipeline_step="export",
            algorithm="a",
            model_version="v",
            source_artifact_refs=(),
            derived_artifact_ref=ref,
            confidence_provenance="invented",
        )


def test_registry_records_transformation_and_links_sources_to_output():
    reg = ProvenanceArtifactRegistry()
    src = artifact_ref_for_bytes(b"photo", "image", "src/photo.jpg")
    out = artifact_ref_for_bytes(b"mesh", "mesh")
    reg.record_transformation(
        TransformationRecord(
            transformation_id="t-1",
            pipeline_step="reconstruction",
            algorithm="colmap_sfm",
            model_version="colmap/3.9",
            source_artifact_refs=(src,),
            derived_artifact_ref=out,
            timestamp=1_700_000_000.0,
            processing_metadata={},
            confidence_provenance="propagated",
        )
    )
    # source -> derived relationship
    derived = reg.derived_from("src/photo.jpg")
    assert any(d.sha256 == out.sha256 for d in derived)
    # derived -> sources
    sources = reg.sources_of(out.sha256)
    assert any(s.sha256 == src.sha256 for s in sources)
    # transformation lookup
    xforms = reg.transformations_for(out.sha256)
    assert len(xforms) == 1 and xforms[0].transformation_id == "t-1"
    # by step
    assert len(reg.transformations_by_step("reconstruction")) == 1
    assert reg.transformations_by_step("export") == []


# --------------------------------------------------------------------------- timestamps + processing metadata


def test_timestamps_and_processing_metadata_are_preserved_not_invented():
    reg = ProvenanceArtifactRegistry()
    ref = artifact_ref_for_bytes(b"data", "observation")
    rec = TransformationRecord(
        transformation_id="t",
        pipeline_step="ingestion",
        algorithm="capture",
        model_version="v1",
        source_artifact_refs=(),
        derived_artifact_ref=ref,
        timestamp=0.0,  # not recorded -> 0.0, never a fabricated wall clock
        processing_metadata={"sensor": "iphone", "focal_mm": 26},
        confidence_provenance="none",
    )
    reg.record_transformation(rec)
    stored = reg.transformations_for(ref.sha256)[0]
    assert stored.timestamp == 0.0
    assert stored.processing_metadata == {"sensor": "iphone", "focal_mm": 26}
    assert stored.confidence_provenance == "none"


# --------------------------------------------------------------------------- graph integration


def test_attach_artifacts_to_graph_adds_nodes_and_edges():
    reg = ProvenanceArtifactRegistry()
    src = artifact_ref_for_bytes(b"photo", "image", "src/photo.jpg")
    out = artifact_ref_for_bytes(b"mesh", "mesh")
    reg.record_transformation(
        TransformationRecord(
            transformation_id="t-1",
            pipeline_step="reconstruction",
            algorithm="colmap_sfm",
            model_version="colmap/3.9",
            source_artifact_refs=(src,),
            derived_artifact_ref=out,
            timestamp=0.0,
            processing_metadata={},
            confidence_provenance="none",
        )
    )
    g = __import__("world_ir.provenance_graph", fromlist=["ProvenanceGraph"]).ProvenanceGraph()
    attach_artifacts_to_graph(g, reg)
    assert f"artifact:{out.sha256}" in g.nodes
    assert f"artifact:{src.sha256}" in g.nodes
    assert "transformation:t-1" in g.nodes
    rels = {r for _, _, r in g.edges}
    assert "derived_from" in rels
    assert "consumed_by" in rels
    assert "produced_by" in rels


# --------------------------------------------------------------------------- persistence across version / restart / export


def test_registry_persists_on_world_metadata_and_round_trips():
    world = WorldIR(id="world-1", name="w")
    g = _geom("geom-1", "file:///a/mesh.ply", _digest("mesh-bytes"), created_in_version=1)
    world.geometries["geom-1"] = g
    reg = build_artifact_registry(world)
    assert len(reg.all_artifacts()) == 1
    persist_registry_to_world(world, reg)

    # simulate version creation / restart: serialize + reload
    reloaded = WorldIR.from_dict(world.to_dict())
    reg2 = restore_registry_from_world(reloaded)
    assert len(reg2.all_artifacts()) == 1
    art = reg2.artifact(_digest("mesh-bytes"))
    assert art is not None and art.kind == "mesh"
    assert art.source_uri == "file:///a/mesh.ply"


def test_world_without_provenance_artifacts_restores_empty_registry():
    world = WorldIR(id="world-2")
    reg = restore_registry_from_world(world)
    assert len(reg.all_artifacts()) == 0
    assert reg.transformations == []


def test_artifact_integrity_passes_for_intact_store():
    store = MemoryArtifactStore()
    store.put(b"mesh-bytes")
    reg = ProvenanceArtifactRegistry()
    reg.register_artifact(artifact_ref_for_bytes(b"mesh-bytes", "mesh"))
    assert verify_artifact_integrity(store, reg) == []


def test_artifact_integrity_detects_tampered_and_missing_artifacts():
    store = MemoryArtifactStore()
    store.put(b"mesh-bytes")
    reg = ProvenanceArtifactRegistry()
    reg.register_artifact(artifact_ref_for_bytes(b"mesh-bytes", "mesh"))
    # tamper: overwrite bytes under same digest uri -> hash mismatch
    store._blobs[_digest("mesh-bytes")] = b"tampered"
    failures = verify_artifact_integrity(store, reg)
    assert len(failures) == 1
    assert failures[0]["artifact"] == _digest("mesh-bytes")
    assert "hash mismatch" in failures[0]["reason"]
    # missing artifact
    reg2 = ProvenanceArtifactRegistry()
    reg2.register_artifact(artifact_ref_for_bytes(b"gone", "export"))
    failures2 = verify_artifact_integrity(store, reg2)
    assert any("missing from store" in f["reason"] for f in failures2)


# --------------------------------------------------------------------------- confidence / uncertainty provenance (never invented)


def test_confidence_provenance_none_when_unmeasured():
    reg = ProvenanceArtifactRegistry()
    ref = artifact_ref_for_bytes(b"data", "observation")
    rec = TransformationRecord(
        transformation_id="t",
        pipeline_step="ingestion",
        algorithm="capture",
        model_version="v1",
        source_artifact_refs=(),
        derived_artifact_ref=ref,
        timestamp=0.0,
        processing_metadata={},
        confidence_provenance="none",
    )
    reg.record_transformation(rec)
    assert reg.transformations_for(ref.sha256)[0].confidence_provenance == "none"


def test_confidence_provenance_accepts_measured_propagated_calibrated():
    reg = ProvenanceArtifactRegistry()
    ref = artifact_ref_for_bytes(b"data", "observation")
    for prov in ("measured", "propagated", "calibrated"):
        rec = TransformationRecord(
            transformation_id=f"t-{prov}",
            pipeline_step="ingestion",
            algorithm="capture",
            model_version="v1",
            source_artifact_refs=(),
            derived_artifact_ref=ref,
            timestamp=0.0,
            processing_metadata={},
            confidence_provenance=prov,
        )
        reg.record_transformation(rec)
    assert len(reg.transformations) == 3


# --------------------------------------------------------------------------- full provenance graph build keeps lineage


def test_build_provenance_graph_records_ensemble_outputs_as_artifacts():
    world = WorldIR(id="world-3")
    world.metadata["ensemble_runs"] = {
        "depth:job-1": {
            "task": "depth",
            "members": [
                {
                    "model": "engine-a",
                    "revision": "rev-1",
                    "input_sha256": [_digest("photo1")],
                    "output_sha256": _digest("out-a"),
                    "provenance": "INFERRED",
                },
            ],
            "fused": {
                "method": "inverse_variance_weighted",
                "output_sha256": _digest("fused"),
                "member_output_sha256": [_digest("out-a")],
                "provenance": "ESTIMATED",
            },
        }
    }
    reg = build_artifact_registry(world)
    fused = reg.artifact(_digest("fused"))
    assert fused is not None and fused.kind == "fused_output"
    out_a = reg.artifact(_digest("out-a"))
    assert out_a is not None
    xforms = reg.transformations_by_step("reconstruction")
    assert any("ensemble" in (t.algorithm or "") for t in xforms)
