"""Explanations and export lineage: what the world knows, lacks, contradicts and cannot support."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.incremental_invalidation_benchmark import build_building
from world_ir.artifact_store import FileArtifactStore
from world_ir.canonical import canonical_hash
from world_ir.explain import explain_entity, explain_world, export_manifest
from world_ir.schema_v1 import Vector3
from world_ir.validation import validate_world_ir
from world_ir.validation_policy import evaluate
from world_ir.world_v1 import WorldIR

OUT = Path(__file__).resolve().parent.parent / "datasets" / "south_building" / "runs" / "worldir"
GEOM, SPARSE = "geom-south-building-sparse-cloud", "south-building-sparse-reconstruction"
golden_only = pytest.mark.skipif(not (OUT / "world.json").is_file(), reason="run scripts/build_south_building_worldir.py --build")


@pytest.fixture(scope="module")
def golden():
    return WorldIR.from_json((OUT / "world.json").read_text(encoding="utf-8")), FileArtifactStore(OUT / "artifacts")


@golden_only
def test_golden_world_explanation_separates_known_unknown_incomplete_and_unsupported(golden):
    w, store = golden
    ex = explain_world(w, store)
    assert ex["schema"] == "worldir.explanation/1" and ex["scale"] == "relative"
    assert [k["subject"] for k in ex["known"]] == [SPARSE]
    assert {u["subject"] for u in ex["unknown"] if u["code"] == "not_observed"} == {"unobserved-interior", "unobserved-facades-and-roof", "unobserved-building-structure"}
    assert sum(1 for u in ex["unknown"] if u["code"] == "stage_not_derived") == 10          # no storey, wall, room or opening was invented
    assert any(i["code"] == "confidence_unmeasured" and i["subject"] == SPARSE for i in ex["incomplete"])
    assert ex["inconsistent"] == []
    assert [u["subject"] for u in ex["unsupported"]] == [SPARSE] and set(ex["unsupported"][0]["operations"]) == {"surface_area", "export_mesh"}
    assert ex["summary"]["known"] == 1 and "NOT a fraction of the physical building" in ex["methodology"]
    json.dumps(ex)                                                                            # plain JSON types only


@golden_only
def test_explain_entity_traces_lineage_and_names_what_a_change_would_touch(golden):
    w, store = golden
    e = explain_entity(w, SPARSE, store)
    assert len(e["lineage"]["evidence"]) == 32 and e["lineage"]["jobs"] == ["south-building-reference-model"] and e["lineage"]["versions"] == ["1"]
    assert e["state"] == "reconstructed_validated" and e["findings"] == []
    assert e["representations"]["point_sampling"] == GEOM and e["representations"]["surface_area"] is None and e["representations"]["export_mesh"] is None
    assert e["if_changed"] == {"recompute": [], "aggregates": [], "relationships_to_recheck": []}


@golden_only
def test_export_manifest_ties_an_export_to_the_world_it_came_from_and_lists_what_it_could_not_export(golden):
    w, store = golden
    m = export_manifest(w, "gltf", store, evaluate(validate_world_ir(w, artifact_store=store)).to_dict())
    assert m["canonical_hash"] == canonical_hash(w) and len(m["evidence_items"]) == 32 and m["scale"] == "relative"
    assert m["geometry_payload_hashes"] == {GEOM: w.geometries[GEOM].data_hash}
    assert [n["entity"] for n in m["not_exported"]] == [SPARSE] and "not exported as a mesh" in m["not_exported"][0]["why"]
    assert m["policy"]["may_export"] is True and len(m["unknown_regions"]) == 3
    pc = export_manifest(w, "pointcloud-note", store)                                          # a non-mesh format does not skip the cloud
    assert pc["not_exported"] == [] and pc["representation_used"] == {SPARSE: None}


def test_inconsistencies_and_missing_evidence_are_explained_not_hidden():
    w = build_building(1, 2)
    g = w.geometries["g-door-0-0"]
    w.geometries["g-door-0-0"].bounds_min, g.bounds_max = Vector3(60, 60, 0), Vector3(61, 61, 2)         # the door left its wall
    ex = explain_world(w)
    codes = {i["code"] for i in ex["inconsistent"]}
    assert "opening_outside_host" in codes and all(i["status"] in ("confirmed", "suspected") and i["resolution"] for i in ex["inconsistent"])
    assert {i["code"] for i in ex["incomplete"]} >= {"reconstructed_unverified", "confidence_unmeasured"} or ex["incomplete"]
    e = explain_entity(w, "door-0-0")
    assert any(f["code"] == "opening_outside_host" for f in e["findings"]) and ["door-0-0", "wall-0-0-0", "part_of"] in e["if_changed"]["relationships_to_recheck"]


def test_manifest_for_a_mesh_format_reports_entities_that_have_no_mesh():
    m = export_manifest(build_building(1, 1), "gltf")
    assert m["representation_used"] == {} and len(m["not_exported"]) == len([1 for e in build_building(1, 1).entities.values() if e.geometry_ids])
