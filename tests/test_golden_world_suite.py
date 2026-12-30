"""Golden world: the real South Building WorldIR, end to end (evidence -> world -> correction -> new version -> reload).

Everything here runs on committed real evidence (32 photographs, COLMAP reference model) and the committed world
built from it. Synthetic data is not used for any claim in this file.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from world_ir.artifact_store import FileArtifactStore
from world_ir.building_stages import ElementState, building_coverage, element_states
from world_ir.consistency import consistency_findings
from world_ir.invalidation import plan_geometry_change
from world_ir.provenance_graph import build_provenance_graph
from world_ir.quality_summary import quality_summary
from world_ir.schema_v1 import Vector3
from world_ir.validation import validate_world_ir
from world_ir.validation_policy import evaluate
from world_ir.world_v1 import WorldIR
from worldstore.store import WorldStore

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "datasets" / "south_building" / "runs" / "worldir"
GEOM, SPARSE = "geom-south-building-sparse-cloud", "south-building-sparse-reconstruction"

pytestmark = [
    pytest.mark.requires("dataset:south_building"),
    pytest.mark.skipif(not (OUT / "world.json").is_file(), reason="run scripts/build_south_building_worldir.py --build"),
]


@pytest.fixture(scope="module")
def golden():
    store = FileArtifactStore(OUT / "artifacts")
    return WorldIR.from_json((OUT / "world.json").read_text(encoding="utf-8")), store


def test_evidence_to_entity_and_camera_to_geometry_traceability(golden):
    w, _ = golden
    g = build_provenance_graph(w)
    images = sorted(json.loads((REPO / "datasets/south_building/MANIFEST.json").read_text(encoding="utf-8"))["committed_subset"]["images"], key=lambda i: i["file"])
    assert g.evidence_for(SPARSE) == [i["file"] for i in images]                       # all 32 committed photographs, by name
    assert g.cameras_for(GEOM) == sorted(f"camera-{Path(i['file']).stem}" for i in images)
    assert g.jobs_for(SPARSE) == ["south-building-reference-model"] and g.versions_for(GEOM) == ["1"]
    assert g.incomplete == []                                                           # nothing in this world lacks a recorded source
    d = g.dependents_of_evidence("P1180141.JPG")
    assert d["geometry"] == [GEOM] and SPARSE in d["entity"] and d["camera"] == ["camera-P1180141"]


def test_validation_policy_quality_consistency_and_coverage_agree_on_what_is_known(golden):
    w, store = golden
    decision = evaluate(validate_world_ir(w, artifact_store=store))
    assert decision.may_persist and decision.may_compile and decision.may_export and not decision.warnings
    assert consistency_findings(w, store) == []
    q = quality_summary(w, store)
    assert q["entities"][SPARSE]["evidence_kind"] == "reconstructed_multi_view" and q["entities"][SPARSE]["evidence_count"] == 32
    assert q["entities"][SPARSE]["confidence"]["semantics"] == "unmeasured"                 # no confidence was ever recorded: say so
    assert q["with_stored_covariance"] == 0 and q["scale"] == "relative" and q["provenance_gaps"] == []
    assert {v["evidence_kind"] for k, v in q["entities"].items() if k.startswith("unobserved")} == {"unknown"}
    cov = building_coverage(w, store)
    assert cov["element_states"] == {"not_applicable": 32, "not_observed": 3, "reconstructed_validated": 1}
    assert cov["evidence"]["evidence_without_a_camera"] == [] and cov["point_cloud"]["points"] == 20242
    assert cov["rooms"]["count"] == cov["storeys"]["count"] == cov["openings"]["count"] == 0       # nothing structural was derived
    assert set(cov["unknown_regions"]) == {"unobserved-interior", "unobserved-facades-and-roof", "unobserved-building-structure"}


def test_no_metric_claim_exists_anywhere_in_the_relative_world(golden):
    w, _ = golden
    g = w.geometries[GEOM]
    assert (g.frame, g.units, g.metric_status) == ("session-local", "model_unit", "relative")
    assert not any(e.custom_properties.get("units") not in (None, "model_unit") for e in w.entities.values())
    assert "metric scale" in w.metadata["not_claimed"] and w.metadata["scale"]["state"] == "relative"


def test_correction_creates_a_new_version_selectively_and_the_old_version_is_preserved(golden, tmp_path):
    import pytest as _pt

    from world_ir.validation_policy import PolicyBlockedError

    w1, store = golden
    with _pt.raises(PolicyBlockedError):                                              # the store cannot see payloads it was not told about
        WorldStore(tmp_path / 'strict').save_version(w1, parent=None, enforce_policy=True)
    ws = WorldStore(tmp_path / "ws")
    v1 = ws.save_version(w1, parent=None, version_id="v-golden-1", enforce_policy=True, payload_store=store)

    w2 = copy.deepcopy(w1)                                                           # a correction: the cloud's declared bounds are revised
    g = w2.geometries[GEOM]
    g.bounds_max = Vector3(g.bounds_max.x + 1.0, g.bounds_max.y, g.bounds_max.z)
    w2.version = 2
    plan = plan_geometry_change(w2, [GEOM])
    assert plan.recompute == {SPARSE} and plan.aggregates == frozenset() and len(plan.untouched) == len(w2.entities) - 1
    assert not any(c.startswith("camera-") for c in plan.recompute | plan.aggregates)            # the 32 cameras are not recomputed
    v2 = ws.save_version(w2, parent=v1.version_id, version_id="v-golden-2")
    assert v2.parent == "v-golden-1" and v2.changed_geometry_ids == [GEOM]
    assert ws.load_version("v-golden-1").geometries[GEOM].bounds_max.x == w1.geometries[GEOM].bounds_max.x       # v1 untouched
    assert ws.load_version("v-golden-2").geometries[GEOM].bounds_max.x == w1.geometries[GEOM].bounds_max.x + 1.0
    # the corrected world's declared bounds no longer match its payload, and the payload gate says so
    d = evaluate(validate_world_ir(w2, artifact_store=store))
    assert d.may_persist and not d.may_export and not d.may_compile                   # payload intact: storable; claim wrong: not exportable


def test_fresh_process_reload_reproduces_the_world_byte_for_byte():
    p = subprocess.run([sys.executable, str(REPO / "scripts" / "build_south_building_worldir.py"), "--verify"],
                       capture_output=True, text=True, cwd=REPO, timeout=300)
    assert p.returncode == 0, p.stderr[-800:]
    assert "reloaded_from_disk\": true" in p.stdout and "valid: True" in p.stdout and "persist blockers: 0" in p.stdout


def test_element_states_for_the_golden_world(golden):
    w, store = golden
    st = element_states(w, store)
    assert st[SPARSE] is ElementState.RECONSTRUCTED_VALIDATED
    assert all(st[e] is ElementState.NOT_APPLICABLE for e in st if e.startswith("camera-"))
    assert element_states(w)[SPARSE] is ElementState.RECONSTRUCTED_UNVERIFIED                     # without the payload store it cannot be validated
