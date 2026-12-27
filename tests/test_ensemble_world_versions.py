"""Lane L4: ensemble runs in world versions, hypotheses through fusion, observed/inferred/generated kept apart."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from provenance import Provenance
from world_ir import (
    Entity,
    EntityType,
    WorldIR,
    attach_competing_hypothesis,
    get_competing_hypotheses,
)
from world_ir.compose import compose_worlds
from world_ir.corrections import merge_entities
from world_ir.hypotheses import CompetingHypothesis, record_ensemble_run
from world_ir.incremental import apply_incremental_update
from world_ir.provenance_graph import build_provenance_graph
from world_ir.schema_v1 import Geometry, GeometryType, Observation, Vector3
from world_ir.uncertainty_model import EpistemicState, propagate_entity_uncertainty
from worldstore.proposals import accept_proposal, propose_update
from worldstore.store import WorldStore

PHOTO = hashlib.sha256(b"photo-1").hexdigest()


def _members():
    return [
        {"model": "depth_a", "revision": "rev-a", "input_sha256": [PHOTO], "data": b"depth from a"},
        {"model": "depth_b", "revision": "rev-b", "input_sha256": [PHOTO], "data": b"depth from b"},
    ]


def _world_with_run(store):
    world = WorldIR(id="w1")
    record_ensemble_run(world, store.artifacts, "run-1", "depth", _members(),
                        fused={"method": "weighted_median", "data": b"fused depth"})
    return world


def test_run_reloads_unchanged_after_restart(tmp_path):
    store = WorldStore(tmp_path)
    world = _world_with_run(store)
    version = store.save_version(world, parent=None)

    reopened = WorldStore(tmp_path)
    loaded = reopened.load_version(version.version_id)
    run = loaded.metadata["ensemble_runs"]["run-1"]

    assert run == world.metadata["ensemble_runs"]["run-1"]
    assert [(m["model"], m["revision"], m["input_sha256"]) for m in run["members"]] == [
        ("depth_a", "rev-a", [PHOTO]), ("depth_b", "rev-b", [PHOTO])]
    for member, original in zip(run["members"], _members()):
        data = reopened.artifacts.get(member["output_uri"])
        assert data == original["data"]
        assert hashlib.sha256(data).hexdigest() == member["output_sha256"]
    assert run["fused"]["member_output_sha256"] == [m["output_sha256"] for m in run["members"]]
    assert reopened.verify_version(version.version_id) == []


def test_run_reloads_unchanged_in_a_new_process(tmp_path):
    """Actual restart: a fresh interpreter (no shared in-memory store) loads the version and its outputs."""
    store = WorldStore(tmp_path)
    world = _world_with_run(store)
    version = store.save_version(world, parent=None)
    expected = world.metadata["ensemble_runs"]["run-1"]

    code = (
        "import hashlib, json, sys\n"
        "from worldstore.store import WorldStore\n"
        "store = WorldStore(sys.argv[1])\n"
        "loaded = store.load_version(sys.argv[2])\n"
        "run = loaded.metadata['ensemble_runs']['run-1']\n"
        "digests = [hashlib.sha256(store.artifacts.get(m['output_uri'])).hexdigest() for m in run['members']]\n"
        "digests.append(hashlib.sha256(store.artifacts.get(run['fused']['output_uri'])).hexdigest())\n"
        "print(json.dumps({'run': run, 'digests': digests, 'failures': store.verify_version(sys.argv[2])}))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code, str(tmp_path), version.version_id],
                          cwd=Path(__file__).resolve().parent.parent, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout.strip().splitlines()[-1])

    assert got["run"] == expected
    assert got["digests"] == [m["output_sha256"] for m in expected["members"]] + [expected["fused"]["output_sha256"]]
    assert got["failures"] == []


def test_generated_member_fuses_as_generated_never_inferred(tmp_path):
    store = WorldStore(tmp_path)
    world = WorldIR(id="w1")
    record_ensemble_run(world, store.artifacts, "run-gen", "depth",
                        [{**_members()[0], "provenance": Provenance.GENERATED}, _members()[1]],
                        fused={"method": "weighted_median", "data": b"fused depth"})

    run = world.metadata["ensemble_runs"]["run-gen"]
    assert run["members"][0]["provenance"] == Provenance.GENERATED.value
    assert run["members"][1]["provenance"] == Provenance.INFERRED.value
    assert run["fused"]["provenance"] == Provenance.GENERATED.value


def test_missing_hypothesis_confidence_is_unknown_not_invented_half():
    assert CompetingHypothesis.from_dict({}).confidence == 0.0
    assert CompetingHypothesis.from_dict({"confidence": None}).confidence == 0.0
    assert CompetingHypothesis.from_dict({"confidence": 0.5}).confidence == 0.5  # an explicit legacy value is preserved


def test_verify_version_reports_lost_model_output(tmp_path):
    store = WorldStore(tmp_path)
    world = _world_with_run(store)
    version = store.save_version(world, parent=None)
    sha = world.metadata["ensemble_runs"]["run-1"]["members"][0]["output_sha256"]
    (tmp_path / "artifacts" / sha[:2] / f"{sha}.bin").write_bytes(b"tampered")

    [failure] = WorldStore(tmp_path).verify_version(version.version_id)
    assert "depth_a" in failure["reason"]


def test_run_record_is_refused_when_untraceable_or_observed(tmp_path):
    store = WorldStore(tmp_path)
    world = _world_with_run(store)
    with pytest.raises(ValueError, match="already"):
        record_ensemble_run(world, store.artifacts, "run-1", "depth", _members())
    for bad in ({"revision": ""}, {"input_sha256": []}, {"input_sha256": ["nope"]},
                {"provenance": Provenance.OBSERVED}, {"output_sha256": "0" * 64}):
        with pytest.raises(ValueError):
            record_ensemble_run(world, store.artifacts, "run-2", "depth", [{**_members()[0], **bad}])
    assert list(world.metadata["ensemble_runs"]) == ["run-1"]


def test_provenance_graph_traces_fused_output_to_photo_and_every_member(tmp_path):
    world = _world_with_run(WorldStore(tmp_path))
    run = world.metadata["ensemble_runs"]["run-1"]
    graph = build_provenance_graph(world)
    upstream = graph.upstream(f"output:{run['fused']['output_sha256']}")
    assert upstream == {f"evidence:sha256:{PHOTO}", *(f"output:{m['output_sha256']}" for m in run["members"])}


def test_compose_keeps_each_source_world_run(tmp_path):
    store = WorldStore(tmp_path)
    first, second = _world_with_run(store), _world_with_run(store)
    out = compose_worlds([("w1", "one", first, 0, 0, 0, 1), ("w2", "two", second, 9, 0, 0, 1)],
                         name="both", kind="neighbourhood")
    assert sorted(out.metadata["ensemble_runs"]) == ["w1:run-1", "w2:run-1"]


def _chair(eid, role, producer):
    entity = Entity(id=eid, type=EntityType.FURNITURE, name=eid, custom_properties={"bounding_box": [[0, 0, 0], [1, 1, 1]]})
    attach_competing_hypothesis(entity, "classification", {"entity_class": role}, producer, 0.7)
    return entity


def _producers(entity):
    return sorted(h.producer for h in get_competing_hypotheses(entity, "classification"))


def test_merging_entities_keeps_every_alternative():
    world = WorldIR(id="w", entities={"a": _chair("a", "chair", "model_a"), "b": _chair("b", "stool", "model_b")})
    merge_entities(world, "a", ["b"])
    assert _producers(world.entities["a"]) == ["model_a", "model_b"]
    active = [h for h in get_competing_hypotheses(world.entities["a"], "classification") if h.is_active]
    assert [h.producer for h in active] == ["model_a"]
    assert world.entities["a"].custom_properties["hypotheses"]["classification"]["target_id"] == "a"


def test_incremental_update_keeps_earlier_alternatives():
    base = WorldIR(id="w", entities={"a": _chair("a", "chair", "model_a")})
    update = _chair("a", "stool", "model_b")
    result = apply_incremental_update(base, [update])
    world = result.new_world
    assert _producers(world.entities["a"]) == ["model_a", "model_b"]
    assert _producers(update) == ["model_b"] and _producers(base.entities["a"]) == ["model_a"]


@pytest.mark.parametrize("provenance,state", [
    (Provenance.OBSERVED, EpistemicState.DIRECTLY_OBSERVED),
    (Provenance.INFERRED, EpistemicState.SEMANTICALLY_INFERRED),
    (Provenance.GENERATED, EpistemicState.GENERATED),
])
def test_observed_inferred_generated_stay_distinct(provenance, state, tmp_path):
    entity = Entity(id="e", type=EntityType.FURNITURE, name="e", provenance=provenance, semantic_labels=["chair"])
    attach_competing_hypothesis(entity, "classification", {"entity_class": "chair"}, "m", 0.7, provenance=provenance)
    store = WorldStore(tmp_path)
    version = store.save_version(WorldIR(id="w", entities={"e": entity}), parent=None)
    loaded = WorldStore(tmp_path).load_version(version.version_id)

    profile = propagate_entity_uncertainty(loaded, "e")
    assert profile.existence.state is state and profile.semantic.state is state
    assert get_competing_hypotheses(loaded.entities["e"], "classification")[0].provenance is provenance


@pytest.mark.parametrize("provenance,state", [
    (Provenance.OBSERVED, EpistemicState.DIRECTLY_OBSERVED),
    (Provenance.INFERRED, EpistemicState.GEOMETRICALLY_INFERRED),
    (Provenance.GENERATED, EpistemicState.GENERATED),
])
def test_facets_keep_provenance_state_when_confidence_unmeasured(provenance, state):
    """With geometry attached but no measured confidence, facets keep their provenance state and confidence stays None."""
    entity = Entity(id="e", type=EntityType.FURNITURE, name="e", provenance=provenance,
                    semantic_labels=["chair"], geometry_ids=["g"])
    geom = Geometry(id="g", type=GeometryType.BOX, bounds_min=Vector3(0, 0, 0), bounds_max=Vector3(1, 1, 1),
                    provenance=provenance)
    world = WorldIR(id="w", entities={"e": entity}, geometries={"g": geom})

    profile = propagate_entity_uncertainty(world, "e")
    assert profile.existence.state is state and profile.existence.confidence is None
    assert profile.geometry.state is state and profile.geometry.confidence is None
    assert profile.position.state is state and profile.position.confidence is None
    assert profile.dimensions.state is state
    if provenance is Provenance.GENERATED:
        assert profile.semantic.state is state
    elif provenance is Provenance.INFERRED:
        assert profile.semantic.state is EpistemicState.SEMANTICALLY_INFERRED


def test_generated_semantic_stays_generated_with_fallback_label():
    entity = Entity(id="e", type=EntityType.FURNITURE, name="e", provenance=Provenance.GENERATED,
                    semantic_labels=["unknown"])
    profile = propagate_entity_uncertainty(WorldIR(id="w", entities={"e": entity}), "e")
    assert profile.semantic.state is EpistemicState.GENERATED
    assert profile.existence.state is EpistemicState.GENERATED


def test_unrecognised_hypothesis_provenance_is_unknown_not_inferred():
    assert CompetingHypothesis.from_dict({"provenance": "measured_by_vibes"}).provenance is Provenance.UNKNOWN


def test_accepting_a_scan_keeps_the_base_alternatives(tmp_path):
    store = WorldStore(tmp_path)

    def world(producer, x, observations):
        geom = Geometry(id="g", type=GeometryType.BOX, bounds_min=Vector3(0, 0, 0), bounds_max=Vector3(x, 1, 1))
        chair = _chair("a", "chair", producer)
        chair.geometry_ids = ["g"]
        chair.observations = [Observation(id=o, sensor_type="camera") for o in observations]
        return WorldIR(id="w", entities={"a": chair}, geometries={"g": geom})

    base = store.save_version(world("model_a", 1, ["o1"]), parent=None)
    proposal = propose_update(store, base.version_id, world("model_b", 2, ["o1", "o2"]))
    adopted = accept_proposal(store, proposal.proposal_id, ["a"], override_conflicts=["a"], reason="new scan")

    assert _producers(store.load_version(adopted.version_id).entities["a"]) == ["model_a", "model_b"]
