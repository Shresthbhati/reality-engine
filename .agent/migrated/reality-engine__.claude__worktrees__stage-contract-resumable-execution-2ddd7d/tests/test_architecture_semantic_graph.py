"""Support / penetration / stair-storey relations, confidence bounds, identity doubt, level planes, circulation."""

from __future__ import annotations

from benchmarks.architecture_relation_benchmark import building, score
from world_ir.architecture_checks import architecture_findings, plane_orientation_findings
from world_ir.artifact_store import FileArtifactStore
from world_ir.entity_reid import MatchKind, reidentify_entities
from world_ir.geometry_data import PointCloudData
from world_ir.relationship_inference import apply_relations, infer_all
from world_ir.schema_v1 import Entity, Geometry, GeometryType, RelationshipKind, Vector3
from world_ir.schema_v1 import EntityType as T
from world_ir.spatial_geometry import RelationEvidence as E
from world_ir.validation import validate_world_ir
from world_ir.world_v1 import WorldIR


def _by_key(w):
    return {(r.source, r.relation, r.target): r for r in infer_all(w, 2)}


def test_clean_building_relations_are_exactly_the_true_ones():
    w, truth = building()
    assert set(_by_key(w)) == truth


def test_contact_never_confirms_a_load_path():
    w, _ = building()
    assert _by_key(w)[("column", "SUPPORTS", "beam")].verdict.evidence is E.CANDIDATE


def test_stored_relations_are_capped_by_the_weakest_endpoint_and_add_no_errors():
    w, _ = building()
    w.entities["R01"].confidence = 0.3
    w.entities["W00"].confidence = None
    out = apply_relations(w, infer_all(w, 2))
    adj = next(r for r in out.entities["R00"].relationships if r.kind is RelationshipKind.ADJACENT_TO and r.target_id == "R01")
    assert adj.confidence == 0.3 and adj.metadata["confidence_upper_bound"] == 0.3
    hosted = next(r for r in out.entities["D00"].relationships if r.target_id == "W00")
    assert hosted.confidence is None
    sup = next(r for r in out.entities["column"].relationships if r.kind is RelationshipKind.SUPPORTS)
    assert sup.confidence is None and sup.metadata["confidence_upper_bound"] == 0.6      # candidate: bound only
    assert {i.code for i in validate_world_ir(out).errors} <= {i.code for i in validate_world_ir(w).errors}


def test_noise_free_and_noisy_scores_are_reproducible():
    assert score(0.05, True, seeds=2) == score(0.05, True, seeds=2)


def _box(eid, kind, x, size, **kw):
    w_g = Geometry(id=f"g-{eid}", type=GeometryType.BOX, bounds_min=Vector3(x, 0, 0), bounds_max=Vector3(x + size[0], size[1], size[2]))
    return w_g, Entity(id=eid, type=kind, name=eid, geometry_ids=[w_g.id], **kw)


def _world(*boxes):
    w = WorldIR(id="w")
    for g, e in boxes:
        w.geometries[g.id], w.entities[e.id] = g, e
    return w


def _kind(before, after, eid="a"):
    return next(m for m in reidentify_entities(before, after).matches if m.before_entity_id == eid).kind


def test_proximity_alone_does_not_make_one_entity():
    before = _world(_box("a", T.WALL, 0, (4.0, 0.2, 2.5)))
    assert _kind(before, _world(_box("b", T.WALL, 0.05, (4.0, 0.2, 2.5)))) is MatchKind.MATCH
    assert _kind(before, _world(_box("b", T.WALL, 1.6, (0.8, 0.2, 2.5)))) is MatchKind.POSSIBLE_MATCH      # size differs
    twins = _world(_box("b", T.WALL, 0.05, (4.0, 0.2, 2.5)), _box("c", T.WALL, 0.1, (4.0, 0.2, 2.5)))
    assert _kind(before, twins) is MatchKind.POSSIBLE_MATCH
    two_before = _world(_box("a", T.WALL, 0, (4.0, 0.2, 2.5)), _box("z", T.WALL, 0.1, (4.0, 0.2, 2.5)))
    assert _kind(two_before, _world(_box("b", T.WALL, 0.05, (4.0, 0.2, 2.5)))) is MatchKind.POSSIBLE_MATCH


def test_disagreeing_labels_block_a_confident_match():
    before = _world(_box("a", T.WALL, 0, (4, 0.2, 2.5), semantic_labels=["brick"]))
    after = _world(_box("b", T.WALL, 0, (4, 0.2, 2.5), semantic_labels=["glass"]))
    assert _kind(before, after) is MatchKind.POSSIBLE_MATCH


def test_storeys_without_a_stair_are_reported_as_possibly_unobserved():
    w, _ = building()

    def codes():
        return {c for _, c, _ in architecture_findings(w)}

    assert "storeys_without_vertical_circulation" not in codes()
    del w.entities["stairs"]
    assert "storeys_without_vertical_circulation" in codes()


def test_a_tilted_floor_and_a_leaning_wall_are_warned_from_their_points(tmp_path):
    store = FileArtifactStore(tmp_path)
    w = WorldIR(id="w", metadata={"compiled_from": {"up": [0, 0, 1]}})
    grid = [(i * 0.5, j * 0.5) for i in range(6) for j in range(6)]
    for eid, kind, pts in (("level", T.FLOOR, [(a, b, 0.0) for a, b in grid]),
                           ("ramp", T.FLOOR, [(a, b, 0.2 * a) for a, b in grid]),
                           ("plumb", T.WALL, [(0.0, a, b) for a, b in grid]),
                           ("lean", T.WALL, [(0.2 * b, a, b) for a, b in grid])):
        uri, digest = store.put(PointCloudData.from_positions(pts).to_bytes())
        w.geometries[f"g-{eid}"] = Geometry(id=f"g-{eid}", type=GeometryType.PLANE, data_uri=uri, data_hash=digest)
        w.entities[eid] = Entity(id=eid, type=kind, name=eid, geometry_ids=[f"g-{eid}"])
    assert sorted((c, m.split()[0]) for _, c, m in plane_orientation_findings(w, store)) == [
        ("floor_plane_tilted", "ramp"), ("wall_plane_tilted", "lean")]
