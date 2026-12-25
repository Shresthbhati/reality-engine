"""Representation operations, consistency findings, coverage states and the quality summary."""

from __future__ import annotations

import math

import pytest

from provenance import Provenance
from world_ir.artifact_store import MemoryArtifactStore
from world_ir.building_stages import ElementState as S, building_coverage, element_states
from world_ir.consistency import consistency_findings
from world_ir.geometry_data import PointCloudData
from world_ir.quality_summary import (
    Covariance3, EvidenceKind, UncertaintyError, quality_summary, sum_independent, transform_covariance,
)
from world_ir.representations import (
    OPERATIONS, authoritative_representation, can_derive, representation_conflicts,
)
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType, Observation, Relationship, RelationshipKind as K, Vector3
from world_ir.unknown_region import add_unknown_region
from world_ir.world_v1 import WorldIR


def sq(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def geom(gid, lo, hi, t=GeometryType.BOX, **kw):
    return Geometry(id=gid, type=t, bounds_min=Vector3(*lo), bounds_max=Vector3(*hi), provenance=Provenance.INFERRED, **kw)


def ent(eid, t, gids=(), rels=(), poly=None, z=0.0, **cp):
    e = Entity(id=eid, type=t, geometry_ids=list(gids), relationships=list(rels), provenance=Provenance.INFERRED, confidence=0.6)
    if poly:
        e.custom_properties["footprint_polygon_xyz_m"] = [[x, y, z] for x, y in poly]
    e.custom_properties.update(cp)
    return e


def rel(kind, tgt):
    return Relationship(kind, tgt, 0.6, Provenance.INFERRED)


def world(ents, geoms):
    w = WorldIR(id="w", metadata={"compiled_from": {"up": [0, 0, 1]}})
    w.entities.update({e.id: e for e in ents})
    w.geometries.update({g.id: g for g in geoms})
    return w


def codes(w, status=None, store=None):
    return {f.code for f in consistency_findings(w, store, 2) if status is None or f.status == status}


# ---------------------------------------------------------------- representation operations

def multi_rep():
    gs = [geom("box", (0, 0, 0), (2, 2, 2)), geom("pc", (0, 0, 0), (2, 2, 2), GeometryType.POINTCLOUD, metric_status="relative"),
          geom("mesh-lo", (0, 0, 0), (2, 2, 2), GeometryType.MESH, lod_level=0, metric_status="metric"),
          geom("mesh-hi", (0, 0, 0), (2, 2, 2), GeometryType.MESH, lod_level=2, metric_status="metric"),
          geom("splat", (0, 0, 0), (2, 2, 2), GeometryType.GAUSSIAN_SPLAT)]
    return world([ent("chair", EntityType.FURNITURE, [g.id for g in gs]), ent("flat", EntityType.FURNITURE, ["box"], rels=[])], gs)


def test_authoritative_representation_serves_each_operation_or_returns_none_never_a_lookalike():
    w = multi_rep()
    assert authoritative_representation(w, "chair", "surface_area").id == "mesh-hi"          # highest LOD of the right type
    assert authoritative_representation(w, "chair", "appearance_render").id == "splat"
    assert authoritative_representation(w, "chair", "point_sampling").id == "pc"
    assert authoritative_representation(w, "flat", "surface_area") is None                    # a box is not a mesh
    assert authoritative_representation(w, "flat", "export_mesh") is None
    assert authoritative_representation(w, "flat", "semantic_box").id == "box"
    assert authoritative_representation(w, "ghost", "surface_area") is None
    with pytest.raises(ValueError):
        authoritative_representation(w, "chair", "teleport")
    assert set(OPERATIONS["export_mesh"]) == {"mesh"}


def test_unsupported_conversions_are_refused_because_they_would_invent_information():
    assert can_derive("tsdf", "mesh")[0] and can_derive("mesh", "box")[0] and can_derive("pointcloud", "mesh")[0]
    for src, dst in (("box", "mesh"), ("box", "pointcloud"), ("gaussian_splat", "mesh"), ("pointcloud", "tsdf"), ("plane", "mesh")):
        ok, why = can_derive(src, dst)
        assert not ok and src in why


def test_contradictory_representations_of_one_entity_are_found_disjoint_confirmed_loose_suspected():
    w = world([ent("wall", EntityType.WALL, ["a", "b"]), ent("fine", EntityType.WALL, ["c", "d"]), ent("loose", EntityType.WALL, ["e", "f"])],
              [geom("a", (0, 0, 0), (5, .2, 3)), geom("b", (40, 40, 0), (45, 40.2, 3)),
               geom("c", (0, 0, 0), (5, .2, 3)), geom("d", (-.1, -.1, 0), (5.1, .3, 3.1)),
               geom("e", (0, 0, 0), (10, 10, 3)), geom("f", (9, 9, 0), (10, 10, 3))])
    assert {(e, s) for e, _, _, s in representation_conflicts(w)} == {("wall", "confirmed"), ("loose", "suspected")}
    assert ("warning", "geometry_representations_disagree") in {(s, c) for s, c, _ in __import__("world_ir.representations", fromlist=["x"]).derivation_problems(w)}


# ---------------------------------------------------------------- consistency findings

def building():
    walls = [ent("wA", EntityType.WALL, ["gwA"], wall_slab={"start_xyz_m": [0, 0, 0], "end_xyz_m": [5, 0, 0], "thickness_m": .2}),
             ent("wB", EntityType.WALL, ["gwB"], wall_slab={"start_xyz_m": [0, 10, 0], "end_xyz_m": [5, 10, 0], "thickness_m": .2})]
    door = ent("door", EntityType.DOOR, ["gd"], rels=[rel(K.PART_OF, "wA")])
    return world(walls + [door], [geom("gwA", (0, -.1, 0), (5, .1, 3)), geom("gwB", (0, 9.9, 0), (5, 10.1, 3)), geom("gd", (1, -.1, 0), (2, .1, 2.1))])


def test_door_on_the_wrong_wall_is_a_confirmed_finding_that_names_the_right_wall():
    w = building()
    assert not codes(w)                                                     # on its own wall: clean
    w.entities["door"].relationships = [rel(K.PART_OF, "wB")]
    f = next(x for x in consistency_findings(w, None, 2) if x.code == "opening_outside_host")
    assert f.status == "confirmed" and f.entities[:2] == ("door", "wB") and "wA" in f.entities and f.resolution.startswith("reassign the host to wA") and "candidate" in f.resolution
    assert set(f.artifacts) == {"gd", "gwB", "gwA"} or {"gd", "gwB"} <= set(f.artifacts)


def test_opening_past_the_end_of_its_host_is_only_suspected():
    w = building()
    w.geometries["gd"] = geom("gd", (4.0, -.1, 0), (7.0, .1, 2.1))
    f = [x for x in consistency_findings(w, None, 2) if x.code == "opening_exceeds_host"]
    assert f and f[0].status == "suspected"                                 # the door footprint is only a bound


def test_spaces_sharing_a_region_are_confirmed_with_exact_footprints_suspected_with_boxes():
    exact = world([ent("a", EntityType.ROOM, ["ga"], poly=sq(0, 0, 4, 4)), ent("b", EntityType.ROOM, ["gb"], poly=sq(2, 2, 6, 6))],
                  [geom("ga", (0, 0, 0), (4, 4, 3)), geom("gb", (2, 2, 0), (6, 6, 3))])
    boxes = world([ent("a", EntityType.ROOM, ["ga"]), ent("b", EntityType.ROOM, ["gb"])], list(exact.geometries.values()))
    assert [f.status for f in consistency_findings(exact, None, 2) if f.code == "spaces_share_region"] == ["confirmed"]
    assert [f.status for f in consistency_findings(boxes, None, 2) if f.code == "spaces_share_region"] == ["suspected"]


def test_floor_above_ceiling_and_connection_without_geometry_and_wrong_storey():
    w = world([ent("room", EntityType.ROOM, ["gr"]),
               ent("floor", EntityType.FLOOR, ["gf"], rels=[rel(K.PART_OF, "room")]),
               ent("ceil", EntityType.CEILING, ["gc"], rels=[rel(K.PART_OF, "room")]),
               ent("far", EntityType.ROOM, ["gfar"]), ent("storey", EntityType.STOREY, ["gs"])],
              [geom("gr", (0, 0, 0), (4, 4, 3)), geom("gf", (0, 0, 2.9), (4, 4, 3.0)), geom("gc", (0, 0, 0), (4, 4, 0.1)),
               geom("gfar", (30, 30, 0), (34, 34, 3)), geom("gs", (0, 0, 20), (10, 10, 23))])
    w.entities["room"].relationships = [rel(K.CONNECTS, "far"), rel(K.PART_OF, "storey")]
    c = codes(w, "confirmed")
    assert {"floor_above_ceiling", "connection_without_geometry"} <= c
    assert "room_on_wrong_storey" in codes(w, "suspected")


def test_stale_representation_and_contradicted_confirmed_relationship_are_findings():
    w = world([ent("a", EntityType.ROOM, ["ga", "gd"], poly=sq(0, 0, 4, 4)), ent("b", EntityType.ROOM, ["gb"], poly=sq(4, 0, 8, 4))],
              [geom("ga", (0, 0, 0), (4, 4, 3), created_in_version=3), geom("gd", (0, 0, 0), (4, 4, 3), GeometryType.MESH, derived_from="ga", created_in_version=2),
               geom("gb", (4, 0, 0), (8, 4, 3))])
    w.entities["a"].relationships = [Relationship(K.ADJACENT_TO, "b", 0.6, Provenance.INFERRED,
                                                  metadata={"evidence_class": "CONFIRMED", "evidence_basis": "exact footprints touch"})]
    assert "stale_representation" not in {x.code for x in consistency_findings(w, None, 2) if x.status != "confirmed"}
    assert {"stale_representation"} <= codes(w, "confirmed") and "confirmed_relationship_contradicted" not in codes(w)
    w.entities["b"].custom_properties["footprint_polygon_xyz_m"] = [[x + 50, y, 0] for x, y in sq(4, 0, 8, 4)]
    w.geometries["gb"] = geom("gb", (54, 0, 0), (58, 4, 3))
    assert "confirmed_relationship_contradicted" in codes(w, "confirmed")


# ---------------------------------------------------------------- coverage states

def test_element_states_distinguish_unobserved_unreconstructed_unverified_validated_corrected_and_blocked():
    store = MemoryArtifactStore()
    uri, digest = store.put(PointCloudData.from_positions([(0, 0, 0), (1, 1, 1)]).to_bytes())
    good = geom("g-ok", (0, 0, 0), (1, 1, 1), GeometryType.POINTCLOUD, data_uri=uri, data_hash=digest, vertex_count=2, evidence_ids=["i1", "i2"])
    bad = geom("g-bad", (0, 0, 0), (1, 1, 1), GeometryType.POINTCLOUD, data_uri=uri, data_hash="0" * 64, vertex_count=2, evidence_ids=["i1"])
    thin = geom("g-thin", (0, 0, 0), (1, 1, 1))
    w = world([ent("validated", EntityType.STRUCTURE, ["g-ok"]), ent("blocked", EntityType.STRUCTURE, ["g-bad"]),
               ent("unverified", EntityType.STRUCTURE, ["g-thin"]), ent("corrected", EntityType.STRUCTURE, ["g-thin"]),
               ent("seen", EntityType.STRUCTURE), ent("never", EntityType.STRUCTURE),
               Entity(id="cam", type=EntityType.SENSOR, provenance=Provenance.RECONSTRUCTED,
                      observations=[Observation(id="o", sensor_type="camera_image", data_uri="file://i1")])],
              [good, bad, thin])
    w.entities["seen"].custom_properties["evidence_ids"] = ["i1"]
    w.metadata["user_corrections"] = [{"kind": "dimension", "entity_id": "corrected", "property": "height_m", "value": 2.5}]
    add_unknown_region(w, "attic", "no access")
    st = element_states(w, store)
    assert st["validated"] is S.RECONSTRUCTED_VALIDATED and st["blocked"] is S.BLOCKED and st["unverified"] is S.RECONSTRUCTED_UNVERIFIED
    assert st["corrected"] is S.MANUALLY_CORRECTED and st["seen"] is S.OBSERVED_NOT_RECONSTRUCTED
    assert st["never"] is S.NOT_OBSERVED and st["attic"] is S.NOT_OBSERVED and st["cam"] is S.NOT_APPLICABLE
    assert element_states(w)["validated"] is S.RECONSTRUCTED_UNVERIFIED            # no store: a payload cannot be called validated


def test_coverage_report_states_its_method_and_lists_gaps_instead_of_a_percentage_of_the_building():
    w = world([ent("room", EntityType.ROOM, ["g"]), Entity(id="cam", type=EntityType.SENSOR, provenance=Provenance.RECONSTRUCTED,
                                                           observations=[Observation(id="o", sensor_type="camera_image", data_uri="file://img1.jpg")])],
              [geom("g", (0, 0, 0), (1, 1, 1), evidence_ids=["img1.jpg", "img2.jpg"])])
    add_unknown_region(w, "attic", "no access")
    c = building_coverage(w)
    assert "NOT a fraction of the physical building" in c["methodology"]
    assert c["evidence"]["evidence_without_a_camera"] == ["img2.jpg"] and c["evidence"]["cameras_with_pose"] == 1
    assert c["unknown_regions"] == {"attic": "no access"} and c["validation"]["store_supplied"] is False
    assert c["rooms"]["count"] == 1 and c["surface_mesh"]["mean_surface_closure"] is None


# ---------------------------------------------------------------- quality summary and uncertainty propagation

def test_quality_summary_labels_how_each_entity_is_known_and_never_invents_numbers():
    w = world([ent("meas", EntityType.WALL, ["g"]), ent("rec", EntityType.WALL, ["g2"]), ent("est", EntityType.WALL), ent("unmeasured", EntityType.WALL)],
              [geom("g", (0, 0, 0), (1, 1, 1)), geom("g2", (0, 0, 0), (1, 1, 1), evidence_ids=["a", "b"])])
    w.entities["meas"].provenance = Provenance.OBSERVED
    w.entities["meas"].observations.append(Observation(id="o1", sensor_type="lidar"))
    w.entities["rec"].provenance = Provenance.RECONSTRUCTED
    w.entities["est"].provenance = Provenance.ESTIMATED
    w.entities["unmeasured"].confidence = None
    w.entities["rec"].custom_properties["covariance"] = [[.01, 0, 0], [0, .01, 0], [0, 0, .01]]
    q = quality_summary(w)
    assert q["schema"] == "worldir.quality/1"
    kinds = {k: v["evidence_kind"] for k, v in q["entities"].items()}
    assert kinds == {"meas": "directly_measured", "rec": "reconstructed_multi_view", "est": "model_estimated", "unmeasured": "relation_inferred"}
    assert q["entities"]["unmeasured"]["confidence"] == {"value": None, "semantics": "unmeasured", "note": "no confidence was recorded"}
    assert q["entities"]["meas"]["confidence"]["semantics"] == "heuristic"             # a bare score is never called calibrated
    assert q["entities"]["rec"]["covariance"] == {"covariance": [[.01, 0, 0], [0, .01, 0], [0, 0, .01]]} and q["entities"]["meas"]["covariance"] is None
    assert q["unmeasured_confidence"] == 1 and q["with_stored_covariance"] == 1
    assert EvidenceKind.MANUALLY_CORRECTED.value == "manually_corrected"


def test_covariance_propagation_is_exact_for_similarity_transforms_and_refuses_everything_else():
    cov = Covariance3(((4.0, 0, 0), (0, 1.0, 0), (0, 0, 0.25)), "model_unit", "relative")
    quarter_turn = ((0, -1, 0), (1, 0, 0), (0, 0, 1))
    out = transform_covariance(cov, quarter_turn)
    assert out.matrix[0][0] == pytest.approx(1.0) and out.matrix[1][1] == pytest.approx(4.0) and out.metric_status == "relative"
    with pytest.raises(UncertaintyError):
        transform_covariance(cov, quarter_turn, scale=0.01)                              # an uncalibrated scale is refused
    metric = transform_covariance(cov, quarter_turn, scale=0.1, scale_is_calibrated=True)
    assert metric.matrix[1][1] == pytest.approx(0.04) and (metric.units, metric.metric_status) == ("meter", "metric")
    with pytest.raises(UncertaintyError):
        transform_covariance(cov, ((1, 0, 0), (0, 1, 0), (0, 0, -1)))                    # a reflection is not a rotation
    with pytest.raises(UncertaintyError):
        transform_covariance(Covariance3(((1, 2, 0), (2, 1, 0), (0, 0, 1)), "meter", "metric"), quarter_turn)   # not PSD
    with pytest.raises(UncertaintyError):
        sum_independent(cov, Covariance3(cov.matrix, "meter", "metric"))
    assert sum_independent(cov, cov).matrix[0][0] == pytest.approx(8.0) and math.isfinite(out.matrix[2][2])
