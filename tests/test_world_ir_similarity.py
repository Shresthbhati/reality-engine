"""world_ir.similarity: every declared quantity transforms by its own rule; everything else fails closed (issue #507)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from fastapi import HTTPException
from scipy.spatial.transform import Rotation

from apps.api.adoption_registration import (
    reframe_candidate,
    reframe_candidate_reported,
    scale_spread,
)
from world_ir.schema_v1 import (
    Entity,
    EntityType,
    Geometry,
    GeometryType,
    Measurement,
    Surface,
    Vector3,
)
from world_ir.similarity import (
    Kind,
    Similarity,
    SimilarityError,
    TransformReport,
    classify,
    plan_basis_of,
    transform_entity_evidence,
    transform_properties,
    transform_quality_metrics,
)
from world_ir.world_v1 import WorldIR

S = 1.5


def _sim(scale=S, yaw=0.4, t=(1.0, 2.0, 3.0), **kw) -> Similarity:
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = scale * Rotation.from_euler("y", yaw).as_matrix(), t  # Y-up: a yaw is a rotation about +Y
    return Similarity.from_matrix(m, **kw)


def _tp(props: dict, sim: Similarity | None = None, up="y") -> tuple[dict, TransformReport]:
    rep = TransformReport()
    transform_properties(props, sim or _sim(), up, where="e", report=rep)
    return props, rep


# ------------------------------------------------------------------------------------------------- the similarity itself


def test_matrix_roundtrip_and_decomposition():
    sim = _sim()
    assert sim.scale == pytest.approx(S)
    assert Similarity.from_matrix(sim.matrix()).scale == pytest.approx(S)
    p = np.array([0.3, 0.2, -0.7])
    assert sim.point(p) == pytest.approx((sim.matrix() @ np.append(p, 1.0))[:3])
    assert float(np.linalg.norm(sim.direction([0, 0, 2.0]))) == pytest.approx(2.0)  # directions rotate, never scale
    assert sim.length(2.0) == pytest.approx(3.0) and sim.area(2.0) == pytest.approx(4.5) and sim.volume(2.0) == pytest.approx(6.75)


@pytest.mark.parametrize("bad", ["shear", "reflect", "aniso", "persp", "nan", "zero"])
def test_a_matrix_that_is_not_a_similarity_is_refused(bad):
    m = _sim().matrix()
    if bad == "shear":
        m[0, 1] += 0.2
    elif bad == "reflect":
        m[0] *= -1
    elif bad == "aniso":
        m[0] *= 1.3
    elif bad == "persp":
        m[3, 0] = 0.01
    elif bad == "nan":
        m[0, 3] = float("nan")
    elif bad == "zero":
        m[:3, :3] = 0
    with pytest.raises(SimilarityError):
        Similarity.from_matrix(m)


def test_an_implausible_gauge_ratio_is_refused():
    for scale in (0.001, 500.0):
        with pytest.raises(SimilarityError):
            _sim(scale=scale)


def test_duck_typed_sim3_from_reconstruction_frames():
    from reconstruction.spatial.frames import Sim3
    s3 = Sim3("a", "b", 2.0, Rotation.from_euler("z", 0.3).as_matrix(), np.array([1.0, 0.0, 0.0]))
    sim = Similarity.from_sim3(s3)
    assert sim.point([1.0, 2.0, 3.0]) == pytest.approx(s3.apply([1.0, 2.0, 3.0]).tolist())


# ------------------------------------------------------------------------------------------------- declared quantities


def test_lengths_scale_by_s_areas_by_s_squared_volumes_by_s_cubed():
    props, rep = _tp({"length_m": 4.0, "thickness_m": 0.2, "floor_area_m2": 10.0, "area": 3.0, "volume_m3": 2.0, "sill_height_m": 0.9})
    assert props["length_m"] == pytest.approx(4.0 * S) and props["thickness_m"] == pytest.approx(0.2 * S)
    assert props["floor_area_m2"] == pytest.approx(10.0 * S**2) and props["area"] == pytest.approx(3.0 * S**2)
    assert props["volume_m3"] == pytest.approx(2.0 * S**3)
    assert props["sill_height_m"] == pytest.approx(0.9 * S), "sill_height_m is an offset above the floor (perception/architecture/openings.py), not an elevation"
    assert rep.transformed == {"length": 3, "area": 2, "volume": 1}


def test_up_axis_coordinates_scale_and_translate_along_up():
    sim = _sim(t=(1.0, 2.5, 3.0))
    props, _ = _tp({"floor_height_m": 0.4, "elevation_m": 3.1}, sim)
    assert props["floor_height_m"] == pytest.approx(0.4 * S + 2.5) and props["elevation_m"] == pytest.approx(3.1 * S + 2.5)


def test_up_coordinate_is_refused_when_the_rotation_tilts_up():
    m = np.eye(4)
    m[:3, :3] = S * Rotation.from_euler("x", 0.3).as_matrix()
    with pytest.raises(SimilarityError, match="up-axis coordinate"):
        _tp({"floor_height_m": 0.4}, Similarity.from_matrix(m))


def test_points_directions_and_point_lists():
    sim = _sim()
    props, _ = _tp({"position": [1.0, 0.0, 0.0], "normal": [0.0, 1.0, 0.0], "start_xyz_m": [0.0, 0.0, 1.0],
                    "footprint_polygon_xyz_m": [[0, 0, 0], [1, 0, 0], [1, 0, 1]], "wall_lengths_m": [1.0, 2.0]}, sim)
    assert props["position"] == pytest.approx(sim.point([1.0, 0.0, 0.0]))
    assert props["normal"] == pytest.approx([0.0, 1.0, 0.0])  # rotation about +Y leaves +Y alone
    assert props["footprint_polygon_xyz_m"][2] == pytest.approx(sim.point([1, 0, 1]))
    assert props["wall_lengths_m"] == pytest.approx([S, 2 * S])


def test_bounds_pair_is_re_expressed_as_an_enclosing_box():
    props, _ = _tp({"bounds_min": [0, 0, 0], "bounds_max": [1, 1, 1]}, _sim(yaw=0.0, t=(0, 0, 0)))
    assert props["bounds_max"] == pytest.approx([S, S, S])


def test_dimension_dicts_follow_their_unit_and_propagate_sigma():
    sim = _sim(scale_std_error=0.01)
    props, _ = _tp({"width": {"value": 2.0, "unit": "m", "state": "RECONSTRUCTED", "uncertainty_m": 0.05},
                    "footprint": {"value": 6.0, "unit": "model_units2", "precision": 0.1}}, sim)
    assert props["width"]["value"] == pytest.approx(2.0 * S)
    # sigma' = hypot(s sigma, v sigma_s) -- the scale's own error enters
    assert props["width"]["uncertainty_m"] == pytest.approx(math.hypot(S * 0.05, 2.0 * 0.01))
    assert props["footprint"]["value"] == pytest.approx(6.0 * S**2)
    assert props["footprint"]["precision"] == pytest.approx(math.hypot(S**2 * 0.1, 2 * S * 0.01 * 6.0))


def test_unknown_sigma_stays_unknown_never_zero():
    props, _ = _tp({"width": {"value": 2.0, "unit": "m", "uncertain": {"value": 2.0, "sigma": None, "basis": "unknown"}}})
    assert props["width"]["uncertain"]["sigma"] is None


def test_unknown_unit_is_refused():
    with pytest.raises(SimilarityError, match="not a declared"):
        _tp({"width": {"value": 2.0, "unit": "furlong"}})


# ------------------------------------------------------------------------------------------------- fail closed


@pytest.mark.parametrize("key", ["span_to_wall_m", "clearance", "height", "perimeter_m2", "ridge_elevation", "gap_width"])
def test_a_metric_looking_field_the_schema_does_not_declare_is_refused_not_guessed(key):
    with pytest.raises(SimilarityError, match="not a schema-declared"):
        _tp({key: 2.0})


def test_ambiguous_head_height_is_refused():
    with pytest.raises(SimilarityError, match="not recorded"):
        _tp({"head_height_m": 2.1})


def test_geo_and_plan_fields_are_refused_under_a_scale():
    with pytest.raises(SimilarityError, match="georeferenced"):
        _tp({"altitude_m": 12.0})
    with pytest.raises(SimilarityError, match="footprint basis"):
        _tp({"footprint_polygon_m": [[0, 0], [1, 0], [1, 1]]})


def test_declared_field_with_the_wrong_shape_is_refused():
    with pytest.raises(SimilarityError):
        _tp({"length_m": "4.0"})
    with pytest.raises(SimilarityError):
        _tp({"position": [1.0, 2.0]})


def test_non_metric_numerics_are_left_alone_and_listed_never_rescaled():
    props, rep = _tp({"inlier_count": 12, "label_score": 0.9, "weird_blob": 7.0, "yaw_rad": 0.3, "confidence": 0.5})
    assert props == {"inlier_count": 12, "label_score": 0.9, "weird_blob": 7.0, "yaw_rad": 0.3, "confidence": 0.5}
    assert rep.unclassified == ["e.weird_blob"]


def test_identity_touches_nothing():
    props = {"length_m": 4.0, "mystery_height": 1.0}
    transform_properties(props, Similarity.from_matrix(np.eye(4)), "y", where="e", report=TransformReport())
    assert props == {"length_m": 4.0, "mystery_height": 1.0}


def test_classification_table_is_declared_not_inferred():
    assert classify("floor_area_m2") is Kind.AREA and classify("length_m") is Kind.LENGTH and classify("floor_height_m") is Kind.UP_COORDINATE
    assert classify("totally_new_m") is None and classify("yaw_deg") is Kind.INVARIANT


# ------------------------------------------------------------------------------------------------- evidence-world shapes


def test_quality_metrics_plane_hull_area_and_residual():
    sim = _sim(t=(0.5, 0.0, 0.0))
    qm = {"plane": {"normal": [0.0, 1.0, 0.0], "offset": 2.0}, "observed_hull": [[0, 0, 0], [1, 0, 0], [1, 0, 1]], "observed_area": 2.0,
          "rms_residual": 0.01, "dimensions_m": [1.0, 2.0, 3.0], "voxel_length_gauge": 0.05, "scale_state": "sfm_gauge"}
    out = transform_quality_metrics(qm, sim, "y", where="g", report=TransformReport())
    n2 = np.array(sim.direction([0.0, 1.0, 0.0]))
    assert out["plane"]["offset"] == pytest.approx(S * 2.0 + n2 @ sim.translation)
    # a point on the original plane stays on the transformed plane: n.p = offset  =>  n'.(sRp+t) = s offset + n'.t
    p = np.array([0.7, 2.0, 0.1])
    assert n2 @ np.array(sim.point(p)) == pytest.approx(out["plane"]["offset"])
    assert out["observed_area"] == pytest.approx(2.0 * S**2) and out["rms_residual"] == pytest.approx(0.01 * S)
    assert out["dimensions_m"] == pytest.approx([S, 2 * S, 3 * S]) and out["voxel_length_gauge"] == pytest.approx(0.05 * S)
    assert out["scale_state"] == "sfm_gauge", "labels are not promoted: adoption moves data into the target gauge, it does not make it metric"


def test_determinations_follow_the_transform_and_keep_the_originals():
    sim = _sim(scale_std_error=0.01)
    cp = {"evidence": {"determinations": {"position": {"value": [1.0, 0.0, 0.0], "uncertainty": 0.02, "frame": "f"},
                                          "dimensions": {"value": [1.0, 2.0, 3.0], "uncertainty": [0.1, 0.1, 0.1]}}}}
    transform_entity_evidence(cp, sim, where="e", report=TransformReport())
    d = cp["evidence"]["determinations"]
    assert d["position"]["value"] == pytest.approx(sim.point([1.0, 0.0, 0.0]))
    assert d["position"]["pre_adoption"]["value"] == [1.0, 0.0, 0.0]
    assert d["dimensions"]["value"] == pytest.approx([S, 2 * S, 3 * S])
    assert d["dimensions"]["uncertainty"][0] == pytest.approx(math.hypot(S * 0.1, 1.0 * 0.01))
    assert d["position"]["uncertainty"]["scale_term"] == "not_propagated"  # no extent known: flagged, not invented


# ------------------------------------------------------------------------------------------------- the adoption re-frame


def _cand(cp=None, tf=None, **kw) -> WorldIR:
    w = WorldIR(id="c", **kw)
    w.entities["e"] = Entity(id="e", type=EntityType.WALL, name="e", transform={"position": {"x": 1.0, "y": 0.5, "z": 2.0}, **(tf or {})},
                             custom_properties=dict(cp or {}))
    return w


def test_reframe_candidate_applies_the_similarity_to_every_declared_quantity_and_records_history():
    sim = _sim()
    cand, rep = reframe_candidate_reported(_cand({"length_m": 4.0, "floor_area_m2": 2.0, "floor_height_m": 0.1}), sim.matrix(), None)
    e = cand.entities["e"]
    p = e.transform["position"]
    assert [p["x"], p["y"], p["z"]] == pytest.approx(sim.point([1.0, 0.5, 2.0]))
    assert e.custom_properties["length_m"] == pytest.approx(4.0 * S) and e.custom_properties["floor_area_m2"] == pytest.approx(2.0 * S**2)
    hist = cand.metadata["transform_history"]
    assert len(hist) == 1 and hist[0]["kind"] == "session_adoption_similarity" and hist[0]["applied"]["scale"] == pytest.approx(S)
    assert rep.transformed["area"] == 1


def test_lineage_accumulates_across_successive_adoptions():
    w = _cand({"length_m": 1.0})
    w = reframe_candidate(w, _sim(scale=1.2).matrix(), None)
    w = reframe_candidate(w, _sim(scale=1.1, yaw=0.0).matrix(), None)
    assert [h["applied"]["scale"] for h in w.metadata["transform_history"]] == pytest.approx([1.2, 1.1])
    assert w.entities["e"].custom_properties["length_m"] == pytest.approx(1.2 * 1.1)


def test_reframe_refuses_an_unclassified_metric_field_with_409():
    with pytest.raises(HTTPException) as exc:
        reframe_candidate(_cand({"mystery_height": 2.0}), _sim().matrix(), None)
    assert exc.value.status_code == 409 and "mystery_height" in exc.value.detail and "refusing this adoption" in exc.value.detail


def test_reframe_refuses_a_candidate_that_declares_a_metric_scale():
    with pytest.raises(HTTPException) as exc:
        reframe_candidate(_cand(metadata={"scale": {"state": "metric"}}), _sim().matrix(), None)
    assert exc.value.status_code == 409 and "metric scale" in exc.value.detail


def test_reframe_refuses_a_shear():
    m = _sim().matrix()
    m[0, 1] += 0.3
    with pytest.raises(HTTPException) as exc:
        reframe_candidate(_cand(), m, None)
    assert exc.value.status_code == 409 and "not a similarity" in exc.value.detail


def test_reframe_refuses_world_level_transforms_it_cannot_express():
    w = _cand()
    w.transforms["world_to_enu"] = object()
    with pytest.raises(HTTPException) as exc:
        reframe_candidate(w, _sim().matrix(), None)
    assert exc.value.status_code == 409 and "world-level" in exc.value.detail


def test_surfaces_follow_the_similarity():
    w = _cand()
    w.surfaces["s"] = Surface(id="s", area=Measurement(value=2.0, unit="m2", precision=0.1), normal_direction=Vector3(0.0, 1.0, 0.0))
    out = reframe_candidate(w, _sim().matrix(), None)
    assert out.surfaces["s"].area.value == pytest.approx(2.0 * S**2)
    assert out.surfaces["s"].normal_direction.y == pytest.approx(1.0)


def test_bounds_only_geometry_is_scaled_exactly_when_the_rotation_is_identity():
    w = _cand()
    w.entities["e"].geometry_ids = ["g"]
    w.geometries["g"] = Geometry(id="g", type=GeometryType.BOX, bounds_min=Vector3(0, 0, 0), bounds_max=Vector3(1, 2, 3))
    out = reframe_candidate(w, _sim(yaw=0.0, t=(0, 0, 0)).matrix(), None)
    g = out.geometries["g"]
    assert (g.bounds_max.x, g.bounds_max.y, g.bounds_max.z) == pytest.approx((S, 2 * S, 3 * S))
    assert not (g.quality_metrics or {}).get("bounds_reframing"), "a pure scale is tight: no 'enclosing box' caveat"


def test_rigid_reframe_now_moves_up_axis_coordinates_it_used_to_leave_in_the_old_frame():
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = Rotation.from_euler("y", 0.5).as_matrix(), (0.0, 2.0, 0.0)
    out = reframe_candidate(_cand({"floor_height_m": 0.4, "length_m": 3.0}), m, None)
    assert out.entities["e"].custom_properties["floor_height_m"] == pytest.approx(2.4)
    assert out.entities["e"].custom_properties["length_m"] == pytest.approx(3.0)


# ------------------------------------------------------------------------------------------------- repeatability


def test_scale_spread():
    assert scale_spread([1.30, 1.30]) == 0.0
    assert scale_spread([1.2, 1.3]) == pytest.approx(0.1 / 1.25)
    with pytest.raises(ValueError):
        scale_spread([1.3])


# ------------------------------------------------------------------------------------------------- independent-review regressions


def test_z_up_candidate_elevations_move_by_the_z_translation_even_without_rotation():
    m = np.diag([2.0, 2.0, 2.0, 1.0])
    m[:3, 3] = (10.0, 20.0, 30.0)
    out = reframe_candidate(_cand({"floor_height_m": 1.0}, metadata={"compiled_from": {"up": [0, 0, 1]}}), m, None)
    assert out.entities["e"].custom_properties["floor_height_m"] == pytest.approx(32.0)


def test_rigid_path_does_not_classify_or_refuse_quality_metrics_it_does_not_change():
    w = _cand()
    w.entities["e"].geometry_ids = ["g"]
    w.geometries["g"] = Geometry(id="g", type=GeometryType.BOX, bounds_min=Vector3(0, 0, 0), bounds_max=Vector3(1, 1, 1),
                                 quality_metrics={"mean_height": 2.0, "uncertainty": {"position": [0.1, 0.1, 0.1]}})
    m = np.eye(4)
    m[:3, 3] = (1.0, 0.0, 0.0)
    out = reframe_candidate(w, m, None)
    assert out.geometries["g"].quality_metrics["mean_height"] == 2.0
    assert out.geometries["g"].quality_metrics["uncertainty"]["position"] == [0.1, 0.1, 0.1]


@pytest.mark.parametrize("qm", [{"observed_area": None}, {"rms_residual": None}, {"dimensions_m": None}, {"x_gauge": "1"}])
def test_malformed_quality_metrics_refuse_with_409_not_500(qm):
    w = _cand()
    w.entities["e"].geometry_ids = ["g"]
    w.geometries["g"] = Geometry(id="g", type=GeometryType.BOX, bounds_min=Vector3(0, 0, 0), bounds_max=Vector3(1, 1, 1), quality_metrics=qm)
    with pytest.raises(HTTPException) as exc:
        reframe_candidate(w, _sim().matrix(), None)
    assert exc.value.status_code == 409


def test_xyz_dict_points_are_converted_not_left_in_the_old_gauge():
    sim = _sim()
    props, _ = _tp({"position": {"x": 1.0, "y": 2.0, "z": 3.0}}, sim)
    assert [props["position"][k] for k in "xyz"] == pytest.approx(sim.point([1.0, 2.0, 3.0]))


def test_evidence_block_other_fields_follow_the_strict_rules():
    props, _ = _tp({"evidence": {"measured": {"length_m": 3.0}}})
    assert props["evidence"]["measured"]["length_m"] == pytest.approx(3.0 * S)
    with pytest.raises(SimilarityError):
        _tp({"evidence": {"measured": {"mystery_height": 3.0}}})


def test_unitless_dimension_dict_is_refused_under_a_scale():
    with pytest.raises(SimilarityError, match="no recorded unit"):
        _tp({"width": {"value": 3.0, "unit": ""}})


def test_rotated_axis_sigmas_become_a_covariance():
    sim = _sim(yaw=math.pi / 2)
    cp = {"evidence": {"determinations": {"position": {"value": [0.0, 0.0, 0.0], "uncertainty": [0.1, 0.0, 0.5]}}}}
    transform_entity_evidence(cp, sim, where="e", report=TransformReport())
    cov = np.array(cp["evidence"]["determinations"]["position"]["uncertainty"]["covariance"])
    assert np.diag(cov) == pytest.approx([(S * 0.5) ** 2, 0.0, (S * 0.1) ** 2], abs=1e-9)  # x and z swapped by the 90-degree yaw


# ------------------------------------------------------------------------------------------------- producer properties


def test_dimension_fusion_scales_values_and_sigmas_and_keeps_the_id_lists():
    """B14 writes fused object sizes to custom_properties[dimension_fusion]; a Sim(3) must re-express them."""
    sim = _sim(scale_std_error=0.01)
    props, rep = _tp({"dimension_fusion": {
        "width_m": {"value": 4.0, "sigma": 0.05, "used": ["img0|r0", "img1|r0"], "rejected": ["img3|r0"]},
        "height_m": {"value": 1.0, "sigma": None, "used": ["img0|r0"], "rejected": []},
        "depth_m": {"value": 0.5, "sigma": 0.02, "used": ["img0|r0"], "rejected": []},
    }}, sim)
    w = props["dimension_fusion"]["width_m"]
    assert w["value"] == pytest.approx(4.0 * S)
    assert w["sigma"] == pytest.approx(math.hypot(S * 0.05, 0.01 * 4.0))  # scale error carried in
    assert w["used"] == ["img0|r0", "img1|r0"] and w["rejected"] == ["img3|r0"]  # identifiers never change
    assert props["dimension_fusion"]["height_m"]["sigma"] is None  # unknown stays unknown
    assert props["dimension_fusion"]["depth_m"]["value"] == pytest.approx(0.5 * S)
    assert rep.transformed["length"] == 3


def test_dimension_fusion_with_an_unexpected_axis_or_shape_is_refused():
    for bad in (
        {"diagonal_m": {"value": 1.0, "sigma": 0.1, "used": [], "rejected": []}},
        {"width_m": 4.0},
        {"width_m": {"value": "4.0", "sigma": 0.1}},
        {"width_m": {"value": 4.0, "sigma": "0.1"}},
        {"width_m": {"value": 4.0, "used": "img0|r0"}},
    ):
        with pytest.raises(SimilarityError):
            _tp({"dimension_fusion": bad})


def test_dimension_fusion_reframe_through_the_adoption_path():
    cp = {"dimension_fusion": {"width_m": {"value": 4.0, "sigma": 0.05, "used": ["img0|r0"], "rejected": []}}}
    out = reframe_candidate(_cand(cp), _sim().matrix(), None)
    rec = out.entities["e"].custom_properties["dimension_fusion"]["width_m"]
    assert rec["value"] == pytest.approx(4.0 * S) and rec["sigma"] == pytest.approx(0.05 * S)
    assert rec["used"] == ["img0|r0"]


@pytest.mark.parametrize("key,value,expected", [
    ("center_xyz_m", [1.0, 2.0, 3.0], None),
    ("rms_m", 0.02, 0.02 * S),
    ("distance_to_wall_m", 0.5, 0.5 * S),
    ("bottom_m", 0.4, 0.4 * S),
    ("top_m", 1.2, 1.2 * S),
    ("ceiling_height_min_m", 2.4, 2.4 * S),
    ("base_height_above_floor_m", 0.1, 0.1 * S),
    ("effective_pitch_mm", 2.0, 2.0 * S),
    ("unobserved_spans_m", [[0.0, 1.0], [2.0, 3.0]], [[0.0, S], [2 * S, 3 * S]]),
])
def test_real_producer_metric_fields_are_declared_and_transformed(key, value, expected):
    sim = _sim(t=(1.0, 2.0, 3.0))
    props, _ = _tp({key: value}, sim)
    if key == "center_xyz_m":
        assert props[key] == pytest.approx(sim.point(value))
    elif key == "unobserved_spans_m":
        assert [p for pair in props[key] for p in pair] == pytest.approx([p for pair in expected for p in pair])
    else:
        assert props[key] == pytest.approx(expected)


def test_display_offset_is_a_vector_scaled_and_rotated_without_translation():
    sim = _sim(yaw=math.pi / 2, t=(10.0, 20.0, 30.0))
    props, _ = _tp({"fusion": {"display_offset": [1.0, 0.0, 0.0]}}, sim)
    out = props["fusion"]["display_offset"]
    expected = sim.scale * sim.rotation @ np.array([1.0, 0.0, 0.0])
    assert out == pytest.approx(expected)  # not moved by the translation


def test_nested_2d_plan_fields_refuse_instead_of_being_left_in_the_old_gauge():
    for key in ("footprint", "footprint_polygon_m", "polygon_m"):
        with pytest.raises(SimilarityError, match="footprint basis"):
            _tp({key: [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]})
    with pytest.raises(SimilarityError, match="footprint basis"):
        _tp({"ceiling_layers": [{"polygon_m": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]}]})


def test_unknown_metric_dict_values_refuse_and_metric_named_labels_pass():
    with pytest.raises(SimilarityError, match="not a schema-declared"):
        _tp({"display_thickness": {"value": 0.002, "basis": "display only, not measured"}})
    props, _ = _tp({"height_basis": "measured", "thickness_basis": "default_unmeasured"})
    assert props == {"height_basis": "measured", "thickness_basis": "default_unmeasured"}


def test_plan_basis_parsing_accepts_orthonormal_and_refuses_malformed():
    good = {"e1": [1.0, 0.0, 0.0], "e2": [0.0, 0.0, 1.0], "up": [0.0, 1.0, 0.0]}
    assert plan_basis_of(good) is not None
    assert plan_basis_of({"e1": [1.0, 0.0, 0.0], "e2": [1.0, 0.0, 0.0]}) is None  # parallel
    assert plan_basis_of({"e1": [2.0, 0.0, 0.0], "e2": [0.0, 0.0, 1.0]}) is None  # not unit
    assert plan_basis_of({"e1": [1.0, 0.0, 0.0], "e2": [0.0, 0.0, 1.0], "up": [1.0, 0.0, 0.0]}) is None  # up not orthogonal
    assert plan_basis_of(None) is None


def _plan_props() -> dict:
    return {
        "footprint_basis": {"e1": [1.0, 0.0, 0.0], "e2": [0.0, 0.0, 1.0], "up": [0.0, 1.0, 0.0]},
        "footprint_polygon_m": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
        "plan_obb_centre_m": [0.5, 0.25],
        "ceiling_layers": [{"polygon_m": [[0.0, 0.0], [1.0, 0.0]]}],
    }


def test_plan_fields_are_reexpressed_when_the_room_records_its_basis():
    """A 2D plan coordinate (a, b) is the world point a*e1 + b*e2; under p' = s R p + t the basis rotates too."""
    sim = _sim(scale=S, yaw=0.4, t=(1.0, 2.0, 3.0))
    cp = _plan_props()
    rep = TransformReport()
    transform_properties(cp, sim, "y", where="room", report=rep, plan_basis=cp["footprint_basis"])
    e1, e2 = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    shift = [float(sim.translation @ (sim.rotation @ e1)), float(sim.translation @ (sim.rotation @ e2))]
    exp = lambda p: [S * p[0] + shift[0], S * p[1] + shift[1]]  # noqa: E731
    flat = lambda pts: [c for p in pts for c in p]  # noqa: E731
    assert flat(cp["footprint_polygon_m"]) == pytest.approx(flat([exp(p) for p in [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]]))
    assert cp["plan_obb_centre_m"] == pytest.approx(exp([0.5, 0.25]))
    assert flat(cp["ceiling_layers"][0]["polygon_m"]) == pytest.approx(flat([exp(p) for p in [[0.0, 0.0], [1.0, 0.0]]]))
    assert cp["footprint_basis"]["e1"] == pytest.approx(sim.direction(e1))
    assert cp["footprint_basis"]["e2"] == pytest.approx(sim.direction(e2))
    assert cp["footprint_basis"]["up"] == pytest.approx(sim.direction([0.0, 1.0, 0.0]))
    assert rep.transformed.get("plan_2d") == 3


def test_reframe_candidate_transforms_room_plan_fields_and_objects_using_the_room_basis():
    room_cp = _plan_props()
    sim = _sim(scale=S, yaw=0.4, t=(1.0, 2.0, 3.0))
    w = _cand(room_cp)
    w.entities["e"].type = EntityType.ROOM
    w.entities["obj"] = Entity(id="obj", type=EntityType.FURNITURE, name="obj", custom_properties={
        "room_id": "e", "plan_obb_centre_m": [0.2, 0.4]})
    out = reframe_candidate(w, sim.matrix(), None)
    e1, e2 = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    shift = [float(sim.translation @ (sim.rotation @ e1)), float(sim.translation @ (sim.rotation @ e2))]
    assert out.entities["e"].custom_properties["plan_obb_centre_m"] == pytest.approx([S * 0.5 + shift[0], S * 0.25 + shift[1]])
    assert out.entities["obj"].custom_properties["plan_obb_centre_m"] == pytest.approx([S * 0.2 + shift[0], S * 0.4 + shift[1]])


def test_rigid_reframe_also_uses_the_recorded_plan_basis():
    w = _cand(_plan_props())
    w.entities["e"].type = EntityType.ROOM
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = Rotation.from_euler("y", 0.4).as_matrix(), (1.0, 2.0, 3.0)
    out = reframe_candidate(w, m, None)
    e1, e2 = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    shift = [float(m[:3, 3] @ (m[:3, :3] @ e1)), float(m[:3, 3] @ (m[:3, :3] @ e2))]
    assert out.entities["e"].custom_properties["plan_obb_centre_m"] == pytest.approx([0.5 + shift[0], 0.25 + shift[1]])
    assert out.entities["e"].custom_properties["footprint_polygon_m"][1] == pytest.approx([1.0 + shift[0], shift[1]])


def test_malformed_basis_does_not_silently_leave_plan_fields_untransformed():
    w = _cand({"footprint_basis": {"e1": [1.0, 0.0, 0.0], "e2": [1.0, 0.0, 0.0]}, "footprint_polygon_m": [[0.0, 0.0], [1.0, 0.0]]})
    with pytest.raises(HTTPException) as exc:
        reframe_candidate(w, _sim().matrix(), None)
    assert exc.value.status_code == 409 and "footprint basis" in exc.value.detail
