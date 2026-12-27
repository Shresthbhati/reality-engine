"""Water W1: mask and shoreline from a segmentation, level from points, the world record.

Named ``test_water_body`` because conftest ignores ``test_water.py`` (the physics module). Synthetic arrays only:
the repository has no photograph of water, so real-photo behaviour is not tested here.
"""

import numpy as np
import pytest

from exporters.boxes import collect_boxes
from geometry.water import support_points, water_level
from perception.water import detect_water, shoreline, water_from_segmentation
from world_ir.schema_v1 import Entity, EntityType
from world_ir.serialization import load_world, save_world
from world_ir.water import captured_appearance, record_water_body
from world_ir.world_v1 import WorldIR

UP = (0.0, 0.0, 1.0)


def _plane(n=60, z=2.0, seed=0, noise=0.001):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(0, 10, n), rng.uniform(0, 8, n), z + rng.normal(0, noise, n)])


def _detection():
    return {"prediction": {"model": "m", "repo": "r", "revision": "v", "confidence": None},
            "labels": ["river"], "area_fraction": 0.3}


def test_only_water_classes_are_water():
    seg = np.array([[0, 0, 1], [2, 2, 1], [2, 2, 3]])
    mask, names = water_from_segmentation(
        {"segmentation": seg, "labels": ["sky", "pool table, billiard table", "water", "sea"]})
    assert names == ["water", "sea"]
    assert np.array_equal(mask, np.isin(seg, [2, 3]))
    with pytest.raises(ValueError):
        water_from_segmentation({"segmentation": seg, "labels": ["water"]})


def test_shoreline_skips_the_frame_edge():
    mask = np.zeros((10, 10), bool)
    mask[5:] = True
    line = shoreline(mask)
    assert line[5].all() and line.sum() == 10


def test_non_segmenter_is_refused():
    with pytest.raises(ValueError):
        detect_water(None, key="sam_vit_base")


def test_support_points_split_by_the_mask_and_count_each_point_once():
    mask = np.zeros((20, 20), bool)
    mask[10:] = True
    xy = np.array([[5, 15], [5, 8], [5, 1], [50, 50]])
    xyz = np.arange(12.0).reshape(4, 3)
    got = support_points([(mask, xy, xyz), (mask, xy, xyz)], band_px=3)
    assert np.array_equal(got["surface"], xyz[:1])
    assert np.array_equal(got["shoreline"], xyz[1:2])


def test_level_from_agreeing_points_in_the_given_up_direction():
    fit = water_level({"surface": _plane(), "shoreline": np.empty((0, 3))}, UP)
    assert fit["basis"] == "surface" and fit["level"] == pytest.approx(2.0, abs=0.01)
    assert fit["bounds_max"][2] == pytest.approx(fit["level"])
    y_up = water_level({"surface": _plane()[:, [0, 2, 1]], "shoreline": np.empty((0, 3))}, (0, 1, 0))
    assert y_up["level"] == pytest.approx(2.0, abs=0.01)


@pytest.mark.parametrize("points", [
    np.empty((0, 3)),
    _plane(noise=2.0),  # scattered heights, as reflections are
    np.column_stack([np.linspace(0, 10, 50), np.zeros(50), np.full(50, 2.0)]),  # one reflected edge
])
def test_level_stays_unknown(points):
    fit = water_level({"surface": points, "shoreline": np.empty((0, 3))}, UP)
    assert fit["level"] is None and fit["reason"]


def test_level_unknown_without_up_or_when_supports_disagree():
    assert water_level({"surface": _plane(), "shoreline": _plane()}, None)["level"] is None
    fit = water_level({"surface": _plane(z=1.0), "shoreline": _plane(z=2.0, seed=1)}, UP)
    assert fit["level"] is None and "disagree" in fit["reason"]


def test_record_survives_reload_and_exports(tmp_path):
    level = water_level({"surface": _plane(), "shoreline": np.empty((0, 3))}, UP)
    mask = np.ones((4, 4), bool)
    appearance = captured_appearance([(np.full((4, 4, 3), 51, np.uint8), mask)])
    world = WorldIR()
    ent = record_water_body(world, level, detections=[_detection()], appearance=appearance,
                            units="model_unit", metric_status="relative")
    back = load_world(save_world(world, tmp_path / "w.json"))
    water = back.entities[ent.id].custom_properties["water"]
    assert water["depth"] is None and water["volume"] is None and water["surface_area"] is None
    assert water["water_level"]["level"] == pytest.approx(2.0, abs=0.01)
    assert water["predictions"][0]["confidence"] is None
    material = back.materials[back.entities[ent.id].material_ids[0]]
    assert material.color_rgb == pytest.approx((0.2, 0.2, 0.2)) and material.properties.density is None
    assert [b.id for b in collect_boxes(back)[0]] == [ent.id]


def test_detect_water_calls_the_segmenter_and_labels_the_prediction(monkeypatch):
    from PIL import Image

    from engine.multiengine import hub_models

    seg = np.array([[0, 1], [1, 0]])
    monkeypatch.setattr(hub_models, "infer",
                          lambda key, loaded, images: {"segmentation": seg, "labels": ["sky", "water"]})
    got = detect_water(Image.new("RGB", (2, 2)), loaded=object())
    assert got["labels"] == ["water"] and got["area_fraction"] == 0.5
    assert got["prediction"]["provenance"] == "INFERRED" and got["prediction"]["confidence"] is None
    assert got["shoreline"].sum() == 2  # both water pixels touch non-water; the frame edge does not count


def test_unknown_segmenter_key_is_refused():
    with pytest.raises(ValueError, match="unknown model"):
        detect_water(None, key="no_such_model")


def test_captured_appearance_float_photos_are_already_unit_scale():
    mask = np.ones((2, 2), bool)
    got = captured_appearance([(np.full((2, 2, 3), 0.2), mask)])
    assert got["color_rgb"] == pytest.approx([0.2, 0.2, 0.2])
    with pytest.raises(ValueError):
        captured_appearance([(np.full((2, 2, 3), 51.0), mask)])  # 0-255 floats: refusing to guess the scale


def test_known_level_on_existing_body_keeps_its_outline_and_transform():
    world = WorldIR()
    mapped = Entity(type=EntityType.WATER, name="osm lake", geometry_ids=["osm-outline"],
                    transform={"position": {"x": 10.0, "y": 20.0, "z": 0.0}})
    level = water_level({"surface": _plane()}, UP)
    ent = record_water_body(world, level, entity=mapped)
    assert ent.geometry_ids == ["osm-outline", f"geom-{ent.id}-water"]
    assert ent.transform == {"position": {"x": 10.0, "y": 20.0, "z": 0.0}}
    with pytest.raises(ValueError, match="bounds"):
        record_water_body(WorldIR(), {"level": 1.0}, entity=Entity(type=EntityType.WATER))


def test_unknown_level_adds_no_geometry_and_extends_a_mapped_body():
    world = WorldIR()
    mapped = Entity(type=EntityType.WATER, name="osm lake", geometry_ids=["osm-outline"])
    ent = record_water_body(world, {"level": None, "reason": "no points"}, entity=mapped)
    assert ent is mapped and ent.geometry_ids == ["osm-outline"] and ent.transform is None and not world.geometries
    with pytest.raises(ValueError):
        record_water_body(world, {"level": None})
    with pytest.raises(ValueError):
        record_water_body(world, {"level": None}, entity=Entity(type=EntityType.WALL))
