"""VS03: the metric scale's uncertainty reaches every dimension, and no metres without a scale source."""
from __future__ import annotations

import math

import pytest

from engine.multiengine.world_scale import scale_block
from world_ir import measure

CAL = {"status": "validated", "scale_m_per_gauge": 2.0, "scale_sigma": 0.04}  # 2 % of scale
METRIC = {"scale": {"state": "metric", "calibration": CAL}}


def _dim(value, **kw):
    return measure.dimension_from_metadata(value, METRIC, state="RECONSTRUCTED", basis="t", **kw)


def test_scale_sigma_reaches_lengths_and_areas():
    assert _dim(5.0)["uncertainty_m"] == pytest.approx(0.10)
    assert _dim(10.0, kind="area")["uncertainty_m"] == pytest.approx(0.40)
    assert _dim(5.0, uncertainty_m=0.1)["uncertainty_m"] == pytest.approx(math.hypot(0.1, 0.1))
    assert scale_block(type("W", (), {"metadata": METRIC, "entities": {}})())["scale_sigma_rel"] == pytest.approx(0.02)


def test_no_scale_term_is_invented():
    verified = measure.dimension_from_metadata(5.0, METRIC, state="VERIFIED", basis="tape")
    assert verified["uncertainty_m"] is None
    for md in ({"scale": {"state": "metric", "calibration": {**CAL, "scale_sigma": None}}},
               {"scale": {"state": "relative", "calibration": CAL}}, {}):
        assert measure.dimension_from_metadata(5.0, md, state="RECONSTRUCTED", basis="t")["uncertainty_m"] is None


def test_stamp_carries_scale_sigma():
    entity = type("E", (), {"custom_properties": {"height_m": 3.0}, "provenance": "reconstructed",
                            "semantic_labels": []})()
    world = type("W", (), {"metadata": METRIC, "entities": {"a": entity}})()
    measure.stamp_world_dimensions(world)
    measure.stamp_world_dimensions(world)  # idempotent: the term is not stacked
    assert entity.custom_properties["dimensions"]["height_m"]["uncertainty_m"] == pytest.approx(0.06)


@pytest.mark.parametrize("requested", ["metric", "authored"])
def test_measurement_route_refuses_metres_for_an_unscaled_world(requested):
    pytest.importorskip("fastapi")
    from fastapi import HTTPException

    from apps.api.routes_measurements import _require_scale_source

    head = type("W", (), {"metadata": {"scale": {"state": "relative"}}, "entities": {}})()
    with pytest.raises(HTTPException):
        _require_scale_source(head, requested)
    _require_scale_source(head, "unknown")
    _require_scale_source(type("W", (), {"metadata": METRIC, "entities": {}})(), "metric")
    generated = type("E", (), {"provenance": "GENERATED"})()
    _require_scale_source(type("W", (), {"metadata": {}, "entities": {"a": generated}})(), "authored")
