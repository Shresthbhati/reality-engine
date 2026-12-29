"""Unit tests for world_ir.local_frame_preservation.

Covers: SfM-gauge data never labelled as metres, metric conversion requires
measured control points, original frames retained on combination.
"""

from __future__ import annotations

import pytest

from world_ir.frame_validator import FrameValidationError
from world_ir.local_frame_preservation import GaugeFrame, LocalFramePreservation


def test_sfm_gauge_frame_cannot_be_labelled_as_metres():
    lfp = LocalFramePreservation()
    with pytest.raises(FrameValidationError):
        lfp.register_local_frame(
            "f-room",
            units="meter",
            metric_status="relative",
        )


def test_sfm_gauge_frame_cannot_be_labelled_as_metres_various_units():
    lfp = LocalFramePreservation()
    for unit in ("m", "m2", "m3", "mm", "cm", "km", "meters", "metres"):
        with pytest.raises(FrameValidationError):
            lfp.register_local_frame(
                f"f-{unit}",
                units=unit,
                metric_status="relative",
            )


def test_relative_frame_with_non_metric_units_is_allowed():
    lfp = LocalFramePreservation()
    g = lfp.register_local_frame(
        "f-room",
        units="sfm_units",
        metric_status="relative",
    )
    assert g.metric_status == "relative"
    assert g.units == "sfm_units"
    assert g.is_sfm_gauge is True


def test_unknown_frame_with_non_metric_units_is_allowed():
    lfp = LocalFramePreservation()
    g = lfp.register_local_frame(
        "f-room",
        units="model_units",
        metric_status="unknown",
    )
    assert g.metric_status == "unknown"
    assert g.is_sfm_gauge is True


def test_metric_frame_with_metric_units_is_allowed():
    lfp = LocalFramePreservation()
    g = lfp.register_local_frame(
        "f-room",
        units="meter",
        metric_status="metric",
        scale_anchored=True,
        control_points=3,
    )
    assert g.metric_status == "metric"
    assert g.is_sfm_gauge is False


def test_metric_frame_requires_control_points_when_anchored():
    lfp = LocalFramePreservation()
    with pytest.raises(ValueError, match="control points"):
        lfp.register_local_frame(
            "f-room",
            units="meter",
            metric_status="metric",
            scale_anchored=True,
            control_points=0,
        )


def test_metric_conversion_without_control_points_raises():
    lfp = LocalFramePreservation()
    lfp.register_local_frame("f-room", units="sfm_units", metric_status="relative")
    with pytest.raises(ValueError, match="control points"):
        lfp.to_metric("f-room", control_points=0)


def test_metric_conversion_with_control_points_succeeds():
    lfp = LocalFramePreservation()
    lfp.register_local_frame("f-room", units="sfm_units", metric_status="relative")
    g = lfp.to_metric("f-room", control_points=5)
    assert g.metric_status == "metric"
    assert g.units == "meter"
    assert g.scale_anchored is True
    assert g.control_points == 5


def test_original_frame_retained_after_combination():
    lfp = LocalFramePreservation()
    lfp.register_local_frame("f-room", units="sfm_units", metric_status="relative")
    lfp.register_local_frame("f-building", units="sfm_units", metric_status="relative")

    combined = lfp.combine(["f-room", "f-building"])
    assert combined.metric_status == "relative"
    assert combined.units == "sfm_units"

    # Original frames are untouched in the registry.
    orig_room = lfp.get_frame("f-room")
    assert orig_room is not None
    assert orig_room.metric_status == "relative"
    assert orig_room.units == "sfm_units"

    orig_building = lfp.get_frame("f-building")
    assert orig_building is not None
    assert orig_building.metric_status == "relative"
    assert orig_building.units == "sfm_units"


def test_combination_with_relative_and_unknown_yields_relative():
    lfp = LocalFramePreservation()
    lfp.register_local_frame("f-room", units="sfm_units", metric_status="relative")
    lfp.register_local_frame("f-building", units="model_units", metric_status="unknown")

    combined = lfp.combine(["f-room", "f-building"])
    assert combined.metric_status == "relative"
    assert combined.units == "sfm_units"


def test_combination_all_unknown_yields_unknown():
    lfp = LocalFramePreservation()
    lfp.register_local_frame("f-room", units="model_units", metric_status="unknown")
    lfp.register_local_frame("f-building", units="model_units", metric_status="unknown")

    combined = lfp.combine(["f-room", "f-building"])
    assert combined.metric_status == "unknown"
    assert combined.units == "sfm_units"


def test_combination_to_metric_without_control_points_raises():
    lfp = LocalFramePreservation()
    lfp.register_local_frame("f-room", units="meter", metric_status="metric", scale_anchored=True, control_points=3)
    lfp.register_local_frame("f-building", units="meter", metric_status="metric", scale_anchored=True, control_points=3)
    with pytest.raises(ValueError, match="control points"):
        lfp.combine(["f-room", "f-building"], allow_metric_conversion=True, control_points=0)


def test_combination_to_metric_with_control_points_and_all_metric_succeeds():
    lfp = LocalFramePreservation()
    lfp.register_local_frame("f-room", units="meter", metric_status="metric", scale_anchored=True, control_points=3)
    lfp.register_local_frame("f-building", units="meter", metric_status="metric", scale_anchored=True, control_points=3)
    combined = lfp.combine(["f-room", "f-building"], allow_metric_conversion=True, control_points=5)
    assert combined.metric_status == "metric"
    assert combined.units == "meter"
    assert combined.scale_anchored is True
    assert combined.control_points == 5


def test_combination_to_metric_rejects_non_metric_source():
    lfp = LocalFramePreservation()
    lfp.register_local_frame("f-room", units="sfm_units", metric_status="relative")
    lfp.register_local_frame("f-building", units="meter", metric_status="metric", scale_anchored=True, control_points=3)
    with pytest.raises(ValueError, match="not all source frames are metric"):
        lfp.combine(["f-room", "f-building"], allow_metric_conversion=True, control_points=5)


def test_empty_combination_raises():
    lfp = LocalFramePreservation()
    with pytest.raises(ValueError, match="at least one frame id"):
        lfp.combine([])


def test_unknown_frame_in_combination_raises():
    lfp = LocalFramePreservation()
    lfp.register_local_frame("f-room", units="sfm_units", metric_status="relative")
    with pytest.raises(ValueError, match="unknown frame"):
        lfp.combine(["f-room", "f-nonexistent"])


def test_assert_no_sfm_as_metres_passes_for_non_metric_frame():
    lfp = LocalFramePreservation()
    lfp.register_local_frame("f-room", units="sfm_units", metric_status="relative")
    lfp.assert_no_sfm_as_metres("f-room")  # should not raise


def test_assert_no_sfm_as_metres_raises_for_mislabeled_frame():
    lfp = LocalFramePreservation()
    with pytest.raises(FrameValidationError):
        lfp.register_local_frame("f-room", units="meter", metric_status="relative")
    # The frame was NOT registered (exception raised), so get_frame returns None
    # and assert_no_sfm_as_metres does not raise -- but the registration itself
    # already rejected it. Verify by checking the frame is absent.
    assert lfp.get_frame("f-room") is None


def test_gauge_frame_to_dict_roundtrip():
    g = GaugeFrame(
        frame_id="f-room",
        units="sfm_units",
        metric_status="relative",
        scale_anchored=False,
        control_points=0,
    )
    d = g.to_dict()
    g2 = GaugeFrame.from_dict(d)
    assert g2 == g
