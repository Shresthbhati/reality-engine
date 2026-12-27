"""Sun direction from EXIF (unknown without both time and location) and the three-part lighting record."""

import copy
import io
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from PIL import Image

from perception.lighting_record import attach_lighting_record
from perception.materials.lighting_estimator import (
    LightingDiagnostics,
    LightingEstimate,
    sun_direction,
    sun_from_photo,
)
from world_ir.lighting_record import set_relighting
from world_ir.world_v1 import WorldIR

GPS = {1: "N", 2: (39.0, 44.0, 32.9), 3: "W", 4: (105.0, 10.0, 42.9)}
UTC_STAMP = {29: "2003:10:17", 7: (19.0, 30.0, 30.0)}


def _photo(gps=None, taken=None, offset=None) -> bytes:
    exif = Image.Exif()
    sub = {}
    if taken:
        sub[0x9003] = taken
    if offset:
        sub[0x9011] = offset
    if sub:
        exif[0x8769] = sub
    if gps:
        exif[0x8825] = gps
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, "JPEG", exif=exif.tobytes())
    return buf.getvalue()


def test_sun_matches_the_nrel_spa_reference_case():
    # Reda and Andreas, NREL/TP-560-34302 worked example: zenith 50.11162, azimuth 194.34024
    when = datetime(2003, 10, 17, 12, 30, 30, tzinfo=timezone(timedelta(hours=-7)))
    east, north, up = sun_direction(when, 39.742476, -105.1786)
    assert math.degrees(math.acos(up)) == pytest.approx(50.11162, abs=0.1)
    assert math.degrees(math.atan2(east, north)) % 360 == pytest.approx(194.34024, abs=0.1)


def test_naive_time_is_refused():
    with pytest.raises(ValueError):
        sun_direction(datetime(2003, 10, 17, 12), 0.0, 0.0)


@pytest.mark.parametrize(
    "photo",
    [_photo(gps=GPS | UTC_STAMP), _photo(gps=GPS, taken="2003:10:17 12:30:30", offset="-07:00")],
    ids=["gps_utc_stamp", "camera_clock_with_offset"],
)
def test_sun_computed_when_time_and_location_are_recorded(photo):
    sun = sun_from_photo(photo)
    assert sun["status"] == "computed"
    assert sun["time_utc"] == "2003-10-17T19:30:30+00:00"
    assert sun["azimuth_deg"] == pytest.approx(194.34, abs=0.2)
    assert sun["elevation_deg"] == pytest.approx(39.89, abs=0.2)


@pytest.mark.parametrize(
    "photo, reason",
    [
        (_photo(gps=GPS), "no_capture_time"),
        (_photo(gps=GPS, taken="2003:10:17 12:30:30"), "capture_time_has_no_time_zone"),
        (_photo(taken="2003:10:17 12:30:30", offset="-07:00"), "no_location"),
        (_photo(), "no_capture_time"),
        # a malformed GPS stamp is not a capture time, and there is no camera clock to fall back on
        (_photo(gps=GPS | {29: "2003:99:99", 7: (19.0, 30.0, 30.0)}), "no_capture_time"),
        (_photo(gps=GPS, taken="2003:10:17 12:30:30", offset="garbage"), "capture_time_unreadable"),
        (_photo(gps=GPS, taken="not a date", offset="-07:00"), "capture_time_unreadable"),
        # latitude 999 degrees is not on Earth
        (
            _photo(
                gps={1: "N", 2: (999.0, 0.0, 0.0), 3: "W", 4: (105.0, 10.0, 42.9), **UTC_STAMP}
            ),
            "no_location",
        ),
        # DMS values without hemisphere refs are not a position
        (
            _photo(gps={2: (39.0, 44.0, 32.9), 4: (105.0, 10.0, 42.9), **UTC_STAMP}),
            "no_location",
        ),
    ],
)
def test_sun_unknown_without_both(photo, reason):
    assert sun_from_photo(photo) == {"status": "unknown", "reason": reason}


def test_malformed_gps_stamp_falls_back_to_camera_clock_with_offset():
    photo = _photo(
        gps=GPS | {29: "2003:99:99", 7: (19.0, 30.0, 30.0)},
        taken="2003:10:17 12:30:30",
        offset="-07:00",
    )
    sun = sun_from_photo(photo)
    assert sun["status"] == "computed"
    assert sun["time_source"] == "exif_datetime_original_with_offset"
    assert sun["time_utc"] == "2003-10-17T19:30:30+00:00"


def test_sun_below_horizon_is_computed_but_not_above_horizon():
    # 07:30:30 UTC at the NREL site is night there; the ephemeris still says where the sun is.
    sun = sun_from_photo(_photo(gps=GPS | {29: "2003:10:17", 7: (7.0, 30.0, 30.0)}))
    assert sun["status"] == "computed"
    assert sun["above_horizon"] is False
    assert sun["elevation_deg"] < 0


def test_unreadable_photo_is_unknown():
    assert sun_from_photo(b"not an image")["status"] == "unknown"


def test_record_keeps_three_parts_apart_and_preserves_edits():
    world = WorldIR()
    record = attach_lighting_record(world, {"a": _photo(gps=GPS | UTC_STAMP), "b": _photo()})
    assert set(record) == {"captured_appearance", "estimated_illumination", "relighting"}
    sun = record["estimated_illumination"]["sun"]
    assert (sun["a"]["status"], sun["b"]["status"]) == ("computed", "unknown")
    assert record["estimated_illumination"]["spherical_harmonics"] is None

    world.environment["lighting_record"]["relighting"] = {"sun_elevation_deg": 10.0}
    attach_lighting_record(world, {"a": _photo()})
    assert world.environment["lighting_record"]["relighting"] == {"sun_elevation_deg": 10.0}

    reloaded = WorldIR.from_dict(world.to_dict())
    assert reloaded.environment["lighting_record"] == world.environment["lighting_record"]


def test_relighting_edits_never_touch_captured_or_estimated():
    world = WorldIR()
    attach_lighting_record(world, {"a": _photo(gps=GPS | UTC_STAMP)})
    record = world.environment["lighting_record"]
    captured_before = copy.deepcopy(record["captured_appearance"])
    estimated_before = copy.deepcopy(record["estimated_illumination"])

    set_relighting(world, {"sun_elevation_deg": 10.0})
    set_relighting(world, {"sun_azimuth_deg": 180.0, "nested": {"intensity": 2.0}})

    after = world.environment["lighting_record"]
    assert after["captured_appearance"] == captured_before
    assert after["estimated_illumination"] == estimated_before
    assert after["relighting"] == {
        "sun_elevation_deg": 10.0,
        "sun_azimuth_deg": 180.0,
        "nested": {"intensity": 2.0},
    }
    # a key that collides with another part's name stays inside relighting
    set_relighting(world, {"captured_appearance": {"a": {"sha256": "forged"}}})
    assert world.environment["lighting_record"]["captured_appearance"] == captured_before


def test_relighting_edits_survive_reattach_without_aliasing():
    world = WorldIR()
    attach_lighting_record(world, {"a": _photo(gps=GPS | UTC_STAMP)})
    set_relighting(world, {"sun_elevation_deg": 10.0})
    edits_before = world.environment["lighting_record"]["relighting"]

    record = attach_lighting_record(world, {"a": _photo()})
    assert record["relighting"] == {"sun_elevation_deg": 10.0}
    assert record["estimated_illumination"]["sun"]["a"]["status"] == "unknown"

    # mutating the new record's edits must not rewrite the pre-attach snapshot
    record["relighting"]["sun_elevation_deg"] = 99.0
    assert edits_before == {"sun_elevation_deg": 10.0}


def test_set_relighting_on_world_without_record_creates_skeleton():
    world = WorldIR()
    record = set_relighting(world, {"sun_elevation_deg": 5.0})
    assert record["captured_appearance"] == {}
    assert record["estimated_illumination"] == {}
    assert record["relighting"] == {"sun_elevation_deg": 5.0}


def test_sh_placeholder_direction_is_recorded_as_unknown():
    fit = LightingEstimate(
        sh_coefficients=np.zeros((9, 3)),
        ambient_irradiance_rgb=(0.3, 0.3, 0.3),
        dominant_light_direction=(0.0, 0.0, 1.0),
        directional_intensity_rgb=(0.0, 0.0, 0.0),
        diagnostics=LightingDiagnostics(
            rmse_rgb=(0.0, 0.0, 0.0),
            total_rmse=0.0,
            sample_count=9,
            condition_number=1.0,
            dominant_direction_confidence=0.0,
        ),
    )
    world = WorldIR()
    attach_lighting_record(world, {"a": _photo()}, fit)
    sh = world.environment["lighting_record"]["estimated_illumination"]["spherical_harmonics"]
    assert sh["dominant_light_direction"] is None
    assert "uniform diffuse albedo" in sh["assumption"]
