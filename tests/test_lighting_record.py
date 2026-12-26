"""Sun direction from EXIF (unknown without both time and location) and the three-part lighting record."""

import io
import math
from datetime import datetime, timedelta, timezone

import pytest
from PIL import Image

from perception.materials.lighting_estimator import sun_direction, sun_from_photo
from perception.lighting_record import attach_lighting_record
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
    ],
)
def test_sun_unknown_without_both(photo, reason):
    assert sun_from_photo(photo) == {"status": "unknown", "reason": reason}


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
