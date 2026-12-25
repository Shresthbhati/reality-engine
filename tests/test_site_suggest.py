"""GE02: Match photos to a GPS track by time, suggest one position, reject photos far apart."""

from pathlib import Path
from unittest.mock import patch

import pytest

from geo.site_suggest import suggest_position, TrackPoint


def _tp(lat: float, lon: float, time_utc: float, alt: float = 100.0, hdop: float = 1.5, acc: float | None = None) -> TrackPoint:
    return TrackPoint(latitude_deg=lat, longitude_deg=lon, altitude_m=alt, time_utc=time_utc, hdop=hdop, accuracy_m=acc)


def _photo(lat: float | None, lon: float | None, wall: float | None, acc: float | None = None) -> TrackPoint | None:
    if lat is None or lon is None:
        return None
    return TrackPoint(latitude_deg=lat, longitude_deg=lon, altitude_m=None, time_utc=None, hdop=None, accuracy_m=acc)


def test_photos_far_apart_give_not_in_one_place():
    """Spec: photos far apart give 'these photos are not in one place', not an average."""
    base = 1_700_000_000.0
    track = [_tp(28.61, 77.20, base + i * 10) for i in range(5)]

    with patch("geo.site_suggest._read_photo") as mock_read:
        mock_read.side_effect = [
            (_tp(28.61, 77.20, base, acc=5.0), base),       # photo 1: photo GPS at base time
            (_tp(28.80, 77.40, base + 30, acc=5.0), base + 30),  # photo 2: photo GPS 22km away
        ]
        out = suggest_position([("p1", Path("a.jpg")), ("p2", Path("b.jpg"))], track, clock_offset_s=0.0)

    assert out["suggestion"] is None
    assert out["reason"] == "these photos are not in one place"


def test_photos_close_together_give_suggestion():
    base = 1_700_000_000.0
    track = [_tp(28.61, 77.20, base + i * 10) for i in range(5)]

    with patch("geo.site_suggest._read_photo") as mock_read:
        mock_read.side_effect = [
            (None, base),       # photo 1: no photo GPS, has wall time
            (None, base + 5),   # photo 2: no photo GPS, has wall time
        ]
        out = suggest_position([("p1", Path("a.jpg")), ("p2", Path("b.jpg"))], track, clock_offset_s=0.0)

    assert out["suggestion"] is not None
    assert out["used"]["track"] == 2
    assert out["spread_m"] is not None and out["spread_m"] < 100


def test_no_photos_gives_no_photos_were_given():
    out = suggest_position([], None, clock_offset_s=0.0)
    assert out["suggestion"] is None
    assert out["reason"] == "no photos were given"


def test_clock_offset_applied():
    base = 1_700_000_000.0
    track = [_tp(28.61, 77.20, base + 30) for _ in range(3)]

    with patch("geo.site_suggest._read_photo") as mock_read:
        mock_read.return_value = (None, base)  # photo wall time at base, no photo GPS

        # Without offset, photo at base doesn't match track at base+30 (gap = 30s, not <= 30)
        out_no_offset = suggest_position([("p1", Path("a.jpg"))], track, clock_offset_s=None)
        assert out_no_offset["suggestion"] is None

        # With +30s offset, it matches
        out = suggest_position([("p1", Path("a.jpg"))], track, clock_offset_s=30.0)
        assert out["suggestion"] is not None


def test_photo_gps_used_directly_not_matched_to_track():
    """Photo's own GPS is used directly, not matched to track."""
    base = 1_700_000_000.0
    track = [_tp(28.90, 77.50, base + i * 10) for i in range(5)]  # far from photo

    with patch("geo.site_suggest._read_photo") as mock_read:
        mock_read.return_value = (_tp(28.61, 77.20, base, acc=5.0), base)
        out = suggest_position([("p1", Path("a.jpg"))], track, clock_offset_s=0.0)

    assert out["suggestion"] is not None
    assert abs(out["suggestion"]["lat"] - 28.61) < 0.001
    assert abs(out["suggestion"]["lon"] - 77.20) < 0.001
    assert out["used"]["photo_gps"] == 1
    assert out["used"]["track"] == 0


def test_latitude_91_rejected_falls_back_to_track():
    """Latitude 91 is off Earth → photo GPS skipped, falls through to track matching."""
    base = 1_700_000_000.0
    track = [_tp(28.61, 77.20, base + i * 10) for i in range(5)]

    with patch("geo.site_suggest._read_photo") as mock_read:
        mock_read.return_value = (None, base)  # real _read_photo returns None for lat 91
        out = suggest_position([("p1", Path("a.jpg"))], track, clock_offset_s=0.0)

    assert out["suggestion"] is not None  # matches track instead
    assert out["used"]["track"] == 1


def test_no_photo_gps_no_track_no_suggestion():
    """Photo has no GPS, no track given → no suggestion."""
    with patch("geo.site_suggest._read_photo") as mock_read:
        mock_read.return_value = (None, None)
        out = suggest_position([("p1", Path("a.jpg"))], None, clock_offset_s=0.0)

    assert out["suggestion"] is None
    assert "no photo has a position" in out["reason"]
