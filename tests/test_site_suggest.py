"""GE02: Match photos to a GPS track by time, suggest one position, reject photos far apart."""

from pathlib import Path
from unittest.mock import patch

import pytest

from geo.site_suggest import TrackPoint, suggest_position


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


def test_midpoint_interpolation_between_track_points():
    """Photo timestamp strictly between bracketing track points within MAX_TIME_GAP_S is linearly interpolated."""
    base = 1_700_000_000.0
    # Unsorted input also handled cleanly; both endpoints have accuracy_m so conservative max is preserved.
    track = [
        _tp(28.620, 77.220, base + 20.0, alt=120.0, hdop=2.0, acc=8.0),
        _tp(28.600, 77.200, base, alt=100.0, hdop=1.2, acc=4.0),
    ]

    with patch("geo.site_suggest._read_photo") as mock_read:
        mock_read.return_value = (None, base + 10.0)
        out = suggest_position([("p1", Path("mid.jpg"))], track, clock_offset_s=0.0)

    assert out["suggestion"] is not None
    assert out["suggestion"]["source"] == "gnss"
    assert out["suggestion"]["lat"] == pytest.approx(28.610, abs=1e-6)
    assert out["suggestion"]["lon"] == pytest.approx(77.210, abs=1e-6)
    assert out["accuracy_m"] == 8.0
    assert out["used"]["track"] == 1
    assert out["not_used"] == []


def test_interpolation_refused_when_bracket_exceeds_max_time_gap():
    """Do not interpolate across an outage whose total bracket exceeds MAX_TIME_GAP_S."""
    base = 1_700_000_000.0
    track = [
        _tp(28.600, 77.200, base, acc=4.0),
        _tp(28.620, 77.220, base + 40.0, acc=4.0),
    ]

    with patch("geo.site_suggest._read_photo") as mock_read:
        mock_read.return_value = (None, base + 20.0)
        out = suggest_position([("p1", Path("gap.jpg"))], track, clock_offset_s=0.0)

    assert out["suggestion"] is None
    assert out["used"]["track"] == 0
    assert out["not_used"] == [{"photo_id": "p1", "reason": "no_track_point_within_time_limit"}]


def test_duplicate_timestamps_handled_without_zero_division():
    """Exact and bracket-adjacent duplicate timestamps never raise ZeroDivisionError."""
    base = 1_700_000_000.0
    track = [
        _tp(28.600, 77.200, base, acc=5.0),
        _tp(28.600, 77.200, base, acc=5.0),
        _tp(28.620, 77.220, base + 20.0, acc=7.0),
    ]

    with patch("geo.site_suggest._read_photo") as mock_read:
        mock_read.side_effect = [
            (None, base),
            (None, base + 10.0),
        ]
        out_exact = suggest_position([("p_exact", Path("exact.jpg"))], track, clock_offset_s=0.0)
        out_interp = suggest_position([("p_interp", Path("interp.jpg"))], track, clock_offset_s=0.0)

    assert out_exact["suggestion"]["lat"] == pytest.approx(28.600, abs=1e-6)
    assert out_exact["suggestion"]["lon"] == pytest.approx(77.200, abs=1e-6)
    assert out_exact["accuracy_m"] == 5.0
    assert out_interp["suggestion"]["lat"] == pytest.approx(28.610, abs=1e-6)
    assert out_interp["suggestion"]["lon"] == pytest.approx(77.210, abs=1e-6)
    assert out_interp["accuracy_m"] == 7.0


def test_interpolation_preserves_unknown_accuracy_as_none():
    """If either bracketing point lacks accuracy_m, interpolated accuracy stays None (never invented)."""
    base = 1_700_000_000.0
    track = [
        _tp(28.600, 77.200, base, acc=4.0),
        _tp(28.620, 77.220, base + 20.0, acc=None),
    ]

    with patch("geo.site_suggest._read_photo") as mock_read:
        mock_read.return_value = (None, base + 10.0)
        out = suggest_position([("p1", Path("unk.jpg"))], track, clock_offset_s=0.0)

    assert out["suggestion"] is not None
    assert out["suggestion"]["lat"] == pytest.approx(28.610, abs=1e-6)
    assert out["suggestion"]["lon"] == pytest.approx(77.210, abs=1e-6)
    assert out["accuracy_m"] is None
