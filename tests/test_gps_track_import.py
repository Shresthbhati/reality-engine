"""GE01: GPX and NMEA tracks become time-stamped positions; unknown stays unknown."""
from __future__ import annotations

import calendar
from functools import reduce

import pytest

from evidence import importers
from evidence.importers import read_gps_track
from evidence.packages import CorruptEvidenceError


def _utc(*t):
    return float(calendar.timegm(t + (0, 0, 0)))


def _nmea(body: str) -> str:
    return f"${body}*{reduce(lambda a, c: a ^ ord(c), body, 0):02X}"


def _gga(tod, lat="4807.038,S", lon="01131.000,W", quality="1", hdop="0.9", alt="545.4"):
    return _nmea(f"GPGGA,{tod},{lat},{lon},{quality},08,{hdop},{alt},M,46.9,M,,")


def _rmc(tod, date, status="A", lat="4807.038,S", lon="01131.000,W"):
    return _nmea(f"GNRMC,{tod},{status},{lat},{lon},022.4,084.4,{date},,")


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_bytes(text if isinstance(text, bytes) else text.encode())
    return str(path)


def _gpx(body):
    return f'<?xml version="1.0"?><gpx xmlns="http://www.topografix.com/GPX/1/1" version="1.1"><trk><trkseg>{body}</trkseg></trk></gpx>'


def test_gpx_points_keep_time_hdop_and_leave_accuracy_empty(tmp_path):
    track = read_gps_track(_write(tmp_path, "a.gpx", _gpx(
        '<trkpt lat="-33.5" lon="-70.25"><ele>12.5</ele><time>2026-03-01T10:00:00+02:00</time><hdop>1.4</hdop></trkpt>'
        '<trkpt lat="1" lon="2"><time>2026-03-01T08:00:01Z</time></trkpt>'
    )))
    first, second = track.points
    assert (first.latitude_deg, first.longitude_deg, first.altitude_m) == (-33.5, -70.25, 12.5)
    assert first.time_utc == _utc(2026, 3, 1, 8, 0, 0)
    assert (first.hdop, first.accuracy_m) == (1.4, None)
    assert (second.altitude_m, second.hdop, second.accuracy_m) == (None, None, None)


def test_point_without_usable_time_is_kept_but_not_matchable(tmp_path):
    track = read_gps_track(_write(tmp_path, "a.gpx", _gpx(
        '<trkpt lat="1" lon="2"/>'
        '<trkpt lat="1" lon="2"><time>2026-03-01T08:00:00</time></trkpt>'
        '<trkpt lat="1" lon="2"><time>yesterday</time></trkpt>'
        '<trkpt lat="1" lon="2"><time>2026-03-01T08:00:00Z</time></trkpt>'
    )))
    assert len(track.points) == 4 and len(track.matchable) == 1
    assert [p.time_utc for p in track.points[:3]] == [None, None, None]
    assert track.skipped == {"time_without_zone": 1, "bad_time": 1}


@pytest.mark.parametrize("lat,lon", [("91", "0"), ("0", "181"), ("nan", "0"), ("0", "inf"), ("", "0")])
def test_gpx_impossible_position_is_rejected(tmp_path, lat, lon):
    track = read_gps_track(_write(tmp_path, "a.gpx", _gpx(f'<trkpt lat="{lat}" lon="{lon}"/>')))
    assert track.points == [] and track.skipped == {"bad_position": 1}


def test_gpx_non_finite_extras_become_unknown(tmp_path):
    track = read_gps_track(_write(tmp_path, "a.gpx", _gpx('<trkpt lat="1" lon="2"><ele>nan</ele><hdop>-1</hdop></trkpt>')))
    assert (track.points[0].altitude_m, track.points[0].hdop) == (None, None)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_gpx_entity_declarations_are_refused(tmp_path, encoding):
    text = '<?xml version="1.0"?><!DOCTYPE gpx [<!ENTITY a "aaaa">]><gpx>&a;</gpx>'
    with pytest.raises(CorruptEvidenceError, match="DOCTYPE"):
        read_gps_track(_write(tmp_path, "a.gpx", text.encode(encoding)))


@pytest.mark.parametrize("name,content,message", [
    ("a.gpx", "", "empty"),
    ("a.nmea", "", "empty"),
    ("a.gpx", _gpx('<trkpt lat="1" lon="2"/>')[:-20], "XML"),
    ("a.gpx", "just some text", "XML"),
    ("a.gpx", "<kml/>", "not a GPX"),
    ("a.nmea", "lat,lon\n1,2\n", "not NMEA"),
])
def test_unreadable_files_raise_a_clear_error(tmp_path, name, content, message):
    with pytest.raises(CorruptEvidenceError, match=message):
        read_gps_track(_write(tmp_path, name, content))


def test_file_over_the_size_limit_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(importers, "MAX_TRACK_BYTES", 10)
    with pytest.raises(CorruptEvidenceError, match="larger than"):
        read_gps_track(_write(tmp_path, "a.gpx", _gpx("")))


def test_nmea_bad_or_missing_checksum_is_skipped_and_counted(tmp_path):
    good = _gga("120000")
    lines = [good, good[:-2] + "00", good.split("*")[0], _gga("120001")[:-1]]
    track = read_gps_track(_write(tmp_path, "a.nmea", "\r\n".join(lines)))
    assert len(track.points) == 1
    assert track.skipped == {"bad_checksum": 2, "missing_checksum": 1}


def test_nmea_signs_hdop_and_one_point_per_epoch(tmp_path):
    track = read_gps_track(_write(tmp_path, "a.nmea", "\n".join(
        [_gga("123519"), _rmc("123519", "230394")]
    )))
    (point,) = track.points
    assert point.latitude_deg == pytest.approx(-(48 + 7.038 / 60))
    assert point.longitude_deg == pytest.approx(-(11 + 31.0 / 60))
    assert (point.altitude_m, point.hdop, point.accuracy_m) == (545.4, 0.9, None)
    assert point.time_utc == _utc(1994, 3, 23, 12, 35, 19)


def test_nmea_date_follows_time_across_midnight(tmp_path):
    track = read_gps_track(_write(tmp_path, "a.nmea", "\n".join(
        [_rmc("235959", "311226"), _gga("000001"), _rmc("000002", "010127")]
    )))
    assert [p.time_utc for p in track.points] == [
        _utc(2026, 12, 31, 23, 59, 59), _utc(2027, 1, 1, 0, 0, 1), _utc(2027, 1, 1, 0, 0, 2)]


def test_nmea_gga_without_any_date_has_no_time(tmp_path):
    track = read_gps_track(_write(tmp_path, "a.nmea", _gga("120000")))
    assert track.points[0].time_utc is None and track.matchable == []


def test_nmea_void_fixes_and_impossible_positions_are_counted(tmp_path):
    track = read_gps_track(_write(tmp_path, "a.nmea", "\n".join([
        _gga("120000", quality="0"),
        _rmc("120001", "230394", status="V"),
        _gga("120002", lat="9100.000,N"),
        _gga("120003", lat="4875.000,N"),
        _gga("120004", lat="4807.038,X"),
        _gga("120005", lat="nan,N"),
    ])))
    assert track.points == []
    assert track.skipped == {"no_fix": 2, "bad_position": 4}
