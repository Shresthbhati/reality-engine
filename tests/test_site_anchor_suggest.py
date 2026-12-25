"""GE02: photos and a GPS track suggest where a site is. The route only suggests."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from tests.test_tenant_isolation import api  # noqa: F401  (real app, real tokens)

NOON = "2026:05:01 12:00:00"  # camera wall clock; the track below is UTC
IST = -19800  # seconds added to a camera on UTC+5:30 to get UTC


def _jpeg(lat=None, lon=None, taken=None, modified=None, h_error=None, shade=0) -> bytes:
    exif = Image.Exif()
    if modified:
        exif[0x0132] = modified
    if taken:
        exif[0x8769] = {0x9003: taken}
    if lat is not None:
        gps = {1: "N" if lat >= 0 else "S", 2: (abs(lat), 0.0, 0.0), 3: "E" if lon >= 0 else "W",
               4: (abs(lon), 0.0, 0.0)}
        if h_error is not None:
            gps[31] = h_error
        exif[0x8825] = gps
    out = io.BytesIO()
    Image.new("RGB", (64, 64), (shade, 90, 120)).save(out, "JPEG", exif=exif)
    return out.getvalue()


@pytest.fixture()
def env(api):  # noqa: F811
    class Env:
        n = 0

        def __init__(self):
            self.api = api
            self.site = api.call("tenant-a", "POST", "/api/sites", json={"name": "S"}).json()["id"]

        def upload(self, name, data, who="tenant-a"):
            r = api.call(who, "POST", "/api/uploads", files={"file": (name, data, "application/octet-stream")})
            assert r.status_code == 201, r.text
            return r.json()["evidence_id"]

        def photo(self, who="tenant-a", **kw):
            self.n += 1  # a different shade each time: identical bytes would be deduplicated
            return self.upload(f"p{self.n}.jpg", _jpeg(shade=self.n * 20, **kw), who)

        def track(self, *points, who="tenant-a"):
            body = "".join(f'<trkpt lat="{la}" lon="{lo}"><time>{t}</time></trkpt>' for la, lo, t in points)
            return self.upload("t.gpx", f"<gpx><trk><trkseg>{body}</trkseg></trk></gpx>".encode(), who)

        def suggest(self, photo_ids, who="tenant-a", site=None, **kw):
            return api.call(who, "POST", f"/api/sites/{site or self.site}/anchor/suggest",
                            json={"photo_ids": photo_ids, **kw})

    return Env()


def _ok(r):
    assert r.status_code == 200, r.text
    return r.json()


def test_photo_gps_is_used_directly_and_nothing_is_written(env):
    anchor = f"/api/sites/{env.site}/anchor"
    env.api.call("tenant-a", "PUT", anchor, json={"lat": 1, "lon": 2})
    before = env.api.call("tenant-a", "GET", anchor).json()
    got = _ok(env.suggest([env.photo(lat=10.0, lon=20.0), env.photo(lat=10.0002, lon=20.0)]))
    assert got["suggestion"]["source"] == "exif_gps"
    assert got["suggestion"]["lat"] == pytest.approx(10.0001, abs=1e-7)
    assert got["suggestion"]["lon"] == pytest.approx(20.0, abs=1e-7)
    assert got["spread_m"] == pytest.approx(22.2, abs=0.2) and got["accuracy_m"] is None
    assert got["used"] == {"photo_gps": 2, "track": 0} and got["not_used"] == []
    assert env.api.call("tenant-a", "GET", anchor).json() == before


def test_photos_without_gps_are_matched_by_time_with_the_given_offset(env):
    ids = [env.photo(taken=NOON)]
    track = env.track((12.0, 77.0, "2026-05-01T06:30:10Z"), (13.0, 78.0, "2026-05-01T12:00:00Z"))
    got = _ok(env.suggest(ids, track_id=track, clock_offset_s=IST))
    assert got["suggestion"] == {"lat": pytest.approx(12.0), "lon": pytest.approx(77.0), "source": "gnss"}
    assert got["clock_offset_s"] == IST and got["used"] == {"photo_gps": 0, "track": 1}


def test_time_without_a_zone_is_not_matched_without_an_offset(env):
    photo = env.photo(taken=NOON)
    got = _ok(env.suggest([photo], track_id=env.track((12.0, 77.0, "2026-05-01T12:00:00Z"))))
    assert got["suggestion"] is None and got["clock_offset_s"] is None
    assert got["not_used"] == [{"photo_id": photo, "reason": "no_clock_offset"}]
    assert got["reason"]


def test_capture_time_is_used_not_the_file_modified_time(env):
    photo = env.photo(taken=NOON, modified="2026:05:01 15:00:00")
    track = env.track((12.0, 77.0, "2026-05-01T12:00:00Z"), (13.0, 78.0, "2026-05-01T15:00:00Z"))
    assert _ok(env.suggest([photo], track_id=track, clock_offset_s=0))["suggestion"]["lat"] == pytest.approx(12.0)
    edited = env.photo(modified=NOON)
    got = _ok(env.suggest([edited], track_id=track, clock_offset_s=0))
    assert got["not_used"] == [{"photo_id": edited, "reason": "no_capture_time"}]


def test_photo_too_far_in_time_is_not_matched(env):
    near, far = env.photo(taken="2026:05:01 12:00:30"), env.photo(taken="2026:05:01 12:00:31")
    track = env.track((12.0, 77.0, "2026-05-01T12:00:00Z"))
    got = _ok(env.suggest([near, far], track_id=track, clock_offset_s=0))
    assert got["limits"] == {"max_time_gap_s": 30, "max_spread_m": 100}
    assert got["used"]["track"] == 1
    assert got["not_used"] == [{"photo_id": far, "reason": "no_track_point_within_time_limit"}]


def test_photos_far_apart_give_no_position(env):
    got = _ok(env.suggest([env.photo(lat=10.0, lon=20.0), env.photo(lat=10.01, lon=20.0)]))
    assert got["suggestion"] is None and got["reason"] == "these photos are not in one place"
    assert got["spread_m"] > 1000 and got["accuracy_m"] is None


@pytest.mark.parametrize("a, b, lat, abs_lon", [
    ((0.0, 179.9999), (0.0, -179.9999), 0.0, 180.0),
    ((89.9999, 0.0), (89.9999, 180.0), 90.0, None),
])
def test_longitude_180_and_poles(env, a, b, lat, abs_lon):
    got = _ok(env.suggest([env.photo(lat=a[0], lon=a[1]), env.photo(lat=b[0], lon=b[1])]))
    assert got["spread_m"] == pytest.approx(22.2, abs=0.2)
    assert got["suggestion"]["lat"] == pytest.approx(lat, abs=1e-6)
    if abs_lon:
        assert abs(got["suggestion"]["lon"]) == pytest.approx(abs_lon, abs=1e-6)


def test_no_photos_one_photo_and_equal_photos(env):
    none = _ok(env.suggest([]))
    assert none["suggestion"] is None and none["reason"] == "no photos were given" and none["spread_m"] is None
    one = _ok(env.suggest([env.photo(lat=-33.0, lon=-70.0)]))
    assert one["suggestion"]["lat"] == pytest.approx(-33.0) and one["suggestion"]["lon"] == pytest.approx(-70.0)
    assert one["spread_m"] is None and one["accuracy_m"] is None
    same = _ok(env.suggest([env.photo(lat=5.0, lon=6.0), env.photo(lat=5.0, lon=6.0)]))
    assert same["spread_m"] == 0.0 and same["suggestion"]["lat"] == pytest.approx(5.0)


def test_accuracy_only_when_the_one_file_states_it(env):
    assert _ok(env.suggest([env.photo(lat=5.0, lon=6.0, h_error=4.5)]))["accuracy_m"] == 4.5


def test_bad_input(env):
    photo, track = env.photo(lat=5.0, lon=6.0), env.track((12.0, 77.0, "2026-05-01T12:00:00Z"))
    assert env.suggest([track]).status_code == 422
    assert env.suggest([photo], track_id=photo).status_code == 422
    assert env.suggest(["ev_nope"]).status_code == 404
    assert env.suggest([photo], track_id=env.upload("bad.gpx", b"<gpx><trk>")).status_code == 422
    assert env.suggest([photo], clock_offset_s=1e12).status_code == 422
    assert env.suggest([photo] * 501).status_code == 422


def test_another_teams_site_photos_and_track_are_not_read(env):
    mine = env.photo(lat=5.0, lon=6.0)
    theirs = env.photo(who="tenant-b", lat=7.0, lon=8.0)
    their_track = env.track((12.0, 77.0, "2026-05-01T12:00:00Z"), who="tenant-b")
    for r, message in ((env.suggest([mine], who="tenant-b"), "Site not found"),
                       (env.suggest([mine, theirs]), "Evidence not found"),
                       (env.suggest([mine], track_id=their_track), "Evidence not found")):
        assert r.status_code == 404 and message in r.text, r.text
