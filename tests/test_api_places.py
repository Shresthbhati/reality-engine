"""PL04: the place API (docs/BUILD_SPEC.md section 16). Two square districts inside one state; no network."""

from __future__ import annotations

import importlib
import json
import shutil
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("aiosqlite")
pytest.importorskip("greenlet")
from fastapi.testclient import TestClient
from shapely.geometry import Point, box, mapping, shape
from sqlalchemy import update

from apps.api.auth import Role, issue_scoped_token
from geo import boundaries
from world_ir.places import BoundarySource

SECRET = "places-test-secret"
ADM1 = "geoboundaries-IND-ADM1"
ADM2 = "geoboundaries-IND-ADM2"
STATE, D1, D2 = f"{ADM1}:S1", f"{ADM2}:D1", f"{ADM2}:D2"
IN_D1 = (28.5, 77.5)  # lat, lon


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}")
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("WORLDSTORE_ROOT", str(tmp_path / "ws"))
    import apps.api.db as db_mod
    importlib.reload(db_mod)
    import apps.api.main as main_mod
    importlib.reload(main_mod)
    with TestClient(main_mod.app) as c:
        yield SimpleNamespace(c=c, db=db_mod, root=tmp_path / "ws", app=main_mod.app)


def _import(env, level, features, year=2021, retrieved="2026-12-23T00:00:00+00:00"):
    source = BoundarySource(f"geoboundaries-IND-ADM{level}", f"test ADM{level}", "https://example.test/x", "ODbL 1.0",
                            "Test Survey, via geoBoundaries", year, retrieved)
    data = json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": mapping(geom), "properties": {"shapeID": own, "shapeName": own}}
        for own, geom in features]}).encode()

    async def run():
        async with env.db.get_sessionmaker()() as session:
            await boundaries.import_levels(session, env.root, [(boundaries.Level("IND", level, source), data)])

    env.c.portal.call(run)


def _borders(env):
    _import(env, 1, [("S1", box(77.0, 28.0, 79.0, 29.0))], year=None)
    _import(env, 2, [("D1", box(77.0, 28.0, 78.0, 29.0)), ("D2", box(78.0, 28.0, 79.0, 29.0))])


def _world(env, name, position=IN_D1, headers=None) -> str:
    body = {"name": name}
    if position:
        body |= {"latitude": position[0], "longitude": position[1]}
    r = env.c.post("/api/worlds", json=body, headers=headers)
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _resolve(env, **params):
    return env.c.get("/api/places/resolve", params={"lat": IN_D1[0], "lon": IN_D1[1], **params})


def _assert_attributed(source, year=2021):
    assert source["licence"] == "ODbL 1.0" and source["attribution"] == "Test Survey, via geoBoundaries"
    assert "year" in source and source["year"] == year


# -- resolve -----------------------------------------------------------------


def test_resolve_is_not_read_as_a_place_id(env):
    paths = list(env.app.openapi()["paths"])
    assert paths.index("/api/places/resolve") < paths.index("/api/places/{place_id}")
    assert _resolve(env).status_code == 200


def test_resolve_inside_with_source_licence_year_and_attribution(env):
    _borders(env)
    body = _resolve(env, accuracy_m=10).json()
    district, state = body["matches"]  # smallest area first
    assert (district["level"], district["status"], district["place"]["id"]) == (2, "inside", D1)
    assert district["level_name"] == "District"
    _assert_attributed(district["place"]["source"])
    assert state["place"]["id"] == STATE
    _assert_attributed(state["place"]["source"], year=None)
    assert {s["id"] for s in body["sources"]} == {ADM1, ADM2}


def test_resolve_without_accuracy_stays_uncertain(env):
    _borders(env)
    district = _resolve(env).json()["matches"][0]
    assert (district["status"], district["place"], district["reason"]) == ("uncertain", None, "position accuracy unknown")
    assert [p["id"] for p in district["candidates"]] == [D1]
    _assert_attributed(district["candidates"][0]["source"])


def test_resolve_near_border_stays_uncertain_with_candidates(env):
    from pyproj import Geod

    _borders(env)
    lon, lat, _ = Geod(ellps="WGS84").fwd(78.0, 28.5, 270, 5)
    district = env.c.get("/api/places/resolve", params={"lat": lat, "lon": lon, "accuracy_m": 10}).json()["matches"][0]
    assert (district["status"], district["place"], district["reason"]) == (
        "uncertain", None, "within position accuracy of a border",
    )
    assert [p["id"] for p in district["candidates"]] == [D1, D2]
    assert district["distance_to_border_m"] == pytest.approx(5, abs=0.5)
    for candidate in district["candidates"]:
        _assert_attributed(candidate["source"])


def test_resolve_with_nothing_imported_says_so(env):
    body = _resolve(env, accuracy_m=10).json()
    assert body == {"matches": [], "sources": [], "reason": "no boundary data imported"}


@pytest.mark.parametrize("params", [
    {"lat": 91}, {"lat": "nan"}, {"lon": "inf"}, {"lon": 181},
    {"accuracy_m": -1}, {"accuracy_m": "nan"}, {"accuracy_m": "inf"},
])
def test_resolve_refuses_impossible_positions(env, params):
    assert _resolve(env, **params).status_code == 422


def test_unknown_ids_are_404(env):
    for path in ("/api/places/nope", "/api/places/nope/children", "/api/places/nope/geometry",
                 "/api/places/nope/worlds", "/api/worlds/nope/place"):
        r = env.c.get(path)
        assert r.status_code == 404 and r.json()["detail"] != "Not Found", path


# -- one place ---------------------------------------------------------------


def test_place_with_parents(env):
    _borders(env)
    body = env.c.get(f"/api/places/{D1}").json()
    assert body["place"]["name"] == "D1"
    [parent] = body["parents"]
    assert (parent["id"], parent["kind"]) == (STATE, "within")
    _assert_attributed(body["place"]["source"])
    _assert_attributed(parent["source"], year=None)


def test_children_pages_are_stable(env):
    _borders(env)
    first = env.c.get(f"/api/places/{STATE}/children", params={"limit": 1}).json()
    assert first["total"] == 2 and [c["id"] for c in first["children"]] == [D1]
    _assert_attributed(first["children"][0]["source"])
    second = env.c.get(f"/api/places/{STATE}/children", params={"limit": 1, "cursor": first["next_cursor"]}).json()
    assert [c["id"] for c in second["children"]] == [D2] and second["next_cursor"] is None
    other = env.c.get(f"/api/places/{D1}/children", params={"cursor": first["next_cursor"]})
    assert other.status_code == 422  # a cursor belongs to the list that made it


@pytest.mark.parametrize("cursor", ["garbage", "", "e30", "WyJjaGlsZHJlbiJd", "é"])
def test_bad_cursor_is_422(env, cursor):
    _borders(env)
    for tail in ("children", "worlds"):
        assert env.c.get(f"/api/places/{STATE}/{tail}", params={"cursor": cursor}).status_code == 422


@pytest.mark.parametrize("limit", [0, 201])
def test_page_size_is_bounded(env, limit):
    _borders(env)
    assert env.c.get(f"/api/places/{STATE}/children", params={"limit": limit}).status_code == 422


# -- geometry ----------------------------------------------------------------


def test_geometry_simplified_in_metres_and_still_valid(env):
    wiggly = box(77.0, 28.0, 78.0, 29.0).union(Point(78.0, 28.5).buffer(0.001))  # a bump of about 100 m
    _import(env, 2, [("D1", wiggly)])
    exact = env.c.get(f"/api/places/{D1}/geometry").json()
    rough = env.c.get(f"/api/places/{D1}/geometry", params={"tolerance_m": 500}).json()
    assert exact["type"] == "Feature"
    _assert_attributed(exact["properties"]["source"])
    a, b = shape(exact["geometry"]), shape(rough["geometry"])
    assert b.is_valid and not b.is_empty
    assert len(b.exterior.coords) < len(a.exterior.coords)
    assert b.symmetric_difference(a).area < 0.001


@pytest.mark.parametrize("tolerance", [-1, 100_001, "nan", "inf"])
def test_geometry_tolerance_is_bounded(env, tolerance):
    _borders(env)
    assert env.c.get(f"/api/places/{D1}/geometry", params={"tolerance_m": tolerance}).status_code == 422


def test_missing_shape_file_is_a_clear_error(env):
    _borders(env)
    shutil.rmtree(env.root / "boundaries" / ADM2)
    for path in (f"/api/places/{D1}/geometry", f"/api/places/{STATE}/worlds"):
        r = env.c.get(path)
        assert r.status_code == 503 and "shape file" in r.json()["detail"]
        assert str(env.root) not in r.text
    r = _resolve(env)
    assert r.status_code == 503 and "shape file" in r.json()["detail"]
    assert env.c.get(f"/api/places/{STATE}/geometry").status_code == 200  # its own file is there


def test_path_outside_the_store_is_refused(env):
    _borders(env)
    (env.root.parent / "secret.geojson").write_text(json.dumps(mapping(box(0, 0, 1, 1))), encoding="utf-8")

    async def tamper():
        from apps.api.models import PlaceRow

        async with env.db.get_sessionmaker()() as session:
            await session.execute(update(PlaceRow).where(PlaceRow.id == D1).values(geometry_path="../secret.geojson"))
            await session.commit()

    env.c.portal.call(tamper)
    assert env.c.get(f"/api/places/{D1}/geometry").status_code == 503


def test_shapes_are_read_once_and_again_after_an_import(env, monkeypatch):
    _borders(env)
    reads = []
    real = boundaries.load_shape
    monkeypatch.setattr(boundaries, "load_shape", lambda root, path: reads.append(path) or real(root, path))
    _resolve(env)
    _resolve(env)
    env.c.get(f"/api/places/{D1}/geometry")
    assert len(reads) == 3
    _import(env, 2, [("D1", box(77.0, 28.0, 77.2, 28.2))], retrieved="2026-12-24T00:00:00+00:00")
    reads.clear()
    assert [m["level"] for m in _resolve(env).json()["matches"] if m["status"] != "none"] == [1]
    assert len(reads) == 2


# -- worlds ------------------------------------------------------------------


def test_worlds_in_a_place(env):
    _borders(env)
    here, other = _world(env, "here"), _world(env, "other", (28.5, 78.5))
    _world(env, "nowhere", None)
    body = env.c.get(f"/api/places/{D1}/worlds").json()
    assert body["total"] == 1 and [(w["id"], w["status"]) for w in body["worlds"]] == [(here, "uncertain")]
    _assert_attributed(body["place"]["source"])
    both = env.c.get(f"/api/places/{STATE}/worlds").json()
    assert {w["id"] for w in both["worlds"]} == {here, other}
    assert env.c.delete(f"/api/worlds/{here}").status_code < 300
    assert env.c.get(f"/api/places/{D1}/worlds").json()["total"] == 0


def test_another_teams_world_is_never_listed_counted_or_paged(env, monkeypatch):
    monkeypatch.setenv("REALITY_SIGNING_KEY", SECRET)
    _borders(env)
    a, b = ({"Authorization": f"Bearer {issue_scoped_token(t, 'u-' + t, Role.EDITOR, secret=SECRET)}"}
            for t in ("team-a", "team-b"))
    mine = sorted([_world(env, "a1", headers=a), _world(env, "a2", headers=a)])
    theirs = _world(env, "b1", headers=b)
    seen, cursor = [], None
    while True:
        params = {"limit": 1} | ({"cursor": cursor} if cursor else {})
        page = env.c.get(f"/api/places/{D1}/worlds", params=params, headers=a).json()
        assert page["total"] == 2
        seen += [w["id"] for w in page["worlds"]]
        cursor = page["next_cursor"]
        if not cursor:
            break
    assert seen == mine
    body = env.c.get(f"/api/places/{D1}/worlds", headers=b).json()
    assert body["total"] == 1 and [w["id"] for w in body["worlds"]] == [theirs]
    r = env.c.get(f"/api/worlds/{theirs}/place", headers=a)
    assert r.status_code == 404 and "b1" not in r.json()["detail"]  # not r.text: the random request_id can contain "b1"


def test_world_place(env):
    _borders(env)
    wid = _world(env, "here")
    body = env.c.get(f"/api/worlds/{wid}/place").json()
    assert body["position"] == {"lat": IN_D1[0], "lon": IN_D1[1], "accuracy_m": None, "from": "world"}
    assert body["physical"] == [{"kind": "world", "id": wid, "name": "here"}]
    assert [(m["level"], m["status"]) for m in body["administrative"]] == [(2, "uncertain"), (1, "uncertain")]
    _assert_attributed(body["administrative"][0]["candidates"][0]["source"])
    assert body["reason"] is None


def test_world_without_a_position(env):
    _borders(env)
    body = env.c.get(f"/api/worlds/{_world(env, 'nowhere', None)}/place").json()
    assert body["administrative"] == [] and body["position"] is None
    assert body["reason"] == "not placed on the map"


def test_world_place_with_nothing_imported(env):
    body = env.c.get(f"/api/worlds/{_world(env, 'here')}/place").json()
    assert body["administrative"] == [] and body["reason"] == "no boundary data imported"


# -- a world placed through its site (PL04-ANCHOR) ----------------------------


def _anchored_site(env, world_id, *, anchor=True, accuracy_m=10.0, **placement) -> str:
    site = env.c.post("/api/sites", json={"name": "s"}).json()["id"]
    r = env.c.post(f"/api/sites/{site}/placements", json={"world_id": world_id, "cell_x": 0, "cell_z": 0, **placement})
    assert r.status_code == 201, r.text
    if anchor:
        r = env.c.put(f"/api/sites/{site}/anchor", json={"lat": IN_D1[0], "lon": IN_D1[1], "rotation_deg": 90,
                                                          "accuracy_m": accuracy_m})
        assert r.status_code == 200, r.text
    return site


def test_a_world_takes_its_position_from_its_site_anchor(env):
    _borders(env)
    wid = _world(env, "placed", position=None)
    # grid x = 30 km "east", z = 0; the grid is turned 90 deg clockwise, so that is 30 km SOUTH of the anchor
    site = _anchored_site(env, wid, offset_x_m=30_000 - 25, offset_z_m=-25)
    body = env.c.get(f"/api/worlds/{wid}/place").json()
    pos = body["position"]
    assert (pos["from"], pos["site_id"], pos["accuracy_m"]) == ("site_anchor", site, 10.0)
    assert pos["lon"] == pytest.approx(IN_D1[1], abs=1e-4) and pos["lat"] == pytest.approx(IN_D1[0] - 0.2707, abs=1e-3)
    assert body["administrative"][0]["place"]["id"] == D1 and body["administrative"][0]["status"] == "inside"
    listed = env.c.get(f"/api/places/{D1}/worlds").json()
    assert [(w["id"], w["status"]) for w in listed["worlds"]] == [(wid, "inside")]


def test_the_worlds_own_position_wins(env):
    wid = _world(env, "own")
    _anchored_site(env, wid, offset_x_m=30_000)
    pos = env.c.get(f"/api/worlds/{wid}/place").json()["position"]
    assert (pos["from"], pos["lat"], pos["lon"]) == ("world", *IN_D1)


def test_world_on_site_anchor_without_accuracy_stays_uncertain(env):
    _borders(env)
    wid = _world(env, "placed-no-accuracy", position=None)
    _anchored_site(env, wid, accuracy_m=None)
    body = env.c.get(f"/api/worlds/{wid}/place").json()
    assert body["position"]["from"] == "site_anchor" and body["position"]["accuracy_m"] is None
    district = body["administrative"][0]
    assert (district["status"], district["place"], district["reason"]) == ("uncertain", None, "position accuracy unknown")
    assert [p["id"] for p in district["candidates"]] == [D1]
    _assert_attributed(district["candidates"][0]["source"])


@pytest.mark.parametrize("sites", [["anchored", "anchored"], ["anchored", "bare"], ["bare"], ["cleared"]])
def test_no_guess_without_exactly_one_anchored_site(env, sites):
    _borders(env)
    wid = _world(env, "w", position=None)
    for kind in sites:
        site = _anchored_site(env, wid, anchor=kind != "bare")
        if kind == "cleared":
            assert env.c.delete(f"/api/sites/{site}").status_code == 204
    body = env.c.get(f"/api/worlds/{wid}/place").json()
    assert (body["position"], body["administrative"], body["reason"]) == (None, [], "not placed on the map")
    assert env.c.get(f"/api/places/{D1}/worlds").json()["total"] == 0


def test_resolve_refuses_an_overflowing_accuracy(env):
    assert _resolve(env, accuracy_m="1e999").status_code == 422
