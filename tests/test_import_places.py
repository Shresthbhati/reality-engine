"""PL02: importing borders (docs/BUILD_SPEC.md section 16). No test here touches the network.

The card names this file test_import_boundaries.py; that name already belongs to the layer-boundary test.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("alembic")
pytest.importorskip("aiosqlite")
import httpx
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from shapely.geometry import box, mapping
from sqlalchemy import event
from sqlalchemy.engine import Engine
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api import db as apidb
from geo import boundaries
from scripts.import_boundaries import main

INI = Path(__file__).resolve().parents[1] / "apps" / "api" / "alembic.ini"
TABLES = {"boundary_sources", "places", "place_relations"}
HOST = "https://www.geoboundaries.org"


def _feature(own_id, shape, name=None):
    geometry = shape if isinstance(shape, dict) else mapping(shape)
    return {"type": "Feature", "geometry": geometry,
            "properties": {"shapeID": own_id, "shapeName": name or own_id}}


STATES = [_feature("S1", box(77.0, 28.0, 79.0, 30.0), "Test State")]
DISTRICTS = [_feature("D1", box(77.0, 28.0, 78.0, 29.0)), _feature("D2", box(78.0, 28.0, 79.0, 29.0))]


class _Broken(httpx.SyncByteStream):
    def __iter__(self):
        yield b'{"type": "FeatureCollection", "features": ['
        raise httpx.ReadError("connection lost")


class Fake:
    """geoBoundaries in memory: replies per level, every request recorded."""

    def __init__(self, features=None, **meta):
        self.features = {1: STATES, 2: DISTRICTS, **(features or {})}
        self.meta = {"boundaryLicense": "Open Data Commons Open Database License 1.0",
                     "boundarySource": "Test Survey", "boundaryYearRepresented": "2021", **meta}
        self.broken: set[int] = set()
        self.override = {}  # url -> httpx.Response factory
        self.requests: list[str] = []
        self.client = httpx.Client(transport=httpx.MockTransport(self.handle))

    def handle(self, request):
        url = str(request.url)
        self.requests.append(url)
        if url in self.override:
            return self.override[url]()
        level = int(url.split("ADM")[1][0])
        if "/api/" in url:
            reply = {"boundaryISO": "IND", "boundaryType": f"ADM{level}",
                     "gjDownloadURL": f"{HOST}/data/IND-ADM{level}.geojson", **self.meta}
            return httpx.Response(200, json={k: v for k, v in reply.items() if v is not None})
        body = json.dumps({"type": "FeatureCollection", "features": self.features[level]}).encode()
        if request.method == "HEAD":
            return httpx.Response(200, headers={"content-length": str(len(body))})
        if level in self.broken:
            return httpx.Response(200, stream=_Broken())
        return httpx.Response(200, content=body)


@pytest.fixture
def env(tmp_path, monkeypatch):
    database = tmp_path / "app.db"
    root = tmp_path / "ws"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{database.as_posix()}")
    monkeypatch.setenv("WORLDSTORE_ROOT", str(root))
    asyncio.run(apidb.dispose_db())
    yield database, root
    asyncio.run(apidb.dispose_db())


def _run(fake, *extra, levels="1,2"):
    return main(["--country", "IND", "--levels", levels, *extra], client=fake.client)


def _rows(database, sql):
    con = sqlite3.connect(database)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def _snapshot(database, root):
    rows = [_rows(database, f"SELECT * FROM {table} ORDER BY 1, 2") for table in sorted(TABLES)]
    for table in rows:  # retrieved_at is when we asked, so it moves on every run
        table[:] = [tuple(v for v in row if not str(v).endswith("+00:00")) for row in table]
    files = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*.geojson")}
    return rows, files


def test_without_yes_prints_and_writes_nothing(env, capsys):
    database, root = env
    fake = Fake()
    assert _run(fake) == 0
    out = capsys.readouterr().out
    for expected in ("Test Survey", "Open Data Commons", "2021", "MB", "--yes"):
        assert expected in out
    assert not database.exists() and not root.exists()


def test_import_writes_places_relations_and_shapes(env):
    database, root = env
    assert _run(Fake(), "--yes") == 0
    assert _rows(database, "SELECT id, level, country, name, min_lat, max_lat, min_lon, max_lon FROM places "
                 "WHERE level = 1") == [
        ("geoboundaries-IND-ADM1:S1", 1, "IND", "Test State", 28.0, 30.0, 77.0, 79.0)]
    assert _rows(database, "SELECT child_id, parent_id, kind, source_id FROM place_relations ORDER BY 1, 2") == [
        ("geoboundaries-IND-ADM2:D1", "geoboundaries-IND-ADM1:S1", "within", "geoboundaries-IND-ADM2"),
        ("geoboundaries-IND-ADM2:D2", "geoboundaries-IND-ADM1:S1", "within", "geoboundaries-IND-ADM2")]
    assert _rows(database, "SELECT licence, year, attribution FROM boundary_sources WHERE id = "
                 "'geoboundaries-IND-ADM2'") == [
        ("Open Data Commons Open Database License 1.0", 2021, "Test Survey, via geoBoundaries")]
    for (path,) in _rows(database, "SELECT geometry_path FROM places"):
        assert path.startswith("boundaries/geoboundaries-IND-ADM")
        assert boundaries.load_shape(root, path).area > 0


def test_running_twice_makes_no_duplicates(env):
    database, root = env
    assert _run(Fake(), "--yes") == 0
    before = _snapshot(database, root)
    assert _run(Fake(), "--yes") == 0
    after = _snapshot(database, root)
    assert after == before
    assert [len(t) for t in after[0]] == [2, 2, 3]


def test_new_data_replaces_old_and_removes_its_files(env):
    database, root = env
    assert _run(Fake(), "--yes") == 0
    assert _run(Fake({2: DISTRICTS[:1]}), "--yes", levels="2") == 0
    assert _rows(database, "SELECT id FROM places WHERE level = 2") == [("geoboundaries-IND-ADM2:D1",)]
    assert len(_rows(database, "SELECT * FROM place_relations")) == 1
    assert len(list((root / "boundaries" / "geoboundaries-IND-ADM2").iterdir())) == 1
    assert len(list(root.rglob("*.geojson"))) == 2


def test_reimporting_the_parent_level_keeps_the_relations(env):
    database, _ = env
    assert _run(Fake(), "--yes") == 0
    assert _run(Fake(), "--yes", levels="1") == 0
    assert len(_rows(database, "SELECT * FROM place_relations")) == 2


def test_no_licence_is_refused(env, capsys):
    database, root = env
    for licence in (None, "  "):
        assert _run(Fake(boundaryLicense=licence), "--yes") == 1
        assert "licence" in capsys.readouterr().err
    assert not database.exists() and not root.exists()


def test_unknown_year_stays_none(env):
    database, _ = env
    assert _run(Fake(boundaryYearRepresented="unknown"), "--yes") == 0
    assert _rows(database, "SELECT DISTINCT year FROM boundary_sources") == [(None,)]


def test_invalid_polygon_is_repaired_and_counted(env, capsys):
    database, root = env
    bowtie = {"type": "Polygon", "coordinates": [[[77, 28], [78, 29], [78, 28], [77, 29], [77, 28]]]}
    empty = {"type": "Polygon", "coordinates": []}
    assert _run(Fake({2: [_feature("D1", bowtie), _feature("D9", empty)]}), "--yes") == 0
    out = capsys.readouterr().out
    assert "repaired 1" in out and "skipped 1" in out
    ((path,),) = _rows(database, "SELECT geometry_path FROM places WHERE level = 2")
    assert boundaries.load_shape(root, path).is_valid


@pytest.mark.parametrize("breakage", ["download", "bad_feature", "empty", "commit"])
def test_a_failure_leaves_the_old_data_in_place(env, monkeypatch, breakage):
    database, root = env
    assert _run(Fake(), "--yes") == 0
    rows, files = _snapshot(database, root)
    changed = [_feature("NEW", box(77.0, 28.0, 77.5, 28.5))]
    fake = Fake({1: changed, 2: changed})
    if breakage == "download":
        fake.broken = {2}
    elif breakage == "bad_feature":
        fake.features[2] = changed + changed  # the same id twice
    elif breakage == "empty":
        fake.features[2] = []
    else:
        async def refuse(self):
            raise RuntimeError("database gone")

        monkeypatch.setattr(AsyncSession, "commit", refuse)
    assert _run(fake, "--yes") == 1
    after_rows, after_files = _snapshot(database, root)
    assert after_rows == rows
    assert {k: after_files[k] for k in files} == files  # a failed commit may leave unreferenced files
    assert not list(root.rglob("*.tmp*"))


def test_redirects_are_followed_only_to_allowed_hosts():
    target = "https://media.githubusercontent.com/media/x/IND-ADM2.geojson"
    fake = Fake()
    fake.override[f"{HOST}/a"] = lambda: httpx.Response(302, headers={"location": "https://github.com/b"})
    fake.override["https://github.com/b"] = lambda: httpx.Response(302, headers={"location": target})
    fake.override[target] = lambda: httpx.Response(200, content=b"ok")
    assert boundaries.fetch(fake.client, f"{HOST}/a") == b"ok"


@pytest.mark.parametrize("bad", [
    "http://github.com/x", "https://github.com.evil.example/x", "https://evilgithub.com/x",
    "https://evil.example/www.geoboundaries.org", "https://www.geoboundaries.org@evil.example/x",
    "https://user:pw@github.com/x", "https://github.com:8443/x", "//evil.example/x", "file:///etc/passwd",
])
def test_a_disallowed_hop_is_refused_before_it_is_requested(bad):
    fake = Fake()
    fake.override[f"{HOST}/a"] = lambda: httpx.Response(302, headers={"location": bad})
    with pytest.raises(boundaries.BoundaryError):
        boundaries.fetch(fake.client, f"{HOST}/a")
    assert fake.requests == [f"{HOST}/a"]


def test_redirect_loops_end():
    fake = Fake()
    fake.override[f"{HOST}/a"] = lambda: httpx.Response(302, headers={"location": f"{HOST}/a"})
    with pytest.raises(boundaries.BoundaryError, match="redirect"):
        boundaries.fetch(fake.client, f"{HOST}/a")


class _Endless(httpx.SyncByteStream):
    sent = 0

    def __iter__(self):
        while self.sent < 1000:  # "endless" next to the limit, bounded so a regression fails instead of filling memory
            self.sent += 10
            yield b"x" * 10


def test_size_limit_is_enforced_while_streaming():
    assert boundaries.MAX_BYTES == 500 * 1024 * 1024
    stream = _Endless()
    fake = Fake()
    fake.override[f"{HOST}/a"] = lambda: httpx.Response(200, stream=stream)
    with pytest.raises(boundaries.BoundaryError, match="limit"):
        boundaries.fetch(fake.client, f"{HOST}/a", limit=100)
    assert stream.sent <= 120


@pytest.mark.parametrize("args", [
    ["--country", "../x", "--levels", "1"], ["--country", "ind", "--levels", "1"],
    ["--country", "IND", "--levels", "6"], ["--country", "IND", "--levels", "1/../.."],
])
def test_bad_country_or_level_never_reaches_a_url(env, args):
    fake = Fake()
    with pytest.raises(SystemExit):
        main([*args, "--yes"], client=fake.client)
    assert fake.requests == []


def test_migration_0010_up_and_down(tmp_path):
    database = tmp_path / "m.db"
    cfg = Config(str(INI))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{database.as_posix()}")
    assert ScriptDirectory.from_config(cfg).get_revision("0010").down_revision == "0009"

    def tables():
        return {r[0] for r in _rows(database, "SELECT name FROM sqlite_master WHERE type = 'table'")}

    command.upgrade(cfg, "head")  # empty database
    assert TABLES <= tables()
    command.downgrade(cfg, "0009")
    assert not TABLES & tables() and "world_edit_state" in tables()

    con = sqlite3.connect(database)  # a database with data in it
    con.execute("INSERT INTO worlds (id, name, status, created_at, updated_at) VALUES "
                "('wld_1', 'Old house', 'active', '2026-01-01', '2026-01-02')")
    con.commit()
    con.close()
    command.upgrade(cfg, "head")
    assert TABLES <= tables()
    assert _rows(database, "SELECT id, name FROM worlds") == [("wld_1", "Old house")]
    indexes = {r[0] for r in _rows(database, "SELECT name FROM sqlite_master WHERE type = 'index'")}
    assert "ix_places_bbox" in indexes


@pytest.mark.parametrize("folder_left", ["as_written", "incomplete"])
def test_reimporting_identical_data_does_not_trust_the_folder(env, folder_left):
    database, root = env
    assert _run(Fake(), "--yes") == 0
    good = _snapshot(database, root)
    first, second = sorted((root / "boundaries" / "geoboundaries-IND-ADM2").rglob("*.geojson"))
    (first.parent.parent / "0123456789abcdef").mkdir()  # an old version whose cleanup was interrupted
    if folder_left == "incomplete":
        first.unlink()
        second.write_text('{"type": "Polygon", "coordi', encoding="utf-8")
    assert _run(Fake(), "--yes") == 0
    assert _snapshot(database, root) == good
    assert [p.name for p in first.parent.parent.iterdir()] == [first.parent.name]


def test_replaced_places_leave_no_relation_behind(env):
    """Foreign keys on, as on Postgres: SQLite ignores them unless asked, so nothing here may rely on them."""

    def enforce(connection, _record):
        connection.cursor().execute("PRAGMA foreign_keys=ON")

    database, _ = env
    assert _run(Fake(), "--yes") == 0
    con = sqlite3.connect(database)  # another source, another country, related to places about to be replaced
    con.execute("INSERT INTO boundary_sources VALUES ('local', 'l', 'u', 'l', 'a', NULL, 't')")
    con.execute("INSERT INTO places VALUES ('local:x', 'x', 'informal', NULL, 'NPL', 'local', NULL, NULL, "
                "0, 1, 0, 1, 'boundaries/local/x.geojson')")
    con.execute("INSERT INTO place_relations VALUES ('local:x', 'geoboundaries-IND-ADM1:S1', 'overlaps', 0.5, 'local')")
    con.execute("INSERT INTO place_relations VALUES ('geoboundaries-IND-ADM2:D1', 'local:x', 'overlaps', 0.5, 'local')")
    con.commit()
    con.close()
    event.listen(Engine, "connect", enforce)
    try:
        assert _run(Fake({1: [_feature("S2", box(77.0, 28.0, 79.0, 30.0))]}), "--yes", levels="1") == 0
    finally:
        event.remove(Engine, "connect", enforce)
    assert _rows(database, "SELECT child_id, parent_id FROM place_relations ORDER BY 1, 2") == [
        ("geoboundaries-IND-ADM2:D1", "geoboundaries-IND-ADM1:S2"),
        ("geoboundaries-IND-ADM2:D1", "local:x"),
        ("geoboundaries-IND-ADM2:D2", "geoboundaries-IND-ADM1:S2")]
    assert _rows(database, "PRAGMA foreign_key_check") == []


def test_the_network_client_ignores_proxies_and_never_redirects_by_itself(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://evil.example:3128")
    client = boundaries.http_client()
    assert not client.trust_env and not client.follow_redirects and not client._mounts
    fake = Fake()
    fake.override[f"{HOST}/a"] = lambda: httpx.Response(302, headers={"location": "https://evil.example/x"})
    fake.client.follow_redirects = True
    with pytest.raises(boundaries.BoundaryError, match="refused"):
        boundaries.fetch(fake.client, f"{HOST}/a")
    assert fake.requests == [f"{HOST}/a"]


def _download(level, tag):
    fake = Fake({level: [_feature(tag, box(77.0, 28.0, 79.0, 30.0))]})
    what = boundaries.describe(fake.client, "IND", level)
    return [(what, boundaries.fetch(fake.client, what.source.url))]


def test_a_second_import_is_refused_until_the_first_has_cleaned_up(env, monkeypatch):
    """B starts between A's commit and A's clean-up: without a lock A removes the folder B then points at."""
    database, root = env
    assert _run(Fake(), "--yes") == 0
    real = AsyncSession.commit
    refused = []

    async def one(tag):
        async with apidb.get_sessionmaker()() as session:
            await boundaries.import_levels(session, root, _download(1, tag))

    async def commit(session):
        await real(session)
        monkeypatch.setattr(AsyncSession, "commit", real)
        try:
            await one("B")
        except boundaries.BoundaryError as exc:
            refused.append(str(exc))

    async def go():
        await apidb.init_db()
        monkeypatch.setattr(AsyncSession, "commit", commit)
        await one("A")
        await apidb.dispose_db()

    asyncio.run(go())
    assert refused and "another import is running" in refused[0]
    for (path,) in _rows(database, "SELECT geometry_path FROM places"):
        assert (root / path).is_file()


_HOLD = """
import os, sys
from geo import boundaries
with boundaries.import_lock(sys.argv[1]):
    print("held", flush=True)
    sys.stdin.readline()
    os._exit(9)
"""


def test_the_lock_stops_another_process_and_dies_with_it(env, capsys):
    database, root = env
    holder = subprocess.Popen([sys.executable, "-c", _HOLD, str(root)], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True, cwd=INI.parents[2])
    try:
        assert holder.stdout.readline() == "held\n"
        fake = Fake()
        assert _run(fake, "--yes") == 1
        assert "another import is running" in capsys.readouterr().err
        assert not database.exists() and len(fake.requests) == 4  # metadata and sizes, no download
    finally:
        holder.communicate("die\n", timeout=60)
    assert _run(Fake(), "--yes") == 0  # the holder was killed without releasing


def test_a_failure_after_the_deletes_rolls_them_back(env, monkeypatch):
    database, root = env
    assert _run(Fake(), "--yes") == 0
    rows, _ = _snapshot(database, root)

    async def refuse(*args):
        raise RuntimeError("disk full")

    monkeypatch.setattr(boundaries, "_relate", refuse)  # after every delete and insert, before the commit
    assert _run(Fake({1: [_feature("NEW", box(77.0, 28.0, 79.0, 30.0))]}), "--yes") == 1
    assert _snapshot(database, root)[0] == rows


@pytest.mark.parametrize("sent, year", [(2021, 2021), ("2021", 2021), ("2021.0", None), (21, None), (True, None),
                                        ([2021], None), (None, None)])
def test_year_as_number_or_text(env, capsys, sent, year):
    fake = Fake(boundaryYearRepresented=sent)
    assert boundaries.describe(fake.client, "IND", 1).source.year == year
    assert _run(fake, levels="1") == 0
    out = capsys.readouterr().out
    assert f"year:    {year or 'unknown'}" in out
    assert (f"the reply said {sent!r}, not a year" in out) == (year is None and sent is not None)


@pytest.mark.parametrize("shape_id", [None, 0, 7, {"a": 1}, ["x"]])
def test_a_shape_id_that_is_not_text_is_refused(env, shape_id):
    database, _ = env
    bad = _feature("D1", box(77.0, 28.0, 78.0, 29.0))
    bad["properties"]["shapeID"] = shape_id
    assert _run(Fake({2: [DISTRICTS[1], bad]}), "--yes") == 1
    assert _rows(database, "SELECT * FROM places") == []


@pytest.mark.parametrize("name", [None, 5, {"en": "x"}, ["x"]])
def test_a_name_that_is_not_text_is_skipped_and_counted(env, capsys, name):
    database, _ = env
    bad = _feature("D1", box(77.0, 28.0, 78.0, 29.0))
    bad["properties"]["shapeName"] = name
    assert _run(Fake({2: [DISTRICTS[1], bad]}), "--yes") == 0
    assert "skipped 1" in capsys.readouterr().out
    assert _rows(database, "SELECT name FROM places WHERE level = 2") == [("D2",)]


@pytest.mark.parametrize("location", [
    "https://g\u0456thub.com/x", "https://g\u0456thub.com/x".encode(), b"https://xn--a/x",
])
def test_a_non_ascii_redirect_host_is_a_boundary_error(location):
    fake = Fake()
    header = [(b"location", location)] if isinstance(location, bytes) else {"location": location}
    fake.override[f"{HOST}/a"] = lambda: httpx.Response(302, headers=header)
    with pytest.raises(boundaries.BoundaryError):
        boundaries.fetch(fake.client, f"{HOST}/a")
