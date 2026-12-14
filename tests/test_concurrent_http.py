"""HTTP-level concurrency test for commit_version - uses asyncio directly."""
from __future__ import annotations

import asyncio
import importlib
from pathlib import Path

import pytest
import pytest_asyncio

pytest.importorskip("fastapi")
pytestmark = pytest.mark.asyncio
pytest.importorskip("sqlalchemy")
pytest.importorskip("aiosqlite")
from httpx import ASGITransport, AsyncClient

from provenance import Provenance
from world_ir import Entity, EntityType
from world_ir.world_v1 import WorldIR


@pytest.fixture()
async def async_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Per-test file-backed database: a real SQLite file (not :memory:) so the
    # two concurrent correction requests write through separate connections,
    # exactly as two HTTP workers would.
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}")
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("WORLDSTORE_ROOT", str(tmp_path / "ws"))
    import apps.api.db as db_mod

    importlib.reload(db_mod)
    import apps.api.main as main_mod

    importlib.reload(main_mod)
    import apps.api.worldstore_service as ws

    ws._stores.clear()

    # ASGITransport runs no lifespan, so the app's startup init_db() never
    # fires: create the schema explicitly on this per-test engine, or every
    # table lookup fails with "no such table". WAL + a generous busy_timeout
    # make the two concurrent writers serialize on the CAS UPDATE (the loser
    # then sees rowcount 0 -> 409) instead of dying on SQLITE_BUSY.
    from sqlalchemy import event

    engine = db_mod.get_engine()

    @event.listens_for(engine.sync_engine, "connect")
    def _wal(dbapi_conn, _record):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA busy_timeout=15000")
        cur.close()

    await db_mod.init_db()

    transport = ASGITransport(app=main_mod.app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
    await db_mod.dispose_db()


async def _seed_world(async_client):
    wid = (await async_client.post("/api/worlds", json={"name": "Conc world"})).json()["id"]
    sid = (await async_client.post("/api/sessions", json={"name": "Session"})).json()["id"]
    await async_client.post(
        f"/api/uploads?session_id={sid}",
        files={"file": ("a.jpg", b"\xff\xd8\xff\xe0abc", "image/jpeg")},
    )

    wir = WorldIR(id=wid)
    wir.entities["wall-1"] = Entity(id="wall-1", type=EntityType.WALL, name="wall", provenance=Provenance.INFERRED, confidence=0.3)

    from apps.api import worldstore_service as svc
    import apps.api.db as db_mod

    async with db_mod.get_sessionmaker()() as db:
        await svc.commit_version(db, world_id=wid, world=wir, parent=None, source_session_ids=["s1"])

    return wid, sid


async def _head(async_client, wid):
    return (await async_client.get(f"/api/worlds/{wid}")).json()["current_version_id"]


async def _reclassify(async_client, wid, entity_id, new_class, parent_version_id):
    return await async_client.post(
        f"/api/worlds/{wid}/corrections/reclassify",
        json={"entity_id": entity_id, "new_class": new_class, "note": "", "parent_version_id": parent_version_id},
    )


@pytest.mark.asyncio
async def test_concurrent_corrections_http(async_client):
    """Two concurrent corrections on the same world: first succeeds, second gets 409."""
    wid, sid = await _seed_world(async_client)
    parent = await _head(async_client, wid)

    classes = ["door", "window"]
    results = await asyncio.gather(*(
        _reclassify(async_client, wid, "wall-1", cls, parent) for cls in classes
    ))

    statuses = sorted([r.status_code for r in results])
    assert statuses == [200, 409], f"Expected [200, 409], got {statuses}: {[r.text for r in results]}"
    winner_class = next(c for c, r in zip(classes, results) if r.status_code == 200)

    # HEAD must have advanced exactly once, and the persisted HEAD content is
    # exactly the winner's correction -- the loser's write is nowhere in it.
    head = await _head(async_client, wid)
    assert head != parent, "HEAD should have advanced"
    versions = (await async_client.get(f"/api/worlds/{wid}/versions")).json()
    items = versions["items"] if isinstance(versions, dict) else versions
    assert len(items) == 2, f"Expected 2 versions, got {len(items)}: {versions}"
    wir = (await async_client.get(f"/api/worlds/{wid}/worldir")).json()
    entity_class = (wir["entities"]["wall-1"].get("custom_properties") or {}).get("entity_class")
    assert entity_class == winner_class, f"HEAD entity_class={entity_class!r}, winner={winner_class!r}"