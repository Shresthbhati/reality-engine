"""Direct concurrency test for commit_version - bypasses HTTP layer."""
from __future__ import annotations

import asyncio
import importlib
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
pytest.importorskip("aiosqlite")
from fastapi.testclient import TestClient

from provenance import Provenance
from world_ir import Entity, EntityType
from world_ir.world_v1 import WorldIR


@pytest.fixture()
def db_maker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}")
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("WORLDSTORE_ROOT", str(tmp_path / "ws"))
    import apps.api.db as db_mod

    importlib.reload(db_mod)
    importlib.reload(db_mod)
    asyncio.run(db_mod.init_db())
    yield db_mod.get_sessionmaker
    asyncio.run(db_mod.dispose_db())


@pytest.mark.asyncio
async def test_concurrent_commit_version_second_gets_409(db_maker):
    """Two concurrent commits with same parent: first succeeds, second gets 409."""
    import apps.api.worldstore_service as svc
    import apps.api.models as models

    session_maker = db_maker()

    async with session_maker() as db:
        wid = "w-concurrent-test"
        wir = WorldIR(id=wid)
        wir.entities["wall-1"] = Entity(id="wall-1", type=EntityType.WALL, name="wall", provenance=Provenance.INFERRED, confidence=0.3)
        db.add(models.World(id=wid, owner_id="user-1", team_id="team-1", name="Concurrent Test World", status="active"))
        await db.commit()
        await svc.commit_version(db, world_id=wid, world=wir, parent=None, source_session_ids=["s1"])
        head_row = await db.execute(
            __import__("sqlalchemy").select(models.World).where(models.World.id == wid)
        )
        head_row = head_row.scalar_one()
        parent_vid = head_row.current_version_id

    async def commit_once():
        async with session_maker() as db:
            wir = WorldIR(id="w-concurrent-test")
            wir.entities["wall-1"] = Entity(id="wall-1", type=EntityType.WALL, name="wall-modified", provenance=Provenance.INFERRED, confidence=0.5)
            try:
                await svc.commit_version(db, world_id="w-concurrent-test", world=wir, parent=parent_vid, source_session_ids=["s1"])
                return "success"
            except svc.ConcurrentModificationError:
                return "conflict"
            except Exception as exc:
                return f"other: {type(exc).__name__}: {exc}"

    results = await asyncio.gather(commit_once(), commit_once())
    statuses = sorted(results)
    assert statuses == ["conflict", "success"], f"Expected [conflict, success], got {statuses}"


@pytest.mark.asyncio
async def test_parent_none_chains_onto_existing_head(db_maker):
    """parent=None (the routes_sites/routes_geo/import callers) must claim the
    current HEAD and chain onto it -- not fall through to the first-version
    IS NULL claim, which conflicts on every write once a version exists."""
    import apps.api.models as models
    import apps.api.worldstore_service as svc

    session_maker = db_maker()

    def _w(label):
        wir = WorldIR(id="w-parent-none")
        wir.entities["wall-1"] = Entity(id="wall-1", type=EntityType.WALL, name=label,
                                         provenance=Provenance.INFERRED, confidence=0.3)
        return wir

    async with session_maker() as db:
        db.add(models.World(id="w-parent-none", owner_id="user-1", team_id="team-1",
                            name="Parent None World", status="active"))
        await db.commit()
        v1 = (await svc.commit_version(db, world_id="w-parent-none", world=_w("V1"), parent=None)).id
        v2 = (await svc.commit_version(db, world_id="w-parent-none", world=_w("V2"), parent=None)).id
        row = await db.get(models.WorldVersion, v2)
        head = (await db.get(models.World, "w-parent-none")).current_version_id
    assert row.parent_version_id == v1, "parent=None must chain onto the claimed HEAD"
    assert head == v2


def test_parent_none_concurrent_writers_exactly_one_moves_head(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Deterministic race for parent=None writers (no sleeps: threading events at
    the adoption hook). Writer A pauses at adoption intent -- after it has
    claimed HEAD=v1, before its store write. Writer B (also parent=None) then
    commits onto v1 and moves HEAD. When A resumes, its conditional HEAD move
    must lose: ConcurrentModificationError naming B's HEAD, HEAD stays B's
    content, and A's orphan is quarantined -- exactly one update survives."""
    import threading

    from sqlalchemy import event, select
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}")
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("WORLDSTORE_ROOT", str(tmp_path / "ws"))
    import apps.api.db as db_mod
    import apps.api.models as models
    import apps.api.worldstore_service as ws

    importlib.reload(db_mod)
    ws._stores.clear()
    url = db_mod.database_url()
    wid = "w-parent-none-race"

    def _engine():
        eng = create_async_engine(url, future=True)

        @event.listens_for(eng.sync_engine, "connect")
        def _wal(dbapi_conn, _record):  # WAL: A's open read snapshot must not block B's commit
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA busy_timeout=10000")
            cur.close()

        return eng

    def _w(label):
        wir = WorldIR(id=wid)
        wir.entities["e1"] = Entity(id="e1", type=EntityType.STRUCTURE, name=label,
                                     provenance=Provenance.RECONSTRUCTED, confidence=0.8)
        return wir

    async def _setup():
        eng = _engine()
        try:
            async with eng.begin() as conn:
                await conn.run_sync(db_mod.Base.metadata.create_all)
            maker = async_sessionmaker(eng, expire_on_commit=False)
            async with maker() as db:
                db.add(models.World(id=wid, name="race"))
                await db.commit()
                return (await ws.commit_version(db, world_id=wid, world=_w("V1"), parent=None)).id
        finally:
            await eng.dispose()

    v1 = asyncio.run(_setup())

    paused, release = threading.Event(), threading.Event()
    a_ident: dict[str, int] = {}
    outcome_a: dict = {}
    outcome_b: dict = {}

    def _hook(stage):
        if stage == "intent" and threading.get_ident() == a_ident.get("id") and not paused.is_set():
            paused.set()
            outcome_a["released"] = release.wait(timeout=30)

    def _writer(label, outcome, is_a=False):
        if is_a:
            a_ident["id"] = threading.get_ident()

        async def run():
            eng = _engine()
            try:
                maker = async_sessionmaker(eng, expire_on_commit=False)
                async with maker() as db:
                    outcome["row"] = (await ws.commit_version(
                        db, world_id=wid, world=_w(label), parent=None)).id
            except ws.ConcurrentModificationError as exc:
                outcome["conflict"] = exc
            finally:
                await eng.dispose()

        asyncio.run(run())

    orig_hook = ws._adoption_hook
    ws._adoption_hook = _hook
    try:
        t_a = threading.Thread(target=_writer, args=("A-loser", outcome_a, True), daemon=True)
        t_a.start()
        assert paused.wait(timeout=30), "writer A never reached the adoption intent pause"
        t_b = threading.Thread(target=_writer, args=("B-winner", outcome_b), daemon=True)
        t_b.start()
        t_b.join(timeout=30)
        assert not t_b.is_alive(), "writer B hung"
        release.set()
        t_a.join(timeout=30)
        assert not t_a.is_alive(), "writer A hung"
    finally:
        ws._adoption_hook = orig_hook

    assert outcome_a.get("released") is True
    winner = outcome_b.get("row")
    assert winner and winner != v1, outcome_b
    conflict = outcome_a.get("conflict")
    assert isinstance(conflict, ws.ConcurrentModificationError), outcome_a
    assert conflict.expected_parent == v1 and conflict.current_head == winner, vars(conflict)

    async def _state():
        eng = _engine()
        try:
            maker = async_sessionmaker(eng, expire_on_commit=False)
            async with maker() as db:
                head = (await db.get(models.World, wid)).current_version_id
                rows = sorted((await db.execute(
                    select(models.WorldVersion.id).where(models.WorldVersion.world_id == wid))).scalars().all())
            return head, rows
        finally:
            await eng.dispose()

    head, rows = asyncio.run(_state())
    store = ws.get_store()
    lineage = sorted(v.version_id for v in store.list_versions() if v.world_id == wid)
    assert head == winner and rows == lineage == sorted([v1, winner]), (head, rows, lineage)
    assert store.quarantined_versions() == [conflict.orphan_version_id]
    assert store.load_version(winner).entities["e1"].name == "B-winner"
