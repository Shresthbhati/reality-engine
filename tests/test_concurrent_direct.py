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
