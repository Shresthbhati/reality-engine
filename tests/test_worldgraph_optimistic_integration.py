"""OptimisticWriter against the REAL commit_version (SQLite + WorldStore): 8 concurrent writers, one entity each."""

from __future__ import annotations

import asyncio
import importlib

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("aiosqlite")

from worldgraph.optimistic import Conflict, OptimisticWriter  # noqa: E402
from worldgraph.retry_policy import RetryPolicy  # noqa: E402

WID = "wld_optim01"


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}")
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("WORLDSTORE_ROOT", str(tmp_path / "ws"))
    import apps.api.db as db_mod

    importlib.reload(db_mod)
    import apps.api.worldstore_service as ws

    ws._stores.clear()
    yield db_mod, ws
    asyncio.run(db_mod.dispose_db())


def _entity(eid):
    from provenance import Provenance
    from world_ir import Entity, EntityType

    return Entity(id=eid, type=EntityType.STRUCTURE, name=eid, provenance=Provenance.RECONSTRUCTED, confidence=0.8)


def test_8_concurrent_async_writers_all_land_on_one_chain_with_no_orphan_left_unrecovered(env):
    db_mod, ws = env

    async def scenario():
        from apps.api.models import World
        from world_ir.world_v1 import WorldIR

        await db_mod.init_db()
        maker = db_mod.get_sessionmaker()
        async with maker() as db:
            db.add(World(id=WID, name="optim"))
            await db.commit()
            v0 = (await ws.commit_version(db, world_id=WID, world=WorldIR(id=WID), parent=None)).id

        store, orphans = ws.get_store(), []

        async def read_head():
            async with maker() as db:
                return (await db.get(World, WID)).current_version_id

        def build_for(eid):
            def build(head):
                world = store.load_version(head)
                world.entities[eid] = _entity(eid)
                return world
            return build

        def rebase_for(eid):
            def rebase(payload, old, new):
                world = store.load_version(new)
                if eid in world.entities:
                    return Conflict("duplicate id", {"id": eid})
                world.entities[eid] = payload.entities[eid]
                return world
            return rebase

        async def commit(payload, expect_parent, *, idempotency_key=None):
            async with maker() as db:                      # a session per attempt: a failed one is never reused
                try:
                    row = await ws.commit_version(db, world_id=WID, world=payload, parent=expect_parent,
                                                  expect_parent=expect_parent)
                except ws.ConcurrentModificationError as exc:
                    orphans.append(exc.orphan_version_id)
                    raise                                   # classified head_moved by shape, no store import needed
                return row.id

        policy = RetryPolicy(max_attempts=200, base_delay=0.001, max_delay=0.02)
        ids = [f"e{i}" for i in range(8)]
        results = await asyncio.gather(*(
            OptimisticWriter(read_head=read_head, build=build_for(i), commit=commit, rebase=rebase_for(i),
                             policy=policy).awrite() for i in ids))

        head = await read_head()
        assert set(store.load_version(head).entities) == set(ids), "a writer's entity was lost"
        lineage = {v.version_id: v.parent for v in store.list_versions() if v.world_id == WID}
        chain, v = [], head
        while v is not None:
            chain.append(v)
            v = lineage[v]
        assert chain[::-1][0] == v0 and len(chain) == 1 + 8, "lineage is one chain: one version per writer"
        assert set(lineage) == set(chain), "every listed version is on the chain (no phantom/orphan in the lineage)"
        assert {r.version_id for r in results} == set(chain) - {v0}
        # orphans produced by lost races are quarantined (recorded), none is silently left adopted or listed
        assert set(orphans) == set(store.quarantined_versions()) and not (set(orphans) & set(chain))
        async with maker() as db:
            report = await ws.reconcile_adoptions(db)
        assert not report["errors"] and not report["quarantined"], f"nothing left to recover: {report}"
        print("\nattempts:", sorted(r.attempts for r in results), "orphans quarantined:", len(orphans))

    asyncio.run(scenario())
