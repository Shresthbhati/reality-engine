"""Parity: on the SAME on-disk state a real hard kill leaves behind, `RecoveryRunner` over LEGACY intents decides exactly
what the real `reconcile_adoptions` does -- so adoption/atomic EXTENDS the crash-recovery guarantees of
tests/test_adoption_transaction.py, it does not change them.

The real `commit_version` is killed at every stage of that file's kill matrix. Then:
  (a) the real reconcile runs on the original state;
  (b) RecoveryRunner.plan() (dry run, real ports, the real legacy intent files) is compared to (a);
  (c) RecoveryRunner.execute() runs on a byte copy of the pre-recovery state and must end in the same state as (a).
Only the tests import apps.api.* and worldstore.*; the ports below are the adapters a later wiring slice would own.
"""

from __future__ import annotations

import asyncio
import shutil
import sqlite3

import pytest

from adoption.atomic import IntentRecord, IntentStore, Journal, Owner, RecoveryRunner, Stage
from tests.test_adoption_transaction import (  # noqa: F401  (fixtures are registered by import)
    WID,
    SimulatedKill,
    _boot,
    _kill_at,
    _v1,
    _world,
    env,
    patch,
)


class RealPorts:
    """RecoveryPorts over a real sqlite DB file and a real WorldStore root (read-only DB access)."""

    def __init__(self, db_path, ws_root, alive=None):
        from worldstore.store import WorldStore

        self.db_path, self.store, self.alive = str(db_path), WorldStore(ws_root), alive
        self.fenced = []

    def _q(self, sql, *args):
        con = sqlite3.connect(self.db_path)
        try:
            return con.execute(sql, args).fetchall()
        finally:
            con.close()

    def mirror_exists(self, vid):
        return bool(self._q("SELECT 1 FROM world_versions WHERE id=?", vid))

    def store_has(self, vid):
        return any(v.version_id == vid for v in self.store.list_versions())

    def quarantine(self, vid):
        try:
            self.store.quarantine_version(vid)
        except ValueError:                       # the version was never written (WorldStoreError is a ValueError)
            pass

    def head_of(self, world_id):
        rows = self._q("SELECT current_version_id FROM worlds WHERE id=?", world_id)
        return rows[0][0] if rows else None

    def liveness(self, owner):
        return self.alive

    def lease_live(self, world_id, token):
        return None

    def fence(self, world_id, token):
        self.fenced.append((world_id, token))


def snapshot(db_path, ws_root):
    ports = RealPorts(db_path, ws_root)
    lineage = sorted(v.version_id for v in ports.store.list_versions() if v.world_id == WID)
    rows = sorted(r[0] for r in ports._q("SELECT id FROM world_versions WHERE world_id=?", WID))
    intents = sorted(p.name for p in (ws_root / "adoption-intents").glob("*")) if (ws_root / "adoption-intents").is_dir() else []
    return {"head": ports.head_of(WID), "rows": rows, "lineage": lineage,
            "quarantined": sorted(ports.store.quarantined_versions()), "intents": intents}


def copy_state(db_path, ws_root, tag):
    ws2, db2 = ws_root.parent / f"ws_{tag}", ws_root.parent / f"app_{tag}.db"
    shutil.copytree(ws_root, ws2)
    src, dst = sqlite3.connect(db_path), sqlite3.connect(db2)
    src.backup(dst)
    src.close(), dst.close()
    return db2, ws2


def runner(db_path, ws_root, tmp_path, tag, alive=None):
    return RecoveryRunner(IntentStore(ws_root / "adoption-intents", fsync=False),
                          Journal(tmp_path / f"journal_{tag}.jsonl", fsync=False),
                          RealPorts(db_path, ws_root, alive), run_id=f"parity-{tag}")


KILLS = ["intent", "stored", "verified", "inside the DB transaction", "committed"]


@pytest.mark.parametrize("where", KILLS)
def test_recovery_over_legacy_intents_matches_reconcile_adoptions_at_every_kill_stage(env, patch, where):  # noqa: F811
    db_mod, ws, tmp = env

    async def scenario():
        maker = await _boot(db_mod)
        v1 = await _v1(ws, maker)
        if where == "inside the DB transaction":
            patch.setattr(ws, "_mirror_row", lambda *a, **k: (_ for _ in ()).throw(SimulatedKill()))
        else:
            patch.setattr(ws, "_adoption_hook", _kill_at(where))
        async with maker() as db:
            with pytest.raises(SimulatedKill):
                await ws.commit_version(db, world_id=WID, world=_world("V2"), parent=v1, expect_parent=v1)
        patch.undo()

        db_path, ws_root = tmp / "app.db", tmp / "ws"
        legacy = IntentStore(ws_root / "adoption-intents").scan()[0]
        assert len(legacy) == 1 and legacy[0].legacy and legacy[0].owner is None, "the real code wrote a legacy intent"
        before = snapshot(db_path, ws_root)
        copy_db, copy_ws = copy_state(db_path, ws_root, "mine")

        plan = runner(db_path, ws_root, tmp, "plan").plan()                      # (b) dry run on the untouched state
        assert snapshot(db_path, ws_root) == before, "plan() must not touch anything"
        async with maker() as db:                                                # (a) the real recovery
            real = await ws.reconcile_adoptions(db)
        assert not real["errors"] and not plan["errors"] and not plan["waiting"] and not plan["escalated"]
        assert set(plan["quarantined"]) == set(real["quarantined"]), (where, plan["quarantined"], real)
        assert set(plan["cleared"]) == set(real["cleared"]), (where, plan["cleared"], real)

        done = runner(copy_db, copy_ws, tmp, "mine").execute()                   # (c) on the pre-recovery copy
        assert (done["quarantined"], done["cleared"]) == (plan["quarantined"], plan["cleared"])
        assert snapshot(copy_db, copy_ws) == snapshot(db_path, ws_root), where
        end = snapshot(db_path, ws_root)
        assert end["intents"] == [] and end["head"] in (v1, *end["rows"])
        journal = Journal(tmp / "journal_mine.jsonl").entries()
        assert journal and journal[0]["actor"] == "parity-mine" and journal[0]["reason"]
        assert runner(copy_db, copy_ws, tmp, "again").execute()["decisions"] == [], "idempotent on real state"

    asyncio.run(scenario())


def test_a_live_extended_intent_is_left_alone_where_the_real_reconcile_would_quarantine_it(env, patch):  # noqa: F811
    """The one place the new runner differs, by design: an intent that names a LIVE owner is not an orphan."""
    db_mod, ws, tmp = env

    async def scenario():
        maker = await _boot(db_mod)
        v1 = await _v1(ws, maker)
        patch.setattr(ws, "_adoption_hook", _kill_at("stored"))
        async with maker() as db:
            with pytest.raises(SimulatedKill):
                await ws.commit_version(db, world_id=WID, world=_world("V2"), parent=v1, expect_parent=v1)
        patch.undo()
        db_path, ws_root = tmp / "app.db", tmp / "ws"
        intents = IntentStore(ws_root / "adoption-intents", fsync=False)
        old = intents.scan()[0][0]
        intents.remove(old.version_id)                                           # as if a worker wrote the new form
        intents.create(IntentRecord(old.version_id, old.world_id, old.parent, old.created_at,
                                    Owner("h", 1, "s", "worker"), None, Stage.STORED))

        live = runner(db_path, ws_root, tmp, "live", alive=True).execute()
        assert live["quarantined"] == [] and [w["version"] for w in live["waiting"]] == [old.version_id]
        assert snapshot(db_path, ws_root)["quarantined"] == [] and len(snapshot(db_path, ws_root)["lineage"]) == 2

        dead = runner(db_path, ws_root, tmp, "dead", alive=False).execute()      # the worker died: now it is an orphan
        assert dead["quarantined"] == [old.version_id]
        end = snapshot(db_path, ws_root)
        assert end["lineage"] == [v1] and end["rows"] == [v1] and end["quarantined"] == [old.version_id]
        assert not end["intents"] and end["head"] == v1

    asyncio.run(scenario())
