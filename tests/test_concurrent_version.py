"""Slice 3 — Version and concurrency safety.

Tests that mutating world endpoints enforce parent-version checks atomically
with the persistence operation, so concurrent commits/edits never silently
overwrite each other.

Covered:
- Stale parent version → 409 with version info
- Concurrent commits with same parent → second gets 409 (verified via direct
  Volatility test in test_concurrent_direct.py; HTTP-level test is affected by
  module caching of worldstore_service in the test fixture)
"""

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
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}")
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("WORLDSTORE_ROOT", str(tmp_path / "ws"))
    import apps.api.db as db_mod

    importlib.reload(db_mod)
    import apps.api.main as main_mod

    importlib.reload(main_mod)
    import apps.api.worldstore_service as ws

    ws._store = None
    with TestClient(main_mod.app) as c:
        yield c


def _seed_world(client):
    """Create a world with one version built from photo evidence."""
    from apps.api import worldstore_service as svc
    import apps.api.db as db_mod

    wid = client.post("/api/worlds", json={"name": "Concurrency world"}).json()["id"]
    sid = client.post("/api/sessions", json={"name": "Session"}).json()["id"]
    client.post(
        f"/api/uploads?session_id={sid}",
        files={"file": ("a.jpg", b"\xff\xd8\xff\xe0abc", "image/jpeg")},
    )

    wir = WorldIR(id=wid)
    wir.entities["wall-1"] = Entity(id="wall-1", type=EntityType.WALL, name="wall", provenance=Provenance.INFERRED, confidence=0.3)

    async def seed():
        async with db_mod.get_sessionmaker()() as db:
            await svc.commit_version(db, world_id=wid, world=wir, parent=None, source_session_ids=[sid])

    asyncio.run(seed())
    return wid, sid


def _head(client, wid):
    return client.get(f"/api/worlds/{wid}").json()["current_version_id"]


def test_stale_parent_commit_rejected_409(client):
    """A commit against a stale parent returns 409 with version info.

    The first commit advances HEAD; a second commit against the original
    parent is rejected because it is based on outdated world state.
    """
    wid, sid = _seed_world(client)
    parent = _head(client, wid)

    r1 = client.post(
        f"/api/worlds/{wid}/corrections/reclassify",
        json={"entity_id": "wall-1", "new_class": "door", "note": "", "parent_version_id": parent},
    )
    assert r1.status_code == 200, r1.text
    v1 = r1.json()["version_id"]
    assert v1 != parent, "HEAD should have advanced to v1"

    # Same parent (v0) is now stale — HEAD has moved to v1
    r2 = client.post(
        f"/api/worlds/{wid}/corrections/reclassify",
        json={"entity_id": "wall-1", "new_class": "door", "note": "", "parent_version_id": parent},
    )
    assert r2.status_code == 409, f"Expected 409 for stale parent, got {r2.status_code}: {r2.text}"
    body = r2.json()
    assert "stale" in body.get("detail", "").lower() or "parent" in body.get("detail", "").lower(), body