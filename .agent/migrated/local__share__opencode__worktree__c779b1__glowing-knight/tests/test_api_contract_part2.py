"""Slice 5 — API contract and client integration (part 2)."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
pytest.importorskip("aiosqlite")
from fastapi.testclient import TestClient  # noqa: E402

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

    wid = client.post("/api/worlds", json={"name": "Contract world"}).json()["id"]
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

    import asyncio
    asyncio.run(seed())
    return wid, sid


def test_correction_endpoint_returns_expected_shape(client):
    """POST /api/worlds/{id}/corrections/reclassify returns version_id,
    operation, entity_id."""
    wid, sid = _seed_world(client)
    before = client.get(f"/api/worlds/{wid}").json()
    before_vid = before["current_version_id"]
    r = client.post(
        f"/api/worlds/{wid}/corrections/reclassify",
        json={"entity_id": "wall-1", "new_class": "door", "note": "", "parent_version_id": before_vid},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert "version_id" in body and body["version_id"] != before_vid
    assert "operation" in body and body["operation"] == "reclassify"
    assert "entity_id" in body and body["entity_id"] == "wall-1"


def test_derived_artifacts_returns_expected_shape(client):
    """GET /api/worlds/{id}/derived-artifacts returns world_id, current_version_id,
    artifacts list, stale_count."""
    wid, sid = _seed_world(client)
    r = client.get(f"/api/worlds/{wid}/derived-artifacts")
    assert r.status_code == 200, f"Unexpected {r.status_code}: {r.text}"
    body = r.json()
    assert "world_id" in body and body["world_id"] == wid
    assert "current_version_id" in body
    assert "artifacts" in body and isinstance(body["artifacts"], list)
    assert "stale_count" in body and isinstance(body["stale_count"], int)
