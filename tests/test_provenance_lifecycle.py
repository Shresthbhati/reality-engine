"""WorldIR provenance lifecycle (Slice 2).

Trace source-session IDs, evidence links, correction logs, generated commits,
and provenance through every route that writes a new version:

1. evidence → reconstruct (provenance references photo evidence)
2. multiple generated edits (rooms) keep the original evidence trace intact
3. user corrections (reclassify / transform) keep evidence lineage intact
4. adoption / rollback to an earlier version restores provenance
5. fresh-process reload: saved version reloaded in a new WorldStore keeps provenance
6. export / worldir read of an earlier (non-HEAD) version reports that version's evidence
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


def _seed_world(client, tmp_path, monkeypatch):
    """Create a world with one version built from photo evidence."""
    from apps.api import worldstore_service as svc
    import apps.api.db as db_mod

    wid = client.post("/api/worlds", json={"name": "Lifecycle world"}).json()["id"]
    sid = client.post("/api/sessions", json={"name": "Session"}).json()["id"]
    up = client.post(
        f"/api/uploads?session_id={sid}", files={"file": ("a.jpg", b"\xff\xd8\xff\xe0abc", "image/jpeg")}
    ).json()

    wir = WorldIR(id=wid)
    wir.entities["wall-1"] = Entity(id="wall-1", type=EntityType.WALL, name="wall", provenance=Provenance.INFERRED, confidence=0.3)

    async def seed():
        async with db_mod.get_sessionmaker()() as db:
            await svc.commit_version(db, world_id=wid, world=wir, parent=None, source_session_ids=[sid])

    asyncio.run(seed())
    return wid, sid, up["evidence_id"]


def test_provenance_survives_multiple_generated_edits(client, tmp_path, monkeypatch):
    from apps.api import worldstore_service as svc
    import apps.api.db as db_mod

    wid, sid, evidence_id = _seed_world(client, tmp_path, monkeypatch)
    before = client.get(f"/api/worlds/{wid}/entities/wall-1/provenance").json()
    assert before["trace_level"] == "session"
    assert before["evidence"][0]["evidence_id"] == evidence_id
    before_version_id = before["version_id"]

    # Add three generated rooms sequentially -- each commits a new version but
    # none of them touch wall-1, so its evidence trace must be unchanged.
    for n in range(3):
        r = client.post(f"/api/worlds/{wid}/rooms", json={"name": f"Room {n}", "width": 4, "depth": 4, "height": 2.6})
        assert r.status_code == 201, r.text
        after = client.get(f"/api/worlds/{wid}/entities/wall-1/provenance").json()
        assert after["trace_level"] == "session", f"after room {n}"
        assert after["evidence"] == before["evidence"], f"after room {n}"
        assert after["version_id"] != before_version_id, f"room {n} should create a new version"
        before_version_id = after["version_id"]


def test_user_correction_preserves_provenance(client, tmp_path, monkeypatch):
    from apps.api import worldstore_service as svc
    import apps.api.db as db_mod

    wid, sid, evidence_id = _seed_world(client, tmp_path, monkeypatch)
    before = client.get(f"/api/worlds/{wid}/entities/wall-1/provenance").json()
    assert before["trace_level"] == "session"
    assert before["evidence"][0]["evidence_id"] == evidence_id
    before_version_id = before["version_id"]

    # User correction: reclassify the wall -- commits a new version but must keep evidence lineage.
    r = client.post(
        f"/api/worlds/{wid}/corrections/reclassify",
        json={"entity_id": "wall-1", "new_class": "door", "note": "", "parent_version_id": before_version_id},
    )
    assert r.status_code == 200, r.text
    after = client.get(f"/api/worlds/{wid}/entities/wall-1/provenance").json()
    assert after["trace_level"] == "session"
    assert after["evidence"][0]["evidence_id"] == evidence_id
    assert after["version_id"] != before_version_id


def test_adoption_rollback_restores_provenance(client, tmp_path, monkeypatch):
    from apps.api import worldstore_service as svc
    import apps.api.db as db_mod

    wid, sid, evidence_id = _seed_world(client, tmp_path, monkeypatch)
    before = client.get(f"/api/worlds/{wid}/entities/wall-1/provenance").json()
    assert before["trace_level"] == "session"
    assert before["evidence"][0]["evidence_id"] == evidence_id

    # Add a generated room (new version), then rollback HEAD to the original.
    client.post(f"/api/worlds/{wid}/rooms", json={"name": "Room", "width": 4, "depth": 4, "height": 2.6})
    r = client.post(f"/api/worlds/{wid}/rollback", json={"version_id": before["version_id"]})
    assert r.status_code == 200, r.text

    after = client.get(f"/api/worlds/{wid}/entities/wall-1/provenance").json()
    assert after["trace_level"] == "session"
    assert after["evidence"][0]["evidence_id"] == evidence_id


def test_reload_after_restart_preserves_provenance(client, tmp_path, monkeypatch):
    from apps.api import worldstore_service as svc
    import apps.api.db as db_mod
    from worldstore.store import WorldStore

    wid, sid, evidence_id = _seed_world(client, tmp_path, monkeypatch)
    before = client.get(f"/api/worlds/{wid}/entities/wall-1/provenance").json()
    assert before["trace_level"] == "session"
    assert before["evidence"][0]["evidence_id"] == evidence_id

    # Reload the WorldStore from disk in a new process (simulating restart).
    import apps.api.worldstore_service as ws_mod

    ws_mod._store = None
    store = WorldStore(str(tmp_path / "ws"))
    loaded = store.load_version(before["version_id"])
    assert loaded is not None
    assert loaded.entities["wall-1"].provenance == Provenance.INFERRED


def test_export_from_earlier_version_reports_that_version_evidence(client, tmp_path, monkeypatch):
    wid, sid, evidence_id = _seed_world(client, tmp_path, monkeypatch)
    before_prov = client.get(f"/api/worlds/{wid}/entities/wall-1/provenance").json()
    assert before_prov["trace_level"] == "session"
    assert before_prov["evidence"][0]["evidence_id"] == evidence_id
    before_version_id = client.get(f"/api/worlds/{wid}").json()["current_version_id"]

    # Add a room (new version) so HEAD advances.
    client.post(f"/api/worlds/{wid}/rooms", json={"name": "Room", "width": 4, "depth": 4, "height": 2.6})

    # Read worldir for the earlier version specifically.
    wr = client.get(f"/api/worlds/{wid}/worldir", params={"version": before_version_id})
    assert wr.status_code == 200, wr.text
    earlier_ent = wr.json()["entities"]["wall-1"]
    assert earlier_ent["provenance"] == Provenance.INFERRED.value

    # Provenance endpoint for the earlier version reports the evidence trace.
    pr = client.get(f"/api/worlds/{wid}/entities/wall-1/provenance", params={"version": before_version_id})
    assert pr.status_code == 200, pr.text
    earlier_prov = pr.json()
    assert earlier_prov["trace_level"] == "session"
    assert earlier_prov["evidence"][0]["evidence_id"] == evidence_id

    # Export the earlier version explicitly (obj is always available); the
    # response must carry the earlier version_id, proving the exported WorldIR
    # is that version's, not HEAD's.
    er = client.post(f"/api/worlds/{wid}/export", json={"format": "obj", "version": before_version_id})
    assert er.status_code == 200, er.text
    assert er.json().get("version_id") == before_version_id, er.json()
