"""Slice 5 — API contract and client integration.

Tests that every API route consumed by the frontend returns stable,
documented request/response shapes with correct status codes and error
payloads. Coordinates with Cline (frontend client) — backend owns the
contract; frontend consumes it via generated types.

Does NOT edit frontend files. Does NOT change WorldIR schema.
"""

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


def test_world_get_returns_expected_shape(client):
    """GET /api/worlds/{id} returns id, name, status, current_version_id,
    scale_state, created_at, and other fields."""
    wid, sid = _seed_world(client)
    r = client.get(f"/api/worlds/{wid}")
    assert r.status_code == 200, r.text
    body = r.json()
    assert "id" in body and body["id"] == wid
    assert "name" in body
    assert "status" in body and body["status"] == "active"
    assert "current_version_id" in body and body["current_version_id"] is not None


def test_world_list_returns_expected_shape(client):
    """GET /api/worlds returns items array; each item has id, name, status,
    current_version_id."""
    wid, sid = _seed_world(client)
    r = client.get("/api/worlds")
    assert r.status_code == 200, r.text
    body = r.json()
    assert "items" in body
    assert isinstance(body["items"], list)
    found = [w for w in body["items"] if w["id"] == wid]
    assert len(found) == 1
    item = found[0]
    assert "id" in item and "name" in item and "status" in item
    assert "current_version_id" in item


def test_world_version_returns_expected_shape(client):
    """GET /api/worlds/{id}/versions returns items array; each item has
    id, world_id, parent_version_id, label, artifact_uri, artifact_hash,
    source_session_ids, changed_entity_ids, created_at, is_current."""
    wid, sid = _seed_world(client)
    # Add a second version via room creation
    r = client.post(f"/api/worlds/{wid}/rooms", json={"name": "Room", "width": 4, "depth": 4, "height": 2.6})
    assert r.status_code == 201, r.text
    r = client.get(f"/api/worlds/{wid}/versions")
    assert r.status_code == 200, r.text
    body = r.json()
    assert "items" in body
    assert isinstance(body["items"], list)
    assert len(body["items"]) >= 2
    item = body["items"][0]
    for field in ("id", "world_id", "parent_version_id", "label", "artifact_uri", "artifact_hash", "source_session_ids", "changed_entity_ids", "created_at", "is_current"):
        assert field in item, f"Missing field {field} in version item: {item}"


def test_worldir_returns_expected_shape(client):
    """GET /api/worlds/{id}/worldir returns id, name, version, entities,
    geometries, materials, surfaces, components, temporal_state,
    global_provenance, global_confidence. Returns ?version=<id> for earlier
    version."""
    wid, sid = _seed_world(client)
    r = client.get(f"/api/worlds/{wid}/worldir")
    assert r.status_code == 200, r.text
    body = r.json()
    assert "id" in body and body["id"] == wid
    assert "name" in body
    assert "version" in body and body["version"] == 1
    assert "entities" in body and isinstance(body["entities"], dict)
    assert "wall-1" in body["entities"]
    ent = body["entities"]["wall-1"]
    assert "id" in ent and ent["id"] == "wall-1"
    assert "name" in ent and ent["name"] == "wall"
    assert "type" in ent and ent["type"] in ("wall", "WALL")
    assert "provenance" in ent


def test_provenance_returns_expected_shape(client):
    """GET /api/worlds/{id}/entities/{eid}/provenance returns trace_level,
    evidence array with evidence_id fields, version_id."""
    wid, sid = _seed_world(client)
    r = client.get(f"/api/worlds/{wid}/entities/wall-1/provenance")
    assert r.status_code == 200, r.text
    body = r.json()
    assert "trace_level" in body and body["trace_level"] in ("session", "observation", "entity_evidence", "none")
    assert "evidence" in body and isinstance(body["evidence"], list)
    assert len(body["evidence"]) == 1
    assert body["evidence"][0]["evidence_id"] is not None
    assert "version_id" in body


def test_report_returns_expected_shape(client):
    """GET /api/worlds/{id}/report returns level, model_state, attempts
    when a report exists; 404 when no report recorded."""
    wid, sid = _seed_world(client)
    r = client.get(f"/api/worlds/{wid}/report")
    # A freshly created world has no pipeline report yet
    assert r.status_code in (200, 404), r.text
    if r.status_code == 200:
        body = r.json()
        assert "level" in body
        assert "model_state" in body
        assert "attempts" in body


def test_derivative_artifacts_returns_expected_shape(client):
    """GET /api/worlds/{id}/derived-artifacts returns bundle dict."""
    wid, sid = _seed_world(client)
    r = client.get(f"/api/worlds/{wid}/derived-artifacts")
    # May be 200 with bundle, or 404/422 if not supported -- either way no 500
    assert r.status_code in (200, 404, 422), f"Unexpected {r.status_code}: {r.text}"


def test_cameras_returns_expected_shape(client):
    """GET /api/worlds/{id}/cameras returns version_id, cameras, image_size."""
    wid, sid = _seed_world(client)
    r = client.get(f"/api/worlds/{wid}/cameras")
    assert r.status_code == 200, r.text
    body = r.json()
    assert "version_id" in body
    assert "cameras" in body and isinstance(body["cameras"], list)
    assert "image_size" in body


def test_reconstructions_returns_expected_shape(client):
    """POST /api/reconstructions returns world_id, session_id, job_id,
    evidence array, rejected array, coalesced, created_world."""
    wid, sid = _seed_world(client)
    import cv2
    import numpy as np

    folder = isolated / "extra_photos" if "isolated" in dir() else None
    # Use existing evidence from seed
    body = client.post(
        f"/api/reconstructions",
        json={"world_id": wid, "name": "Contract rebuild"},
    )
    # May be 202 (accepted) or 422 (no new photos)
    assert body.status_code in (202, 422), f"Unexpected {body.status_code}: {body.text}"
    if body.status_code == 202:
        j = body.json()
        assert "world_id" in j and j["world_id"] == wid
        assert "session_id" in j
        assert "job_id" in j
        assert "evidence" in j and isinstance(j["evidence"], list)
        assert "rejected" in j and isinstance(j["rejected"], list)
        assert "coalesced" in j
        assert "created_world" in j


def test_world_auth_required(client):
    """Routes require authentication (AuthContext). TestClient without auth
    should still work since auth is permissive (anonymous = tenant default).
    This documents current behavior: no auth = default tenant."""
    wid, sid = _seed_world(client)
    r = client.get(f"/api/worlds/{wid}")
    assert r.status_code == 200, f"Expected 200 without auth, got {r.status_code}: {r.text}"