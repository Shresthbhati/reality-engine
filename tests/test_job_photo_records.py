"""The reconstruct job writes the lighting record (and, when asked, the water record) into the world."""

from __future__ import annotations

import hashlib

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
pytest.importorskip("aiosqlite")

from tests.test_application_api import _attach, _upload_photo, _wait_job, client  # noqa: F401  (fixture)

PHOTOS = [b"\xff\xd8\xff\xe0jpeg-" + f"{i}".encode() * 8 for i in range(3)]  # what the upload helper stores


def _reconstructed_world(client, tmp_path, monkeypatch):
    monkeypatch.setenv("REALITY_TEST_BACKEND", "tests.test_cli_compile:_TwoViewBackend")
    monkeypatch.setenv("WORLDSTORE_ROOT", str(tmp_path / "ws"))
    import apps.api.worldstore_service as ws_svc

    ws_svc._store = None
    sid = client.post("/api/sessions", json={"name": "Records"}).json()["id"]
    wid = client.post("/api/worlds", json={"name": "Records world"}).json()["id"]
    _attach(client, wid, sid)
    for i, data in enumerate(PHOTOS):
        _upload_photo(client, sid, f"frame_{i:02d}.jpg", data)
    job = _wait_job(client, client.post(f"/api/sessions/{sid}/reconstruct").json()["job_id"], timeout=90.0)
    assert job["status"] in ("succeeded", "partial"), job.get("error")  # the fake backend's grade is not this test
    return client.get(f"/api/worlds/{wid}/worldir").json()


def test_job_records_lighting_from_the_original_photo_bytes(client, tmp_path, monkeypatch):
    world = _reconstructed_world(client, tmp_path, monkeypatch)
    record = world["environment"]["lighting_record"]
    assert {v["sha256"] for v in record["captured_appearance"].values()} == {hashlib.sha256(d).hexdigest() for d in PHOTOS}
    assert {v["status"] for v in record["estimated_illumination"]["sun"].values()} == {"unknown"}
    assert "water" not in world["metadata"]  # opt-in: nothing runs and nothing is written
