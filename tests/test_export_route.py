"""POST /api/worlds/{id}/export for the six core formats, through the real route: export -> download -> the downloaded
bytes are the exported content (hash matches), per-version selection works, and unavailable/unsupported formats
fail with a typed status instead of a silent empty file.

Drives apps.api.routes_export / sdk.reality.export on a version persisted through worldstore.WorldStore.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
pytest.importorskip("aiosqlite")
from fastapi.testclient import TestClient

from tests.test_export_pipeline_e2e import _promoted_world

CORE = ("gltf", "usda", "blender", "cityjson", "citygml", "ifc", "geojson")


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


def _world_with_geometry(client, tmp_path) -> tuple[str, str]:
    from worldstore.store import WorldStore

    wid = client.post("/api/worlds", json={"name": "exportable"}).json()["id"]
    wir = _promoted_world()
    wir.id = wid
    stored = WorldStore(tmp_path / "ws").save_version(wir, parent=None)

    async def _seed():
        import apps.api.db as db_mod
        from apps.api.models import World, WorldVersion

        async with db_mod.get_sessionmaker()() as db:
            db.add(WorldVersion(id=stored.version_id, world_id=wid, parent_version_id=None,
                                artifact_uri=stored.artifact_uri, artifact_hash=stored.artifact_hash,
                                source_session_ids=[], changed_entity_ids=[]))
            (await db.get(World, wid)).current_version_id = stored.version_id
            await db.commit()

    asyncio.run(_seed())
    return wid, stored.version_id


@pytest.mark.parametrize("fmt", CORE)
def test_core_format_exports_downloads_and_hashes(client, tmp_path, fmt):
    if fmt == "ifc":
        pytest.importorskip("ifcopenshell")
    wid, vid = _world_with_geometry(client, tmp_path)
    r = client.post(f"/api/worlds/{wid}/export", json={"format": fmt})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["version_id"] == vid
    assert len(body["entities_exported"]) == 4 and body["entities_skipped"] == []
    dl = client.get(body["download_url"])
    assert dl.status_code == 200 and dl.content
    stored_digest = body["artifact_uri"].removeprefix("sha256://")
    assert hashlib.sha256(dl.content).hexdigest() == stored_digest
    again = client.post(f"/api/worlds/{wid}/export", json={"format": fmt}).json()
    assert again["artifact_uri"] == body["artifact_uri"], "same version + format must export identical bytes"


def test_ifc_download_is_a_real_ifc_file(client, tmp_path):
    ifcopenshell = pytest.importorskip("ifcopenshell")
    wid, _ = _world_with_geometry(client, tmp_path)
    body = client.post(f"/api/worlds/{wid}/export", json={"format": "ifc"}).json()
    data = client.get(body["download_url"]).content
    path = tmp_path / "out.ifc"
    path.write_bytes(data)
    assert len(ifcopenshell.open(str(path)).by_type("IfcWall")) >= 1


def test_unknown_format_is_422_not_a_silent_file(client, tmp_path):
    wid, _ = _world_with_geometry(client, tmp_path)
    assert client.post(f"/api/worlds/{wid}/export", json={"format": "fbx"}).status_code == 422


def test_ifc_without_ifcopenshell_is_501_not_an_empty_file(client, tmp_path, monkeypatch):
    wid, _ = _world_with_geometry(client, tmp_path)
    import builtins

    real_import = builtins.__import__

    def _no_ifc(name, *a, **k):
        if name.split(".")[0] == "ifcopenshell":
            raise ImportError("No module named 'ifcopenshell'")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", _no_ifc)
    r = client.post(f"/api/worlds/{wid}/export", json={"format": "ifc"})
    assert r.status_code == 501 and "ifcopenshell" in r.text.lower()


def test_formats_lists_every_format_available_for_a_compiled_world(client, tmp_path):
    wid, _ = _world_with_geometry(client, tmp_path)
    r = client.get(f"/api/worlds/{wid}/export/formats")
    assert r.status_code == 200
    by_name = {f["format"]: f for f in r.json()["formats"]}
    assert {"gltf", "usda", "cityjson", "godot"} <= set(by_name)
    assert by_name["gltf"] == {"format": "gltf", "available": True, "reason": None}
    if by_name["ifc"]["available"] is False:  # only legitimate reason: the optional library is absent
        assert "IfcOpenShell" in by_name["ifc"]["reason"]


def test_formats_explains_why_a_world_without_a_version_cannot_export(client):
    wid = client.post("/api/worlds", json={"name": "empty"}).json()["id"]
    r = client.get(f"/api/worlds/{wid}/export/formats")
    assert r.status_code == 200
    formats = r.json()["formats"]
    assert formats and all(not f["available"] for f in formats)
    assert all("no reconstruction versions" in f["reason"] for f in formats)


def test_formats_for_unknown_world_is_404(client):
    assert client.get("/api/worlds/does-not-exist/export/formats").status_code == 404


def test_the_exporter_runs_off_the_event_loop(client, tmp_path, monkeypatch):
    """The real exporters are CPU-bound (seconds to minutes on a big world). Run on the event loop they
    freeze every other API request; the route must hand them to the threadpool. Detected exactly: a
    running asyncio loop exists only on the loop thread, never in a worker thread."""
    import sdk.reality as reality_mod

    wid, _ = _world_with_geometry(client, tmp_path)
    seen: dict = {}
    real_export = reality_mod.export

    def spy(world, fmt, artifact_store=None):
        try:
            asyncio.get_running_loop()
            seen["on_event_loop"] = True
        except RuntimeError:
            seen["on_event_loop"] = False
        return real_export(world, fmt, artifact_store=artifact_store)

    monkeypatch.setattr(reality_mod, "export", spy)
    r = client.post(f"/api/worlds/{wid}/export", json={"format": "gltf"})
    assert r.status_code == 200, r.text
    assert seen.get("on_event_loop") is False, "the exporter ran on the event-loop thread and blocks the whole API"


async def test_run_export_bounds_concurrent_exports(monkeypatch):
    """Exports are memory-heavy: at most EXPORT_CONCURRENCY run at once, every caller still completes."""
    import threading
    import time

    import apps.api.routes_export as ra

    monkeypatch.setattr(ra, "EXPORT_CONCURRENCY", 2)
    ra._gates.clear()
    running = peak = 0
    lock = threading.Lock()

    def work():
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        time.sleep(0.05)
        with lock:
            running -= 1
        return "ok"

    results = await asyncio.gather(*(ra._run_export(work) for _ in range(6)))
    assert results == ["ok"] * 6, "the gate must not deadlock or drop work"
    assert peak <= 2, f"{peak} exports ran at once (limit 2)"


async def test_run_export_releases_the_gate_on_cancel(monkeypatch):
    """A client disconnect cancels the awaiting request. The worker thread cannot be stopped (it finishes
    its content-addressed write -- measured: anyio abandons the thread on the asyncio backend), but the gate
    must be released so later exports are not blocked by a request nobody is waiting for."""
    import threading
    import time

    import apps.api.routes_export as ra

    monkeypatch.setattr(ra, "EXPORT_CONCURRENCY", 1)
    ra._gates.clear()
    finished: list[bool] = []
    started = threading.Event()

    def slow():
        started.set()
        time.sleep(0.3)
        finished.append(True)
        return "slow"

    task = asyncio.ensure_future(ra._run_export(slow))
    for _ in range(200):
        if started.is_set():
            break
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await asyncio.wait_for(ra._run_export(lambda: "next"), timeout=2.0) == "next", "the gate was released"
    deadline = time.time() + 2.0
    while not finished and time.time() < deadline:
        await asyncio.sleep(0.02)
    assert finished, "the abandoned worker still runs to completion (nothing is torn down mid-write)"


def test_gltf_and_ply_both_download_non_empty_from_one_compiled_world(client, tmp_path):
    wid, _ = _world_with_geometry(client, tmp_path)
    body = client.post(f"/api/worlds/{wid}/export", json={"format": "gltf"}).json()
    gltf = client.get(body["download_url"])
    assert gltf.status_code == 200 and gltf.content
    ply = client.get(f"/api/worlds/{wid}/points")
    # a world with point geometry streams a PLY; one without must say so (typed status), never an empty 200
    assert (ply.status_code == 200 and ply.content.startswith(b"ply")) or (
        ply.status_code in (404, 409) and ply.json().get("detail")
    ), (ply.status_code, ply.text[:200])
