"""B01: a job that dies after `reconstruct` reuses it on retry, but only while what it was built from still stands."""

from __future__ import annotations

import importlib
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("aiosqlite")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}")
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("WORLDSTORE_ROOT", str(tmp_path / "ws"))
    monkeypatch.setenv("REALITY_TEST_BACKEND", "tests.test_cli_compile:_TwoViewBackend")
    import apps.api.db as db_mod

    importlib.reload(db_mod)
    import apps.api.main as main_mod

    importlib.reload(main_mod)
    import apps.api.worldstore_service as ws

    ws._store = None
    with TestClient(main_mod.app) as c:
        yield c


def _upload(c, sid, i):
    r = c.post(f"/api/uploads?session_id={sid}",
               files={"file": (f"f{i}.jpg", b"\xff\xd8\xff\xe0" + str(i).encode() * 8, "image/jpeg")})
    assert r.status_code == 201


@pytest.mark.parametrize("during_crash, runs", [("nothing", 1), ("new_photo", 2), ("state_lost", 2)])
def test_retry_after_a_crash_following_reconstruct(client, monkeypatch, during_crash, runs):
    import apps.api.jobs as jobs
    from engine.pipeline.stages.content_store import storage_root

    built: list[set[str]] = []
    real_run, real_fits, crashed = jobs.run_progressive, jobs.attach_furniture_fits, []

    def counted(*a, **kw):
        prog = real_run(*a, **kw)
        built.append(set(prog.world.entities))
        return prog

    def crash_once(*a, **kw):  # first thing after `reconstruct` that can die
        if not crashed:
            crashed.append(True)
            if during_crash == "new_photo":
                _upload(client, sid, 9)
            if during_crash == "state_lost":
                for blob in storage_root().rglob("*"):
                    if blob.is_file() and blob.read_bytes()[:1] == b"\x80":  # the pickled reconstruct state
                        blob.unlink()
            raise RuntimeError("worker died")
        return real_fits(*a, **kw)

    monkeypatch.setattr(jobs, "run_progressive", counted)
    monkeypatch.setattr(jobs, "attach_furniture_fits", crash_once)

    sid = client.post("/api/sessions", json={"name": "C"}).json()["id"]
    wid = client.post("/api/worlds", json={"name": "W"}).json()["id"]
    assert client.post(f"/api/worlds/{wid}/attach/{sid}").status_code == 200
    for i in range(3):
        _upload(client, sid, i)
    jid = client.post(f"/api/sessions/{sid}/reconstruct").json()["job_id"]
    for _ in range(400):
        job = client.get(f"/api/jobs/{jid}").json()
        if job["status"] in ("succeeded", "partial", "failed", "cancelled"):
            break
        time.sleep(0.25)

    assert crashed and job["status"] in ("succeeded", "partial"), job
    assert len(built) == runs
    assert set(client.get(f"/api/worlds/{wid}/worldir").json()["entities"]) == built[-1]  # the world is that build


def test_saved_state_is_refused_when_an_output_it_points_at_no_longer_verifies(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS

    from apps.api import reconstruct_resume as resume
    from world_ir.artifact_store import FileArtifactStore

    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "artifacts"))
    store = FileArtifactStore(tmp_path / "pipeline-artifacts")
    uri, digest = store.put(b"cloud")
    session = NS(staging=tmp_path / "staging")
    session.staging.mkdir()
    (session.staging / "manifest.json").write_text("{}")
    prog = NS(stage_facts={"colmap_session": {"strategy": "full"}},
              world=NS(geometries={"g": NS(data_uri=uri)}))
    sha = resume.save("mark", session, {"prog": prog})[resume.OUTPUT]

    assert resume.load(sha, "mark", session, store)
    assert resume.load(sha, "other inputs", session, store) is None
    (session.staging / "manifest.json").write_text('{"another": "run"}')
    assert resume.load(sha, "mark", session, store) is None
    (session.staging / "manifest.json").write_text("{}")
    store._path_for(digest).write_bytes(b"rot")
    assert resume.load(sha, "mark", session, store) is None
