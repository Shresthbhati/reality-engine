"""GET /api/system/workers: aggregate queue depth and worker health.

Regression guard: this endpoint must be tenant-scoped and must never expose
job identifiers, payloads, errors or another tenant's data.
"""
from __future__ import annotations

import asyncio
import importlib
import time
from datetime import timedelta

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
pytest.importorskip("aiosqlite")
from fastapi.testclient import TestClient
from sqlalchemy import event

from apps.api.auth import Role, issue_scoped_token, rate_limiter
from apps.api.models import utcnow

SECRET = "worker-health-test-secret"


@pytest.fixture()
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}")
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("WORLDSTORE_ROOT", str(tmp_path / "ws"))
    monkeypatch.setenv("REALITY_SIGNING_KEY", SECRET)
    monkeypatch.setenv("REALITY_API_TOKEN", "master-token-for-tests")
    # Counts in these tests describe stored rows; an in-process worker claiming a job between the
    # INSERT and the aggregate query makes the expected depth race. The worker has its own tests.
    monkeypatch.setenv("REALITY_DISABLE_IN_PROCESS_WORKER", "1")
    import apps.api.db as db_mod
    importlib.reload(db_mod)
    import apps.api.main as main_mod
    importlib.reload(main_mod)
    rate_limiter.reset()
    with TestClient(main_mod.app) as c:
        yield c
    rate_limiter.reset()


def _hdr(tenant: str, role: Role = Role.EDITOR) -> dict[str, str]:
    return {"Authorization": "Bearer " + issue_scoped_token(tenant, f"user-{tenant}", role, secret=SECRET)}


def _new_job(team: str, status: str = "queued", heartbeat: bool = False) -> str:
    import apps.api.db as db_mod
    from apps.api.jobs import enqueue_job

    async def _setup() -> str:
        async with db_mod.get_sessionmaker()() as db:
            j = enqueue_job(db, "PROCESS_EVIDENCE", "session", "s-" + team, team_id=team, payload={})
            j.status = status
            if heartbeat:
                j.heartbeat_at = utcnow() - timedelta(hours=2)
            await db.commit()
            return j.id

    return asyncio.run(_setup())


def test_diagnostics_shape_and_tenant_scope(api):
    _new_job("tenant-a")
    r = api.get("/api/system/workers", headers=_hdr("tenant-a"))
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["queue_depth"] == 1
    assert d["running"] == 0
    assert d["terminal"] == {"succeeded": 0, "partial": 0, "failed": 0, "cancelled": 0}
    assert d["stale_running"] == 0
    assert "job_id" not in d and "error" not in d and "payload" not in d

    other = api.get("/api/system/workers", headers=_hdr("tenant-b"))
    assert other.status_code == 200, other.text
    assert other.json()["queue_depth"] == 0


def test_system_admin_sees_fleet_counts(api):
    _new_job("tenant-a")
    _new_job("tenant-b")
    r = api.get("/api/system/workers", headers=_hdr("root", Role.SYSTEM_ADMIN))
    assert r.status_code == 200, r.text
    assert r.json()["queue_depth"] == 2


def test_stale_running_jobs_are_counted(api):
    _new_job("tenant-a", status="running", heartbeat=True)
    d = api.get("/api/system/workers", headers=_hdr("tenant-a")).json()
    assert d["running"] == 1
    assert d["stale_running"] == 1
    assert d["oldest_queued_age_s"] is None


def test_running_job_with_worker_id_does_not_500(api):
    import apps.api.db as db_mod
    from apps.api.models import Job

    async def _add() -> None:
        async with db_mod.get_sessionmaker()() as db:
            db.add(Job(id="job_live", type="PROCESS_EVIDENCE", entity_type="session", entity_id="s", team_id="tenant-a",
                       status="running", worker_id="worker-A", heartbeat_at=utcnow()))
            await db.commit()

    asyncio.run(_add())
    r = api.get("/api/system/workers", headers=_hdr("tenant-a"))
    assert r.status_code == 200, r.text
    assert r.json()["running"] == 1


def test_endpoint_requires_authentication(api):
    r = api.get("/api/system/workers")
    assert r.status_code in (401, 403), r.text


def test_diagnostics_uses_a_bounded_number_of_queries(api):
    """N+1 guard: a queue summary must not query once per job."""
    import apps.api.db as db_mod
    from apps.api.queue_diagnostics import queue_diagnostics

    for team in ("tenant-a", "tenant-b"):
        for _ in range(5):
            _new_job(team)

    statements: list[str] = []

    def before_cursor(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    async def run() -> dict:
        engine = db_mod.get_engine()
        event.listen(engine.sync_engine, "before_cursor_execute", before_cursor)
        try:
            async with db_mod.get_sessionmaker()() as db:
                return await queue_diagnostics(db, team_id="tenant-a")
        finally:
            event.remove(engine.sync_engine, "before_cursor_execute", before_cursor)

    result = asyncio.run(run())
    assert result["queue_depth"] == 5
    assert len(statements) <= 5, statements
