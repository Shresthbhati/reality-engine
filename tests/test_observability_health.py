"""Tests for health and readiness checks in the observability service."""

from __future__ import annotations

import asyncio
import importlib

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
pytest.importorskip("aiosqlite")

from apps.api.observability_service import get_health, get_readiness
from apps.api.models import Job, utcnow


@pytest.fixture()
def db_session(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}")
    import apps.api.db as db_mod
    importlib.reload(db_mod)
    return db_mod


async def _init_db(db_session):
    await db_session.init_db()


@pytest.mark.asyncio
async def test_get_health_ok(db_session):
    await _init_db(db_session)
    maker = db_session.get_sessionmaker()
    async with maker() as db:
        health = await get_health(db)
    assert health["status"] == "ok"
    assert "timestamp" in health
    assert "checks" in health
    db_checks = [c for c in health["checks"] if c["name"] == "db"]
    assert len(db_checks) == 1
    assert db_checks[0]["status"] == "ok"


@pytest.mark.asyncio
async def test_get_readiness_ok(db_session):
    await _init_db(db_session)
    maker = db_session.get_sessionmaker()
    async with maker() as db:
        readiness = await get_readiness(db)
    assert "ready" in readiness
    assert "timestamp" in readiness
    assert "checks" in readiness
    readiness_names = {c["name"] for c in readiness["checks"]}
    assert "db" in readiness_names
    assert "worldstore" in readiness_names


@pytest.mark.asyncio
async def test_get_health_returns_job_table_queryable(db_session):
    await _init_db(db_session)
    maker = db_session.get_sessionmaker()
    async with maker() as db:
        db.add(Job(id="job_health_1", team_id="t", type="RECONSTRUCT_SESSION",
                   entity_type="session", entity_id="s", status="queued",
                   created_at=utcnow()))
        await db.commit()
        health = await get_health(db)
    assert health["status"] == "ok"
