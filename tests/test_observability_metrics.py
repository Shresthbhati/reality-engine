"""Tests for execution metrics tracking (CPU, RAM, GPU, stage duration,
queue delay, artifact generation) in the observability service."""

from __future__ import annotations

import asyncio
import importlib

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
pytest.importorskip("aiosqlite")

from apps.api.observability_service import (
    record_job_metric, record_artifact_generation, record_queue_delay,
    record_persistence_failure, record_lifecycle_transition, get_job_metrics,
)
from apps.api.models import Job, utcnow


@pytest.fixture()
def db_session(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}")
    import apps.api.db as db_mod
    importlib.reload(db_mod)
    return db_mod


async def _init_db(db_session):
    await db_session.init_db()


async def _make_job(db_session, job_id="job_metrics_1"):
    await _init_db(db_session)
    maker = db_session.get_sessionmaker()
    async with maker() as db:
        j = Job(id=job_id, team_id="tenant-a", type="RECONSTRUCT_SESSION",
                entity_type="session", entity_id="sess_m", status="running",
                created_at=utcnow(), started_at=utcnow())
        db.add(j)
        await db.commit()
        return j.id


@pytest.mark.asyncio
async def test_metric_event_recorded_and_retrieved(db_session):
    job_id = await _make_job(db_session)
    maker = db_session.get_sessionmaker()
    async with maker() as db:
        await record_job_metric(db, job_id, "ram_used_mb", 1024.0, "MB",
                                stage="reconstruct", correlation_id="cid-m")
        await db.commit()

    async with maker() as db:
        j = await db.get(Job, job_id)
    metrics = await get_job_metrics(db, j)
    metric_events = metrics["metric_events"]
    ram_events = [e for e in metric_events if e.get("context", {}).get("metric") == "ram_used_mb"]
    assert len(ram_events) == 1
    assert ram_events[0]["context"]["value"] == 1024.0


@pytest.mark.asyncio
async def test_artifact_generation_tracked(db_session):
    job_id = await _make_job(db_session)
    maker = db_session.get_sessionmaker()
    async with maker() as db:
        await record_artifact_generation(db, job_id, "sha256://points", 5000,
                                         stage="compile_validate", correlation_id="cid-a")
        await record_artifact_generation(db, job_id, "sha256://cameras", 2000,
                                         stage="compile_validate", correlation_id="cid-a")
        await db.commit()

    async with maker() as db:
        j = await db.get(Job, job_id)
    metrics = await get_job_metrics(db, j)
    assert metrics["artifact_count"] == 2
    assert len(metrics["artifacts"]) == 2
    sizes = {a["size_bytes"] for a in metrics["artifacts"]}
    assert sizes == {5000, 2000}


@pytest.mark.asyncio
async def test_queue_delay_tracked(db_session):
    job_id = await _make_job(db_session)
    maker = db_session.get_sessionmaker()
    async with maker() as db:
        await record_queue_delay(db, job_id, 5.0, correlation_id="cid-q")
        await record_queue_delay(db, job_id, 7.5, correlation_id="cid-q")
        await db.commit()

    async with maker() as db:
        j = await db.get(Job, job_id)
    metrics = await get_job_metrics(db, j)
    assert metrics["queue_delay_count"] == 2
    assert metrics["total_queue_delay_s"] == 12.5


@pytest.mark.asyncio
async def test_persistence_failure_tracked(db_session):
    job_id = await _make_job(db_session)
    maker = db_session.get_sessionmaker()
    async with maker() as db:
        await record_persistence_failure(db, job_id, "commit rejected",
                                         stage="changeset_commit",
                                         failure_kind="version_commit_failed",
                                         correlation_id="cid-p")
        await db.commit()

    async with maker() as db:
        j = await db.get(Job, job_id)
    metrics = await get_job_metrics(db, j)
    assert metrics["persistence_failure_count"] == 1
    assert metrics["persistence_failures"][0]["failure_kind"] == "version_commit_failed"


@pytest.mark.asyncio
async def test_lifecycle_transitions_tracked(db_session):
    job_id = await _make_job(db_session)
    maker = db_session.get_sessionmaker()
    async with maker() as db:
        await record_lifecycle_transition(db, job_id, None, "queued", correlation_id="cid-l")
        await record_lifecycle_transition(db, job_id, "queued", "running", correlation_id="cid-l")
        await record_lifecycle_transition(db, job_id, "running", "succeeded", correlation_id="cid-l")
        await db.commit()

    async with maker() as db:
        j = await db.get(Job, job_id)
    metrics = await get_job_metrics(db, j)
    assert len(metrics["lifecycle_transitions"]) == 3
    to_statuses = [t["to"] for t in metrics["lifecycle_transitions"]]
    assert to_statuses == ["queued", "running", "succeeded"]
