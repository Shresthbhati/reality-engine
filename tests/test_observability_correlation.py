"""Tests for correlation ID propagation through the observability service.

Correlation IDs thread a single job's events from ingestion through
reconstruction, persistence, and export so every log line carries the same id.
"""

from __future__ import annotations

import asyncio
import importlib

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
pytest.importorskip("aiosqlite")

from engine.core.logging import (
    get_logger, set_correlation_id, get_correlation_id,
    clear_correlation_id, correlation_id as cid_ctx,
    LogLevel, LogEntry, sanitize_context,
)
from apps.api.observability_service import (
    record_job_log, record_job_metric, record_artifact_generation,
    record_persistence_failure, record_queue_delay, record_lifecycle_transition,
    get_job_logs, get_job_metrics, get_dashboard_contract,
)
from apps.api.models import Job, JobLog, new_id, utcnow


@pytest.fixture()
def db_session(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}")
    import apps.api.db as db_mod
    importlib.reload(db_mod)
    return db_mod


async def _init_db(db_session):
    await db_session.init_db()


async def _make_job(db_session, job_id="job_corr_1", status="running"):
    await _init_db(db_session)
    maker = db_session.get_sessionmaker()
    async with maker() as db:
        j = Job(id=job_id, team_id="tenant-a", type="RECONSTRUCT_SESSION",
                entity_type="session", entity_id="sess_1", status=status,
                created_at=utcnow(), started_at=utcnow())
        db.add(j)
        await db.commit()
        return j.id


def test_correlation_id_context_manager():
    clear_correlation_id()
    assert get_correlation_id() is None
    with cid_ctx("job-123"):
        assert get_correlation_id() == "job-123"
        with cid_ctx("job-456"):
            assert get_correlation_id() == "job-456"
        assert get_correlation_id() == "job-123"
    assert get_correlation_id() is None


def test_set_get_clear_correlation_id():
    clear_correlation_id()
    set_correlation_id("cid-abc")
    assert get_correlation_id() == "cid-abc"
    clear_correlation_id()
    assert get_correlation_id() is None


def test_log_entry_includes_correlation_id():
    entry = LogEntry(
        timestamp="2024-01-01T12:00:00Z", level="INFO", module="test",
        message="hello", context={"k": "v"}, correlation_id="cid-123",
    )
    data = entry.to_json()
    assert '"correlation_id": "cid-123"' in data


def test_logger_propagates_contextvar_correlation_id():
    clear_correlation_id()
    logger = get_logger("test.corr", min_level=LogLevel.DEBUG)
    set_correlation_id("ctx-cid-1")
    logger.info("message with implicit correlation", context={"k": "v"})
    clear_correlation_id()


def test_sanitize_context_redacts_sensitive_keys():
    ctx = {
        "filename": "/tmp/secret_photo.jpg",
        "artifact_uri": "sha256://deadbeef",
        "session_id": "sess_abc123",
        "checksum": "a1b2c3d4",
        "normal_key": "safe value",
        "nested": {"password": "hunter2", "public": "ok"},
    }
    out = sanitize_context(ctx)
    assert out["filename"].startswith("<redacted:")
    assert "secret_photo" not in out["filename"]
    assert out["artifact_uri"].startswith("<redacted:")
    assert "deadbeef" not in out["artifact_uri"]
    assert out["session_id"].startswith("<redacted:")
    assert out["checksum"].startswith("<redacted:")
    assert out["normal_key"] == "safe value"
    assert out["nested"]["password"].startswith("<redacted:")
    assert out["nested"]["public"] == "ok"


def test_sanitize_context_none():
    assert sanitize_context(None) is None


@pytest.mark.asyncio
async def test_record_and_retrieve_logs_with_correlation_id(db_session):
    job_id = await _make_job(db_session)
    cid = "corr-job-1"
    maker = db_session.get_sessionmaker()
    async with maker() as db:
        await record_job_log(db, job_id,
            "Stage started", stage="reconstruct", level="INFO",
            correlation_id=cid,
            context={"photos": 5},
        )
        await db.commit()

    logs = await get_job_logs(db, job_id)
    assert len(logs) >= 1
    found = [l for l in logs if l.get("context", {}).get("correlation_id") == cid]
    assert len(found) == 1
    assert found[0]["message"] == "Stage started"
    assert found[0]["stage"] == "reconstruct"


@pytest.mark.asyncio
async def test_record_job_metric(db_session):
    job_id = await _make_job(db_session)
    maker = db_session.get_sessionmaker()
    async with maker() as db:
        await record_job_metric(db, job_id, "stage_duration_s", 25.5, "seconds",
                                stage="reconstruct", correlation_id="cid-metric")
        await db.commit()

    logs = await get_job_logs(db, job_id)
    metric_logs = [l for l in logs if l.get("context", {}).get("metric") == "stage_duration_s"]
    assert len(metric_logs) == 1
    assert metric_logs[0]["context"]["value"] == 25.5
    assert metric_logs[0]["context"]["unit"] == "seconds"


@pytest.mark.asyncio
async def test_record_artifact_generation(db_session):
    job_id = await _make_job(db_session)
    maker = db_session.get_sessionmaker()
    async with maker() as db:
        await record_artifact_generation(
            db, job_id, "sha256://abc123points.ply", 4096,
            stage="compile_validate", correlation_id="cid-artifact")
        await db.commit()

    logs = await get_job_logs(db, job_id)
    arts = [l for l in logs if l.get("context", {}).get("artifact_uri")]
    assert len(arts) == 1
    assert arts[0]["context"]["size_bytes"] == 4096


@pytest.mark.asyncio
async def test_record_persistence_failure(db_session):
    job_id = await _make_job(db_session)
    maker = db_session.get_sessionmaker()
    async with maker() as db:
        await record_persistence_failure(
            db, job_id, "version commit rejected",
            stage="changeset_commit", failure_kind="version_commit_failed",
            correlation_id="cid-persist")
        await db.commit()

    logs = await get_job_logs(db, job_id)
    fails = [l for l in logs if l.get("context", {}).get("persistence_failure")]
    assert len(fails) == 1
    assert fails[0]["level"] == "ERROR"
    assert fails[0]["context"]["failure_kind"] == "version_commit_failed"


@pytest.mark.asyncio
async def test_record_queue_delay(db_session):
    job_id = await _make_job(db_session)
    maker = db_session.get_sessionmaker()
    async with maker() as db:
        await record_queue_delay(db, job_id, 12.5, stage="queued", correlation_id="cid-queue")
        await db.commit()

    logs = await get_job_logs(db, job_id)
    delays = [l for l in logs if l.get("context", {}).get("queue_delay")]
    assert len(delays) == 1
    assert delays[0]["context"]["waited_s"] == 12.5


@pytest.mark.asyncio
async def test_record_lifecycle_transition(db_session):
    job_id = await _make_job(db_session)
    maker = db_session.get_sessionmaker()
    async with maker() as db:
        await record_lifecycle_transition(
            db, job_id, "queued", "running", stage=None, correlation_id="cid-life")
        await db.commit()

    logs = await get_job_logs(db, job_id)
    trans = [l for l in logs if l.get("context", {}).get("lifecycle_transition")]
    assert len(trans) == 1
    assert trans[0]["context"]["from_status"] == "queued"
    assert trans[0]["context"]["to_status"] == "running"


@pytest.mark.asyncio
async def test_get_job_metrics_aggregates(db_session):
    job_id = await _make_job(db_session)
    maker = db_session.get_sessionmaker()
    async with maker() as db:
        await record_job_metric(db, job_id, "stage_duration_s", 10.0, "seconds",
                                stage="reconstruct", correlation_id="cid-m")
        await record_artifact_generation(db, job_id, "sha256://x", 100,
                                         stage="reconstruct", correlation_id="cid-m")
        await record_queue_delay(db, job_id, 3.0, correlation_id="cid-m")
        await record_lifecycle_transition(db, job_id, None, "queued", correlation_id="cid-m")
        await db.commit()

    async with maker() as db:
        j = await db.get(Job, job_id)
    metrics = await get_job_metrics(db, j)
    assert metrics["job_id"] == job_id
    assert metrics["queue_delay_count"] == 1
    assert metrics["total_queue_delay_s"] == 3.0
    assert metrics["artifact_count"] == 1
    assert len(metrics["lifecycle_transitions"]) == 1


def test_dashboard_contract_shape():
    contract = get_dashboard_contract()
    assert contract["contract_version"] == "1.0"
    assert "events" in contract
    assert "job_log" in contract["events"]
    assert "job_metric" in contract["events"]
    assert "artifact_generation" in contract["events"]
    assert "persistence_failure" in contract["events"]
    assert "queue_delay" in contract["events"]
    assert "lifecycle_transition" in contract["events"]
    assert "sanitization" in contract
    assert "correlation_id" in contract
    assert contract["sanitization"]["sensitive_keys_redacted"] is True
