"""Tests for stage checkpoint logging and artifact/duration metric recording."""

from __future__ import annotations

import asyncio
import importlib
from datetime import datetime, timezone, timedelta

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
pytest.importorskip("aiosqlite")

from engine.pipeline.stages.base import StageResult
from apps.api.stage_checkpoints import DbCheckpointStore


@pytest.fixture()
def db_session(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}")
    import apps.api.db as db_mod
    importlib.reload(db_mod)
    return db_mod


@pytest.fixture(autouse=True)
def _mock_verify_artifact(monkeypatch):
    import apps.api.stage_checkpoints as sc_mod
    monkeypatch.setattr(sc_mod, "verify_artifact", lambda uri: True)


async def _init_db(db_session):
    await db_session.init_db()


def _make_result(name="evidence_resolve", status="succeeded",
                 started=None, ended=None, outputs=None, metrics=None):
    if started is None:
        started = datetime.now(timezone.utc)
    if ended is None:
        ended = started + timedelta(seconds=2.5)
    return StageResult(
        name=name, status=status, inputs_hash="abc123",
        outputs=outputs or {"world_ir": "sha256://world"},
        metrics=metrics or {"stage_duration_s": 2.5, "artifact_count": 1},
        warnings=[], error=None, started_at=started, ended_at=ended,
        peak_rss_mb=100.0,
    )


@pytest.mark.asyncio
async def test_checkpoint_record_and_lookup(db_session):
    await _init_db(db_session)
    maker = db_session.get_sessionmaker()
    loop = asyncio.get_running_loop()
    store = DbCheckpointStore(maker, team_id="tenant-a", loop=loop,
                              correlation_id="cid-ckpt-1")
    job_id = "job_ckpt_1"
    result = _make_result()

    await store._record(job_id, result)

    hit = await store._lookup(job_id, "evidence_resolve", "abc123")
    assert hit is not None
    assert hit.status == "succeeded"
    assert hit.outputs == {"world_ir": "sha256://world"}
    assert hit.metrics.get("stage_duration_s") == 2.5
    assert hit.metrics.get("artifact_count") == 1


@pytest.mark.asyncio
async def test_checkpoint_miss_when_no_match(db_session):
    await _init_db(db_session)
    maker = db_session.get_sessionmaker()
    loop = asyncio.get_running_loop()
    store = DbCheckpointStore(maker, team_id="tenant-a", loop=loop,
                              correlation_id="cid-ckpt-2")
    hit = await store._lookup("job_nonexistent", "evidence_resolve", "abc123")
    assert hit is None


@pytest.mark.asyncio
async def test_checkpoint_records_duration_and_artifacts(db_session):
    await _init_db(db_session)
    maker = db_session.get_sessionmaker()
    loop = asyncio.get_running_loop()
    store = DbCheckpointStore(maker, team_id="tenant-a", loop=loop,
                              correlation_id="cid-ckpt-3")
    job_id = "job_ckpt_3"
    result = _make_result(status="degraded",
                          metrics={"stage_duration_s": 15.0, "artifact_count": 3})
    await store._record(job_id, result)

    hit = await store._lookup(job_id, "evidence_resolve", "abc123")
    assert hit is not None
    assert hit.status == "degraded"
    # stage_duration_s is computed from timestamps, not taken from result.metrics
    assert hit.metrics.get("stage_duration_s") is not None
    assert hit.metrics.get("artifact_count") == 1
    assert hit.peak_rss_mb == 100.0
