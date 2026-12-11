"""Job diagnostics must explain resource-admission refusals actionably."""

from __future__ import annotations

import asyncio
import importlib

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("aiosqlite")

from apps.api.models import Job, JobStageRun, utcnow
from apps.api.observability_service import get_job_diagnostics


@pytest.fixture()
def db_maker(tmp_path, monkeypatch):
    db_file = tmp_path / "diag_admission.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "artifacts"))
    import apps.api.db as db_mod
    importlib.reload(db_mod)
    asyncio.run(db_mod.init_db())
    yield db_mod.get_sessionmaker()
    asyncio.run(db_mod.dispose_db())


def test_diagnostics_surfaces_admission_refusal_numbers(db_maker):
    job_id = "job_admission_case"

    async def setup():
        async with db_maker() as db:
            db.add(Job(id=job_id, type="RECONSTRUCT_SESSION", entity_type="session", entity_id="ses_1",
                       status="failed", error="admission refused: RAM: need 2500 MB + 768 MB reserve, 1903 MB available"))
            db.add(JobStageRun(
                id="jsr_adm", job_id=job_id, team_id="t1", name="depth", version="1",
                inputs_hash="a" * 64, status="failed", attempt=1,
                metrics={"admission_need_ram_mb": 2500.0, "admission_need_vram_mb": 0.0,
                         "admission_waited_s": 30.0, "admission_refused": 1.0},
                warnings=[], error="admission refused: RAM: need 2500 MB + 768 MB reserve, 1903 MB available",
                started_at=utcnow(), ended_at=utcnow(),
            ))
            await db.commit()
        async with db_maker() as db:
            job = await db.get(Job, job_id)
            return await get_job_diagnostics(db, job)

    diag = asyncio.run(setup())
    assert len(diag["admission"]) == 1
    entry = diag["admission"][0]
    assert entry["stage"] == "depth"
    assert entry["refused"] is True
    assert entry["need_ram_mb"] == 2500.0
    assert entry["waited_s"] == 30.0
    assert "need 2500 MB" in entry["error"]


def test_diagnostics_has_empty_admission_for_healthy_jobs(db_maker):
    async def setup():
        async with db_maker() as db:
            db.add(Job(id="job_ok", type="PROCESS_EVIDENCE", entity_type="evidence", entity_id="ev_1",
                       status="succeeded"))
            db.add(JobStageRun(id="jsr_ok", job_id="job_ok", team_id="t1", name="evidence_resolve",
                               version="1", inputs_hash="b" * 64, status="succeeded", attempt=1,
                               metrics={"rmse": 0.1}, warnings=[], started_at=utcnow()))
            await db.commit()
        async with db_maker() as db:
            job = await db.get(Job, "job_ok")
            return await get_job_diagnostics(db, job)

    assert asyncio.run(setup())["admission"] == []
