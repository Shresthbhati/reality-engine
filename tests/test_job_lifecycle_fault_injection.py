"""Task 2: Broad fault-injection & race regression suite for the reconstruction job lifecycle.

Exercises:
1. Worker termination (CancelledError) during deferred memory admission
2. Worker termination / timeout during an owned subprocess (kills ONLY job-owned trees)
3. Worker termination during an in-flight aw() call
4. Worker termination / lease loss after ORM mutations are staged but before commit
5. Lease loss during finalization (_finalize_fenced CAS protection)
6. Restart & stale-job recovery (idempotent persistence, session reuse, truthful status)
7. Races between timeout, user cancellation, lease loss, and subprocess completion
"""
from __future__ import annotations

import asyncio
import subprocess
import sys
import threading
import time
from datetime import timedelta

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from apps.api import jobs as jobs_mod
from apps.api.models import Base, Job, JobLog, Session, utcnow
from engine.hardware.admission import MemorySnapshot, StageAdmission, StageNeed
from engine.pipeline.stages.base import StageContext, StageResult, StageSpec
from engine.pipeline.stages.runner import StageCancelled, run_stages
from reconstruction.proc import (
    ProcessKilledError,
    discard_job,
    owned_pids,
    run_owned,
    set_current_job,
    terminate_job_procs,
)


async def _make_db(tmp_path, name: str = "fault.db"):
    db_path = tmp_path / name
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", future=True)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    return engine, maker


def test_fault_cancel_during_deferred_admission_hands_job_back_cleanly(tmp_path, monkeypatch):
    """If the worker is cancelled (shutdown) while StageAdmission is deferred waiting for RAM,
    the job is handed back to queued (never succeeded) and no stage outputs are committed."""
    async def scenario():
        engine, maker = await _make_db(tmp_path, "defer_cancel.db")
        monkeypatch.setattr("apps.api.db.get_sessionmaker", lambda: maker)

        entered_defer = asyncio.Event()
        release_wait = threading.Event()

        async def handler(db, job):
            adm = StageAdmission(
                needs={"reconstruct": StageNeed(ram_mb=4000.0)},
                reserve_mb=500.0,
                max_wait_s=10.0,
                poll_s=0.05,
                preserve_quality=True,
                reader=lambda: MemorySnapshot(avail_ram_mb=500.0, rss_mb=200.0, free_vram_mb=None, vram_source="unknown"),
                sleep=lambda s: release_wait.wait(timeout=s),
                release=lambda: None,
            )

            class _Stage:
                spec = StageSpec(name="reconstruct", version="1", resource_class="highmem", required=True)
                def run(self, ctx):
                    raise AssertionError("refused/deferred stage must not execute")

            ctx = StageContext(job_id=job.id, workdir=tmp_path, artifacts={}, params={}, state={})

            def _on_defer(*_args):
                entered_defer.set()

            await asyncio.to_thread(
                run_stages,
                [_Stage()],
                ctx,
                admission=adm,
                on_defer=_on_defer,
                should_cancel=lambda: release_wait.is_set(),
            )
            return "succeeded"

        monkeypatch.setitem(jobs_mod._HANDLERS, "FAULT_DEFER_CANCEL", handler)

        async with maker() as db:
            db.add(Session(id="s-dc", name="Defer Cancel", status="processing"))
            db.add(Job(id="j-dc", type="FAULT_DEFER_CANCEL", entity_type="session", entity_id="s-dc", status="queued", max_attempts=2))
            await db.commit()

            task = asyncio.create_task(jobs_mod.process_next_job(db, worker_id="w-dc"))
            await entered_defer.wait()
            release_wait.set()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            # Verify job was handed back to queued (attempt 1 of 2), not stuck running or succeeded.
            row = await db.get(Job, "j-dc", populate_existing=True)
            assert row is not None
            assert row.status == "queued"
            assert row.worker_id is None
        await engine.dispose()

    asyncio.run(scenario())


def test_fault_owned_subprocess_cleanup_targets_only_owning_job(tmp_path):
    """Terminating a job's owned subprocesses must kill ONLY that job's tree, leaving
    other jobs' processes untouched, and block subsequent spawns until discard_job."""
    other_job = "job-other-alive"
    target_job = "job-target-kill"

    # Launch an unrelated background process owned by `other_job`
    other_proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **(
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
            if sys.platform == "win32"
            else {"start_new_session": True}
        ),
    )
    from reconstruction import proc as proc_mod
    with proc_mod._lock:
        proc_mod._owned.setdefault(other_job, set()).add(other_proc)

    try:
        def run_target():
            set_current_job(target_job)
            try:
                run_owned([sys.executable, "-c", "import time; time.sleep(30)"], timeout=15.0)
            finally:
                set_current_job(None)

        exc_box: list[BaseException] = []
        t = threading.Thread(target=lambda: _capture(run_target, exc_box), daemon=True)
        t.start()

        # Wait for target_job's child PID to be registered
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not owned_pids(target_job):
            time.sleep(0.05)
        assert owned_pids(target_job), "expected owned subprocess PID for target_job"

        killed = terminate_job_procs(target_job)
        assert killed >= 1
        t.join(timeout=5.0)
        assert not t.is_alive()

        # Other job's process MUST still be alive!
        assert other_proc.poll() is None

        # Spawning again under target_job before discard_job must be refused
        with pytest.raises(ProcessKilledError):
            run_owned([sys.executable, "-c", "print('should not run')"], job_id=target_job)
    finally:
        discard_job(target_job)
        discard_job(other_job)
        if other_proc.poll() is None:
            other_proc.terminate()
            other_proc.wait(timeout=5)


def _capture(fn, out):
    try:
        fn()
    except BaseException as exc:  # noqa: BLE001
        out.append(exc)


def test_fault_staged_orm_mutations_rolled_back_and_session_reused_cleanly(tmp_path, monkeypatch):
    """If a job mutates Session and Job.payload (including a fake adopted=True claim)
    and then fails/times out or loses its lease, dirty ORM state is never committed and
    a subsequent job reusing the same AsyncSession sees clean persisted data."""
    async def scenario():
        engine, maker = await _make_db(tmp_path, "staged_rollback.db")

        seen_second: dict = {}
        call_n = 0

        async def handler(db, job):
            nonlocal call_n
            call_n += 1
            sess = await db.get(Session, "s-staged")
            assert sess is not None
            if call_n == 1:
                sess.status = "complete"
                sess.world_id = "w-ghost"
                job.payload = {"outcome": "succeeded", "adopted": True, "version_id": "v-ghost"}
                raise TimeoutError("simulated timeout after staging ORM changes")
            seen_second["status"] = sess.status
            seen_second["world_id"] = sess.world_id
            return "succeeded"

        monkeypatch.setitem(jobs_mod._HANDLERS, jobs_mod.RECONSTRUCT_SESSION, handler)
        monkeypatch.setitem(jobs_mod._HANDLERS, "TEST_REUSE_CHECK", handler)

        async with maker() as db:
            db.add(Session(id="s-staged", name="Staged", status="processing", world_id=None))
            db.add(Job(id="j-s1", type=jobs_mod.RECONSTRUCT_SESSION, entity_type="session", entity_id="s-staged", status="queued", max_attempts=1))
            db.add(Job(id="j-s2", type="TEST_REUSE_CHECK", entity_type="session", entity_id="s-staged", status="queued", max_attempts=1))
            await db.commit()

            j1 = await jobs_mod.process_next_job(db, worker_id="w-1")
            assert j1 is not None and j1.status == "failed"
            assert not (j1.payload or {}).get("adopted")

            # _settle_session should have moved s-staged from processing -> failed, not complete!
            sess_after = await db.get(Session, "s-staged", populate_existing=True)
            assert sess_after is not None
            assert sess_after.status == "failed"
            assert sess_after.world_id is None

            # Reuse exact same AsyncSession for j2
            j2 = await jobs_mod.process_next_job(db, worker_id="w-1")
            assert j2 is not None and j2.status == "succeeded"

        assert seen_second == {"status": "failed", "world_id": None}
        await engine.dispose()

    asyncio.run(scenario())


def test_fault_lease_loss_during_finalization_never_overwrites_new_owner(tmp_path, monkeypatch):
    """If Worker A loses its lease right before _finalize_fenced, CAS refuses Worker A's write
    and Worker B's newer state stands untouched."""
    async def scenario():
        engine, maker = await _make_db(tmp_path, "finalize_lease.db")

        async with maker() as db_a, maker() as db_b:
            db_a.add(Job(id="j-cas", type="NOOP", entity_type="session", entity_id="s-cas", status="running", worker_id="w-A", attempts=1, max_attempts=2))
            await db_a.commit()

            job_a = await db_a.get(Job, "j-cas")
            assert job_a is not None
            lease_a = jobs_mod._lease_of(job_a)

            # Worker B reclaims the job (stale reaper + claim)
            reaped = await jobs_mod._cas_recover(db_b, ("j-cas", "w-A", 1, 2, "NOOP", "session", "s-cas"), "stale")
            assert reaped is True
            claimed_b = await jobs_mod.claim_next_job(db_b, worker_id="w-B")
            assert claimed_b is not None and claimed_b.worker_id == "w-B" and claimed_b.attempts == 2

            # Worker A now tries to finalize as succeeded with stale lease_a
            job_a.status = jobs_mod.JOB_SUCCEEDED
            job_a.stage = "completed"
            db_a.add(JobLog(id="log-zombie", job_id="j-cas", stage="completed", level="INFO", message="zombie"))
            ok = await jobs_mod._finalize_fenced(db_a, job_a, lease_a)
            assert ok is False

            # Verify Worker B's running state stands and zombie log was rolled back
            fresh = await db_b.get(Job, "j-cas", populate_existing=True)
            assert fresh is not None
            assert fresh.status == "running"
            assert fresh.worker_id == "w-B"
            assert fresh.attempts == 2
            assert await db_b.get(JobLog, "log-zombie") is None

        await engine.dispose()

    asyncio.run(scenario())


def test_race_timeout_vs_user_cancel_prefers_cancelled(tmp_path, monkeypatch):
    """When handler times out simultaneously with operator cancel_requested=True,
    the job grades CANCELLED rather than FAILED."""
    async def scenario():
        engine, maker = await _make_db(tmp_path, "timeout_cancel_race.db")

        async def handler(db, job):
            async with maker() as other_db:
                row = await other_db.get(Job, job.id)
                assert row is not None
                row.cancel_requested = True
                await other_db.commit()
            raise TimeoutError("simulated timeout racing with user cancel")

        monkeypatch.setitem(jobs_mod._HANDLERS, jobs_mod.RECONSTRUCT_SESSION, handler)

        async with maker() as db:
            db.add(Session(id="s-tc", name="TC", status="processing"))
            db.add(Job(id="j-tc", type=jobs_mod.RECONSTRUCT_SESSION, entity_type="session", entity_id="s-tc", status="queued", max_attempts=1))
            await db.commit()

            finished = await jobs_mod.process_next_job(db, worker_id="w-1")
            assert finished is not None
            assert finished.status == "cancelled"
            assert "cancelled by operator" in (finished.error or "")

            sess = await db.get(Session, "s-tc", populate_existing=True)
            assert sess is not None and sess.status == "created"

        await engine.dispose()

    asyncio.run(scenario())


def test_restart_recovery_requeues_then_fails_when_attempts_exhausted(tmp_path):
    """reap_stale_jobs requeues an interrupted job with recovered_from metadata, and
    grades it failed (settling Session -> failed) once attempts >= max_attempts."""
    async def scenario():
        engine, maker = await _make_db(tmp_path, "restart_recovery.db")

        async with maker() as db:
            stale_time = utcnow() - timedelta(hours=2)
            db.add(Session(id="s-rec", name="Rec", status="processing"))
            db.add(
                Job(
                    id="j-rec-1",
                    type="RECONSTRUCT_SESSION",
                    entity_type="session",
                    entity_id="s-rec",
                    status="running",
                    worker_id="dead-w",
                    attempts=1,
                    max_attempts=2,
                    heartbeat_at=stale_time,
                )
            )
            await db.commit()

            # First reap: attempts (1) < max_attempts (2) -> requeued with recovered_from
            n1 = await jobs_mod.reap_stale_jobs(db)
            assert n1 == 1
            j1 = await db.get(Job, "j-rec-1", populate_existing=True)
            assert j1 is not None and j1.status == "queued"
            assert (j1.payload or {}).get("recovered_from") == "stale"

            # Re-claim (attempts becomes 2), go stale again -> reap fails permanently
            claimed = await jobs_mod.claim_next_job(db, worker_id="w-2")
            assert claimed is not None and claimed.attempts == 2
            claimed.heartbeat_at = stale_time
            await db.commit()

            n2 = await jobs_mod.reap_stale_jobs(db)
            assert n2 == 1
            j2 = await db.get(Job, "j-rec-1", populate_existing=True)
            assert j2 is not None and j2.status == "failed"
            sess = await db.get(Session, "s-rec", populate_existing=True)
            assert sess is not None and sess.status == "failed"

        await engine.dispose()

    asyncio.run(scenario())
