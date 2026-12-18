"""Dedicated regression tests for abandoned stage threads and aw() race safety in apps/api/jobs.py."""
from __future__ import annotations

import asyncio
import inspect
import threading
import warnings

import pytest

from apps.api.jobs import _make_abandoned_aw, _run_reconstruct_session
from apps.api.models import Job


def test_aw_rejects_and_closes_coro_when_already_abandoned():
    async def scenario():
        loop = asyncio.get_running_loop()
        abandoned = threading.Event()
        aw_lock = threading.Lock()
        inflight: set = set()
        aw = _make_abandoned_aw(loop, abandoned, aw_lock, inflight)

        abandoned.set()
        executed = False

        async def db_work():
            nonlocal executed
            executed = True
            return "mutated"

        coro = db_work()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            with pytest.raises(RuntimeError, match="abandoned"):
                await asyncio.to_thread(aw, coro)

        assert executed is False
        assert inspect.getcoroutinestate(coro) == inspect.CORO_CLOSED
        assert not [w for w in caught if "was never awaited" in str(w.message)]

    asyncio.run(scenario())


def test_aw_rejects_when_stage_cancellation_event_is_set():
    async def scenario():
        loop = asyncio.get_running_loop()
        abandoned = threading.Event()
        stage_cancelled = threading.Event()
        aw_lock = threading.Lock()
        inflight: set = set()
        aw = _make_abandoned_aw(
            loop,
            abandoned,
            aw_lock,
            inflight,
            get_stage_cancelled=lambda: stage_cancelled,
        )

        stage_cancelled.set()
        executed = False

        async def db_work():
            nonlocal executed
            executed = True

        with pytest.raises(RuntimeError, match="abandoned"):
            await asyncio.to_thread(aw, db_work())

        assert executed is False

    asyncio.run(scenario())


def test_aw_race_abandonment_between_scheduling_and_loop_execution():
    """If abandonment lands after run_coroutine_threadsafe submits but before the loop runs the task,
    _run_guarded() must abort on the loop without executing the inner DB coroutine."""

    async def scenario():
        loop = asyncio.get_running_loop()
        abandoned = threading.Event()
        aw_lock = threading.Lock()
        inflight: set = set()
        aw = _make_abandoned_aw(loop, abandoned, aw_lock, inflight)

        executed = False

        async def db_work():
            nonlocal executed
            executed = True
            return "mutated"

        # Queue a callback on the loop that flips `abandoned` before any subsequently
        # scheduled run_coroutine_threadsafe callback can start on the loop.
        loop_held = threading.Event()
        release_loop = threading.Event()

        def hold_and_abandon():
            loop_held.set()
            release_loop.wait(timeout=2.0)
            with aw_lock:
                abandoned.set()

        loop.call_soon(hold_and_abandon)
        coro = db_work()

        def worker():
            loop_held.wait(timeout=2.0)
            # `abandoned` is still False here, so aw() passes the pre-submit check and
            # submits _run_guarded() to `loop`, then blocks on fut.result().
            return aw(coro)

        worker_thread_exc: list[BaseException] = []
        t = threading.Thread(
            target=lambda: _capture_exc(worker, worker_thread_exc),
            daemon=True,
        )
        t.start()

        # Wait until aw() has submitted the future while hold_and_abandon is still blocking?
        # No: hold_and_abandon runs on the event loop thread itself! Wait a beat in a helper
        # thread so aw() submits before we release hold_and_abandon.
        def releaser():
            deadline = threading.Event()
            for _ in range(100):
                with aw_lock:
                    if inflight:
                        break
                deadline.wait(0.005)
            release_loop.set()

        r = threading.Thread(target=releaser, daemon=True)
        r.start()

        # Pump the loop once so hold_and_abandon + _run_guarded execute.
        await asyncio.sleep(0.05)
        t.join(timeout=2.0)
        r.join(timeout=2.0)

        assert not t.is_alive()
        assert executed is False
        assert len(worker_thread_exc) == 1
        assert isinstance(worker_thread_exc[0], RuntimeError)
        assert inspect.getcoroutinestate(coro) == inspect.CORO_CLOSED

    asyncio.run(scenario())


def _capture_exc(fn, out: list[BaseException]) -> None:
    try:
        fn()
    except BaseException as exc:  # noqa: BLE001
        out.append(exc)


def test_run_reconstruct_session_drains_inflight_aw_before_returning_on_cancel(monkeypatch):
    """When _run_reconstruct_session is cancelled while an aw() DB coroutine is in flight,
    the wrapper sets abandoned under aw_lock and drains the in-flight future before returning."""

    async def scenario():
        loop = asyncio.get_running_loop()
        coro_started = asyncio.Event()
        coro_finished = False
        straggler_exc: list[BaseException] = []
        straggler_ran_after = threading.Event()

        async def fake_inner(db, job, holder):
            nonlocal coro_finished
            aw = _make_abandoned_aw(
                loop,
                holder["abandoned"],
                holder["aw_lock"],
                holder["inflight_futures"],
            )

            async def inflight_db_op():
                nonlocal coro_finished
                coro_started.set()
                await asyncio.sleep(0.05)
                coro_finished = True

            def thread_body():
                aw(inflight_db_op())
                # Now the handler should already be abandoned; a subsequent aw() must fail.
                async def post_abandon_op():
                    raise AssertionError("post-abandon coroutine must never run")

                try:
                    aw(post_abandon_op())
                except BaseException as exc:  # noqa: BLE001
                    straggler_exc.append(exc)
                finally:
                    straggler_ran_after.set()

            t = threading.Thread(target=thread_body, daemon=True)
            t.start()
            await coro_started.wait()
            # Keep the inner handler suspended until the caller cancels it.
            await asyncio.Future()

        monkeypatch.setattr("apps.api.jobs._run_reconstruct_session_inner", fake_inner)

        job = Job(id="j-race", type="RECONSTRUCT_SESSION", entity_type="session", entity_id="s-1")
        task = asyncio.create_task(_run_reconstruct_session(None, job))  # type: ignore[arg-type]
        await coro_started.wait()
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        # By the time _run_reconstruct_session exits, the in-flight DB coroutine was drained
        # (never left running concurrently with process_next_job's AsyncSession access).
        assert coro_finished is True
        assert straggler_ran_after.wait(timeout=2.0)
        assert len(straggler_exc) == 1
        assert isinstance(straggler_exc[0], RuntimeError)

    asyncio.run(scenario())


def test_reused_session_does_not_inherit_stale_orm_mutations_from_abandoned_job(tmp_path, monkeypatch):
    """If an abandoned/timed-out handler mutates ORM rows (Session, Job) in `db` before
    abandonment, `process_next_job` must roll back and expire the session so:
    1. The dirty ORM mutations are never committed during finalization.
    2. A later job reusing the same `AsyncSession` never inherits stale ORM state."""
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from apps.api import jobs as jobs_mod
    from apps.api.models import Base, Session

    async def scenario():
        db_path = tmp_path / "abandoned_orm_reuse.db"
        engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", future=True)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        maker = async_sessionmaker(engine, expire_on_commit=False)

        observed_in_second_job: dict = {}

        async def first_job_handler(db, job):
            sess = await db.get(Session, "sess-shared")
            assert sess is not None
            # Dirty ORM state on both Session and Job without committing, then time out.
            sess.name = "STALE_DIRTY_NAME_FROM_ABANDONED_JOB"
            sess.world_id = "world-dirty"
            job.payload = {"stale": True}
            raise TimeoutError("simulated timeout after dirtying ORM")

        async def second_job_handler(db, job):
            sess = await db.get(Session, "sess-shared")
            assert sess is not None
            observed_in_second_job["name"] = sess.name
            observed_in_second_job["world_id"] = sess.world_id
            observed_in_second_job["status"] = sess.status
            return "succeeded"

        calls = 0

        async def dispatch_handler(db, job):
            nonlocal calls
            calls += 1
            if calls == 1:
                return await first_job_handler(db, job)
            return await second_job_handler(db, job)

        monkeypatch.setitem(jobs_mod._HANDLERS, "TEST_ORM_ISOLATION", dispatch_handler)

        async with maker() as db:
            db.add(Session(id="sess-shared", name="Clean Original Name", status="created", world_id=None))
            db.add(
                Job(
                    id="job-1",
                    type="TEST_ORM_ISOLATION",
                    entity_type="session",
                    entity_id="sess-shared",
                    status="queued",
                    attempts=0,
                    max_attempts=1,
                )
            )
            db.add(
                Job(
                    id="job-2",
                    type="TEST_ORM_ISOLATION",
                    entity_type="session",
                    entity_id="sess-shared",
                    status="queued",
                    attempts=0,
                    max_attempts=1,
                )
            )
            await db.commit()

            # Reuse the exact same AsyncSession `db` across both jobs (expire_on_commit=False).
            j1 = await jobs_mod.process_next_job(db, worker_id="w-1")
            assert j1 is not None
            assert j1.status == "failed"
            assert j1.payload is None or "stale" not in j1.payload

            j2 = await jobs_mod.process_next_job(db, worker_id="w-1")
            assert j2 is not None
            assert j2.status == "succeeded"

        assert observed_in_second_job == {
            "name": "Clean Original Name",
            "world_id": None,
            "status": "created",
        }
        await engine.dispose()

    asyncio.run(scenario())
