"""An idle API must not keep a finished (or failed) reconstruction's models: the next job's admission needs the memory."""
from __future__ import annotations

import pytest

import apps.api.jobs as jobs
from engine.hardware.model_pool import default_pool
from tests.test_dead_worker_recovery import _add_running, _reap, env  # noqa: F401 -- temp-database fixture

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("fails", [False, True])
async def test_pooled_models_are_unloaded_after_a_reconstruction(env, monkeypatch, fails):  # noqa: F811
    unloaded = []

    class Model:
        def unload(self):
            unloaded.append(True)

    async def handler(db, job):
        with default_pool().acquire("release-test", lambda name: Model(), vram_mb=1):
            pass
        if fails:
            raise RuntimeError("stage failed")
        return "succeeded"

    monkeypatch.setitem(jobs._HANDLERS, jobs.RECONSTRUCT_SESSION, handler)
    await _add_running(env, job_type=jobs.RECONSTRUCT_SESSION)
    assert await _reap(env) == 1                                    # back to queued, so it can be claimed
    async with env() as db:
        await jobs.process_next_job(db, worker_id="worker-B")
    assert unloaded == [True] and "release-test" not in default_pool().loaded()
