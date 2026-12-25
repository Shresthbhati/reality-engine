"""Stage contract: required outputs are enforced and only idempotent stages are retried."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from engine.pipeline.stages.base import StageContext, StageResult, StageSpec
from engine.pipeline.stages.runner import run_stages


def _result(name, status="succeeded", outputs=None):
    now = datetime.now(timezone.utc)
    return StageResult(name=name, status=status, inputs_hash="", outputs=dict(outputs or {}), metrics={}, warnings=[], error=None,
                       started_at=now, ended_at=now, peak_rss_mb=None)


class Fn:
    def __init__(self, spec, fn):
        self.spec, self.fn, self.calls = spec, fn, 0

    def run(self, ctx):
        self.calls += 1
        return self.fn(self.calls)


def _ctx(tmp_path: Path):
    return StageContext(job_id="j", workdir=tmp_path, artifacts={}, params={})


def test_success_without_required_outputs_is_failed(tmp_path):
    st = Fn(StageSpec("a", "1", "cpu", True, requires_outputs=("world",)), lambda n: _result("a", "succeeded", {}))
    m = run_stages([st], _ctx(tmp_path))
    assert m.stages[0].status == "failed" and "world" in m.stages[0].error
    assert m.grade([st.spec]) == "failed"


def test_required_outputs_present_passes(tmp_path):
    st = Fn(StageSpec("a", "1", "cpu", True, requires_outputs=("world",)), lambda n: _result("a", "succeeded", {"world": "h"}))
    assert run_stages([st], _ctx(tmp_path)).stages[0].status == "succeeded"


def test_idempotent_stage_is_retried_and_records_attempts(tmp_path):
    def flaky(n):
        if n < 3:
            raise RuntimeError("transient")
        return _result("a")

    st = Fn(StageSpec("a", "1", "cpu", True, idempotent=True, retries=2), flaky)
    m = run_stages([st], _ctx(tmp_path))
    assert st.calls == 3 and m.stages[0].status == "succeeded" and m.stages[0].metrics["attempts"] == 3.0


def test_non_idempotent_stage_is_never_retried(tmp_path):
    def boom(n):
        raise RuntimeError("x")

    st = Fn(StageSpec("a", "1", "cpu", True, retries=5), boom)  # retries ignored without idempotent=True
    m = run_stages([st], _ctx(tmp_path))
    assert st.calls == 1 and m.stages[0].status == "failed"


def test_stage_deadline_fails_the_stage_and_is_never_retried(tmp_path):
    import threading

    release = threading.Event()

    def slow(n):
        release.wait(5)
        return _result("a")

    st = Fn(StageSpec("a", "1", "cpu", True, idempotent=True, retries=3), slow)
    try:
        m = run_stages([st], _ctx(tmp_path), stage_timeouts={"a": 0.1})
    finally:
        release.set()
    assert st.calls == 1  # abandoned, not retried, even though idempotent
    r = m.stages[0]
    assert r.status == "failed" and "deadline" in r.error and r.metrics["timed_out"] == 1.0


def test_stage_without_a_deadline_runs_inline(tmp_path):
    st = Fn(StageSpec("a", "1", "cpu", True), lambda n: _result("a"))
    assert run_stages([st], _ctx(tmp_path), stage_timeouts={"other": 0.1}).stages[0].status == "succeeded"


def test_stage_timeouts_env_is_parsed_and_malformed_entries_are_ignored(monkeypatch):
    from apps.api.jobs import _stage_timeouts

    monkeypatch.setenv("RE_STAGE_TIMEOUTS_S", "reconstruct=3600, compile_validate=300,bad,x=notnum,y=-1")
    assert _stage_timeouts() == {"reconstruct": 3600.0, "compile_validate": 300.0}
    monkeypatch.delenv("RE_STAGE_TIMEOUTS_S")
    assert _stage_timeouts() == {}


def test_retries_exhausted_is_failed(tmp_path):
    def boom(n):
        raise RuntimeError("x")

    st = Fn(StageSpec("a", "1", "cpu", True, idempotent=True, retries=1), boom)
    m = run_stages([st], _ctx(tmp_path))
    assert st.calls == 2 and m.stages[0].status == "failed"


# ---- cooperative cancellation: an abandoned stage is told to stop and its late result is never accepted -----------------------

class _MemStore:
    def __init__(self):
        self.rows = {}

    def lookup(self, job_id, name, inputs_hash):
        return self.rows.get((job_id, name, inputs_hash))

    def record(self, job_id, result):
        self.rows[(job_id, result.name, result.inputs_hash)] = result


def test_deadline_sets_the_stage_cancel_event_and_a_late_result_is_discarded(tmp_path):
    import threading

    saw_cancel, finished = threading.Event(), threading.Event()

    class Straggler:
        spec = StageSpec("slow", "1", "cpu", False)

        def run(self, ctx):
            ctx.cancel.wait(5)  # a cooperative stage notices the runner's stop request ...
            if ctx.cancelled:
                saw_cancel.set()
            finished.set()
            return _result("slow", "succeeded", {"late": "x" * 64})  # ... but may still return a "successful" result

    nxt = Fn(StageSpec("next", "1", "cpu", False), lambda n: _result("next"))
    store, ctx = _MemStore(), _ctx(tmp_path)
    m = run_stages([Straggler(), nxt], ctx, checkpoints=store, stage_timeouts={"slow": 0.1})
    assert saw_cancel.wait(5) and finished.wait(5)  # the straggler observed cancellation and then returned
    slow = m.stages[0]
    assert slow.status == "failed" and slow.metrics["timed_out"] == 1.0 and slow.outputs == {}
    assert "late" not in ctx.artifacts and "late" not in {k for r in m.stages for k in r.outputs}
    assert all(r.status != "succeeded" for k, r in store.rows.items() if k[1] == "slow")  # nothing reusable was checkpointed
    assert m.stages[1].status == "succeeded"  # the next stage is not born cancelled
    assert m.grade([Straggler.spec, nxt.spec]) == "partial"


def test_check_cancel_raises_only_for_the_abandoned_attempt(tmp_path):
    import pytest

    from engine.pipeline.stages.base import StageAbandoned

    ctx = _ctx(tmp_path)
    ctx.check_cancel()  # not cancelled: no-op
    ctx.cancel.set()
    with pytest.raises(StageAbandoned):
        ctx.check_cancel()

    seen = []
    st = Fn(StageSpec("a", "1", "cpu", True), lambda n: seen.append(1) or _result("a"))
    parent = _ctx(tmp_path)
    parent.cancel.set()  # the runner hands every attempt a fresh event, never the parent's
    assert run_stages([st], parent).stages[0].status == "succeeded"


# ---- checkpoint resumption is keyed to inputs, params and stage version ---------------------------------------------------------

def _chain(version_down="1"):
    up = Fn(StageSpec("up", "1", "cpu", True, requires_outputs=("x",)),
            lambda n: _result("up", "succeeded", {"x": "h" * 64}))
    down = Fn(StageSpec("down", version_down, "cpu", True, inputs=("x",)), lambda n: _result("down", "succeeded", {"y": "y" * 64}))
    return up, down


def _go(tmp_path, stages, store, params=None):
    ctx = StageContext(job_id="j", workdir=tmp_path, artifacts={}, params=dict(params or {}))
    return run_stages(stages, ctx, checkpoints=store)


def test_resume_reuses_only_when_declared_inputs_params_and_version_are_unchanged(tmp_path):
    store = _MemStore()
    up, down = _chain()
    _go(tmp_path, [up, down], store, {"seed": "A"})
    _go(tmp_path, [up, down], store, {"seed": "A"})
    assert (up.calls, down.calls) == (1, 1)  # identical run: both resumed

    _go(tmp_path, [up, down], store, {"seed": "B"})
    assert (up.calls, down.calls) == (2, 2)  # a param change invalidates

    up2, down2 = _chain(version_down="2")
    _go(tmp_path, [up2, down2], store, {"seed": "A"})
    assert (up2.calls, down2.calls) == (0, 1)  # a version bump re-runs only that stage; upstream stays resumed


def test_changed_declared_input_artifact_invalidates_the_downstream_checkpoint(tmp_path):
    store = _MemStore()
    out = {"v": "a" * 64}
    up = Fn(StageSpec("up", "1", "cpu", True), lambda n: _result("up", "succeeded", {"x": out["v"]}))
    down = Fn(StageSpec("down", "1", "cpu", True, inputs=("x",)), lambda n: _result("down", "succeeded", {"y": "y" * 64}))
    store_up = store

    class NoUpCache(_MemStore):  # force `up` to re-run so only its OUTPUT changes, isolating the downstream key
        def lookup(self, job_id, name, inputs_hash):
            return None if name == "up" else store_up.lookup(job_id, name, inputs_hash)

        def record(self, job_id, result):
            store_up.record(job_id, result)

    _go(tmp_path, [up, down], NoUpCache())
    out["v"] = "b" * 64
    _go(tmp_path, [up, down], NoUpCache())
    assert down.calls == 2  # same params/version, different input artifact hash -> miss
    out["v"] = "b" * 64
    _go(tmp_path, [up, down], NoUpCache())
    assert down.calls == 2  # same input artifact again -> hit


def test_a_failed_checkpoint_is_never_resumed(tmp_path):
    store = _MemStore()

    def flaky(n):
        if n == 1:
            raise RuntimeError("boom")
        return _result("a")

    st = Fn(StageSpec("a", "1", "cpu", True), flaky)
    assert _go(tmp_path, [st], store).stages[0].status == "failed"
    assert _go(tmp_path, [st], store).stages[0].status == "succeeded" and st.calls == 2
