"""End-to-end cancellation: owned subprocesses, loop/boundary checkpoints, rollback, publication races, fresh tokens.

Deterministic: stub children are the interpreter itself; no COLMAP, no models, no sleeps used as synchronisation (files and events).
"""
from __future__ import annotations

import sys
import threading
import time
from datetime import datetime, timezone
from types import SimpleNamespace as NS

import psutil
import pytest

from engine.core.cancel import StageAbandoned, bind_cancel, checkpoint, current_cancel
from engine.pipeline.stages.base import StageContext, StageResult, StageSpec
from engine.pipeline.stages.rollback import rollback_on_abandon
from engine.pipeline.stages.runner import StageCancelled, run_stages
from reconstruction.proc import run_owned

SLEEPER = [sys.executable, "-c", "import time; time.sleep(120)"]
IGNORER = r"""
import os, signal, sys, time
for name in ("SIGTERM", "SIGBREAK"):
    if hasattr(signal, name):
        signal.signal(getattr(signal, name), signal.SIG_IGN)
open(sys.argv[1], "w").write(str(os.getpid()))
time.sleep(120)
"""
WRITER = r"""
import os, sys, time
open(sys.argv[1], "w").write(str(os.getpid()))
time.sleep(120)
"""


def _wait_file(path, timeout=30):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if path.exists() and path.read_text().strip():
            return int(path.read_text())
        time.sleep(0.02)
    raise AssertionError("child never became ready")


def _run_in_thread(fn):
    box = {}

    def go():
        try:
            box["ret"] = fn()
        except BaseException as exc:  # noqa: BLE001
            box["exc"] = exc

    t = threading.Thread(target=go)
    t.start()
    return t, box


def _ok(name, outputs=None):
    t = datetime.now(timezone.utc)
    return StageResult(name, "succeeded", "", dict(outputs or {}), {}, [], None, t, t, None)


def _ctx(tmp_path):
    return StageContext(job_id="j", workdir=tmp_path, artifacts={}, params={})


# ---- owned subprocess ---------------------------------------------------------------------------------------------------------

def test_cancel_during_subprocess_stops_exactly_that_child(tmp_path):
    ready, ev = tmp_path / "pid", threading.Event()
    bystander = psutil.Popen(SLEEPER)  # an UNRELATED process of the same kind: it must be left alone
    try:
        t, box = _run_in_thread(lambda: run_owned([sys.executable, "-c", WRITER, str(ready)], cancel=ev, capture_output=True))
        pid = _wait_file(ready)
        t0 = time.monotonic()
        ev.set()
        t.join(30)
        elapsed = time.monotonic() - t0
        assert isinstance(box.get("exc"), StageAbandoned) and "ret" not in box
        assert not psutil.pid_exists(pid) and elapsed < 10
        assert bystander.is_running() and bystander.status() != psutil.STATUS_ZOMBIE
    finally:
        bystander.kill()
        bystander.wait(10)


def test_a_child_that_ignores_graceful_stop_is_force_killed_after_the_grace_period(tmp_path, monkeypatch):
    monkeypatch.setenv("RE_PROC_GRACE_S", "0.5")
    ready, ev = tmp_path / "pid", threading.Event()
    t, box = _run_in_thread(lambda: run_owned([sys.executable, "-c", IGNORER, str(ready)], cancel=ev, capture_output=True))
    pid = _wait_file(ready)
    t0 = time.monotonic()
    ev.set()
    t.join(30)
    assert isinstance(box.get("exc"), StageAbandoned)
    assert not psutil.pid_exists(pid)
    assert time.monotonic() - t0 >= 0.4  # it WAS given the grace period before the force-stop


def test_cancel_before_spawn_never_starts_the_process(tmp_path):
    marker, ev = tmp_path / "pid", threading.Event()
    ev.set()
    with pytest.raises(StageAbandoned):
        run_owned([sys.executable, "-c", WRITER, str(marker)], cancel=ev)
    assert not marker.exists()


def test_repeated_cancellation_is_idempotent_and_refuses_further_spawns(tmp_path):
    ready, ev = tmp_path / "pid", threading.Event()
    t, box = _run_in_thread(lambda: run_owned([sys.executable, "-c", WRITER, str(ready)], cancel=ev, capture_output=True))
    pid = _wait_file(ready)
    ev.set()
    ev.set()
    t.join(30)
    assert isinstance(box.get("exc"), StageAbandoned) and not psutil.pid_exists(pid)
    ev.set()
    with pytest.raises(StageAbandoned):
        run_owned(SLEEPER, cancel=ev)


class _FlipEvent:
    """Not cancelled at the pre-spawn check, cancelled by the time the child has already finished: the completion/cancel race."""

    def __init__(self):
        self.n = 0

    def is_set(self):
        self.n += 1
        return self.n > 1


def test_cancellation_racing_process_completion_wins_and_output_is_not_returned():
    with pytest.raises(StageAbandoned):
        run_owned([sys.executable, "-c", "print('done')"], cancel=_FlipEvent(), capture_output=True, text=True)


def test_runner_deadline_stops_a_stage_blocked_in_an_owned_subprocess(tmp_path):
    ready = tmp_path / "pid"

    class Blocked:
        spec = StageSpec("colmap_like", "1", "gpu", False)

        def run(self, ctx):
            run_owned([sys.executable, "-c", WRITER, str(ready)], capture_output=True)  # picks the runner's event up implicitly
            raise AssertionError("must not return")

    m = run_stages([Blocked()], _ctx(tmp_path), stage_timeouts={"colmap_like": 1.0})
    pid = _wait_file(ready)
    end = time.monotonic() + 15
    while psutil.pid_exists(pid) and time.monotonic() < end:
        time.sleep(0.05)
    assert m.stages[0].status == "failed" and m.stages[0].metrics["timed_out"] == 1.0
    assert not psutil.pid_exists(pid)  # the abandoned stage's own child did not outlive it


# ---- cancellation primitives and fallbacks ------------------------------------------------------------------------------------

def test_stage_abandoned_is_not_absorbed_by_except_exception_fallbacks():
    started = []
    ev = threading.Event()
    ev.set()
    with bind_cancel(ev):
        with pytest.raises(StageAbandoned):
            try:
                checkpoint("multiview")
            except Exception:  # the ladder's "multi-view failed -> single-image bootstrap" shape
                started.append("fallback")
    assert started == []


def test_checkpoint_in_a_loop_stops_at_the_next_iteration_and_is_cheap():
    ev, done = threading.Event(), []
    with bind_cancel(ev):
        with pytest.raises(StageAbandoned):
            for i in range(1000):
                checkpoint("loop")
                done.append(i)
                if i == 3:
                    ev.set()
    assert done == [0, 1, 2, 3]
    assert current_cancel() is None  # binding restored on exit
    n = 200_000
    t0 = time.perf_counter()
    with bind_cancel(threading.Event()):
        for _ in range(n):
            checkpoint()
    assert (time.perf_counter() - t0) / n < 5e-6  # microseconds per call: negligible against any per-view model call


def test_a_retry_attempt_gets_a_fresh_unset_token_and_the_bound_token_is_released(tmp_path):
    seen = []

    class S:
        spec = StageSpec("a", "1", "cpu", True, idempotent=True, retries=1)

        def run(self, ctx):
            seen.append(ctx.cancel)
            if len(seen) == 1:
                ctx.cancel.set()
                raise RuntimeError("transient")
            return _ok("a")

    m = run_stages([S()], _ctx(tmp_path))
    assert m.stages[0].status == "succeeded" and len(seen) == 2 and seen[0] is not seen[1] and not seen[1].is_set()
    assert current_cancel() is None


# ---- rollback / atomic publication --------------------------------------------------------------------------------------------

def test_rollback_restores_points_world_and_metadata_only_when_abandoned():
    result = NS(points=[1, 2])
    world = NS(entities={"e0": 1}, geometries={"g0": 1}, metadata={"k": "v"})
    with pytest.raises(StageAbandoned):
        with rollback_on_abandon(result, world):
            result.points.extend([3, 4])
            world.entities["e1"] = 2
            world.geometries["g1"] = 2
            world.metadata["k"] = "changed"
            world.metadata["new"] = 1
            raise StageAbandoned("x")
    assert result.points == [1, 2] and world.entities == {"e0": 1} and world.geometries == {"g0": 1} and world.metadata == {"k": "v"}
    with pytest.raises(ValueError):  # an ordinary failure keeps today's behaviour (the stage's own handling decides)
        with rollback_on_abandon(result, world):
            result.points.append(9)
            raise ValueError("boom")
    assert result.points == [1, 2, 9]


def _fine_ctx(tmp_path):
    pose = NS(result=NS(points=[0]), evidence_items=[], backend=None, run=None)
    return StageContext(job_id="j", workdir=tmp_path, artifacts={}, params={}, state={
        "evidence_items": [], "vertical_slice_options": NS(), "pose": pose, "scale": NS(scale_state=None, meters_per_unit=1.0),
        "layout": NS(world=NS(entities={}, geometries={}, metadata={}), diagnostics=None, compile_options=None, layout_facts={}),
        "frame": NS(frame_record=NS(rotation=None), unit_k=1.0), "perception": NS(facts={}), "mesh": NS(facts={}),
        "depth": NS(metric_maps=[])})


def test_scale_publishes_scale_frame_and_pose_all_or_nothing(tmp_path, monkeypatch):
    from engine.pipeline import vertical_slice as vs
    from engine.pipeline.stages.s05_scale import Scale

    ctx = _fine_ctx(tmp_path)
    old_pose = ctx.state["pose"]
    ctx.state.pop("scale"), ctx.state.pop("frame")
    sc = NS(result=NS(), unit_k=1.0, unit_facts={}, scale_note="", scale_error=None, meters_per_unit=None)
    monkeypatch.setattr(vs, "run_scale", lambda *a, **k: sc)
    monkeypatch.setattr(vs, "run_frame", lambda *a, **k: (ctx.cancel.set(), NS(result=NS()))[1])  # cancelled during run_frame
    with pytest.raises(StageAbandoned):
        Scale().run(ctx)
    assert "scale" not in ctx.state and "frame" not in ctx.state and ctx.state["pose"] is old_pose


def test_abandoned_depth_dense_and_perception_leave_no_points_or_objects_behind(tmp_path, monkeypatch):
    from engine.pipeline import vertical_slice as vs
    from engine.pipeline.stages.s06_depth import Depth
    from engine.pipeline.stages.s07_dense import Dense
    from engine.pipeline.stages.s09_perception import Perception

    ctx = _fine_ctx(tmp_path)
    pts, world = ctx.state["pose"].result.points, ctx.state["layout"].world
    published = {k: ctx.state.get(k) for k in ("depth", "dense")}
    perception_before = ctx.state["perception"]

    def appender(*a, **k):
        pts.extend([7, 8, 9])
        world.entities["obj"] = 1
        world.geometries["geo"] = 1
        ctx.cancel.set()  # abandoned right after the in-place work
        return NS(facts={}, metric_maps=[], world=world, diagnostics=None, dense_mvs_facts={}, plane_sweep_facts={}, fusion_facts={},
                  structure_facts=None, table=None)

    for fn, stage in (("run_depth", Depth()), ("run_dense", Dense()), ("run_perception", Perception())):
        ctx.cancel.clear()
        monkeypatch.setattr(vs, fn, appender)
        with pytest.raises(StageAbandoned):
            stage.run(ctx)
        if fn != "run_perception":  # perception only promotes objects into the world, never appends points
            assert pts == [0], fn
        if fn != "run_depth":  # the depth stage only touches the point cloud, never the world
            assert world.entities == {} and world.geometries == {}, fn
        world.entities.clear(), world.geometries.clear()
        del pts[1:]
    assert {k: ctx.state.get(k) for k in ("depth", "dense")} == published and ctx.state["perception"] is perception_before


def test_run_dense_stops_between_its_sequential_heavy_steps(monkeypatch):
    from engine.pipeline import vertical_slice as vs

    called, ev = [], threading.Event()
    monkeypatch.setattr(vs, "_dense_mvs_stage", lambda *a, **k: (called.append("mvs"), ev.set(), {"status": "skipped"})[2])
    monkeypatch.setattr(vs, "_plane_sweep_stage", lambda *a, **k: called.append("sweep") or {})
    monkeypatch.setattr(vs, "_fusion_stage", lambda *a, **k: called.append("fusion") or {})
    opts = NS(dense_auto=False, dense_mvs_enabled=False)
    with bind_cancel(ev), pytest.raises(StageAbandoned):
        vs.run_dense(NS(points=[]), NS(), None, None, [], opts, scale_state=None, meters_per_unit=1.0, frame_rotation=None,
                     unit_k=1.0, perception_facts={}, mesh_facts={})
    assert called == ["mvs"]  # plane sweep and fusion never started


# ---- publication / checkpoint races and operator abort ------------------------------------------------------------------------

class _Store:
    def __init__(self):
        self.rows = {}

    def lookup(self, job_id, name, h):
        return self.rows.get((name, h))

    def record(self, job_id, result):
        self.rows[(result.name, result.inputs_hash)] = result


def test_operator_abort_mid_stage_cancels_records_failed_and_discards_the_late_result(tmp_path):
    abort, release, store, ended = threading.Event(), threading.Event(), _Store(), []

    class S:
        spec = StageSpec("heavy", "1", "cpu", True)

        def run(self, ctx):
            threading.Timer(0.1, abort.set).start()  # the operator cancels while it runs
            ctx.cancel.wait(10)
            release.set()
            return _ok("heavy", {"late": "x" * 64})  # a late "success" that must never be taken

    ctx = _ctx(tmp_path)
    with pytest.raises(StageCancelled):
        run_stages([S()], ctx, checkpoints=store, abort=abort, on_end=ended.append)
    assert release.wait(10)
    (row,) = store.rows.values()
    assert row.status == "failed" and row.metrics["cancelled"] == 1.0 and row.outputs == {}
    assert "late" not in ctx.artifacts and [r.status for r in ended] == ["failed"]


def test_abort_set_before_a_stage_starts_runs_nothing(tmp_path):
    ran = []

    class S:
        spec = StageSpec("a", "1", "cpu", True)

        def run(self, ctx):
            ran.append(1)
            return _ok("a")

    abort = threading.Event()
    abort.set()
    with pytest.raises(StageCancelled):
        run_stages([S()], _ctx(tmp_path), abort=abort)
    assert ran == []


def test_a_straggler_finishing_after_the_deadline_never_leaves_a_succeeded_checkpoint(tmp_path):
    store, go = _Store(), threading.Event()

    class S:
        spec = StageSpec("slow", "1", "cpu", False)

        def run(self, ctx):
            ctx.cancel.wait(10)
            go.set()
            return _ok("slow", {"o": "y" * 64})

    run_stages([S()], _ctx(tmp_path), checkpoints=store, stage_timeouts={"slow": 0.1})
    assert go.wait(10)
    time.sleep(0.3)
    assert [r.status for r in store.rows.values()] == ["failed"]  # nothing reusable, now or after the straggler returned
    ran = []

    class Fast:
        spec = StageSpec("slow", "1", "cpu", False)

        def run(self, ctx):
            ran.append(ctx.cancelled)
            return _ok("slow")

    m = run_stages([Fast()], _ctx(tmp_path), checkpoints=store)  # a fresh run re-executes with a fresh, unset token
    assert ran == [False] and m.stages[0].status == "succeeded"
