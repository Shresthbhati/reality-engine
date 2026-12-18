"""Cooperative cancellation in the production stages: an abandoned stage starts no further expensive work and publishes nothing."""
from __future__ import annotations

import threading
from types import SimpleNamespace as NS

import pytest

from engine.pipeline import vertical_slice as vs
from engine.pipeline.stages.base import StageAbandoned, StageContext
from engine.pipeline.stages.runner import run_stages
from engine.pipeline.stages.s04_pose import Pose
from engine.pipeline.stages.s06_depth import Depth
from engine.pipeline.stages.s07_dense import Dense
from engine.pipeline.stages.s09_perception import Perception


def _ctx(tmp_path):
    pose = NS(result=NS(), evidence_items=[], backend=None, run=None)
    return StageContext(job_id="j", workdir=tmp_path, artifacts={}, params={}, state={
        "evidence_items": [], "vertical_slice_options": NS(intrinsics=None, perception_attributes=False),
        "pose": pose, "scale": NS(scale_state=None, meters_per_unit=1.0), "layout": NS(world=None, diagnostics=None, compile_options=None),
        "frame": NS(frame_record=NS(rotation=None), unit_k=1.0), "perception": NS(facts={}), "mesh": NS(facts={}),
        "depth": NS(metric_maps=[])})


# (stage, vertical_slice function it calls, ctx.state key it publishes)
CASES = [(Pose, "run_pose", "pose"), (Depth, "run_depth", "depth"), (Dense, "run_dense", "dense"), (Perception, "run_perception", "perception")]


@pytest.mark.parametrize("stage_cls,fn,key", CASES)
def test_a_cancelled_stage_never_starts_its_expensive_call(tmp_path, monkeypatch, stage_cls, fn, key):
    calls = []
    monkeypatch.setattr(vs, fn, lambda *a, **k: calls.append(1))
    ctx = _ctx(tmp_path)
    before = ctx.state.get(key)
    ctx.cancel.set()
    with pytest.raises(StageAbandoned):
        stage_cls().run(ctx)
    assert calls == [] and ctx.state.get(key) is before


@pytest.mark.parametrize("stage_cls,fn,key", CASES)
def test_a_stage_cancelled_mid_call_publishes_nothing(tmp_path, monkeypatch, stage_cls, fn, key):
    ctx = _ctx(tmp_path)
    before = ctx.state.get(key)

    def expensive(*a, **k):
        ctx.cancel.set()  # the runner abandons the stage while the heavy call runs
        return NS(facts={"dense_points": 5}, result=NS(camera_poses=[], points=[], registration_status="success"), evidence_items=[],
                  backend=None, world=None, diagnostics=None, metric_maps=[], dense_mvs_facts={}, plane_sweep_facts={}, fusion_facts={},
                  structure_facts=None, table=None, observations=None)

    monkeypatch.setattr(vs, fn, expensive)
    with pytest.raises(StageAbandoned):
        stage_cls().run(ctx)
    assert ctx.state.get(key) is before


def test_the_perception_attribute_pass_and_artifact_write_are_skipped_once_cancelled(tmp_path, monkeypatch):
    import engine.pipeline.stages.s09_perception as sp

    ctx = _ctx(tmp_path)
    ctx.state["vertical_slice_options"].perception_attributes = True
    monkeypatch.setattr(vs, "run_perception", lambda *a, **k: NS(facts={}, table=object()))
    ran = []
    monkeypatch.setattr(sp, "_attribute_pass", lambda *a: ran.append("attr") or ctx.cancel.set() or {})
    monkeypatch.setattr(sp, "persist_observation_table", lambda t: ran.append("persist") or ("s", "u"))
    with pytest.raises(StageAbandoned):
        Perception().run(ctx)
    assert ran == ["attr"]  # cancelled during the attribute pass -> the artifact is never persisted


def test_runner_deadline_stops_the_ladder_at_the_next_fine_stage_and_publishes_none_of_it(tmp_path, monkeypatch):
    from engine.pipeline.stages import ladder
    from engine.pipeline.stages.base import StageSpec, current_cancel

    started, seen_cancel, sink = [], threading.Event(), {}

    class A:
        spec = StageSpec("a", "1", "cpu", True)

        def run(self, ctx):
            started.append("a")
            ctx.cancel.wait(5)
            if ctx.cancelled:
                seen_cancel.set()
            return NS(name="a")

    class B:
        spec = StageSpec("b", "1", "cpu", True)

        def run(self, ctx):
            started.append("b")
            return NS(name="b")

    monkeypatch.setattr(ladder, "fine_chain", lambda: [A, B])

    class Reconstruct:  # stands in for the host segment that calls the ladder inside the runner's stage thread
        spec = StageSpec("reconstruct", "1", "gpu", True)

        def run(self, ctx):
            assert current_cancel() is not None
            return ladder.run_fine_stages([], None, sink)

    ctx = StageContext(job_id="j", workdir=tmp_path, artifacts={}, params={})
    m = run_stages([Reconstruct()], ctx, stage_timeouts={"reconstruct": 0.1})
    assert seen_cancel.wait(5)
    assert m.stages[0].status == "failed" and m.stages[0].metrics["timed_out"] == 1.0
    import time
    time.sleep(0.2)  # let the straggler hit its post-stage check
    assert started == ["a"] and sink == {}  # B never started; A's late result was not published


def test_a_cancelled_host_segment_is_not_started_or_reported(tmp_path):
    from engine.pipeline.stages.s03_reconstruct import Reconstruct

    called = []
    ctx = StageContext(job_id="j", workdir=tmp_path, artifacts={}, params={}, state={"segments": {"reconstruct": lambda c: called.append(1)}})
    ctx.cancel.set()
    with pytest.raises(StageAbandoned):
        Reconstruct().run(ctx)
    assert called == []

    ctx2 = StageContext(job_id="j", workdir=tmp_path, artifacts={}, params={}, state={})
    ctx2.state["segments"] = {"reconstruct": lambda c: ctx2.cancel.set() or NS(warnings=[], outputs={"x": "y"}, metrics={})}
    with pytest.raises(StageAbandoned):
        Reconstruct().run(ctx2)


# ---- ladder boundary coverage for the stages with no in-stage checks: scale, mesh, layout, detail, finalize ----------------------

def _chain_names():
    from engine.pipeline.stages.ladder import fine_chain

    return [c.spec.name for c in fine_chain()]


def _patched_chain(monkeypatch, ctrl):
    """Keep the REAL fine_chain classes and order; replace only each ``run`` with a recorder. ``ctrl(name, ctx)`` may cancel."""
    from engine.pipeline.stages.ladder import fine_chain

    started = []
    for cls in fine_chain():
        name = cls.spec.name

        def run(self, ctx, _n=name):
            started.append(_n)
            ctrl(_n, ctx)
            return NS(name=_n)

        monkeypatch.setattr(cls, "run", run)
    return started


@pytest.mark.parametrize("target", ["scale", "mesh", "layout", "detail", "finalize"])
def test_cancel_before_a_fine_stage_prevents_it_from_starting(monkeypatch, target):
    from engine.pipeline.stages.base import bind_cancel
    from engine.pipeline.stages.ladder import run_fine_stages

    names = _chain_names()
    prev = names[names.index(target) - 1]
    event = threading.Event()
    started = _patched_chain(monkeypatch, lambda n, ctx: ctx.cancel.set() if n == prev else None)
    sink = {}
    with bind_cancel(event), pytest.raises(StageAbandoned):
        run_fine_stages([], None, sink)
    assert started[-1] == prev and target not in started  # the previous stage ran; the target (and everything after) never started
    assert target not in sink and prev not in sink  # the stage that finished after cancellation is not published either


@pytest.mark.parametrize("target", ["scale", "mesh", "layout", "detail", "finalize"])
def test_cancel_during_a_fine_stage_discards_its_late_result_and_starts_nothing_after(monkeypatch, target):
    from engine.pipeline.stages.base import bind_cancel
    from engine.pipeline.stages.ladder import run_fine_stages

    names = _chain_names()
    after = names[names.index(target) + 1:]
    started = _patched_chain(monkeypatch, lambda n, ctx: ctx.cancel.set() if n == target else None)
    sink = {}
    with bind_cancel(threading.Event()), pytest.raises(StageAbandoned):
        run_fine_stages([], None, sink)
    assert started[-1] == target and not set(after) & set(started)
    assert target not in sink  # the late "success" never reaches the sink; earlier stages' results stay
    assert set(sink) == set(names[: names.index(target)])


def test_an_uncancelled_ladder_still_publishes_every_stage(monkeypatch):
    from engine.pipeline.stages.ladder import run_fine_stages

    started = _patched_chain(monkeypatch, lambda n, ctx: ctx.state.__setitem__("slice_result", "ok"))
    sink = {}
    assert run_fine_stages([], None, sink) == "ok"
    assert list(sink) == started == _chain_names()


# ---- in-stage guards: scale, mesh, layout, detail, finalize ---------------------------------------------------------------------

def _fine_ctx(tmp_path):
    ctx = _ctx(tmp_path)
    ctx.state.update({"layout": NS(world=NS(entities=[]), diagnostics=None, compile_options=None, layout_facts={}),
                      "dense": NS(), "detail": NS(facts={}), "clock": {}})
    return ctx


def _any(**kw):
    return NS(result=NS(), unit_k=1.0, unit_facts={}, scale_note="", scale_error=None, meters_per_unit=None, scale_state=None,
              facts={}, layout_facts={}, points_total=0, world=NS(entities=[]), cameras_registered=0, **kw)


GUARDED = [("s05_scale", "Scale", ["run_scale", "run_frame"], ["scale", "frame"]), ("s08_mesh", "Mesh", ["run_mesh"], ["mesh"]),
           ("s10_layout", "Layout", ["run_layout"], ["layout"]), ("s10_detail", "Detail", ["run_detail"], ["detail"]),
           ("s10_finalize", "Finalize", ["run_finalize"], ["slice_result"])]


def _stage(mod, cls):
    import importlib

    return getattr(importlib.import_module(f"engine.pipeline.stages.{mod}"), cls)()


@pytest.mark.parametrize("mod,cls,fns,keys", GUARDED)
def test_guarded_stage_cancelled_at_entry_starts_no_heavy_call(tmp_path, monkeypatch, mod, cls, fns, keys):
    calls = []
    for f in fns:
        monkeypatch.setattr(vs, f, lambda *a, **k: calls.append(1))
    ctx = _fine_ctx(tmp_path)
    ctx.cancel.set()
    with pytest.raises(StageAbandoned):
        _stage(mod, cls).run(ctx)
    assert calls == []


@pytest.mark.parametrize("mod,cls,fns,keys", GUARDED)
@pytest.mark.parametrize("which", [0, 1])
def test_guarded_stage_cancelled_mid_call_publishes_no_state(tmp_path, monkeypatch, mod, cls, fns, keys, which):
    if which >= len(fns):
        pytest.skip("single heavy call")
    ctx = _fine_ctx(tmp_path)
    before = {k: ctx.state.get(k) for k in keys}
    for i, f in enumerate(fns):
        monkeypatch.setattr(vs, f, lambda *a, _i=i, **k: (ctx.cancel.set() if _i == which else None) or _any())
    with pytest.raises(StageAbandoned):
        _stage(mod, cls).run(ctx)
    published = [k for k in keys if ctx.state.get(k) is not before[k]]
    # cancelled during the first call -> nothing published; during run_frame (scale only) -> `frame`/`pose` stay unpublished
    assert "frame" not in published and "mesh" not in published and "layout" not in published and "detail" not in published \
        and "slice_result" not in published
    if which == 0:
        assert published == []
