"""P101: stage contract and runner (pure, no database)."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from engine.pipeline.stages.base import (
    StageContext,
    StageResult,
    StageSpec,
    compute_inputs_hash,
)
from engine.pipeline.stages.runner import StageCancelled, run_stages
from engine.pipeline.stages.artifacts import put_json


def _now() -> datetime:
    return datetime.now(timezone.utc)


class FakeStage:
    def __init__(self, name, status="succeeded", required=True, raises=None):
        self.spec = StageSpec(name=name, version="1", resource_class="cpu", required=required)
        self._status = status
        self._raises = raises
        self.calls = 0

    def run(self, ctx):
        self.calls += 1
        if self._raises:
            raise self._raises
        t = _now()
        return StageResult(
            name=self.spec.name, status=self._status, inputs_hash="h", outputs={},
            metrics={}, warnings=[], error=None, started_at=t, ended_at=t, peak_rss_mb=None,
        )


def _ctx(tmp_path: Path) -> StageContext:
    return StageContext(job_id="j1", workdir=tmp_path, artifacts={}, params={}, state={}, log=lambda m: None)


def _grade(stages, tmp_path):
    m = run_stages(stages, _ctx(tmp_path))
    return m, m.grade([s.spec for s in stages])


def test_runs_in_order(tmp_path):
    stages = [FakeStage("a"), FakeStage("b"), FakeStage("c")]
    m, g = _grade(stages, tmp_path)
    assert [r.name for r in m.stages] == ["a", "b", "c"]
    assert g == "succeeded"


def test_required_failure_stops_and_grades_failed(tmp_path):
    stages = [FakeStage("a"), FakeStage("b", status="failed"), FakeStage("c")]
    m, g = _grade(stages, tmp_path)
    assert [r.name for r in m.stages] == ["a", "b"]
    assert stages[2].calls == 0
    assert g == "failed"


def test_optional_failure_continues_and_grades_partial(tmp_path):
    stages = [FakeStage("a"), FakeStage("b", status="failed", required=False), FakeStage("c")]
    m, g = _grade(stages, tmp_path)
    assert [r.name for r in m.stages] == ["a", "b", "c"]
    assert g == "partial"


def test_degraded_grades_partial(tmp_path):
    _, g = _grade([FakeStage("a", status="degraded")], tmp_path)
    assert g == "partial"


def test_skipped_does_not_change_grade(tmp_path):
    _, g = _grade([FakeStage("a"), FakeStage("b", status="skipped")], tmp_path)
    assert g == "succeeded"
    _, g = _grade([FakeStage("a", status="degraded"), FakeStage("b", status="skipped")], tmp_path)
    assert g == "partial"


def test_cancel_before_second_stage_raises(tmp_path):
    stages = [FakeStage("a"), FakeStage("b")]
    seen = []
    with pytest.raises(StageCancelled):
        run_stages(stages, _ctx(tmp_path), should_cancel=lambda: bool(seen) or seen.append(1) or False,
                   on_end=lambda r: None)
    assert stages[0].calls == 1
    assert stages[1].calls == 0


def test_checkpoint_hit_skips_run(tmp_path):
    t = _now()
    stage = FakeStage("a")
    inputs_hash = compute_inputs_hash(stage.spec.version, {}, {})
    cached = StageResult(name="a", status="succeeded", inputs_hash=inputs_hash, outputs={"x": "d" * 64},
                         metrics={}, warnings=[], error=None, started_at=t, ended_at=t, peak_rss_mb=None)

    class Store:
        def lookup(self, job_id, name, inputs_hash):
            return cached

        def record(self, job_id, result):
            raise AssertionError("must not re-record a hit")

    m = run_stages([stage], _ctx(tmp_path), checkpoints=Store())
    assert stage.calls == 0
    assert m.stages == [cached]


def test_exception_becomes_failed_result(tmp_path):
    stages = [FakeStage("a", raises=ValueError("boom"), required=False), FakeStage("b")]
    m, g = _grade(stages, tmp_path)
    assert m.stages[0].status == "failed"
    assert m.stages[0].error == repr(ValueError("boom"))
    assert m.stages[1].status == "succeeded"
    assert g == "partial"


def test_inputs_hash_is_order_independent_sha256():
    h = compute_inputs_hash("1", {"a": "x", "b": "y"}, {"p": 1})
    assert h == compute_inputs_hash("1", {"b": "y", "a": "x"}, {"p": 1})
    assert len(h) == 64 and h == h.lower()


def test_non_succeeded_checkpoint_is_not_reused():
    from datetime import datetime, timezone

    class _Store:
        def lookup(self, job_id, name, inputs_hash):
            now = datetime.now(timezone.utc)
            return StageResult(name=name, status="failed", inputs_hash=inputs_hash, outputs={}, metrics={},
                               warnings=[], error="old", started_at=now, ended_at=now, peak_rss_mb=None)

        def record(self, job_id, result):
            pass

    ran = []

    class _S:
        spec = StageSpec(name="a", version="1", resource_class="cpu", required=True)

        def run(self, ctx):
            ran.append(1)
            now = datetime.now(timezone.utc)
            return StageResult(name="a", status="succeeded", inputs_hash="", outputs={}, metrics={},
                               warnings=[], error=None, started_at=now, ended_at=now, peak_rss_mb=None)

    ctx = StageContext(job_id="j", workdir=Path("."), artifacts={}, params={})
    m = run_stages([_S()], ctx, checkpoints=_Store())
    assert ran == [1] and m.stages[0].status == "succeeded"


def test_inputs_hash_param_order_independent():
    assert compute_inputs_hash("1", {"a": "x"}, {"p": 1, "q": 2}) == compute_inputs_hash(
        "1", {"a": "x"}, {"q": 2, "p": 1}
    )


def test_inputs_hash_version_change_differs():
    assert compute_inputs_hash("1", {"a": "x"}, {"p": 1}) != compute_inputs_hash("2", {"a": "x"}, {"p": 1})


def test_inputs_hash_artifact_change_differs():
    assert compute_inputs_hash("1", {"a": "x", "b": "y"}, {}) != compute_inputs_hash("1", {"a": "x", "b": "z"}, {})


def test_inputs_hash_param_change_differs():
    assert compute_inputs_hash("1", {"a": "x"}, {"p": 1}) != compute_inputs_hash("1", {"a": "x"}, {"p": 2})


def test_inputs_hash_is_64_lowercase_hex():
    import re

    assert re.fullmatch(r"[0-9a-f]{64}", compute_inputs_hash("1", {}, {}))


def test_timeout_marks_context_cancelled_without_spec_cleanup(tmp_path):
    from engine.pipeline.stages.runner import StageTimeout, _run_with_deadline

    class SlowStage(FakeStage):
        def run(self, ctx):
            import time

            time.sleep(0.05)
            return super().run(ctx)

    stage = SlowStage("slow")
    ctx = _ctx(tmp_path)
    with pytest.raises(StageTimeout):
        _run_with_deadline(stage, ctx, 0.001)
    assert ctx.state["cancellation_requested"] is True
    assert ctx.state["stage_abandoned"] == "slow"


def test_running_stage_observes_timeout_cancellation_event(tmp_path):
    from engine.pipeline.stages.runner import StageTimeout, _run_with_deadline

    observed = []

    class CooperativeStage(FakeStage):
        def run(self, ctx):
            import time

            while not ctx.cancelled:
                time.sleep(0.001)
            observed.append(True)
            return super().run(ctx)

    ctx = _ctx(tmp_path)
    with pytest.raises(StageTimeout):
        _run_with_deadline(CooperativeStage("cooperative"), ctx, 0.02)
    deadline = __import__("time").monotonic() + 0.2
    while not observed and __import__("time").monotonic() < deadline:
        __import__("time").sleep(0.001)
    assert observed == [True]


def test_successive_stage_verdicts_do_not_block_later_stages(tmp_path):
    stages = [FakeStage("first"), FakeStage("second")]
    manifest = run_stages(stages, _ctx(tmp_path))
    assert [result.status for result in manifest.stages] == ["succeeded", "succeeded"]
    assert [stage.calls for stage in stages] == [1, 1]


def test_kahn_orders_out_of_order_inputs(tmp_path, monkeypatch):
    """B01: the runner orders stages by the inputs/outputs DAG (Kahn's algorithm), not by list order."""
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "artifacts"))
    log = []

    class B01OrderedStage:
        def __init__(self, name, inputs=(), output_name="out"):
            self.spec = StageSpec(name=name, version="1", resource_class="cpu", required=True,
                                  inputs=inputs, outputs=(output_name,))
            self.output_name = output_name
            self.calls = 0

        def run(self, ctx):
            self.calls += 1
            log.append(self.spec.name)
            sha = put_json({"name": self.spec.name})
            return StageResult(
                name=self.spec.name, status="succeeded", inputs_hash="",
                outputs={self.output_name: sha},
                metrics={}, warnings=[], error=None,
                started_at=_now(), ended_at=_now(), peak_rss_mb=None,
            )

    # Deliberately handed to the runner in reverse dependency order.
    a = B01OrderedStage("a", output_name="a_out")
    b = B01OrderedStage("b", inputs=("a_out",), output_name="b_out")
    c = B01OrderedStage("c", inputs=("b_out",))
    run_stages([c, b, a], _ctx(tmp_path))
    assert log == ["a", "b", "c"], "Kahn's algorithm must order by the inputs/outputs DAG"
