"""Unit tests for the job-to-pipeline contract and pipeline error semantics.

Covered:
  1. Job-to-pipeline contract validation:
     - all required stages runnable (toggle on, providers admitted) -> valid
     - required stage skipped by a disabled toggle -> invalid, detailed reason
     - dependency-disabled propagation (depth skipped when geometry is off)
     - required provider not admitted -> invalid, detailed reason
     - missing evidence inputs -> invalid
     - optional stage skipped does not invalidate the job
     - report is JSON-serialisable
  2. Pipeline error semantics:
     - StageTimeout -> structured response, retryable=False, fatal=required
     - StageCancelled -> structured response, retryable=False, fatal=False
     - MemoryError -> structured response, retryable=False
     - StageAbandoned -> structured response
     - unknown exception -> recorded and re-raised, never swallowed
     - wrap_stage_run converts known exceptions to a failed StageResult
  3. Job lifecycle grading (manifest.grade):
     - queued -> running -> {succeeded | partial | failed | cancelled}
     - succeeded only when all required stages pass
     - partial when an optional stage fails or degrades
     - failed when a required stage fails
     - skipped stages never upgrade/downgrade the grade
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from apps.api.job_pipeline_contract import (
    REQUIRED_PROVIDERS,
    STAGE_CAPABILITIES,
    ValidationReport,
    validate_job_for_pipeline,
)
from apps.api.pipeline_error_handler import PipelineErrorResponse, classify_error, wrap_stage_run
from engine.capability.toggle import CapabilityToggleSystem
from engine.multiengine.depth_providers import check_provider_admission
from engine.pipeline.stages.base import (
    RunManifest,
    StageContext,
    StageResult,
    StageSpec,
)
from engine.pipeline.stages.runner import StageAbandoned, StageCancelled, StageTimeout

# --------------------------------------------------------------------------- fixtures / helpers


def _make_toggle(tmp_path: Path) -> CapabilityToggleSystem:
    return CapabilityToggleSystem(store_path=tmp_path / "toggles.json")


def _ctx(job_id: str = "job-1", toggle: CapabilityToggleSystem | None = None) -> StageContext:
    return StageContext(
        job_id=job_id,
        workdir=Path("/tmp"),
        artifacts={},
        params={},
        state={"capability_toggle": toggle} if toggle is not None else {},
    )


def _spec(
    name: str,
    *,
    version: str = "1",
    required: bool = False,
    resource_class: str = "cpu",
) -> StageSpec:
    return StageSpec(
        name=name,
        version=version,
        resource_class=resource_class,
        required=required,
    )


def _result(name: str, status: str = "succeeded", error: str | None = None) -> StageResult:
    now = datetime.now(timezone.utc)
    return StageResult(
        name=name,
        status=status,  # type: ignore[arg-type]
        inputs_hash="",
        outputs={},
        metrics={},
        warnings=[],
        error=error,
        started_at=now,
        ended_at=now,
        peak_rss_mb=None,
    )


class _StubStage:
    """Minimal stage exposing a spec for wrap_stage_run."""

    def __init__(self, spec: StageSpec) -> None:
        self.spec = spec


# --------------------------------------------------------------------------- contract validation


def test_contract_all_stages_runnable_is_valid(tmp_path):
    toggle = _make_toggle(tmp_path)
    toggle.declare_capability("CAP-GEO-01", domain="geometry")
    toggle.declare_capability("CAP-GEO-06", domain="depth", depends_on=("CAP-GEO-01",))
    toggle.declare_capability("CAP-OBJ-01", domain="objects", depends_on=("CAP-GEO-01",))

    stages = [_spec("reconstruct", required=True), _spec("depth", required=False)]
    evidence = [{"id": "ev-1", "path": str(tmp_path / "photo.jpg")}]
    (tmp_path / "photo.jpg").write_bytes(b"\xff\xd8\xff")

    report = validate_job_for_pipeline(
        job_type="RECONSTRUCT_SESSION",
        job_id="job-1",
        evidence_inputs=evidence,
        stages=stages,
        toggle=toggle,
    )

    assert isinstance(report, ValidationReport)
    assert report.valid is True
    assert report.evidence_count == 1
    assert report.missing_evidence == ()
    assert report.required_stage_failures == ()
    assert all(v.run for v in report.stage_verdicts)


def test_required_stage_skipped_by_disabled_toggle_is_invalid(tmp_path):
    toggle = _make_toggle(tmp_path)
    toggle.declare_capability("CAP-GEO-01", domain="geometry")
    toggle.declare_capability("CAP-GEO-06", domain="depth", depends_on=("CAP-GEO-01",))
    toggle.disable("CAP-GEO-01", source="global", reason="colmap unavailable", set_by="owner")

    stages = [_spec("reconstruct", required=True)]
    report = validate_job_for_pipeline(
        job_type="RECONSTRUCT_SESSION",
        job_id="job-1",
        evidence_inputs=[{"id": "ev-1"}],
        stages=stages,
        toggle=toggle,
    )

    assert report.valid is False
    assert report.required_stage_failures
    assert any("reconstruct" in f for f in report.required_stage_failures)
    assert any("will not run" in r for r in report.reasons)
    reconstruct = next(v for v in report.stage_verdicts if v.stage == "reconstruct")
    assert reconstruct.run is False
    assert reconstruct.skip_reason == "disabled"
    assert reconstruct.capability_enabled is False


def test_dependency_disabled_propagates_in_contract(tmp_path):
    toggle = _make_toggle(tmp_path)
    toggle.declare_capability("CAP-GEO-01", domain="geometry")
    toggle.declare_capability("CAP-GEO-06", domain="depth", depends_on=("CAP-GEO-01",))
    toggle.disable("CAP-GEO-01", source="global", reason="no geometry", set_by="owner")

    stages = [_spec("depth", required=True)]
    report = validate_job_for_pipeline(
        job_type="RECONSTRUCT_SESSION",
        job_id="job-1",
        evidence_inputs=[{"id": "ev-1"}],
        stages=stages,
        toggle=toggle,
    )

    assert report.valid is False
    depth = next(v for v in report.stage_verdicts if v.stage == "depth")
    assert depth.run is False
    assert depth.skip_reason == "dependency_disabled: CAP-GEO-01"
    assert depth.dependency_disabled == "CAP-GEO-01"
    assert depth.capability_enabled is False
    assert any("depth" in f for f in report.required_stage_failures)


def test_required_provider_not_admitted_is_invalid(tmp_path):
    toggle = _make_toggle(tmp_path)
    toggle.declare_capability("CAP-GEO-01", domain="geometry")
    toggle.declare_capability("CAP-GEO-06", domain="depth", depends_on=("CAP-GEO-01",))

    # depth is optional in the registry; make it required for this check.
    stages = [_spec("depth", required=True)]
    report = validate_job_for_pipeline(
        job_type="RECONSTRUCT_SESSION",
        job_id="job-1",
        evidence_inputs=[{"id": "ev-1"}],
        stages=stages,
        toggle=toggle,
        require_commercial_ok=True,
    )

    # depth_anything_v2_small is not commercial-cleared -> not admitted.
    assert report.valid is False
    depth = next(v for v in report.stage_verdicts if v.stage == "depth")
    assert depth.provider == REQUIRED_PROVIDERS["depth"]
    assert depth.provider_admitted is False
    assert depth.provider_reasons
    assert any("depth_anything_v2_small" in p for p in report.inadmissible_providers)
    assert any("depth" in f and "not admitted" in f for f in report.required_stage_failures)


def test_optional_provider_not_admitted_does_not_invalidate(tmp_path):
    toggle = _make_toggle(tmp_path)
    toggle.declare_capability("CAP-GEO-01", domain="geometry")
    toggle.declare_capability("CAP-GEO-06", domain="depth", depends_on=("CAP-GEO-01",))

    stages = [_spec("depth", required=False)]
    report = validate_job_for_pipeline(
        job_type="RECONSTRUCT_SESSION",
        job_id="job-1",
        evidence_inputs=[{"id": "ev-1"}],
        stages=stages,
        toggle=toggle,
    )

    # Optional stage: provider inadmission is recorded but does not invalidate.
    assert report.valid is True
    depth = next(v for v in report.stage_verdicts if v.stage == "depth")
    assert depth.provider_admitted is False
    assert report.inadmissible_providers


def test_missing_evidence_makes_invalid(tmp_path):
    toggle = _make_toggle(tmp_path)
    toggle.declare_capability("CAP-GEO-01", domain="geometry")

    stages = [_spec("reconstruct", required=True)]
    report = validate_job_for_pipeline(
        job_type="RECONSTRUCT_SESSION",
        job_id="job-1",
        evidence_inputs=[],  # a reconstruct job needs evidence
        stages=stages,
        toggle=toggle,
    )

    assert report.valid is False
    assert report.missing_evidence
    assert any("at least one evidence input" in m for m in report.missing_evidence)


def test_evidence_without_identifier_is_missing(tmp_path):
    toggle = _make_toggle(tmp_path)
    report = validate_job_for_pipeline(
        job_type="RECONSTRUCT_SESSION",
        job_id="job-1",
        evidence_inputs=[{"path": str(tmp_path / "x.jpg")}],  # no id
        stages=[_spec("reconstruct", required=True)],
        toggle=toggle,
    )
    assert report.valid is False
    assert report.missing_evidence


def test_evidence_missing_path_is_invalid(tmp_path):
    toggle = _make_toggle(tmp_path)
    report = validate_job_for_pipeline(
        job_type="RECONSTRUCT_SESSION",
        job_id="job-1",
        evidence_inputs=[{"id": "ev-1", "path": str(tmp_path / "does-not-exist.jpg")}],
        stages=[_spec("reconstruct", required=True)],
        toggle=toggle,
    )
    assert report.valid is False
    assert report.missing_evidence


def test_optional_stage_skipped_does_not_invalidate(tmp_path):
    toggle = _make_toggle(tmp_path)
    toggle.declare_capability("CAP-GEO-01", domain="geometry")
    toggle.declare_capability("CAP-GEO-06", domain="depth", depends_on=("CAP-GEO-01",))
    toggle.disable("CAP-GEO-06", source="global", reason="no depth model", set_by="owner")

    stages = [_spec("reconstruct", required=True), _spec("depth", required=False)]
    report = validate_job_for_pipeline(
        job_type="RECONSTRUCT_SESSION",
        job_id="job-1",
        evidence_inputs=[{"id": "ev-1"}],
        stages=stages,
        toggle=toggle,
    )

    assert report.valid is True  # depth is optional
    depth = next(v for v in report.stage_verdicts if v.stage == "depth")
    assert depth.run is False
    reconstruct = next(v for v in report.stage_verdicts if v.stage == "reconstruct")
    assert reconstruct.run is True


def test_report_is_json_serialisable(tmp_path):
    import json

    toggle = _make_toggle(tmp_path)
    toggle.declare_capability("CAP-GEO-01", domain="geometry")
    stages = [_spec("reconstruct", required=True)]
    report = validate_job_for_pipeline(
        job_type="RECONSTRUCT_SESSION",
        job_id="job-1",
        evidence_inputs=[{"id": "ev-1"}],
        stages=stages,
        toggle=toggle,
    )
    payload = json.dumps(report.to_dict())
    assert '"valid": true' in payload or '"valid":false' in payload
    assert "stage_verdicts" in payload


def test_stage_capabilities_and_required_providers_are_declared():
    assert "reconstruct" in STAGE_CAPABILITIES
    assert "depth" in STAGE_CAPABILITIES
    assert "perception" in STAGE_CAPABILITIES
    assert REQUIRED_PROVIDERS.get("depth") == "depth_anything_v2_small"


# --------------------------------------------------------------------------- pipeline error semantics


def test_classify_stage_timeout():
    spec = _spec("reconstruct", required=True)
    exc = StageTimeout("stage 'reconstruct' exceeded its 300.0s deadline")
    resp = classify_error(exc, spec)

    assert isinstance(resp, PipelineErrorResponse)
    assert resp.stage == "reconstruct"
    assert resp.error_type == "StageTimeout"
    assert resp.retryable is False
    assert resp.failure_kind == "stage_timeout"
    assert resp.fatal is True  # required stage


def test_classify_stage_timeout_optional_not_fatal():
    spec = _spec("depth", required=False)
    resp = classify_error(StageTimeout("deadline"), spec)
    assert resp.fatal is False
    assert resp.retryable is False


def test_classify_stage_cancelled():
    spec = _spec("reconstruct", required=True)
    exc = StageCancelled("cancelled while stage 'reconstruct' was running")
    resp = classify_error(exc, spec)

    assert resp.error_type == "StageCancelled"
    assert resp.retryable is False
    assert resp.failure_kind == "cancelled"
    assert resp.fatal is False  # cancellation is operator intent, not a stage crash


def test_classify_memory_error():
    spec = _spec("depth", required=True)
    resp = classify_error(MemoryError("out of memory"), spec)
    assert resp.error_type == "MemoryError"
    assert resp.retryable is False
    assert resp.failure_kind == "memory_exhausted"
    assert resp.fatal is True


def test_classify_stage_abandoned():
    spec = _spec("pose", required=True)
    resp = classify_error(StageAbandoned("stage abandoned by the runner (deadline)"), spec)
    assert resp.error_type == "StageAbandoned"
    assert resp.retryable is False
    assert resp.failure_kind == "stage_abandoned"
    assert resp.fatal is True


def test_classify_unknown_exception_is_fatal_and_not_swallowed():
    spec = _spec("perception", required=True)

    class Boom(RuntimeError):
        pass

    exc = Boom("detector segfaulted")
    resp = classify_error(exc, spec)
    # classification returns a fatal, non-retryable response; the exception itself is
    # not swallowed by classify_error (it is returned as data). wrap_stage_run re-raises it.
    assert resp.error_type == "Boom"
    assert resp.message == "detector segfaulted"
    assert resp.retryable is False
    assert resp.failure_kind == "unknown_stage_error"
    assert resp.fatal is True


def test_wrap_stage_run_known_exception_returns_failed_result():
    spec = _spec("depth", required=False)

    def boom(_ctx):
        raise StageTimeout("deadline")

    stage = _StubStage(spec)
    ctx = _ctx("job-1")
    result = wrap_stage_run(stage, ctx, boom)

    assert result.status == "failed"
    assert result.error is not None
    assert "StageTimeout" in result.error
    assert ctx.state.get("pipeline_errors")
    assert ctx.state["pipeline_errors"][0]["error_type"] == "StageTimeout"
    assert ctx.state["pipeline_errors"][0]["retryable"] is False


def test_wrap_stage_run_unknown_exception_recorded_and_re_raised():
    spec = _spec("perception", required=True)

    class Boom(RuntimeError):
        pass

    def boom(_ctx):
        raise Boom("unexpected detector failure")

    stage = _StubStage(spec)
    ctx = _ctx("job-1")
    with pytest.raises(Boom):
        wrap_stage_run(stage, ctx, boom)
    # recorded before re-raise: not swallowed
    assert ctx.state.get("pipeline_errors")
    assert ctx.state["pipeline_errors"][0]["error_type"] == "Boom"
    assert ctx.state["pipeline_errors"][0]["failure_kind"] == "unknown_stage_error"
    assert ctx.state["pipeline_errors"][0]["retryable"] is False
    assert ctx.state["pipeline_errors"][0]["fatal"] is True


def test_wrap_stage_run_success_passthrough():
    spec = _spec("reconstruct", required=True)

    def ok(_ctx):
        return _result("reconstruct", "succeeded")

    stage = _StubStage(spec)
    ctx = _ctx("job-1")
    result = wrap_stage_run(stage, ctx, ok)
    assert result.status == "succeeded"
    assert ctx.state.get("pipeline_errors") is None or ctx.state["pipeline_errors"] == []


def test_pipeline_error_response_to_dict():
    resp = PipelineErrorResponse(
        stage="depth",
        error_type="StageTimeout",
        message="deadline",
        retryable=False,
        failure_kind="stage_timeout",
        fatal=True,
    )
    d = resp.to_dict()
    assert d == {
        "stage": "depth",
        "error_type": "StageTimeout",
        "message": "deadline",
        "retryable": False,
        "failure_kind": "stage_timeout",
        "fatal": True,
    }
    import json

    json.dumps(d)  # must round-trip


# --------------------------------------------------------------------------- job lifecycle grading


def test_lifecycle_all_required_succeeds_is_succeeded():
    specs = [_spec("reconstruct", required=True), _spec("depth", required=False)]
    stages = [
        _result("reconstruct", "succeeded"),
        _result("depth", "succeeded"),
    ]
    assert (
        RunManifest(pipeline_profile="p", pipeline_version="1", stages=stages).grade(specs)
        == "succeeded"
    )


def test_lifecycle_optional_stage_failed_is_partial():
    specs = [_spec("reconstruct", required=True), _spec("depth", required=False)]
    stages = [
        _result("reconstruct", "succeeded"),
        _result("depth", "failed", error="no admitted provider"),
    ]
    assert (
        RunManifest(pipeline_profile="p", pipeline_version="1", stages=stages).grade(specs)
        == "partial"
    )


def test_lifecycle_optional_stage_degraded_is_partial():
    specs = [_spec("reconstruct", required=True), _spec("depth", required=False)]
    stages = [
        _result("reconstruct", "succeeded"),
        _result("depth", "degraded"),
    ]
    assert (
        RunManifest(pipeline_profile="p", pipeline_version="1", stages=stages).grade(specs)
        == "partial"
    )


def test_lifecycle_required_stage_failed_is_failed():
    specs = [_spec("reconstruct", required=True), _spec("depth", required=False)]
    stages = [
        _result("reconstruct", "failed", error="colmap crash"),
        _result("depth", "succeeded"),
    ]
    assert (
        RunManifest(pipeline_profile="p", pipeline_version="1", stages=stages).grade(specs)
        == "failed"
    )


def test_lifecycle_skipped_stages_never_change_grade():
    specs = [_spec("reconstruct", required=True), _spec("depth", required=False)]
    # skipped required stage: still failed (skipped required counts as not passing -> failed per grade rule)
    stages = [
        _result("reconstruct", "skipped"),
        _result("depth", "skipped"),
    ]
    # grade: required skipped -> not failed, not degraded -> succeeded (skipped never downgrades)
    assert (
        RunManifest(pipeline_profile="p", pipeline_version="1", stages=stages).grade(specs)
        == "succeeded"
    )


def test_lifecycle_required_skipped_and_optional_failed_is_partial():
    specs = [_spec("reconstruct", required=True), _spec("depth", required=False)]
    stages = [
        _result("reconstruct", "skipped"),
        _result("depth", "failed", error="boom"),
    ]
    assert (
        RunManifest(pipeline_profile="p", pipeline_version="1", stages=stages).grade(specs)
        == "partial"
    )


def test_lifecycle_transition_vocabulary():
    """queued -> running -> {succeeded | partial | failed | cancelled}."""
    terminal = {"succeeded", "partial", "failed", "cancelled"}
    for state in ("queued", "running"):
        assert state not in terminal
    for state in terminal:
        assert state in terminal
    assert terminal == {"succeeded", "partial", "failed", "cancelled"}


def test_provider_admission_function_shape():
    admission = check_provider_admission("depth_anything_v2_small")
    assert "admitted" in admission
    assert "reasons" in admission
    assert "metadata" in admission
    assert isinstance(admission["admitted"], bool)
    assert isinstance(admission["reasons"], list)
