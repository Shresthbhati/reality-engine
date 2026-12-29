"""Structured error handling for pipeline stage execution.

Wraps a stage's ``run()`` so every failure becomes a structured, JSON-serialisable
error response (stage name, error type, message, retryable flag) instead of being
swallowed or surfaced as a raw exception. Unknown exceptions are never silently
swallowed: they are classified, recorded on the stage context, and re-raised so the
runner's existing failed-``StageResult`` path records them.

Stage statuses stay as the runner's verdict (succeeded / degraded / skipped / failed);
this handler only classifies *exceptions* and never performs lifecycle transitions.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from engine.pipeline.stages.base import (
    StageAbandoned,
    StageContext,
    StageResult,
    StageSpec,
)
from engine.pipeline.stages.runner import StageCancelled, StageTimeout


@dataclass(frozen=True)
class PipelineErrorResponse:
    """A structured classification of one pipeline-stage failure."""

    stage: str
    error_type: str
    message: str
    retryable: bool
    failure_kind: str | None
    fatal: bool  # True when the job cannot recover from this stage failure

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "error_type": self.error_type,
            "message": self.message,
            "retryable": self.retryable,
            "failure_kind": self.failure_kind,
            "fatal": self.fatal,
        }


def _is_memory_exhaustion(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):  # also covers numpy's _ArrayMemoryError at runtime
        return True
    text = str(exc).lower()
    return "out of memory" in text or "bad_alloc" in text


def classify_error(
    exc: BaseException, stage: StageSpec, ctx: StageContext | None = None
) -> PipelineErrorResponse:
    """Classify an exception raised while running one stage into a structured response.

    Never returns ``None``: every exception classifies to a concrete error type with a
    retryable flag and a failure_kind that matches the engine's existing convention
    (see ``engine.pipeline.progressive.InsufficientEvidence.failure_kind``).
    """
    del ctx  # reserved for future per-context classification
    if isinstance(exc, StageCancelled):
        return PipelineErrorResponse(
            stage=stage.name,
            error_type="StageCancelled",
            message=str(exc) or "stage cancelled by operator",
            retryable=False,
            failure_kind="cancelled",
            fatal=False,
        )
    if isinstance(exc, StageTimeout):
        return PipelineErrorResponse(
            stage=stage.name,
            error_type="StageTimeout",
            message=str(exc) or f"stage {stage.name!r} exceeded its deadline",
            retryable=False,
            failure_kind="stage_timeout",
            fatal=stage.required,
        )
    if isinstance(exc, StageAbandoned):
        return PipelineErrorResponse(
            stage=stage.name,
            error_type="StageAbandoned",
            message=str(exc) or "stage abandoned by the runner (deadline)",
            retryable=False,
            failure_kind="stage_abandoned",
            fatal=stage.required,
        )
    if _is_memory_exhaustion(exc):
        return PipelineErrorResponse(
            stage=stage.name,
            error_type="MemoryError",
            message=str(exc) or "memory exhausted during stage",
            retryable=False,
            failure_kind="memory_exhausted",
            fatal=stage.required,
        )
    # Unknown exception: never swallowed. Fatal and non-retryable; the caller records
    # it (via wrap_stage_run) and then lets it propagate.
    return PipelineErrorResponse(
        stage=stage.name,
        error_type=type(exc).__name__,
        message=str(exc) or f"{type(exc).__name__} in stage {stage.name!r}",
        retryable=False,
        failure_kind="unknown_stage_error",
        fatal=True,
    )


def wrap_stage_run(
    stage,
    ctx: StageContext,
    run: Callable[[StageContext], StageResult],
) -> StageResult:
    """Run ``run(ctx)`` and guarantee a structured error on every failure.

    On success returns the stage's ``StageResult``. On any known exception
    (``StageTimeout``, ``StageCancelled``, ``StageAbandoned``, ``MemoryError``),
    classifies it, records the structured response on
    ``ctx.state["pipeline_errors"]`` (so it is never swallowed), and returns a
    failed ``StageResult``. Unknown exceptions are recorded *and re-raised* so the
    caller's error boundary sees them too -- nothing is silently dropped.
    """
    spec = stage.spec
    now = datetime.now(timezone.utc)
    try:
        return run(ctx)
    except BaseException as exc:
        response = classify_error(exc, spec, ctx)
        errors = ctx.state.setdefault("pipeline_errors", [])
        errors.append(response.to_dict())
        if response.failure_kind == "unknown_stage_error":
            # Never swallow an unknown exception: surface it after recording.
            raise
        return StageResult(
            name=spec.name,
            status="failed",
            inputs_hash="",
            outputs={},
            metrics={},
            warnings=[f"{response.error_type}: {response.message}"],
            error=f"{response.error_type}: {response.message}",
            started_at=now,
            ended_at=now,
            peak_rss_mb=None,
        )


def stage_error_to_dict(response: PipelineErrorResponse) -> dict[str, Any]:
    """Convenience: render a :class:`PipelineErrorResponse` as a plain dict."""
    return response.to_dict()
