"""Structured error handling for pipeline stage execution.

Wraps a stage's ``run()`` so every failure becomes a structured, JSON-serialisable
error response (stage name, error type, message, retryable flag) instead of being
swallowed or surfaced as a raw exception. Unknown exceptions are never silently
swallowed: they are classified, recorded on the stage context, and re-raised so the
runner's existing failed-``StageResult`` path records them.

Stage statuses stay as the runner's verdict (succeeded / degraded / skipped / failed);
this handler only classifies *exceptions* and never performs lifecycle transitions.

Every classified error is logged with a correlation ID and, where applicable, a
failure_kind that maps to the engine's existing convention. Persistence failures
(WorldStore commit, read-back verification, artifact storage) are classified
separately so the dashboard can distinguish pipeline errors from persistence errors.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

from engine.pipeline.stages.base import (
    StageAbandoned,
    StageContext,
    StageResult,
    StageSpec,
)
from engine.pipeline.stages.runner import StageCancelled, StageTimeout
from engine.core.logging import get_logger, get_correlation_id, sanitize_context

_logger = get_logger("apps.api.pipeline_error_handler")


@dataclass(frozen=True)
class PipelineErrorResponse:
    """A structured classification of one pipeline-stage failure."""

    stage: str
    error_type: str
    message: str
    retryable: bool
    failure_kind: str | None
    fatal: bool  # True when the job cannot recover from this stage failure
    correlation_id: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "error_type": self.error_type,
            "message": self.message,
            "retryable": self.retryable,
            "failure_kind": self.failure_kind,
            "fatal": self.fatal,
            "correlation_id": self.correlation_id,
        }


# Failure kinds specific to persistence (WorldStore / artifact storage / read-back)
PERSISTENCE_FAILURE_KINDS = frozenset({
    "version_commit_failed",
    "read_back_verification_failed",
    "artifact_storage_failed",
    "worldstore_unavailable",
    "concurrent_modification",
})


def _is_memory_exhaustion(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):  # also covers numpy's _ArrayMemoryError at runtime
        return True
    text = str(exc).lower()
    return "out of memory" in text or "bad_alloc" in text


def _is_persistence_error(exc: BaseException) -> bool:
    """Detect persistence-layer failures: WorldStore commit, read-back verification,
    concurrent modification, artifact storage."""
    text = str(exc).lower()
    persistence_signals = (
        "commit_version", "verify_version", "read-back", "readback",
        "worldstore", "concurrentmodification", "concurrent modification",
        "artifact storage", "artifact_uri", "content store",
    )
    return any(s in text for s in persistence_signals)


def classify_persistence_failure(
    exc: BaseException, stage: str, correlation_id: Optional[str] = None
) -> PipelineErrorResponse:
    """Classify a persistence-layer failure (WorldStore, artifact store, read-back)."""
    cid = correlation_id or get_correlation_id()
    text = str(exc).lower()
    if "concurrent" in text or "concurrentmodification" in text:
        kind = "concurrent_modification"
    elif "read-back" in text or "readback" in text or "verify_version" in text:
        kind = "read_back_verification_failed"
    elif "commit_version" in text or "commit" in text:
        kind = "version_commit_failed"
    elif "artifact" in text or "content store" in text:
        kind = "artifact_storage_failed"
    else:
        kind = "worldstore_unavailable"
    return PipelineErrorResponse(
        stage=stage,
        error_type=type(exc).__name__,
        message=str(exc) or f"{type(exc).__name__} in persistence stage {stage!r}",
        retryable=kind == "concurrent_modification",
        failure_kind=kind,
        fatal=True,
        correlation_id=cid,
    )


def classify_error(
    exc: BaseException, stage: StageSpec, ctx: StageContext | None = None,
    correlation_id: Optional[str] = None,
) -> PipelineErrorResponse:
    """Classify an exception raised while running one stage into a structured response.

    Never returns ``None``: every exception classifies to a concrete error type with a
    retryable flag and a failure_kind that matches the engine's existing convention
    (see ``engine.pipeline.progressive.InsufficientEvidence.failure_kind``).

    Persistence-layer failures are detected and classified separately so the
    dashboard can track them as persistence failures rather than generic pipeline
    errors.
    """
    cid = correlation_id or get_correlation_id()
    del ctx  # reserved for future per-context classification

    # Persistence-layer failures take priority over generic classification.
    if _is_persistence_error(exc):
        return classify_persistence_failure(exc, stage.name, cid)

    if isinstance(exc, StageCancelled):
        response = PipelineErrorResponse(
            stage=stage.name,
            error_type="StageCancelled",
            message=str(exc) or "stage cancelled by operator",
            retryable=False,
            failure_kind="cancelled",
            fatal=False,
            correlation_id=cid,
        )
    elif isinstance(exc, StageTimeout):
        response = PipelineErrorResponse(
            stage=stage.name,
            error_type="StageTimeout",
            message=str(exc) or f"stage {stage.name!r} exceeded its deadline",
            retryable=False,
            failure_kind="stage_timeout",
            fatal=stage.required,
            correlation_id=cid,
        )
    elif isinstance(exc, StageAbandoned):
        response = PipelineErrorResponse(
            stage=stage.name,
            error_type="StageAbandoned",
            message=str(exc) or "stage abandoned by the runner (deadline)",
            retryable=False,
            failure_kind="stage_abandoned",
            fatal=stage.required,
            correlation_id=cid,
        )
    elif _is_memory_exhaustion(exc):
        response = PipelineErrorResponse(
            stage=stage.name,
            error_type="MemoryError",
            message=str(exc) or "memory exhausted during stage",
            retryable=False,
            failure_kind="memory_exhausted",
            fatal=stage.required,
            correlation_id=cid,
        )
    else:
        # Unknown exception: never swallowed. Fatal and non-retryable; the caller records
        # it (via wrap_stage_run) and then lets it propagate.
        response = PipelineErrorResponse(
            stage=stage.name,
            error_type=type(exc).__name__,
            message=str(exc) or f"{type(exc).__name__} in stage {stage.name!r}",
            retryable=False,
            failure_kind="unknown_stage_error",
            fatal=True,
            correlation_id=cid,
        )

    _logger.error("Stage failure classified", context=sanitize_context(response.to_dict()))
    return response


def wrap_stage_run(
    stage,
    ctx: StageContext,
    run: Callable[[StageContext], StageResult],
    correlation_id: Optional[str] = None,
) -> StageResult:
    """Run ``run(ctx)`` and guarantee a structured error on every failure.

    On success returns the stage's ``StageResult``. On any known exception
    (``StageTimeout``, ``StageCancelled``, ``StageAbandoned``, ``MemoryError``),
    classifies it, records the structured response on
    ``ctx.state["pipeline_errors"]`` (so it is never swallowed), and returns a
    failed ``StageResult``. Unknown exceptions are recorded *and re-raised* so the
    caller's error boundary sees them too -- nothing is silently dropped.

    Persistence failures are classified with a persistence failure_kind and
    logged for the dashboard.
    """
    cid = correlation_id or get_correlation_id()
    spec = stage.spec
    now = datetime.now(timezone.utc)
    try:
        return run(ctx)
    except BaseException as exc:
        response = classify_error(exc, spec, ctx, cid)
        errors = ctx.state.setdefault("pipeline_errors", [])
        errors.append(response.to_dict())
        if response.failure_kind == "unknown_stage_error":
            # Never swallow an unknown exception: surface it after recording.
            raise
        # Persistence failures are fatal: re-raise so the job fails rather than
        # silently continuing with partially persisted state.
        if response.failure_kind in PERSISTENCE_FAILURE_KINDS:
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
