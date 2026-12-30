"""Tests for pipeline error classification and persistence failure tracking."""

from __future__ import annotations

from engine.pipeline.stages.base import StageSpec
from engine.pipeline.stages.runner import StageCancelled, StageTimeout, StageAbandoned
from apps.api.pipeline_error_handler import (
    classify_error, classify_persistence_failure, wrap_stage_run,
    PipelineErrorResponse, PERSISTENCE_FAILURE_KINDS,
)
from engine.core.logging import clear_correlation_id, set_correlation_id


def _make_spec(name="reconstruct", required=True):
    return StageSpec(name=name, version="1", resource_class="cpu",
                     required=required, inputs=(), requires_outputs=())


def test_classify_stage_cancelled():
    clear_correlation_id()
    resp = classify_error(StageCancelled("op cancel"), _make_spec("reconstruct"),
                          correlation_id="cid-cancel-1")
    assert resp.error_type == "StageCancelled"
    assert resp.failure_kind == "cancelled"
    assert resp.fatal is False
    assert resp.retryable is False
    assert resp.correlation_id == "cid-cancel-1"
    d = resp.to_dict()
    assert d["correlation_id"] == "cid-cancel-1"


def test_classify_stage_timeout_required_fatal():
    clear_correlation_id()
    resp = classify_error(StageTimeout("deadline"), _make_spec("reconstruct", required=True),
                          correlation_id="cid-timeout-1")
    assert resp.error_type == "StageTimeout"
    assert resp.failure_kind == "stage_timeout"
    assert resp.fatal is True


def test_classify_stage_timeout_optional_not_fatal():
    clear_correlation_id()
    resp = classify_error(StageTimeout("deadline"), _make_spec("depth", required=False),
                          correlation_id="cid-timeout-2")
    assert resp.fatal is False


def test_classify_memory_exhaustion():
    clear_correlation_id()
    resp = classify_error(MemoryError("oom"), _make_spec("reconstruct"),
                          correlation_id="cid-mem-1")
    assert resp.error_type == "MemoryError"
    assert resp.failure_kind == "memory_exhausted"
    assert resp.fatal is True


def test_classify_unknown_error_is_fatal_and_not_retryable():
    clear_correlation_id()
    resp = classify_error(ValueError("bad input"), _make_spec("reconstruct"),
                          correlation_id="cid-unknown-1")
    assert resp.error_type == "ValueError"
    assert resp.failure_kind == "unknown_stage_error"
    assert resp.fatal is True
    assert resp.retryable is False


def test_classify_persistence_failure_kinds():
    clear_correlation_id()
    kinds = [
        ("version commit rejected", "version_commit_failed"),
        ("read-back verification failed", "read_back_verification_failed"),
        ("artifact storage failed", "artifact_storage_failed"),
        ("worldstore unavailable", "worldstore_unavailable"),
        ("concurrent modification detected", "concurrent_modification"),
    ]
    for message, expected_kind in kinds:
        resp = classify_persistence_failure(RuntimeError(message), "changeset_commit",
                                            correlation_id="cid-pf-1")
        assert resp.failure_kind == expected_kind, f"{message!r} -> {resp.failure_kind}"
        assert resp.fatal is True


def test_persistence_failure_kinds_frozen_set():
    assert "version_commit_failed" in PERSISTENCE_FAILURE_KINDS
    assert "read_back_verification_failed" in PERSISTENCE_FAILURE_KINDS
    assert "artifact_storage_failed" in PERSISTENCE_FAILURE_KINDS
    assert "worldstore_unavailable" in PERSISTENCE_FAILURE_KINDS
    assert "concurrent_modification" in PERSISTENCE_FAILURE_KINDS


def test_pipeline_error_response_to_dict():
    clear_correlation_id()
    resp = PipelineErrorResponse(
        stage="reconstruct", error_type="ValueError", message="bad",
        retryable=False, failure_kind="unknown_stage_error", fatal=True,
        correlation_id="cid-dict-1",
    )
    d = resp.to_dict()
    assert d["stage"] == "reconstruct"
    assert d["error_type"] == "ValueError"
    assert d["message"] == "bad"
    assert d["retryable"] is False
    assert d["failure_kind"] == "unknown_stage_error"
    assert d["fatal"] is True
    assert d["correlation_id"] == "cid-dict-1"
