"""Tests for the operational dashboard data contract."""

from __future__ import annotations

from apps.api.observability_service import get_dashboard_contract


def test_dashboard_contract_has_required_sections():
    contract = get_dashboard_contract()
    assert contract["contract_version"] == "1.0"
    assert "description" in contract
    assert "events" in contract
    assert "sanitization" in contract
    assert "correlation_id" in contract


def test_dashboard_contract_event_types():
    contract = get_dashboard_contract()
    events = contract["events"]
    required = ["job_log", "job_metric", "artifact_generation",
                "persistence_failure", "queue_delay", "lifecycle_transition"]
    for name in required:
        assert name in events, f"missing event type {name}"
        assert "fields" in events[name]


def test_dashboard_contract_job_log_fields():
    fields = get_dashboard_contract()["events"]["job_log"]["fields"]
    for f in ("id", "job_id", "timestamp", "stage", "level", "message", "context"):
        assert f in fields


def test_dashboard_contract_job_metric_fields_and_metrics():
    em = get_dashboard_contract()["events"]["job_metric"]
    fields = em["fields"]
    for f in ("job_id", "timestamp", "metric", "value", "unit", "stage", "context"):
        assert f in fields
    metrics = em["metrics"]
    for m in ("stage_duration_s", "peak_rss_mb", "gpu_lock_wait_s",
              "admission_need_ram_mb", "admission_need_vram_mb"):
        assert m in metrics


def test_dashboard_contract_persistence_failure_kinds():
    kinds = get_dashboard_contract()["events"]["persistence_failure"]["failure_kinds"]
    for k in ("version_commit_failed", "read_back_verification_failed",
              "artifact_storage_failed", "worldstore_unavailable",
              "concurrent_modification"):
        assert k in kinds


def test_dashboard_contract_lifecycle_statuses():
    statuses = get_dashboard_contract()["events"]["lifecycle_transition"]["statuses"]
    for s in ("queued", "started", "running", "succeeded", "partial", "failed", "cancelled"):
        assert s in statuses


def test_dashboard_contract_correlation_id_section():
    cid = get_dashboard_contract()["correlation_id"]
    assert "propagated_via" in cid
    assert "description" in cid
