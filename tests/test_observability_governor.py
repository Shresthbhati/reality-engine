"""Tests for resource governor resource tracking and governed execution metrics."""

from __future__ import annotations

from engine.core.resource_governor import (
    probe_system_resources, compute_governor_policy, GovernedExecution,
    ResourceSnapshot, GovernorPolicy, GovernedExecutionReport,
    get_current_resource_usage, chunk_point_cloud_spatially,
)
from engine.core.logging import clear_correlation_id, set_correlation_id
from datetime import datetime, timezone


def test_probe_system_resources_returns_snapshot():
    clear_correlation_id()
    snap = probe_system_resources(correlation_id="cid-probe-1")
    assert isinstance(snap, ResourceSnapshot)
    assert snap.total_ram_mb > 0
    assert snap.available_ram_mb > 0
    assert snap.cpu_cores > 0
    assert snap.correlation_id == "cid-probe-1"
    assert snap.sampled_at.endswith("Z")


def test_compute_governor_policy_returns_policy():
    clear_correlation_id()
    snap = probe_system_resources(correlation_id="cid-policy-1")
    policy = compute_governor_policy(image_count=50, point_count=100_000,
                                     snapshot=snap, correlation_id="cid-policy-1")
    assert isinstance(policy, GovernorPolicy)
    assert policy.tier in (1, 2, 3)
    assert policy.max_image_dim_px > 0
    assert policy.max_workers > 0
    assert policy.rationale


def test_governed_execution_report_has_cpu_and_memory():
    clear_correlation_id()
    with GovernedExecution("test_task", budget_s=5.0,
                           correlation_id="cid-geo-1") as ge:
        _ = sum(range(100))
    assert ge.report is not None
    report = ge.report
    assert isinstance(report, GovernedExecutionReport)
    assert report.task_name == "test_task"
    assert report.elapsed_s >= 0
    assert report.budget_s == 5.0
    assert isinstance(report.within_budget, bool)
    assert report.peak_memory_mb >= 0
    assert report.correlation_id == "cid-geo-1"
    report_dict = report.to_dict()
    assert "cpu_percent" in report_dict
    assert "correlation_id" in report_dict


def test_get_current_resource_usage_shape():
    clear_correlation_id()
    usage = get_current_resource_usage(correlation_id="cid-usage-1")
    assert "timestamp" in usage
    assert usage["correlation_id"] == "cid-usage-1"
    assert "cpu_percent" in usage
    assert "ram" in usage
    assert "gpu" in usage
    ram = usage["ram"]
    for k in ("total_mb", "available_mb", "used_percent", "process_rss_mb"):
        assert k in ram
    gpu = usage["gpu"]
    for k in ("device", "free_vram_mb", "total_vram_mb", "vram_used_mb"):
        assert k in gpu


def test_chunk_point_cloud_spatially_logs_and_yields():
    clear_correlation_id()
    points = [(float(i), float(i), float(i)) for i in range(1000)]
    chunks = list(chunk_point_cloud_spatially(points, max_chunk_size=300,
                                              correlation_id="cid-chunk-1"))
    assert len(chunks) == 4
    sizes = [len(c) for c in chunks]
    assert sizes == [300, 300, 300, 100]


def test_resource_snapshot_to_dict():
    clear_correlation_id()
    snap = ResourceSnapshot(
        total_ram_mb=16384, available_ram_mb=8192, cpu_cores=8,
        gpu_name="NVIDIA RTX 4050", free_vram_mb=4096,
        sampled_at="2024-01-01T00:00:00Z", correlation_id="cid-snap-1",
    )
    d = snap.to_dict()
    assert d["total_ram_mb"] == 16384
    assert d["available_ram_mb"] == 8192
    assert d["cpu_cores"] == 8
    assert d["gpu_name"] == "NVIDIA RTX 4050"
    assert d["free_vram_mb"] == 4096
    assert d["correlation_id"] == "cid-snap-1"
