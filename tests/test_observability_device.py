"""Tests for device selection logging, VRAM metrics, and GPU lock queue-delay tracking."""

from __future__ import annotations

from engine.core.device import (
    select_device, get_device_metrics, release_vram, DeviceInfo, DeviceMetrics,
)
from engine.core.logging import clear_correlation_id, set_correlation_id, LogLevel


def test_select_device_returns_cpu_when_forced(monkeypatch):
    monkeypatch.setenv("REALITY_DEVICE", "cpu")
    info = select_device(correlation_id="cid-device-1")
    assert info.device == "cpu"
    assert info.correlation_id == "cid-device-1"
    assert "REALITY_DEVICE=cpu" in info.reason


def test_get_device_metrics_returns_shape():
    clear_correlation_id()
    metrics = get_device_metrics(correlation_id="cid-metrics-1")
    assert isinstance(metrics, DeviceMetrics)
    assert metrics.device in ("cpu", "cuda")
    assert metrics.correlation_id == "cid-metrics-1"
    assert metrics.timestamp.endswith("Z")


def test_device_info_has_is_gpu_property():
    cpu_info = DeviceInfo("cpu", False, "cpu", None, None, "forced", "2024-01-01T00:00:00Z")
    assert cpu_info.is_gpu is False
    cuda_info = DeviceInfo("cuda", True, "NVIDIA RTX 4050", 1024, 6144, "ok", "2024-01-01T00:00:00Z")
    assert cuda_info.is_gpu is True


def test_release_vram_accepts_correlation_id(monkeypatch):
    # Should not raise even without torch
    release_vram(correlation_id="cid-release-1")


def test_select_device_logs_with_correlation_id(monkeypatch, capsys):
    monkeypatch.setenv("REALITY_DEVICE", "cpu")
    set_correlation_id("cid-logged-1")
    try:
        select_device(correlation_id="cid-logged-1")
        captured = capsys.readouterr()
        assert "cid-logged-1" in captured.out
        assert "Device selected: cpu" in captured.out
    finally:
        clear_correlation_id()


def test_gpu_lock_constants():
    from engine.core.gpu_lock import LOCK, WAIT_S, POLL_S
    assert LOCK is not None
    assert WAIT_S == 600.0
    assert POLL_S == 5.0
