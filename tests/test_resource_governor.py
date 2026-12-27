"""Unit tests for Performance and Resource Governor (Wave 6, Block 38)."""

import sys
import time
import types

import pytest

from engine.core.device import release_vram, select_device
from engine.core.resource_governor import (
    GovernedExecution,
    GovernedExecutionReport,
    GovernorPolicy,
    ResourceSnapshot,
    chunk_point_cloud_spatially,
    compute_governor_policy,
    probe_system_resources,
)
from engine.hardware.admission import MemorySnapshot, StageAdmission, StageNeed
from engine.hardware.reservations import ReservationBook


def test_probe_system_resources():
    res = probe_system_resources()
    assert isinstance(res, ResourceSnapshot)
    assert res.total_ram_mb > 1024
    assert res.available_ram_mb > 0
    assert res.cpu_cores >= 1
    assert isinstance(res.gpu_name, str)


def test_compute_governor_policy_tiers():
    # 1. Abundant resources -> Tier 1
    high_res = ResourceSnapshot(
        total_ram_mb=32768,
        available_ram_mb=24576,
        cpu_cores=16,
        gpu_name="NVIDIA RTX 4090",
        free_vram_mb=16000,
    )
    p1 = compute_governor_policy(image_count=50, point_count=100_000, snapshot=high_res)
    assert p1.tier == 1
    assert p1.max_image_dim_px >= 3840
    assert p1.decimation_ratio == 1.0
    assert p1.enable_out_of_core is False

    # 2. Constrained resources -> Tier 3
    low_res = ResourceSnapshot(
        total_ram_mb=4096,
        available_ram_mb=1800,
        cpu_cores=2,
        gpu_name="cpu",
        free_vram_mb=None,
    )
    p3 = compute_governor_policy(image_count=200, point_count=2_000_000, snapshot=low_res)
    assert p3.tier == 3
    assert p3.max_image_dim_px <= 1024
    assert p3.decimation_ratio <= 0.25
    assert p3.enable_out_of_core is True
    assert p3.max_workers <= 2


def test_chunk_point_cloud_spatially():
    # 750 points spread along X axis
    pts = [(float(x) * 0.1, 0.0, 0.0) for x in range(750)]

    chunks = list(chunk_point_cloud_spatially(pts, max_chunk_size=200))
    # 750 / 200 = 4 chunks (200, 200, 200, 150)
    assert len(chunks) == 4
    assert len(chunks[0]) == 200
    assert len(chunks[1]) == 200
    assert len(chunks[2]) == 200
    assert len(chunks[3]) == 150

    # Total points preserved
    total_pts = sum(len(c) for c in chunks)
    assert total_pts == 750


def test_governed_execution_context():
    policy = GovernorPolicy(
        tier=2,
        max_image_dim_px=1920,
        max_points_in_memory=500_000,
        voxel_pitch_m=0.015,
        decimation_ratio=0.5,
        max_workers=4,
        enable_out_of_core=False,
        rationale="Test policy",
    )

    with GovernedExecution(task_name="test_filter_dense_cloud", budget_s=2.0, policy=policy) as gov:
        time.sleep(0.05)

    assert gov.report is not None
    assert isinstance(gov.report, GovernedExecutionReport)
    assert gov.report.task_name == "test_filter_dense_cloud"
    assert gov.report.elapsed_s >= 0.04
    assert gov.report.within_budget is True
    assert gov.report.policy.tier == 2


def test_select_device_handles_windows_cuda_visible_devices_zero_count(monkeypatch):
    monkeypatch.delenv("REALITY_DEVICE", raising=False)
    empty_cache_calls = []

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 0,
        get_device_name=lambda _idx: (_ for _ in ()).throw(AssertionError("Invalid device id")),
        empty_cache=lambda: empty_cache_calls.append(1),
    )
    fake_torch = types.SimpleNamespace(cuda=fake_cuda)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    info = select_device()
    assert info.device == "cpu"
    assert info.is_gpu is False
    assert info.fp16 is False
    assert info.free_vram_mb is None

    snap = probe_system_resources()
    assert snap.gpu_name == "cpu"
    assert snap.free_vram_mb is None

    release_vram()
    assert empty_cache_calls == []


def test_select_device_rejects_zero_vram_and_negative_budget(monkeypatch):
    monkeypatch.delenv("REALITY_DEVICE", raising=False)
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_name=lambda _idx: "Fake 6GB GPU",
        mem_get_info=lambda: (0, 6144 * 1024 * 1024),
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=fake_cuda))

    info = select_device(min_free_vram_mb=-100)
    assert info.device == "cpu"
    assert info.free_vram_mb == 0
    assert "only 0 MB VRAM free" in info.reason


def test_compute_governor_policy_guards_negative_and_zero_inputs():
    zero_res = ResourceSnapshot(
        total_ram_mb=0,
        available_ram_mb=0,
        cpu_cores=0,
        gpu_name="cpu",
        free_vram_mb=0,
    )
    p_zero = compute_governor_policy(image_count=-50, point_count=-1000, snapshot=zero_res)
    assert p_zero.tier == 3
    assert p_zero.enable_out_of_core is True
    assert p_zero.max_workers >= 1


def test_chunk_point_cloud_rejects_non_positive_chunk_size():
    pts = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
    with pytest.raises(ValueError, match="positive"):
        list(chunk_point_cloud_spatially(pts, max_chunk_size=0))
    with pytest.raises(ValueError, match="positive"):
        list(chunk_point_cloud_spatially(pts, max_chunk_size=-5))


def test_reservation_refuses_over_budget_vram_even_when_ram_is_unknown():
    book = ReservationBook()
    snap_6gb = MemorySnapshot(avail_ram_mb=None, rss_mb=500.0, free_vram_mb=6144.0, vram_source="fake")
    # Over-budget (> 6 GB) VRAM request must be refused cleanly, never bypassed by unknown RAM
    r_over = book.try_reserve(owner="over", ram_mb=1000.0, vram_mb=7000.0, snapshot=snap_6gb)
    assert r_over is None
    assert book.reserved_vram_mb == 0.0
    assert book.refused == 1

    # Unknown VRAM must also be refused when RAM is unknown
    snap_no_vram = MemorySnapshot(avail_ram_mb=None, rss_mb=500.0, free_vram_mb=None, vram_source="unknown")
    r_none = book.try_reserve(owner="no-vram", ram_mb=500.0, vram_mb=1000.0, snapshot=snap_no_vram)
    assert r_none is None
    assert book.reserved_vram_mb == 0.0


def test_admission_headroom_vram_uses_reserved_vram_not_ram():
    book = ReservationBook()
    snap = MemorySnapshot(avail_ram_mb=8000.0, rss_mb=500.0, free_vram_mb=6000.0, vram_source="fake")
    policy = StageAdmission(
        mode="enforce",
        needs={"gpu_stage": StageNeed(ram_mb=1000.0, vram_mb=2500.0)},
        book=book,
        reserve_mb=0.0,
        vram_reserve_mb=0.0,
        max_wait_s=0.0,
        reader=lambda: snap,
        sleep=lambda _s: None,
        release=lambda: None,
    )
    adm = policy.admit("gpu_stage")
    assert adm.decision == "admit"
    assert adm.metrics["admission_reserved_ram_mb"] == 1000.0
    assert adm.metrics["admission_reserved_vram_mb"] == 2500.0
    assert adm.metrics["admission_headroom_vram_mb"] == 3500.0
    adm.release()
