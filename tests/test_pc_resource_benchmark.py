"""CI-safe tests for the PC resource measurement/regression benchmark."""

from __future__ import annotations

from benchmarks.hardware.pc_resource_benchmark import run_pc_resource_benchmark


def test_declared_resource_budgets_show_concurrent_oom():
    from benchmarks.hardware.pc_resource_benchmark import _perception_profiles

    profiles = _perception_profiles()
    concurrent = sum(float(p["vram_mb"]) for p in profiles.values())
    assert concurrent > 5200.0

    result = run_pc_resource_benchmark(mode="gpu", include_stress_cases=False, load_multiplier=0.0)
    assert result.budget_mb == 5200.0
    assert result.peak_vram_mb is not None
    assert result.peak_vram_mb <= result.budget_mb


def test_sequential_execution_unloads_models():
    result = run_pc_resource_benchmark(mode="gpu", include_stress_cases=False, load_multiplier=0.0)
    assert result.completed == len(result.stages)
    assert all(stage.status == "completed" for stage in result.stages)
    assert result.sequential_eviction_verified is True
    assert result.eviction_verified is True
    assert result.peak_vram_mb is not None
    assert result.peak_vram_mb <= 2100.0


def test_cancellation_cleans_up_resident_models():
    result = run_pc_resource_benchmark(mode="gpu", cancel_after=1, load_multiplier=0.0)
    assert result.cancelled is True
    assert result.cancellation_cleanup_verified is True
    assert result.completed == 1


def test_oom_refusal_and_recovery():
    result = run_pc_resource_benchmark(mode="gpu", include_stress_cases=True, load_multiplier=0.0)
    refused = [stage for stage in result.stages if stage.status == "refused"]
    assert refused
    assert result.oom_refusal_verified is True


def test_missing_weights_are_unavailable_not_guessed():
    result = run_pc_resource_benchmark(mode="gpu", include_stress_cases=True, load_multiplier=0.0)
    unavailable = [stage for stage in result.stages if stage.status == "unavailable"]
    assert unavailable
    assert result.missing_weights_verified is True


def test_cpu_only_profile_runs_without_vram():
    result = run_pc_resource_benchmark(mode="cpu", include_stress_cases=False, load_multiplier=0.0)
    assert result.mode == "cpu"
    assert result.peak_vram_mb == 0.0
    assert result.completed == len(result.stages)
    assert all(stage.status == "completed" for stage in result.stages)


def test_machine_and_version_metadata_present():
    result = run_pc_resource_benchmark(mode="gpu", include_stress_cases=False, load_multiplier=0.0)
    assert "python" in result.machine
    assert "versions" in result.machine
    assert "torch" in result.machine["versions"]
    assert "profile_sources" in result.machine


def test_hardware_mode_records_without_crashing():
    result = run_pc_resource_benchmark(
        mode="cpu", hardware=True, include_stress_cases=False, load_multiplier=0.0
    )
    assert result.hardware is True
    assert result.peak_rss_mb is None or result.peak_rss_mb >= 0.0


def test_increasing_photo_count_stays_bounded():
    result = run_pc_resource_benchmark(
        mode="gpu", include_stress_cases=False, load_multiplier=0.0, photo_count=3
    )
    assert result.photo_count == 3
    assert result.completed == len(result.stages)
    assert all(stage.status == "completed" for stage in result.stages)
    assert result.peak_vram_mb is not None
    assert result.peak_vram_mb <= 2100.0


def test_hardware_mode_reports_unavailable_gpu(monkeypatch):
    import sys
    import types

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False), version=types.SimpleNamespace(cuda=None)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    result = run_pc_resource_benchmark(
        mode="cpu", hardware=True, include_stress_cases=False, load_multiplier=0.0
    )
    assert result.machine["gpu"]["status"] == "unavailable"
