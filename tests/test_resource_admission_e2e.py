"""Milestone 1 regression tests: workload-aware resource estimation, quality preservation,
deferred/refused/shrinking/unavailable headroom, and cancellation while deferred."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from engine.hardware.admission import (
    MemorySnapshot,
    StageAdmission,
    StageNeed,
    build_workload_needs,
)
from engine.pipeline.stages.base import StageContext, StageResult, StageSpec
from engine.pipeline.stages.runner import StageCancelled, run_stages


def _now():
    return datetime.now(timezone.utc)


class _DummyStage:
    def __init__(self, name: str, required: bool = True):
        self.spec = StageSpec(name=name, version="1", resource_class="highmem", required=required)
        self.calls = 0

    def run(self, ctx: StageContext) -> StageResult:
        self.calls += 1
        t = _now()
        return StageResult(
            name=self.spec.name,
            status="succeeded",
            inputs_hash="",
            outputs={},
            metrics={},
            warnings=[],
            error=None,
            started_at=t,
            ended_at=t,
            peak_rss_mb=None,
        )


def test_build_workload_needs_scales_with_photo_count_and_respects_gpu_availability():
    needs_small, basis_small = build_workload_needs(photo_count=5, gpu_available=True)
    needs_large, basis_large = build_workload_needs(photo_count=40, gpu_available=True)
    needs_cpu, basis_cpu = build_workload_needs(photo_count=40, gpu_available=False)

    assert needs_large["reconstruct"].ram_mb > needs_small["reconstruct"].ram_mb
    assert needs_small["reconstruct"].vram_mb > 0
    assert needs_small["perception"].vram_mb >= 1700.0
    assert needs_cpu["reconstruct"].vram_mb == 0.0
    assert needs_cpu["perception"].vram_mb == 0.0
    assert "whole-device estimate" in basis_small["reconstruct"]
    assert "CPU path" in basis_cpu["perception"]
    assert "N=40" in basis_large["reconstruct"]


def test_from_env_preserves_quality_and_refuses_instead_of_silent_downgrade(monkeypatch, tmp_path):
    monkeypatch.setenv("RE_MEMORY_ADMISSION", "enforce")
    monkeypatch.delenv("RE_ADMISSION_ALLOW_DOWNGRADE", raising=False)

    need = StageNeed(
        ram_mb=2500.0,
        vram_mb=1700.0,
        fallback="low_res",
        fallback_ram_mb=500.0,
        fallback_vram_mb=0.0,
        quality_effect="half resolution",
    )
    snap = MemorySnapshot(avail_ram_mb=1500.0, rss_mb=300.0, free_vram_mb=4000.0, vram_source="nvidia-smi")
    adm = StageAdmission.from_env(
        needs={"reconstruct": need},
        reader=lambda: snap,
        sleep=lambda _s: None,
        release=lambda: None,
        max_wait_s=0.0,
    )
    assert adm is not None
    assert adm.preserve_quality is True

    stage = _DummyStage("reconstruct")
    ctx = StageContext(job_id="j1", workdir=tmp_path, artifacts={}, params={}, state={})
    manifest = run_stages([stage], ctx, admission=adm)
    assert stage.calls == 0
    assert manifest.stages[0].status == "failed"
    assert "admission refused" in (manifest.stages[0].error or "")


def test_shrinking_headroom_defers_and_refuses_later_stage_without_downgrade(tmp_path):
    snaps = [
        # Stage 1 ('evidence_resolve') fits comfortably
        MemorySnapshot(avail_ram_mb=6000.0, rss_mb=200.0, free_vram_mb=4000.0, vram_source="nvidia-smi"),
        # Stage 2 ('reconstruct') sees shrunk RAM and stays low across polls -> refused
        MemorySnapshot(avail_ram_mb=1100.0, rss_mb=400.0, free_vram_mb=4000.0, vram_source="nvidia-smi"),
        MemorySnapshot(avail_ram_mb=1000.0, rss_mb=420.0, free_vram_mb=4000.0, vram_source="nvidia-smi"),
    ]
    deferred_events: list[tuple[str, float]] = []
    admit_decisions: list[str] = []

    adm = StageAdmission(
        needs={
            "evidence_resolve": StageNeed(ram_mb=150.0),
            "reconstruct": StageNeed(ram_mb=2500.0, vram_mb=1700.0),
        },
        reserve_mb=500.0,
        max_wait_s=1.0,
        poll_s=1.0,
        preserve_quality=True,
        reader=lambda: snaps.pop(0) if len(snaps) > 1 else snaps[0],
        sleep=lambda _s: None,
        release=lambda: None,
        sampler_interval_s=0.01,
    )

    s1, s2 = _DummyStage("evidence_resolve"), _DummyStage("reconstruct")
    ctx = StageContext(job_id="j-shrink", workdir=tmp_path, artifacts={}, params={}, state={})
    manifest = run_stages(
        [s1, s2],
        ctx,
        admission=adm,
        on_defer=lambda st, _probs, waited, _snap: deferred_events.append((st, waited)),
        on_admit=lambda a: admit_decisions.append(a.decision),
    )

    assert s1.calls == 1
    assert s2.calls == 0
    assert manifest.stages[0].status == "succeeded"
    assert manifest.stages[1].status == "failed"
    assert manifest.stages[1].metrics["admission_refused"] == 1.0
    assert deferred_events == [("reconstruct", 0.0)]
    assert admit_decisions == ["admit", "fail"]


def test_cancellation_while_deferred_aborts_wait_immediately(tmp_path):
    polls = 0
    cancel_flag = False

    def read_low():
        nonlocal polls, cancel_flag
        polls += 1
        if polls >= 2:
            cancel_flag = True
        return MemorySnapshot(avail_ram_mb=800.0, rss_mb=300.0, free_vram_mb=500.0, vram_source="nvidia-smi")

    adm = StageAdmission(
        needs={"reconstruct": StageNeed(ram_mb=2500.0, vram_mb=1700.0)},
        reserve_mb=500.0,
        max_wait_s=30.0,
        poll_s=1.0,
        preserve_quality=True,
        reader=read_low,
        sleep=lambda _s: None,
        release=lambda: None,
    )

    stage = _DummyStage("reconstruct")
    ctx = StageContext(job_id="j-cancel-defer", workdir=tmp_path, artifacts={}, params={}, state={})
    with pytest.raises(StageCancelled, match="cancelled while deferred"):
        run_stages(
            [stage],
            ctx,
            admission=adm,
            should_cancel=lambda: cancel_flag,
            on_defer=lambda *_args: None,
        )

    assert stage.calls == 0
    assert polls == 2, "must exit wait loop as soon as cancel is observed, not sleep 30s"
