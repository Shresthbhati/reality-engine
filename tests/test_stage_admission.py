"""Workstream 4: memory-aware stage admission, resource release and per-stage RSS (fake readers; no models, no GPU)."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from engine.hardware import admission as adm
from engine.hardware.admission import MemorySnapshot, StageAdmission, StageNeed
from engine.pipeline.stages.base import StageContext, StageResult, StageSpec
from engine.pipeline.stages.runner import run_stages


def _now():
    return datetime.now(timezone.utc)


class Stage:
    def __init__(self, name, *, required=True, raises=None, status="succeeded"):
        self.spec = StageSpec(name=name, version="1", resource_class="cpu", required=required)
        self.calls, self._raises, self._status = 0, raises, status

    def run(self, ctx):
        self.calls += 1
        if self._raises:
            raise self._raises
        t = _now()
        return StageResult(self.spec.name, self._status, "", {}, {}, [], None, t, t, None)


def _snap(ram=8000.0, vram=None, rss=500.0):
    return MemorySnapshot(avail_ram_mb=ram, rss_mb=rss, free_vram_mb=vram, vram_source="fake")


def _admission(snaps, needs, **kw):
    seq = list(snaps)
    released = []
    a = StageAdmission(needs=needs, reserve_mb=500, max_wait_s=kw.pop("max_wait_s", 4), poll_s=1,
                       reader=lambda: seq.pop(0) if len(seq) > 1 else seq[0], sleep=lambda s: None,
                       release=lambda: released.append(1), sampler_interval_s=0.01, **kw)
    return a, released


def _run(stages, a, tmp_path):
    ctx = StageContext(job_id="j", workdir=tmp_path, artifacts={}, params={}, state={})
    m = run_stages(stages, ctx, admission=a)
    return m, ctx, m.grade([s.spec for s in stages])


def test_admitted_stage_records_rss_and_releases_after_heavy_stages(tmp_path):
    a, released = _admission([_snap()], {"a": StageNeed(ram_mb=1000)})
    m, ctx, grade = _run([Stage("a"), Stage("b")], a, tmp_path)
    assert grade == "succeeded" and len(released) == 1, "released after the heavy stage only (gc is GIL-bound)"
    r = m.stages[0]
    assert r.metrics["rss_before_mb"] == 500.0 and r.metrics["avail_ram_before_mb"] == 8000.0
    assert r.metrics["rss_after_mb"] > 0 and r.peak_rss_mb and r.peak_rss_mb > 0
    assert ctx.state["admission"]["a"]["decision"] == "admit"


def test_insufficient_ram_fails_the_stage_with_numbers_and_never_runs_it(tmp_path):
    a, _ = _admission([_snap(ram=900)], {"heavy": StageNeed(ram_mb=2500)})
    stages = [Stage("heavy"), Stage("after")]
    m, _, grade = _run(stages, a, tmp_path)
    r = m.stages[0]
    assert r.status == "failed" and "admission refused" in r.error and "need 2500 MB" in r.error and "900 MB available" in r.error
    assert r.metrics["admission_refused"] == 1.0 and r.metrics["admission_waited_s"] == 4.0
    assert stages[0].calls == 0 and stages[1].calls == 0, "refused stage not run; required failure stops the run"
    assert grade == "failed"


def test_deferred_stage_runs_once_memory_frees_up(tmp_path):
    a, released = _admission([_snap(ram=900), _snap(ram=900), _snap(ram=6000)], {"heavy": StageNeed(ram_mb=2500)})
    stage = Stage("heavy")
    m, ctx, grade = _run([stage], a, tmp_path)
    assert grade == "succeeded" and stage.calls == 1
    assert m.stages[0].metrics["admission_waited_s"] == 2.0 and "after waiting" in ctx.state["admission"]["heavy"]["reason"]
    assert len(released) >= 3, "each deferral poll collects garbage before re-reading memory"


def test_degrade_records_fallback_and_quality_effect_and_grades_partial(tmp_path):
    need = StageNeed(ram_mb=2500, fallback="half_resolution", fallback_ram_mb=800, quality_effect="coarser depth, +-4 cm")
    a, _ = _admission([_snap(ram=1500)], {"depth": need})
    m, ctx, grade = _run([Stage("depth", required=False)], a, tmp_path)
    r = m.stages[0]
    assert r.status == "degraded" and grade == "partial"
    assert "half_resolution" in r.warnings[0] and "coarser depth" in r.warnings[0]
    assert ctx.state["admission"]["depth"]["fallback"] == "half_resolution"


def test_vram_need_without_a_gpu_reading_is_refused_not_assumed(tmp_path):
    a, _ = _admission([_snap(vram=None)], {"gpu": StageNeed(vram_mb=1700)}, max_wait_s=0)
    m, _, grade = _run([Stage("gpu")], a, tmp_path)
    assert m.stages[0].status == "failed" and "VRAM" in m.stages[0].error and grade == "failed"
    a2, _ = _admission([_snap(vram=1000)], {"gpu": StageNeed(vram_mb=1700)}, max_wait_s=0)
    assert _run([Stage("gpu")], a2, tmp_path)[2] == "failed"
    a3, _ = _admission([_snap(vram=5000)], {"gpu": StageNeed(vram_mb=1700)}, max_wait_s=0)
    assert _run([Stage("gpu")], a3, tmp_path)[2] == "succeeded"


def test_record_mode_measures_but_never_refuses(tmp_path):
    a, _ = _admission([_snap(ram=100)], {"heavy": StageNeed(ram_mb=2500)}, mode="record")
    m, _, grade = _run([Stage("heavy")], a, tmp_path)
    assert grade == "succeeded" and "would refuse" in a.admit("heavy").reason and m.stages[0].metrics["avail_ram_before_mb"] == 100.0


def test_unknown_ram_reading_does_not_block(tmp_path):
    a, _ = _admission([_snap(ram=None)], {"heavy": StageNeed(ram_mb=2500)})
    assert _run([Stage("heavy")], a, tmp_path)[2] == "succeeded"


def test_a_failing_stage_still_releases_and_records_after_metrics(tmp_path):
    a, released = _admission([_snap()], {})
    m, _, grade = _run([Stage("boom", raises=RuntimeError("oom"))], a, tmp_path)
    assert grade == "failed" and released and "rss_after_mb" in m.stages[0].metrics


def test_checkpoint_hits_are_not_admitted(tmp_path):
    class Hit:
        def lookup(self, job_id, name, h):
            t = _now()
            return StageResult(name, "succeeded", h, {}, {}, [], None, t, t, None)

        def record(self, job_id, result):
            raise AssertionError("a reused stage is not re-recorded")

    a, released = _admission([_snap(ram=1)], {"heavy": StageNeed(ram_mb=9999)})
    ctx = StageContext(job_id="j", workdir=tmp_path, artifacts={}, params={}, state={})
    m = run_stages([Stage("heavy")], ctx, checkpoints=Hit(), admission=a)
    assert m.stages[0].status == "succeeded" and not released


def test_real_readers_return_sane_numbers_and_env_modes(monkeypatch):
    assert adm.read_rss_mb() and adm.read_rss_mb() > 5
    assert adm.read_available_ram_mb() and adm.read_available_ram_mb() > 1
    adm.release_resources()  # must not raise and must not import torch
    monkeypatch.setenv("RE_MEMORY_ADMISSION", "off")
    assert StageAdmission.from_env() is None
    monkeypatch.setenv("RE_MEMORY_ADMISSION", "bogus")
    assert StageAdmission.from_env().mode == "enforce"

# ---- resource-aware handling under changing availability (RAM and VRAM) ---------------------------------------------

def test_vram_reserve_is_kept_for_other_gpu_processes(tmp_path):
    """Free VRAM is the DEVICE's free memory; the reserve keeps room for the display and other GPU clients."""
    a, _ = _admission([_snap(vram=2000)], {"gpu": StageNeed(vram_mb=1700)}, max_wait_s=0)
    m, _, grade = _run([Stage("gpu")], a, tmp_path)
    assert grade == "failed" and "reserve" in m.stages[0].error and "2000 MB free" in m.stages[0].error
    # Just enough once the reserve is subtracted -> normal capacity admits.
    a2, _ = _admission([_snap(vram=2212)], {"gpu": StageNeed(vram_mb=1700)}, max_wait_s=0)
    assert _run([Stage("gpu")], a2, tmp_path)[2] == "succeeded"


def test_memory_shrinking_while_waiting_is_refused_after_the_budget(tmp_path):
    """Another process can take memory while we wait: a later good reading is never assumed."""
    a, _ = _admission([_snap(ram=900), _snap(ram=700), _snap(ram=500)], {"heavy": StageNeed(ram_mb=2500)})
    stage = Stage("heavy")
    m, _, grade = _run([stage], a, tmp_path)
    assert grade == "failed" and stage.calls == 0, "a stage is never run on stale headroom"
    assert "insufficient memory after waiting" in m.stages[0].error
    assert m.stages[0].metrics["admission_waited_s"] == 4.0


def test_refused_optional_stage_grades_partial_never_succeeded(tmp_path):
    a, _ = _admission([_snap(ram=900)], {"opt": StageNeed(ram_mb=2500)}, max_wait_s=0)
    m, _, grade = _run([Stage("opt", required=False)], a, tmp_path)
    assert m.stages[0].status == "failed" and grade == "partial"


def test_memory_exhaustion_mid_stage_is_a_failure_with_a_clear_reason(tmp_path):
    """Availability can change DURING a stage; that is a resource failure with numbers, never a success."""
    a, _ = _admission([_snap()], {})
    m, _, grade = _run([Stage("boom", raises=MemoryError("array allocation failed"))], a, tmp_path)
    r = m.stages[0]
    assert grade == "failed" and r.status == "failed"
    assert r.metrics["memory_exhausted"] == 1.0
    assert "memory exhausted during stage 'boom'" in r.error and "available RAM" in r.error

    m2, _, grade2 = _run([Stage("gpu_boom", raises=RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))], a, tmp_path)
    assert grade2 == "failed" and m2.stages[0].metrics["memory_exhausted"] == 1.0


def test_free_vram_follows_cuda_visible_devices():
    rows = {0: 1000.0, 1: 5000.0}
    assert adm._select_free_vram(rows, None) == 1000.0, "default is device 0"
    assert adm._select_free_vram(rows, [1]) == 5000.0, "the first VISIBLE device is the one that matters"
    assert adm._select_free_vram(rows, [2, 1]) == 5000.0, "unknown first index falls through to the next visible"
    assert adm._select_free_vram({}, [1]) is None


def test_visible_gpu_indices_parses_only_physical_indices(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    assert adm._visible_gpu_indices() == [1, 0]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abc123")
    assert adm._visible_gpu_indices() is None
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert adm._visible_gpu_indices() is None


def test_dense_quality_tiering_is_unchanged(monkeypatch):
    """The product default stays the fast dense tier; full quality stays an explicit opt-in."""
    from apps.api.jobs import _dense_quality_options

    monkeypatch.delenv("REALITY_DENSE_QUALITY", raising=False)
    assert _dense_quality_options() == {
        "dense_max_image_size": 800,
        "dense_num_src_images": 4,
        "dense_geom_consistency": False,
    }
    monkeypatch.setenv("REALITY_DENSE_QUALITY", "full")
    assert _dense_quality_options() == {}

# ---- measured VRAM needs for the stages that run inside the reconstruct rung --------------------------

class FineStage:
    """A stand-in fine stage: records whether it ran and optionally sets the rung's result."""

    def __init__(self, name, *, required=False, sets_result=False):
        self.spec = StageSpec(name=name, version="1", resource_class="gpu", required=required)
        self.calls = 0
        self._sets = sets_result

    def run(self, ctx):
        self.calls += 1
        if self._sets:
            ctx.state["slice_result"] = "done"
        t = _now()
        return StageResult(self.spec.name, "succeeded", "", {}, {}, [], None, t, t, None)


def _rung_admission(snap):
    return StageAdmission(
        needs=adm.fine_stage_needs(), reserve_mb=0, vram_reserve_mb=0, max_wait_s=0, poll_s=1,
        reader=lambda: snap, sleep=lambda s: None, release=lambda: None,
    )


def test_fine_stage_vram_needs_are_derived_from_measured_model_footprints():
    """The numbers are the measured table's, not new estimates: if a measurement changes, this fails."""
    from engine.hardware.model_pool import MEASURED_VRAM_MB

    needs = adm.fine_stage_needs()
    assert needs["depth"].vram_mb == max(
        MEASURED_VRAM_MB["dpt_hybrid"], MEASURED_VRAM_MB["depth_anything_v2_small_fp16"]
    )
    assert needs["perception"].vram_mb == (
        MEASURED_VRAM_MB["grounding_dino_tiny_fp16"] + MEASURED_VRAM_MB["sam2_1_hiera_small_fp32"]
    )
    assert needs["dense"].vram_mb == adm.DENSE_MVS_MEASURED_VRAM_MB


def test_rung_admission_refuses_depth_when_vram_is_low(monkeypatch):
    from engine.pipeline.stages import ladder as ladder_mod

    depth, final = FineStage("depth"), FineStage("finalize", required=True, sets_result=True)
    monkeypatch.setattr(ladder_mod, "fine_chain", lambda: [lambda: depth, lambda: final])
    sink = {}
    assert ladder_mod.run_fine_stages([], object(), sink, admission=_rung_admission(_snap(vram=200))) == "done"
    assert depth.calls == 0, "a refused stage never runs"
    assert final.calls == 1, "an optional refusal does not stop the rung"
    assert sink["depth"].status == "failed" and "admission refused" in sink["depth"].error
    assert sink["depth"].metrics["admission_refused"] == 1.0


def test_rung_admission_refusal_of_optional_stage_leaves_the_state_later_stages_read(monkeypatch):
    """Refusing an optional stage must not leave a hole in ctx.state: finalize reads depth, perception, mesh, dense and
    detail. Before the fix a refused depth stage made finalize die with KeyError('depth') and the whole multi-view rung
    fell back to the single-image bootstrap (the real adoption-journey failure)."""
    from engine.pipeline.stages import ladder as ladder_mod
    from engine.pipeline.stages.s06_depth import Depth

    class FinalizeReadsDepth:
        spec = StageSpec(name="finalize", version="1", resource_class="cpu", required=True)
        seen = None

        def run(self, ctx):
            self.seen = ctx.state["depth"]
            ctx.state["slice_result"] = "done"
            t = _now()
            return StageResult(self.spec.name, "succeeded", "", {}, {}, [], None, t, t, None)

    final = FinalizeReadsDepth()
    monkeypatch.setattr(ladder_mod, "fine_chain", lambda: [Depth, lambda: final])
    sink = {}
    assert ladder_mod.run_fine_stages([], object(), sink, admission=_rung_admission(_snap(vram=200))) == "done"
    assert sink["depth"].status == "failed" and "admission refused" in sink["depth"].error
    assert final.seen.facts["status"] == "skipped" and "admission refused" in final.seen.facts["note"]


def test_every_optional_fine_stage_leaves_its_state_when_refused(tmp_path):
    """Each optional fine stage publishes the outcome its downstream stages read, even when admission refuses it."""
    from types import SimpleNamespace

    from engine.pipeline.stages.s06_depth import Depth
    from engine.pipeline.stages.s07_dense import Dense
    from engine.pipeline.stages.s08_mesh import Mesh
    from engine.pipeline.stages.s09_perception import Perception
    from engine.pipeline.stages.s10_detail import Detail

    layout = SimpleNamespace(world="world", diagnostics="diagnostics")
    ctx = StageContext(job_id="j", workdir=tmp_path, artifacts={}, params={}, state={"layout": layout})
    for cls, key in ((Depth, "depth"), (Dense, "dense"), (Mesh, "mesh"), (Perception, "perception"),
                     (Detail, "detail")):
        cls().on_refused(ctx, "admission refused: not enough memory")
        outcome = ctx.state[key]
        if key == "dense":
            assert outcome.world == "world" and outcome.plane_sweep_facts["status"] == "skipped"
        else:
            assert outcome.facts["status"] == "skipped" and "admission refused" in outcome.facts["note"]


def test_rung_admission_runs_depth_with_sufficient_vram(monkeypatch):
    from engine.pipeline.stages import ladder as ladder_mod

    depth, final = FineStage("depth"), FineStage("finalize", required=True, sets_result=True)
    monkeypatch.setattr(ladder_mod, "fine_chain", lambda: [lambda: depth, lambda: final])
    sink = {}
    ladder_mod.run_fine_stages([], object(), sink, admission=_rung_admission(_snap(vram=6000)))
    assert depth.calls == 1 and sink["depth"].status == "succeeded"


def test_rung_admission_unavailable_vram_reading_is_refused_with_reason(monkeypatch):
    from engine.pipeline.stages import ladder as ladder_mod

    depth, final = FineStage("depth"), FineStage("finalize", required=True, sets_result=True)
    monkeypatch.setattr(ladder_mod, "fine_chain", lambda: [lambda: depth, lambda: final])
    sink = {}
    ladder_mod.run_fine_stages([], object(), sink, admission=_rung_admission(_snap(vram=None)))
    assert depth.calls == 0
    assert "no GPU memory reading is available" in sink["depth"].error


def test_rung_admission_refusal_of_required_stage_raises(monkeypatch):
    import pytest

    from engine.pipeline.stages import ladder as ladder_mod

    pose = FineStage("perception", required=True)
    monkeypatch.setattr(ladder_mod, "fine_chain", lambda: [lambda: pose])
    with pytest.raises(RuntimeError, match="admission refused for required stage"):
        ladder_mod.run_fine_stages([], object(), {}, admission=_rung_admission(_snap(vram=100)))


def test_for_needs_shares_mode_and_limits():
    a = StageAdmission(mode="record", reserve_mb=100, vram_reserve_mb=50, max_wait_s=3, poll_s=1)
    b = a.for_needs({"x": StageNeed(ram_mb=1)})
    assert (b.mode, b.reserve_mb, b.vram_reserve_mb, b.max_wait_s, b.poll_s) == ("record", 100, 50, 3, 1)
    assert "x" in b.needs and "x" not in a.needs


def test_vram_reading_prefers_nvidia_smi_on_windows_wddm(monkeypatch):
    """WDDM: torch's mem_get_info was measured blind to other processes, so nvidia-smi wins there."""
    import sys
    import types

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True, mem_get_info=lambda: (4000 * adm.MB, 6000 * adm.MB))
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(adm.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout="0, 2600\n"))

    monkeypatch.setattr(adm.sys, "platform", "win32")
    assert adm.read_free_vram_mb() == (2600.0, "nvidia-smi")
    monkeypatch.setattr(adm.sys, "platform", "linux")
    assert adm.read_free_vram_mb() == (4000.0, "torch")

@pytest.fixture(autouse=True)
def _clean_global_reservation_book():
    """Each test starts and ends with an empty process-wide ledger (no order dependence)."""
    from engine.hardware.reservations import global_reservation_book

    global_reservation_book().reset()
    yield
    global_reservation_book().reset()
