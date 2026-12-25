"""QA01: engine ablation, with fake engines only (no GPU, no real capture)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import engine_ablation as ab  # noqa: E402

BASE = {"status": "ok", "registered_cameras": 8, "reprojection_error_px": 0.7, "wall_count": 4, "openings": 2,
        "time_s": 1.0, "peak_gpu_mb": None, "engines": {"a": "ran", "b": "ran"}}


def fake(overrides=None):
    """A runner with fake engines: ``overrides`` maps the engine turned off (None = baseline) to record changes."""
    calls = []

    def run(dataset, off, run_dir):
        calls.append((str(dataset), off))
        rec = {**BASE, "engines": {k: v for k, v in BASE["engines"].items() if k != off}}
        rec.update((overrides or {}).get(off, {}))
        return rec

    run.calls = calls
    return run


def go(tmp_path, run, datasets=("cap1",), **kw):
    kw.setdefault("gpu_used", lambda: 0.0)
    return ab.ablate(list(datasets), tmp_path / "r.json", run=run, engines=("a", "b"), **kw)


def verdicts(result, capture="cap1"):
    return {e: row["verdict"] for e, row in result["captures"][capture]["table"].items()}


@pytest.mark.parametrize("status", ["failed", "unavailable"])
def test_failed_or_unavailable_engine_is_never_no_effect(tmp_path, status):
    res = go(tmp_path, fake({None: {"engines": {"a": status, "b": "ran"}}}))
    assert verdicts(res) == {"a": status, "b": "no_change"}
    assert res["removal_candidates"] == []


def test_engine_with_no_record_is_not_reported(tmp_path):
    res = go(tmp_path, fake({None: {"engines": {"b": "ran"}}}))
    assert verdicts(res)["a"] == "not_reported"


def test_same_input_same_table_and_difference_is_shown(tmp_path):
    run = fake({"a": {"wall_count": 3}})
    first = go(tmp_path / "1", run)
    assert first["captures"]["cap1"]["table"] == go(tmp_path / "2", run)["captures"]["cap1"]["table"]
    assert verdicts(first) == {"a": "changed", "b": "no_change"}
    assert first["captures"]["cap1"]["table"]["a"]["differences"] == {"wall_count": [4, 3]}


def test_a_metric_that_moves_between_two_baselines_is_noise_not_an_engine_effect(tmp_path):
    seen = []

    def run(dataset, off, run_dir):
        seen.append(off)
        cameras = 8 if off is None and seen.count(None) == 1 else 5
        return {**fake()(dataset, off, run_dir), "registered_cameras": cameras}

    assert verdicts(go(tmp_path, run)) == {"a": "within_noise", "b": "within_noise"}


def test_unmeasured_is_not_no_change(tmp_path):
    none = {"wall_count": None, "openings": None}
    res = go(tmp_path, fake({None: none, "a": none, "b": none}))
    assert verdicts(res) == {"a": "not_measured", "b": "not_measured"}


def test_a_world_without_walls_cannot_show_that_an_engine_does_nothing(tmp_path):
    none = {"wall_count": 0, "openings": 0}
    res = go(tmp_path, fake({None: none, "a": none, "b": none}), datasets=("c1", "c2", "c3"))
    assert verdicts(res, "c1") == {"a": "not_measured", "b": "not_measured"}
    assert res["removal_candidates"] == []


def test_baseline_failure_skips_the_engine_runs(tmp_path):
    run = fake({None: {"status": "failed", "error": "boom"}})
    res = go(tmp_path, run)
    assert verdicts(res) == {"a": "baseline_failed", "b": "baseline_failed"}
    assert run.calls == [("cap1", None)]


def test_failed_off_run_and_engine_that_stayed_on(tmp_path):
    res = go(tmp_path, fake({"a": {"status": "failed"}, "b": {"engines": {"a": "ran", "b": "ran"}}}))
    assert verdicts(res) == {"a": "run_failed", "b": "not_disabled"}


def test_crash_keeps_finished_runs_and_rerun_only_does_the_rest(tmp_path):
    ok = fake()

    def crashing(dataset, off, run_dir):
        if off == "b":
            raise KeyboardInterrupt
        return ok(dataset, off, run_dir)

    with pytest.raises(KeyboardInterrupt):
        go(tmp_path, crashing)
    saved = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert set(saved["captures"]["cap1"]["runs"]) == {"baseline", "off:a"}
    again = fake()
    go(tmp_path, again)
    assert again.calls == [("cap1", "b"), ("cap1", None)]


def test_a_run_that_raises_is_recorded_and_the_others_continue(tmp_path):
    ok = fake()

    def run(dataset, off, run_dir):
        if off == "a":
            raise RuntimeError("engine blew up")
        return ok(dataset, off, run_dir)

    res = go(tmp_path, run)
    assert verdicts(res) == {"a": "run_failed", "b": "no_change"}
    assert "engine blew up" in res["captures"]["cap1"]["runs"]["off:a"]["error"]


@pytest.mark.parametrize("used", [1500.0, None])
def test_refuses_to_start_when_the_gpu_is_busy_or_unknown(tmp_path, used):
    run = fake()
    with pytest.raises(ab.GpuBusy):
        go(tmp_path, run, gpu_used=lambda: used)
    assert run.calls == []


def test_removal_candidate_needs_three_captures_and_report_says_difference_only(tmp_path):
    assert go(tmp_path, fake(), datasets=("c1", "c2"))["removal_candidates"] == []
    res = go(tmp_path, fake(), datasets=("c3",))  # captures accumulate in the same file
    assert res["removal_candidates"] == ["a", "b"]
    assert "not accuracy" in res["notice"]


def test_record_takes_only_what_the_report_measured():
    report = {
        "stage1_registration": {"bundle_adjustment": {"status": "refused", "n_cameras": 5},
                                "engine_executions": [{"engine_id": "lightglue_aliked", "status": "failed"}]},
        "stage2_production_run": {"status": "partial", "vram_peak_mb": None,
                                  "engine_executions": [{"engine_id": "midas", "status": "succeeded"},
                                                        {"engine_id": "sam2", "status": "skipped"}]},
    }
    rec = ab.record_from_report(report, None)
    assert rec["status"] == "ok"
    assert rec["registered_cameras"] is rec["reprojection_error_px"] is rec["peak_gpu_mb"] is None
    assert rec["wall_count"] is rec["openings"] is None
    assert rec["engines"] == {"lightglue_aliked": "failed", "midas": "ran", "sam2": "unavailable"}
    assert ab.record_from_report({}, None)["status"] == "failed"


def test_disable_turns_the_engine_off_in_every_place_the_run_uses_it(monkeypatch):
    from apps.api import evidence_world_stage as stage
    from perception import engine_adapters, engine_orchestrator as orch

    def register():
        orch.register_engine(orch.EngineSpec(engine_id="maskrcnn", architecture_id="fake"), lambda *a: None)
        return ["maskrcnn"]

    monkeypatch.setattr(orch, "_ENGINES", {})
    monkeypatch.setattr(orch, "_ENGINE_FNS", {})
    monkeypatch.setattr(engine_adapters, "register_all_engines", register)
    monkeypatch.setattr(stage, "_default_flow_inputs", lambda: ("reg", {"mask_rcnn": 1, "midas": 2}, "probe"))
    monkeypatch.setenv(stage.ENV_DEPTH_ENGINES, "midas,maskrcnn")

    ab.disable("maskrcnn")

    assert engine_adapters.register_all_engines() == []
    assert orch.list_engines() == []
    assert stage._default_flow_inputs()[1] == {"midas": 2}
    assert ab.os.environ[stage.ENV_DEPTH_ENGINES] == "midas"
