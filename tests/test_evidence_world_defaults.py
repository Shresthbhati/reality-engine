"""The evidence stage is on by default: which depth engines it picks, what it skips and why, ensemble fusion, and no job-time
downloads. Engines are doubles; nothing loads a model."""

# ruff: noqa: F811
from __future__ import annotations

from types import SimpleNamespace

import pytest

from apps.api import evidence_world_stage as ew
from engine.multiengine.contract import Availability, AvailabilityStatus, Task
from tests.test_lift_stage_e2e import (  # noqa: F401 -- ``photos`` is a fixture
    DX,
    H,
    _camera,
    _Depth,
    _inputs,
    _inverse_depth,
    _per_view,
    _points,
    photos,
)


def _engine(eid, *, licence="Apache-2.0", commercial=True, ok=True, arr=None):
    d = _Depth(_per_view() if arr is None else arr)
    d.spec = SimpleNamespace(engine_id=eid, name=eid, version="v1", tasks=frozenset({Task.DEPTH}), licence=licence,
                             commercial_ok=commercial)
    status = AvailabilityStatus.AVAILABLE if ok else AvailabilityStatus.BLOCKED
    d.check_available = lambda: Availability(status, "ready" if ok else "weights are not cached", evidence=("double",) if ok else ())
    return d


@pytest.fixture(autouse=True)
def _no_multi_engine(monkeypatch):
    """The second (registry-wide) pass would load real models; these tests are about the stage's depth engines."""
    from engine.pipeline import perception_services

    monkeypatch.setattr(perception_services, "run_multi_engine_for_job", lambda **k: {"status": "skipped", "reason": "test"})


@pytest.fixture()
def no_gate(monkeypatch):
    from engine.hardware import model_gate

    monkeypatch.setattr(model_gate, "refusal", lambda key: None)


def test_default_depth_engines_are_only_the_installed_commercial_ones_and_every_skip_says_why(no_gate):
    adapters = {e.spec.engine_id: e for e in (
        _engine("ok_a"), _engine("nc", licence="CC-BY-NC-4.0", commercial=False), _engine("undeclared", licence="", commercial=None),
        _engine("absent", ok=False))}
    selected, skipped = ew.default_depth_engines(adapters)
    why = {s["engine_id"]: s["reason"] for s in skipped}
    assert selected == ["ok_a"]
    assert "licence" in why["nc"] and "licence" in why["undeclared"] and "not cached" in why["absent"]


def test_an_engine_the_machine_cannot_hold_is_skipped_with_the_gate_reason(monkeypatch):
    from engine.hardware import model_gate

    monkeypatch.setattr(model_gate, "refusal", lambda key: "needs 9000 MB of RAM, this PC has 100")
    selected, skipped = ew.default_depth_engines({"ok_a": _engine("ok_a")})
    assert selected == [] and "RAM" in skipped[0]["reason"]


def test_midas_without_cached_weights_is_neither_selected_nor_downloaded(monkeypatch, tmp_path, no_gate):
    torch = pytest.importorskip("torch")
    from engine.multiengine.adapters.depth_adapters import MidasEngineAdapter
    from engine.multiengine.contract import Device, EngineError

    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    monkeypatch.setattr(torch.hub, "load", lambda *a, **k: pytest.fail("torch.hub.load would download at job time"))
    selected, skipped = ew.default_depth_engines({"midas": _engine("midas", licence="MIT")})
    assert selected == [] and "not cached" in skipped[0]["reason"]
    with pytest.raises(EngineError, match="not cached"):
        MidasEngineAdapter(_engine("midas").spec)._load_model_weights(Device("cpu"))


def test_uncached_weights_keep_the_multi_engine_pass_from_downloading(monkeypatch, tmp_path):
    from perception.multi_engine_stage import uncached_weight_engines

    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    assert set(uncached_weight_engines()) == {"lightglue_aliked", "midas", "maskrcnn"}


def _run(tmp_path, photos, adapters_extra, **kw):
    def inputs():
        reg, adapters, probe = _inputs(None)()
        adapters.pop("fake_depth")
        adapters.update(adapters_extra)
        return reg, adapters, probe

    cams = {p: _camera(DX[__import__("os").path.basename(p)]) for p in photos}
    return ew.run_for_job(team_id="t1", world_id="w1", job_id="job-1", sources=photos, base=tmp_path / "ws", flow_inputs=inputs,
                          cameras=cams, points3d=_points(), **kw)


def test_with_nothing_configured_the_job_runs_the_default_depth_engines(tmp_path, photos, monkeypatch, no_gate):
    monkeypatch.delenv(ew.ENV_DEPTH_ENGINES, raising=False)
    r = _run(tmp_path, photos, {"ok_a": _engine("ok_a"), "nc": _engine("nc", licence="CC-BY-NC-4.0", commercial=False)})
    assert r["depth_selection"]["selected"] == ["ok_a"] and r["depth_selection"]["skipped"][0]["engine_id"] == "nc"
    assert [d["engine_id"] for d in r["depth"]] == ["ok_a"] and r["lifting"]["lifted"] == 2


def test_the_env_can_switch_depth_off(tmp_path, photos, monkeypatch, no_gate):
    monkeypatch.setenv(ew.ENV_DEPTH_ENGINES, "none")
    r = _run(tmp_path, photos, {"ok_a": _engine("ok_a")})
    assert r["depth_selection"] == {"mode": "off", "selected": [], "skipped": []} and "depth" not in r


def _wrong_in_one_strip(left):
    """Right everywhere except one vertical strip (15% off) -- a different strip per engine, so only a combination is right."""
    def f(src):
        d = _inverse_depth(DX[__import__("os").path.basename(src)])
        d[:, left:left + 90] *= 1.15
        return d

    return f


def test_engines_of_different_families_are_fused_and_the_held_out_points_decide(tmp_path, photos, no_gate):
    r = _run(tmp_path, photos, {n: _engine(n, arr=_wrong_in_one_strip(x)) for n, x in (("m_a", 40), ("m_b", 330), ("m_c", 660))},
             depth_engines=["m_a", "m_b", "m_c"])
    images = r["lifting"]["images"]
    for img in images:
        ens = img["ensemble"]
        errs = ens["held_out_relative_rmse"]
        assert set(errs) == {"m_a", "m_b", "m_c", "fused"} and ens["median_disagreement"] > 0
        best_single = min(errs[k] for k in ("m_a", "m_b", "m_c"))
        assert (ens["used"] == "fused") == (errs["fused"] is not None and errs["fused"] < best_single)
    print([i["ensemble"]["held_out_relative_rmse"] for i in images], [i["ensemble"]["used"] for i in images])
    assert any(i["ensemble"]["used"] == "fused" for i in images)  # the median removes all three errors
    assert r["lifting"]["lifted"] == 2
