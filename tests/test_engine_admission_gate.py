"""Unit tests for the engine admission gate and depth-stage admission wiring.

Covers: admitted engine -> True, non-commercial without dev mode -> False,
missing adapter -> False, unknown engine -> False, no admitted provider -> skipped result.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from engine.capability.toggle import CapabilityToggleSystem
from engine.multiengine.admission_gate import admission_reasons, is_engine_admitted
from engine.multiengine.contract import (
    Availability,
    AvailabilityStatus,
    EngineSpec,
    Task,
)
from engine.multiengine.registry import EngineRegistry
from engine.pipeline.stages.base import StageContext
from engine.pipeline.stages.s06_depth import Depth
from engine.pipeline.vertical_slice import DepthOutcome, VerticalSliceOptions


# ------------------------------------------------------------------ helpers


def _make_spec(
    engine_id: str,
    *,
    integration: str = "adapter",
    commercial_ok: bool = True,
    tasks: frozenset[Task] | None = None,
) -> EngineSpec:
    return EngineSpec(
        engine_id=engine_id,
        name=engine_id,
        version="1",
        tasks=tasks or frozenset({Task.DEPTH}),
        input_schema="RGB image",
        output_schema="depth_map",
        probe=lambda: Availability(AvailabilityStatus.AVAILABLE, "ok", evidence=("test",)),
        licence="MIT",
        commercial_ok=commercial_ok,
        integration=integration,
    )


def _make_reg(*specs: EngineSpec) -> EngineRegistry:
    reg = EngineRegistry()
    for s in specs:
        reg.register(s)
    return reg


def _key(name: str) -> str:
    from engine.multiengine.master_registry import _key as k

    return k(name)


# ------------------------------------------------------------------ admission gate


def test_admitted_engine_returns_true():
    reg = _make_reg(_make_spec("good_engine"))
    with patch(
        "engine.multiengine.admission_gate._master_statuses",
        return_value={_key("good_engine"): "adapter"},
    ):
        assert is_engine_admitted("good_engine", reg=reg) is True


def test_non_commercial_without_dev_mode_is_false():
    reg = _make_reg(_make_spec("bad_engine", commercial_ok=False))
    with patch(
        "engine.multiengine.admission_gate._master_statuses",
        return_value={_key("bad_engine"): "adapter"},
    ):
        assert is_engine_admitted("bad_engine", reg=reg) is False


def test_non_commercial_with_dev_mode_is_true():
    reg = _make_reg(_make_spec("bad_engine", commercial_ok=False))
    with patch(
        "engine.multiengine.admission_gate._master_statuses",
        return_value={_key("bad_engine"): "adapter"},
    ):
        assert is_engine_admitted("bad_engine", reg=reg, dev_mode=True) is True


def test_missing_adapter_is_false():
    reg = _make_reg(_make_spec("no_adapter", integration="registry-only"))
    with patch(
        "engine.multiengine.admission_gate._master_statuses",
        return_value={_key("no_adapter"): "adapter"},
    ):
        assert is_engine_admitted("no_adapter", reg=reg) is False


def test_unknown_engine_is_false():
    reg = _make_reg()
    assert is_engine_admitted("no_such_engine", reg=reg) is False


def test_status_below_adapter_is_false():
    reg = _make_reg(_make_spec("low_engine"))
    with patch(
        "engine.multiengine.admission_gate._master_statuses",
        return_value={_key("low_engine"): "registered"},
    ):
        assert is_engine_admitted("low_engine", reg=reg) is False


def test_admission_reasons_empty_when_admitted():
    reg = _make_reg(_make_spec("good_engine"))
    with patch(
        "engine.multiengine.admission_gate._master_statuses",
        return_value={_key("good_engine"): "adapter"},
    ):
        assert admission_reasons("good_engine", reg=reg) == []


def test_admission_reasons_nonempty_when_not_admitted():
    reg = _make_reg(_make_spec("bad_engine", commercial_ok=False))
    with patch(
        "engine.multiengine.admission_gate._master_statuses",
        return_value={_key("bad_engine"): "adapter"},
    ):
        reasons = admission_reasons("bad_engine", reg=reg)
        assert len(reasons) > 0
        assert any("commercial" in r.lower() for r in reasons)


# ------------------------------------------------------------------ depth stage admission wiring


def _enabled_toggle() -> CapabilityToggleSystem:
    toggle = CapabilityToggleSystem()
    toggle.declare_capability("CAP-GEO-06")
    toggle.declare_capability("CAP-GEO-01")
    return toggle


def _make_ctx(
    tmp_path: Path,
    depth_model: str | None = "midas_dpt_hybrid",
    with_pose_scale: bool = False,
) -> StageContext:
    opts = VerticalSliceOptions(depth_model=depth_model)
    toggle = _enabled_toggle()
    state: dict = {
        "vertical_slice_options": opts,
        "capability_toggle": toggle,
    }
    if with_pose_scale:
        state["pose"] = SimpleNamespace(result=SimpleNamespace(), evidence_items=[])
        state["scale"] = SimpleNamespace(scale_state="relative")
    return StageContext(
        job_id="test",
        workdir=tmp_path,
        artifacts={},
        params={},
        state=state,
    )


def test_no_admitted_provider_skips_depth_stage(tmp_path: Path):
    """When no depth provider is admitted, the stage records 'skipped' with reason 'no_admitted_provider'."""
    ctx = _make_ctx(tmp_path, depth_model="midas_dpt_hybrid")

    with patch(
        "engine.multiengine.depth_providers.check_provider_admission",
        return_value={"admitted": False, "reasons": ["licence not verified"], "metadata": None},
    ):
        result = Depth().run(ctx)

    assert result.status == "skipped"
    assert any("no_admitted_provider" in w for w in result.warnings)
    assert ctx.state["depth"].facts.get("status") == "skipped"
    assert ctx.state["depth"].facts.get("note") == "no_admitted_provider"


def test_admitted_provider_depth_stage_proceeds(tmp_path: Path):
    """When a depth provider is admitted, the stage does not refuse at the admission gate."""
    ctx = _make_ctx(tmp_path, depth_model="depth_pro", with_pose_scale=True)

    with patch(
        "engine.multiengine.depth_providers.check_provider_admission",
        return_value={"admitted": True, "reasons": [], "metadata": {"model_id": "depth_pro"}},
    ):
        result = Depth().run(ctx)

    # Must not be refused at the admission gate (no "no_admitted_provider" skip).
    assert not any("no_admitted_provider" in w for w in result.warnings)


def test_depth_model_none_is_not_refused_by_admission(tmp_path: Path):
    """depth_model=None means disabled, not refused by admission; the stage handles it normally."""
    ctx = _make_ctx(tmp_path, depth_model=None, with_pose_scale=True)

    result = Depth().run(ctx)
    assert result.status == "skipped"
    assert not any("no_admitted_provider" in w for w in result.warnings)


def test_no_registered_provider_is_skipped(tmp_path: Path):
    """When no provider is registered for the configured depth model, skip with no_admitted_provider."""
    ctx = _make_ctx(tmp_path, depth_model="nonexistent_depth_model")

    result = Depth().run(ctx)
    assert result.status == "skipped"
    assert any("no_admitted_provider" in w for w in result.warnings)


# ------------------------------------------------------------------ admission audit report


def test_admission_report_is_json_serialisable():
    from engine.multiengine.admission_audit import admission_report

    import json

    report = admission_report()
    payload = json.dumps(report, default=str)
    assert "total_engines" in report
    assert "engines" in report
    assert "summary" in report
    assert report["summary"]["implemented"] >= 0
    assert report["summary"]["integrated"] >= 0
    assert isinstance(payload, str)
    assert len(payload) > 0
