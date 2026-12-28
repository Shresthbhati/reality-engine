"""Tests for the toggle-aware pipeline integration (BUILD_SPEC sec 28.6).

Covered: enabled stages run, disabled stages skip, dependency-disabled propagation,
job-scoped override of a global disable, skipped StageResult shape, and capability metadata.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from engine.capability.pipeline_integration import (
    StageCapability,
    StageToggleVerdict,
    build_skipped_result,
    capability_metadata,
    stage_toggle_verdict,
)
from engine.capability.toggle import CapabilityToggleSystem
from engine.pipeline.stages.base import StageContext


def _sys(tmp_path: Path) -> CapabilityToggleSystem:
    return CapabilityToggleSystem(store_path=tmp_path / "toggles.json")


def _ctx(job_id: str = "job-1") -> StageContext:
    return StageContext(
        job_id=job_id,
        workdir=Path("/tmp"),
        artifacts={},
        params={},
    )


def test_enabled_stage_runs(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-TEX-02", domain="texture")
    cap = StageCapability("CAP-TEX-02", domain="texture")
    ctx = _ctx("job-1")

    verdict = stage_toggle_verdict(s, cap, ctx)
    assert verdict.run is True
    assert isinstance(verdict, StageToggleVerdict)
    assert verdict.state.enabled is True
    assert verdict.skip_reason is None


def test_disabled_stage_skips_with_reason(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-LGT-07", domain="lighting")
    s.disable("CAP-LGT-07", source="global", reason="no inverse-rendering model", set_by="owner")
    cap = StageCapability("CAP-LGT-07", domain="lighting")
    ctx = _ctx("job-1")

    verdict = stage_toggle_verdict(s, cap, ctx)
    assert verdict.run is False
    assert verdict.skip_reason == "disabled"
    assert verdict.state.enabled is False


def test_job_scope_overrides_global_disable(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-TEX-05", domain="texture")
    s.disable("CAP-TEX-05", source="global", reason="albedo not derivable", set_by="owner")
    cap = StageCapability("CAP-TEX-05", domain="texture")

    # global view: disabled
    assert stage_toggle_verdict(s, cap, _ctx("job-1")).run is False

    # job-scoped enable overrides global for this job
    s.enable("CAP-TEX-05", source="job", reason="user measured albedo", set_by="user")
    verdict = stage_toggle_verdict(s, cap, _ctx("job-1"))
    assert verdict.run is True


def test_dependency_disabled_propagates(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-WTR-01", domain="water")
    s.declare_capability("CAP-WTR-05", domain="water", depends_on=("CAP-WTR-01",))
    s.disable("CAP-WTR-01", source="global", reason="no water photos", set_by="owner")

    cap = StageCapability("CAP-WTR-05", domain="water", depends_on=("CAP-WTR-01",))
    verdict = stage_toggle_verdict(s, cap, _ctx("job-1"))
    assert verdict.run is False
    assert verdict.skip_reason == "dependency_disabled: CAP-WTR-01"


def test_dependency_disabled_recorded_in_metadata(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-WTR-01", domain="water")
    s.declare_capability("CAP-WTR-05", domain="water", depends_on=("CAP-WTR-01",))
    s.disable("CAP-WTR-01", source="global", reason="no water photos", set_by="owner")

    ctx = _ctx("job-1")
    meta = capability_metadata(s, "CAP-WTR-05", ctx)
    assert meta["enabled"] is False
    assert meta["dependency_disabled"] == "CAP-WTR-01"
    assert "CAP-WTR-01" in meta["disabled_dependencies"]


def test_build_skipped_result_shape(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-GEO-01", domain="geometry")
    s.disable("CAP-GEO-01", source="global", reason="colmap unavailable", set_by="owner")
    cap = StageCapability("CAP-GEO-01", domain="geometry")
    verdict = stage_toggle_verdict(s, cap, _ctx("job-1"))
    assert verdict.run is False

    result = build_skipped_result("s06_depth", "abc123", verdict.state, verdict.skip_reason)
    assert result.status == "skipped"  # StageStatus is a Literal; compare to the string
    assert result.name == "s06_depth"
    assert result.inputs_hash == "abc123"
    assert result.outputs == {}
    assert result.metrics == {}
    assert result.error is None
    assert "disabled" in result.warnings[0]
    assert isinstance(result.started_at, datetime)
    assert isinstance(result.ended_at, datetime)


def test_unknown_capability_rejected(tmp_path):
    s = _sys(tmp_path)
    cap = StageCapability("CAP-NOPE-99", domain="x")
    with pytest.raises(Exception):
        stage_toggle_verdict(s, cap, _ctx("job-1"))
