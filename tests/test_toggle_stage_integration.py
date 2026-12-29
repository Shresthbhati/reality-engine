"""Unit tests for toggle-aware stage integration into production stages.

Covered:
  1. A stage with its toggle disabled returns a skipped StageResult with the correct
     skip_reason and never runs its body.
  2. A stage with its toggle enabled runs normally (gate_stage returns None).
  3. Dependency-disabled propagation: a stage whose dependency is disabled is skipped
     with ``dependency_disabled: <id>``.
  4. Job-scoped override of a global disable: a per-job enable wins over global disable.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from engine.capability.pipeline_integration import (
    StageCapability,
    build_skipped_result,
    stage_toggle_verdict,
)
from engine.capability.toggle import CapabilityToggleSystem
from engine.pipeline.stages.base import StageContext
from engine.pipeline.stages.toggle_wrapper import gate_stage


def _sys(tmp_path: Path) -> CapabilityToggleSystem:
    return CapabilityToggleSystem(store_path=tmp_path / "toggles.json")


def _ctx(job_id: str = "job-1", toggle=None) -> StageContext:
    return StageContext(
        job_id=job_id,
        workdir=Path("/tmp"),
        artifacts={},
        params={},
        state={"capability_toggle": toggle} if toggle is not None else {},
    )


def _spec(name: str = "depth", version: str = "1"):
    return type("Spec", (), {"name": name, "version": version})()


# ---------------------------------------------------------------- gate_stage

def test_gate_stage_disabled_returns_skipped(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-GEO-01", domain="geometry")
    s.declare_capability("CAP-GEO-06", domain="depth", depends_on=("CAP-GEO-01",))
    s.disable("CAP-GEO-06", source="global", reason="no depth model", set_by="owner")

    cap = StageCapability("CAP-GEO-06", domain="depth", depends_on=("CAP-GEO-01",))
    ctx = _ctx("job-1", toggle=s)

    result = gate_stage(cap, ctx, _spec("depth"))
    assert result is not None
    assert result.status == "skipped"
    assert result.name == "depth"
    assert result.inputs_hash  # computed by gate_stage, non-empty
    assert len(result.inputs_hash) == 64  # sha256 hex digest
    assert result.outputs == {}
    assert result.metrics == {}
    assert result.error is None
    assert result.warnings[0].startswith("disabled")
    assert isinstance(result.started_at, datetime)
    assert isinstance(result.ended_at, datetime)


def test_gate_stage_enabled_returns_none(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-GEO-01", domain="geometry")
    s.declare_capability("CAP-GEO-06", domain="depth", depends_on=("CAP-GEO-01",))

    cap = StageCapability("CAP-GEO-06", domain="depth", depends_on=("CAP-GEO-01",))
    ctx = _ctx("job-1", toggle=s)

    result = gate_stage(cap, ctx, _spec("depth"))
    assert result is None  # may run normally


def test_gate_stage_dependency_disabled_propagates(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-GEO-01", domain="geometry")
    s.declare_capability("CAP-GEO-06", domain="depth", depends_on=("CAP-GEO-01",))
    s.disable("CAP-GEO-01", source="global", reason="colmap unavailable", set_by="owner")

    cap = StageCapability("CAP-GEO-06", domain="depth", depends_on=("CAP-GEO-01",))
    ctx = _ctx("job-1", toggle=s)

    result = gate_stage(cap, ctx, _spec("depth"))
    assert result is not None
    assert result.status == "skipped"
    assert result.name == "depth"
    assert "dependency_disabled: CAP-GEO-01" in result.warnings[0]


# ---------------------------------------------------------------- stage_toggle_verdict directly

def test_stage_toggle_verdict_disabled_with_reason(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-GEO-01", domain="geometry")
    s.declare_capability("CAP-OBJ-01", domain="objects", depends_on=("CAP-GEO-01",))
    s.disable("CAP-OBJ-01", source="global", reason="no detector weights", set_by="owner")

    cap = StageCapability("CAP-OBJ-01", domain="objects", depends_on=("CAP-GEO-01",))
    verdict = stage_toggle_verdict(s, cap, _ctx("job-1"))

    assert verdict.run is False
    assert verdict.skip_reason == "disabled"
    assert verdict.state.enabled is False


def test_stage_toggle_verdict_dependency_disabled(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-GEO-01", domain="geometry")
    s.declare_capability("CAP-OBJ-01", domain="objects", depends_on=("CAP-GEO-01",))
    s.disable("CAP-GEO-01", source="global", reason="no geometry", set_by="owner")

    cap = StageCapability("CAP-OBJ-01", domain="objects", depends_on=("CAP-GEO-01",))
    verdict = stage_toggle_verdict(s, cap, _ctx("job-1"))

    assert verdict.run is False
    assert verdict.skip_reason == "dependency_disabled: CAP-GEO-01"


# ---------------------------------------------------------------- job-scope override

def test_job_scope_override_of_global_disable(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-GEO-01", domain="geometry")
    s.declare_capability("CAP-GEO-06", domain="depth", depends_on=("CAP-GEO-01",))
    s.disable("CAP-GEO-06", source="global", reason="globally off", set_by="owner")

    cap = StageCapability("CAP-GEO-06", domain="depth", depends_on=("CAP-GEO-01",))

    # global view: disabled (dependency CAP-GEO-01 is enabled, so only the explicit disable matters)
    assert stage_toggle_verdict(s, cap, _ctx("job-1")).run is False

    # job-scoped enable overrides global for this job
    s.enable("CAP-GEO-06", source="job", reason="user requested depth", set_by="user")
    assert stage_toggle_verdict(s, cap, _ctx("job-1")).run is True


# ---------------------------------------------------------------- build_skipped_result shape

def test_build_skipped_result_all_fields(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-GEO-01", domain="geometry")
    s.disable("CAP-GEO-01", source="global", reason="colmap unavailable", set_by="owner")
    cap = StageCapability("CAP-GEO-01", domain="geometry")
    verdict = stage_toggle_verdict(s, cap, _ctx("job-1"))

    result = build_skipped_result("s03_reconstruct", "abc123", verdict.state, verdict.skip_reason)
    assert result.status == "skipped"
    assert result.name == "s03_reconstruct"
    assert result.inputs_hash == "abc123"
    assert result.outputs == {}
    assert result.metrics == {}
    assert result.error is None
    assert "disabled" in result.warnings[0]
    assert isinstance(result.started_at, datetime)
    assert isinstance(result.ended_at, datetime)
    assert result.peak_rss_mb is None
