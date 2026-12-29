"""Toggle gating wired into production stages (BUILD_SPEC sec 28.6, REQ-TOG-02).

Covers all five toggle scope levels (global/project/world/job/entity) precedence,
dependency-disabled propagation, UnknownCapability, skipped StageResult shape, and
enabled-stage passthrough. Uses synthetic StageContext and CapabilityToggleSystem
instances -- no real images, no GPU.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from engine.capability.pipeline_integration import StageCapability, stage_toggle_verdict
from engine.capability.toggle import CapabilityToggleSystem, UnknownCapability
from engine.pipeline.stages.base import StageContext, compute_inputs_hash
from engine.pipeline.stages.s03_reconstruct import Reconstruct
from engine.pipeline.stages.s06_depth import Depth
from engine.pipeline.stages.s09_perception import Perception
from engine.pipeline.stages.s11_compile_validate import CompileValidate

# (stage name, capability id, domain, dependencies) -- mirrors the declarations in each stage module.
_CAPS = [
    ("reconstruct", "CAP-GEO-01", "geometry", ()),
    ("depth", "CAP-GEO-06", "depth", ("CAP-GEO-01",)),
    ("perception", "CAP-OBJ-01", "objects", ("CAP-GEO-01",)),
    ("compile_validate", "CAP-OBJ-03", "semantics", ("CAP-OBJ-01",)),
]


def _sys(tmp_path: Path) -> CapabilityToggleSystem:
    return CapabilityToggleSystem(store_path=tmp_path / "toggles.json")


def _declare_all(s: CapabilityToggleSystem) -> None:
    s.declare_capability("CAP-GEO-01", domain="geometry")
    s.declare_capability("CAP-GEO-06", domain="depth", depends_on=("CAP-GEO-01",))
    s.declare_capability("CAP-OBJ-01", domain="objects", depends_on=("CAP-GEO-01",))
    s.declare_capability("CAP-OBJ-03", domain="semantics", depends_on=("CAP-OBJ-01",))


def _ctx(job_id: str = "job-1", toggle=None) -> StageContext:
    ctx = StageContext(job_id=job_id, workdir=Path("/tmp"), artifacts={}, params={})
    if toggle is not None:
        ctx.state["capability_toggle"] = toggle
    return ctx


def _assert_skipped(result, stage_name, reason_substring: str) -> None:
    assert result.status == "skipped"
    assert result.name == stage_name
    assert result.inputs_hash == compute_inputs_hash(
        {"reconstruct": "1", "depth": "1", "perception": "1", "compile_validate": "2"}[stage_name],
        {},
        {},
    )
    assert result.outputs == {}
    assert result.metrics == {}
    assert result.error is None
    assert result.warnings, "skipped result must carry a warning with the skip reason"
    assert reason_substring in result.warnings[0]
    assert isinstance(result.started_at, datetime)
    assert isinstance(result.ended_at, datetime)


# ---------------------------------------------------------------------------
# (1) Global disable -> every stage skipped
# ---------------------------------------------------------------------------
def test_global_disable_skips_all_stages(tmp_path):
    s = _sys(tmp_path)
    _declare_all(s)
    s.disable("CAP-GEO-01", source="global", reason="no geometry source", set_by="owner")

    ctx = _ctx("job-1", toggle=s)
    results = {name: stage.run(ctx) for name, stage, _cap_id in _stages()}

    # CAP-GEO-01 itself disabled -> "disabled"
    assert results["reconstruct"].status == "skipped"
    assert "disabled" in results["reconstruct"].warnings[0]
    # depth / perception depend on disabled CAP-GEO-01 -> "dependency_disabled: CAP-GEO-01"
    assert results["depth"].status == "skipped"
    assert "dependency_disabled: CAP-GEO-01" in results["depth"].warnings[0]
    assert results["perception"].status == "skipped"
    assert "dependency_disabled: CAP-GEO-01" in results["perception"].warnings[0]
    # compile_validate -> CAP-OBJ-01 -> its dependency CAP-GEO-01 disabled
    assert results["compile_validate"].status == "skipped"
    assert "dependency_disabled: CAP-OBJ-01" in results["compile_validate"].warnings[0]

    _assert_skipped(results["reconstruct"], "reconstruct", "disabled")


# ---------------------------------------------------------------------------
# (2) Per-job override of a global disable -> that job's stage proceeds
# ---------------------------------------------------------------------------
def test_job_override_of_global_disable(tmp_path):
    s = _sys(tmp_path)
    _declare_all(s)
    s.disable("CAP-GEO-01", source="global", reason="no geometry", set_by="owner")
    ctx = _ctx("job-1", toggle=s)

    cap = StageCapability("CAP-GEO-01", domain="geometry")
    assert stage_toggle_verdict(s, cap, ctx).run is False
    assert Reconstruct().run(ctx).status == "skipped"

    # job-scoped enable overrides the global disable for this job
    s.enable("CAP-GEO-01", source="job", reason="job-1 override", set_by="user")
    verdict = stage_toggle_verdict(s, cap, ctx)
    assert verdict.run is True
    assert verdict.skip_reason is None


# ---------------------------------------------------------------------------
# (3) Per-world override -> that world's stage proceeds
# ---------------------------------------------------------------------------
def test_world_override_of_global_disable(tmp_path):
    s = _sys(tmp_path)
    _declare_all(s)
    s.disable("CAP-GEO-01", source="global", reason="no geometry", set_by="owner")
    ctx = _ctx("job-1", toggle=s)

    cap = StageCapability("CAP-GEO-01", domain="geometry")
    assert stage_toggle_verdict(s, cap, ctx).run is False

    # world-scoped enable overrides global (world is more specific than global)
    s.enable("CAP-GEO-01", source="world", reason="world override", set_by="user")
    verdict = stage_toggle_verdict(s, cap, ctx)
    assert verdict.run is True
    assert verdict.skip_reason is None


# ---------------------------------------------------------------------------
# (4) Dependency disabled -> dependent stage skipped with "dependency_disabled: <id>"
# ---------------------------------------------------------------------------
def test_dependency_disabled_skips_dependent_stage(tmp_path):
    s = _sys(tmp_path)
    _declare_all(s)
    s.disable("CAP-GEO-01", source="global", reason="no geometry", set_by="owner")
    ctx = _ctx("job-1", toggle=s)

    result = Depth().run(ctx)
    assert result.status == "skipped"
    assert "dependency_disabled: CAP-GEO-01" in result.warnings[0]

    cap = StageCapability("CAP-GEO-06", domain="depth", depends_on=("CAP-GEO-01",))
    verdict = stage_toggle_verdict(s, cap, ctx)
    assert verdict.run is False
    assert verdict.skip_reason == "dependency_disabled: CAP-GEO-01"

    _assert_skipped(result, "depth", "dependency_disabled: CAP-GEO-01")


# ---------------------------------------------------------------------------
# (5) Undeclared capability -> UnknownCapability raised
# ---------------------------------------------------------------------------
def test_undeclared_capability_raises_unknown_capability(tmp_path):
    s = _sys(tmp_path)
    ctx = _ctx("job-1", toggle=s)
    cap = StageCapability("CAP-NOPE-99", domain="x")
    with pytest.raises(UnknownCapability):
        stage_toggle_verdict(s, cap, ctx)
    with pytest.raises(UnknownCapability):
        s.is_enabled("CAP-NOPE-99")


# ---------------------------------------------------------------------------
# (6) Skipped stage result has correct shape
# ---------------------------------------------------------------------------
def test_skipped_result_shape(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-GEO-01", domain="geometry")
    s.disable("CAP-GEO-01", source="global", reason="colmap unavailable", set_by="owner")
    ctx = _ctx("job-1", toggle=s)
    result = Reconstruct().run(ctx)
    _assert_skipped(result, "reconstruct", "disabled")


# ---------------------------------------------------------------------------
# (7) Enabled stage proceeds to normal execution (gate does not block)
# ---------------------------------------------------------------------------
def test_enabled_stage_proceeds_to_normal_execution(tmp_path):
    s = _sys(tmp_path)
    _declare_all(s)
    ctx = _ctx("job-1", toggle=s)
    for name, cap_id, domain, deps in _CAPS:
        verdict = stage_toggle_verdict(
            s, StageCapability(cap_id, domain=domain, depends_on=deps), ctx
        )
        assert verdict.run is True, f"{name}: enabled stage must proceed"
        assert verdict.skip_reason is None


# ---------------------------------------------------------------------------
# Precedence across all five scope levels
# ---------------------------------------------------------------------------
def test_precedence_all_five_levels(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-GEO-01", domain="geometry")

    assert s.is_enabled("CAP-GEO-01") is True

    # global disable applies at the top level
    s.disable("CAP-GEO-01", source="global", reason="g", set_by="owner")
    assert s.is_enabled("CAP-GEO-01") is False
    assert s.is_enabled("CAP-GEO-01", source="global") is False
    # project floor still sees the global disable (global <= project)
    assert s.is_enabled("CAP-GEO-01", source="project") is False

    # project enable overrides global (project > global)
    s.enable("CAP-GEO-01", source="project", reason="p", set_by="user")
    assert s.is_enabled("CAP-GEO-01") is True
    assert s.is_enabled("CAP-GEO-01", source="global") is False  # floor global unchanged

    # world disable overrides project (world > project)
    s.disable("CAP-GEO-01", source="world", reason="w", set_by="owner")
    assert s.is_enabled("CAP-GEO-01") is False

    # job enable overrides world (job > world)
    s.enable("CAP-GEO-01", source="job", reason="j", set_by="user")
    assert s.is_enabled("CAP-GEO-01") is True

    # entity override wins over job (entity > job)
    s.disable("CAP-GEO-01", source="job", reason="j2", set_by="user")
    s.enable("CAP-GEO-01", source="entity", reason="e", set_by="user")
    assert s.is_enabled("CAP-GEO-01") is True


def _stages():
    return [
        (name, _CLASS[name](), cap_id)
        for name, cap_id, _domain, _deps in _CAPS
    ]


_CLASS = {
    "reconstruct": Reconstruct,
    "depth": Depth,
    "perception": Perception,
    "compile_validate": CompileValidate,
}
