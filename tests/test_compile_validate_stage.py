"""P106: the ``compile_validate`` stage delegates to the host segment and compiles WorldIR.

Regression cover for the stage rewrite that dropped the host segment (architectural
constraints, room geometry, stored ``world_ir`` output) and imported a compiler module
that does not exist. Both paths are tested with no GPU and no real job.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from engine.pipeline.stages.base import StageContext
from engine.pipeline.stages.registry import SegmentReport
from engine.pipeline.stages.s11_compile_validate import CompileValidate
from world_ir.artifact_store import MemoryArtifactStore
from world_ir.world_v1 import WorldIR


def _ctx(state: dict, tmp_path: Path) -> StageContext:
    base = {"workdir": tmp_path}
    return StageContext(job_id="j", workdir=tmp_path, artifacts={}, params={}, state={**base, **state})


def test_host_segment_outputs_warnings_and_metrics_are_preserved(tmp_path):
    called = []

    def seg(ctx):
        called.append(True)
        return SegmentReport(warnings=["room_boundary_open"], metrics={"geometry_errors": 1.0},
                             outputs={"world_ir": "a" * 64})

    res = CompileValidate().run(_ctx({"segments": {"compile_validate": seg}}, tmp_path))
    assert called == [True]
    assert res.status == "degraded"
    assert res.warnings == ["room_boundary_open"]
    assert res.metrics == {"geometry_errors": 1.0}
    assert res.outputs == {"world_ir": "a" * 64}


def test_host_segment_without_warnings_succeeds(tmp_path):
    def seg(ctx):
        return SegmentReport(outputs={"world_ir": "b" * 64})

    res = CompileValidate().run(_ctx({"segments": {"compile_validate": seg}}, tmp_path))
    assert res.status == "succeeded" and res.outputs["world_ir"] == "b" * 64 and res.error is None


def test_segment_exception_is_recorded_and_re_raised(tmp_path):
    def seg(ctx):
        raise RuntimeError("constraints exploded")

    ctx = _ctx({"segments": {"compile_validate": seg}}, tmp_path)
    with pytest.raises(RuntimeError, match="constraints exploded"):
        CompileValidate().run(ctx)
    assert isinstance(ctx.state.get("stage_exc"), RuntimeError)


def test_world_ir_is_compiled_by_the_real_compiler_and_artifact_stored(tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "artifacts"))
    world = WorldIR(id="w-stage", name="stage world")
    store = MemoryArtifactStore()
    ctx = _ctx({"world_ir": world, "artifact_store": store}, tmp_path)

    res = CompileValidate().run(ctx)

    assert res.status in ("succeeded", "degraded"), res
    assert res.error is None
    assert len(res.outputs["world_ir"]) == 64
    assert res.outputs["compiled_package_id"]
    payload = json.loads(store.get(res.outputs["compiled_package_artifact_uri"]))
    assert payload["package_id"] == res.outputs["compiled_package_id"]
    assert payload["source_world_id"] == "w-stage"
    assert ctx.state["compiled_package"].package_id == res.outputs["compiled_package_id"]
    assert res.error is None


def test_no_world_and_no_segment_is_skipped_with_reason(tmp_path):
    res = CompileValidate().run(_ctx({}, tmp_path))
    assert res.status == "skipped"
    assert "no WorldIR" in res.warnings[0] and res.error is None
