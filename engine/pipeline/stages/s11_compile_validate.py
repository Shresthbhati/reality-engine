"""P106 coarse stage `compile_validate`: thin wrapper over the host-supplied segment (see registry.SegmentStage)."""
from __future__ import annotations

from engine.capability.pipeline_integration import StageCapability
from engine.pipeline.stages.base import StageContext, StageResult, StageSpec
from engine.pipeline.stages.registry import SegmentStage
from engine.pipeline.stages.toggle_wrapper import gate_stage

_CAPABILITY = StageCapability("CAP-OBJ-03", domain="semantics", depends_on=("CAP-OBJ-01",))


class CompileValidate(SegmentStage):
    # a validated world always exists when this stage returns (it raises otherwise): it is stored, its hash published and REQUIRED
    spec = StageSpec(name="compile_validate", version="2", resource_class="cpu", required=True, requires_outputs=("world_ir",))

    def run(self, ctx: StageContext) -> StageResult:
        skipped = gate_stage(_CAPABILITY, ctx, self.spec)
        if skipped is not None:
            return skipped
        return super().run(ctx)
