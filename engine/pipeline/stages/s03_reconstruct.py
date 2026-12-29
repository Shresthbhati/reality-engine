"""P108 stage `reconstruct`: the progressive LADDER (multi-view reconstruction, falling back to the single-image
bootstrap), via the host-supplied segment (see registry.SegmentStage).

The fine-grained stages (pose, scale, depth, layout, perception, mesh, dense, detail, finalize) run INSIDE the ladder's
multi-view rung (``ladder.run_fine_stages``) and are reported by ``ladder.LadderReport`` right after this stage. The
ladder itself cannot be dissolved into independent stages: its rung choice (``progressive._multiview_weakness``) needs
the finished multi-view world, and a multi-view failure must fall back to a lower rung rather than fail the job.
"""
from __future__ import annotations

from engine.capability.pipeline_integration import StageCapability
from engine.pipeline.stages.base import StageContext, StageResult, StageSpec
from engine.pipeline.stages.registry import SegmentStage
from engine.pipeline.stages.toggle_wrapper import gate_stage

_CAPABILITY = StageCapability("CAP-GEO-01", domain="geometry", depends_on=())


class Reconstruct(SegmentStage):
    spec = StageSpec(name="reconstruct", version="1", resource_class="gpu", required=True, reuse_degraded=True)

    def run(self, ctx: StageContext) -> StageResult:
        skipped = gate_stage(_CAPABILITY, ctx, self.spec)
        if skipped is not None:
            return skipped
        return super().run(ctx)
