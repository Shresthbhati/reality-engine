"""Toggle gating for pipeline stages (BUILD_SPEC sec 28.6).

Each production stage calls :func:`gate_stage` at the top of ``run()`` with its
declared :class:`StageCapability`. When the capability (or a dependency) is
disabled, a ``skipped`` :class:`StageResult` is returned with an explicit reason;
otherwise ``None`` is returned and the stage proceeds with normal execution.

The toggle system is taken from ``ctx.state["capability_toggle"]`` when the test
or host supplies one, falling back to a process-default instance backed by the
persisted toggle store.
"""

from __future__ import annotations

from engine.capability.pipeline_integration import (
    StageCapability,
    build_skipped_result,
    stage_toggle_verdict,
)
from engine.capability.toggle import CapabilityToggleSystem
from engine.pipeline.stages.base import (
    StageContext,
    StageResult,
    StageSpec,
    compute_inputs_hash,
)

_DEFAULT_TOGGLE = CapabilityToggleSystem()
# Production capabilities wired into stage gating (BUILD_SPEC sec 28.2). Declared on the
# process-default toggle so stages that run without a host-supplied toggle still resolve
# cleanly (all default-enabled); a host or test supplying its own toggle via
# ``ctx.state["capability_toggle"]`` takes precedence.
_DEFAULT_TOGGLE.declare_capability("CAP-GEO-01", domain="geometry")
_DEFAULT_TOGGLE.declare_capability("CAP-GEO-02", domain="geometry")
_DEFAULT_TOGGLE.declare_capability("CAP-GEO-06", domain="depth", depends_on=("CAP-GEO-01",))
_DEFAULT_TOGGLE.declare_capability("CAP-GEO-07", domain="depth_eval", depends_on=("CAP-GEO-06",))
_DEFAULT_TOGGLE.declare_capability("CAP-OBJ-01", domain="objects", depends_on=("CAP-GEO-01",))
_DEFAULT_TOGGLE.declare_capability("CAP-OBJ-02", domain="objects", depends_on=("CAP-OBJ-01",))
_DEFAULT_TOGGLE.declare_capability("CAP-OBJ-03", domain="semantics", depends_on=("CAP-OBJ-01",))
_DEFAULT_TOGGLE.declare_capability("CAP-GEO-ROOM", domain="geometry", depends_on=("CAP-GEO-01",))
_DEFAULT_TOGGLE.declare_capability("CAP-MAT-01", domain="materials", depends_on=("CAP-GEO-01",))
_DEFAULT_TOGGLE.declare_capability("CAP-PROV-01", domain="provenance")
_DEFAULT_TOGGLE.declare_capability("CAP-REG-01", domain="regression")
_DEFAULT_TOGGLE.declare_capability("CAP-OUT-01", domain="output")


def _resolve_toggle(ctx: StageContext) -> CapabilityToggleSystem:
    toggle = ctx.state.get("capability_toggle")
    return toggle if toggle is not None else _DEFAULT_TOGGLE


def gate_stage(
    capability: StageCapability,
    ctx: StageContext,
    spec: StageSpec,
) -> StageResult | None:
    """Return a skipped StageResult when the capability is disabled; None to proceed."""
    toggle = _resolve_toggle(ctx)
    verdict = stage_toggle_verdict(toggle, capability, ctx)
    if not verdict.run:
        return build_skipped_result(
            spec.name,
            compute_inputs_hash(spec.version, ctx.artifacts, ctx.params),
            verdict.state,
            verdict.skip_reason,
        )
    return None
