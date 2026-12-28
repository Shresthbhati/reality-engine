"""Toggle-aware pipeline stage execution (BUILD_SPEC sec 28.6).

A pipeline stage declares which capability it provides and which capabilities it depends on.
Before a stage runs, the wrapper checks the effective toggle state. A disabled capability
(or a disabled dependency) means the stage is recorded as ``skipped`` with a reason — never
silently substituted, never failed, never allowed to run another provider.

This is an opt-in utility: stages import it and call :func:`stage_toggle_verdict` at the top of
``run()``. It does not modify the stage contract in ``engine/pipeline/stages/base.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from engine.capability.toggle import CapabilityToggleSystem, ToggleState
from engine.pipeline.stages.base import StageContext, StageResult


@dataclass(frozen=True)
class StageCapability:
    """What a stage provides and what it needs to execute.

    ``capability_id`` is a CAP-* id from BUILD_SPEC section 28.2. ``depends_on`` lists the CAP-*
    ids this stage requires; if any is disabled, this stage is skipped too.
    """

    capability_id: str
    domain: str | None = None
    depends_on: tuple[str, ...] = ()


@dataclass(frozen=True)
class StageToggleVerdict:
    """The resolved toggle decision for one stage."""

    run: bool                 # True -> the stage may execute; False -> it must be skipped
    state: ToggleState        # the resolved toggle state for this stage's capability
    skip_reason: str | None   # "disabled" or "dependency_disabled: <id>" when run is False


def stage_toggle_verdict(
    toggle: CapabilityToggleSystem,
    stage: StageCapability,
    ctx: StageContext,
) -> StageToggleVerdict:
    """Resolve whether a stage may run under the current toggle configuration.

    Resolution uses the ``job`` scope floor with the job id as context, so a per-job toggle
    overrides global/project/world for this job, while a global disable still applies when no
    more-specific toggle exists. A disabled dependency propagates: the stage is skipped and the
    disabling dependency id is reported.
    """
    state = toggle.effective_state(stage.capability_id, source="job", context={"job": ctx.job_id})

    if not state.enabled:
        if state.dependency_disabled is not None:
            skip_reason = f"dependency_disabled: {state.dependency_disabled}"
        else:
            skip_reason = "disabled"
        return StageToggleVerdict(run=False, state=state, skip_reason=skip_reason)

    return StageToggleVerdict(run=True, state=state, skip_reason=None)


def build_skipped_result(
    stage_name: str,
    inputs_hash: str,
    state: ToggleState,
    skip_reason: str,
) -> StageResult:
    """Build a ``skipped`` StageResult for a stage that did not execute because of a toggle.

    Skipped stages carry no outputs and never upgrade or downgrade the job grade
    (see ``RunManifest.grade`` in ``engine/pipeline/stages/base.py``).
    """
    now = datetime.now(timezone.utc)
    return StageResult(
        name=stage_name,
        status="skipped",  # StageStatus is a Literal; use the string directly
        inputs_hash=inputs_hash,
        outputs={},
        metrics={},
        warnings=[f"{skip_reason}; capability {state.capability_id} toggled off ({state.source}, v{state.version})"],
        error=None,
        started_at=now,
        ended_at=now,
        peak_rss_mb=None,
    )


def capability_metadata(
    toggle: CapabilityToggleSystem,
    capability_id: str,
    ctx: StageContext,
) -> dict[str, Any]:
    """Return a JSON-serialisable capability-execution record for WorldIR/job metadata.

    Includes the resolved state and every disabled dependency so the record is auditable.
    """
    state = toggle.effective_state(capability_id, source="job", context={"job": ctx.job_id})
    return {
        "capability_id": state.capability_id,
        "enabled": state.enabled,
        "reason": state.reason,
        "source": state.source,
        "version": state.version,
        "dependency_disabled": state.dependency_disabled,
        "disabled_dependencies": sorted(
            toggle.all_disabled_dependencies(capability_id, source="job", context={"job": ctx.job_id})
        ),
    }
