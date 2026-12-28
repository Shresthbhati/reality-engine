"""Independent capability toggle system (BUILD_SPEC sec 28.6)."""

from engine.capability.pipeline_integration import (
    StageCapability,
    StageToggleVerdict,
    build_skipped_result,
    capability_metadata,
    stage_toggle_verdict,
)
from engine.capability.toggle import (
    CapabilityToggleSystem,
    CircularDependency,
    ToggleError,
    ToggleRecord,
    ToggleState,
    UnknownCapability,
)

__all__ = [
    "CapabilityToggleSystem",
    "CircularDependency",
    "ToggleError",
    "ToggleRecord",
    "ToggleState",
    "UnknownCapability",
    "StageCapability",
    "StageToggleVerdict",
    "build_skipped_result",
    "capability_metadata",
    "stage_toggle_verdict",
]
