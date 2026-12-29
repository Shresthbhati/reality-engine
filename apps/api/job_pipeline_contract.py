"""Pre-execution validation of a job request against the pipeline stage capabilities.

Validates a job before it is handed to the pipeline:

  * required stages have admitted providers (B1's provider admission gate)
  * toggle-enabled capabilities match job requirements (A1's capability toggle)
  * evidence inputs exist

Returns a detailed, JSON-serialisable validation report -- never a bare boolean -- so
the caller can see exactly why a job would be rejected or degraded before execution.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from engine.capability.pipeline_integration import StageCapability, stage_toggle_verdict
from engine.capability.toggle import CapabilityToggleSystem, UnknownCapability
from engine.multiengine.depth_providers import VRAM_CEILING_MB, check_provider_admission
from engine.pipeline.stages.base import StageContext, StageSpec

#: Stage -> capability declaration. Mirrors each stage module's toggle capability so the
#: contract can reason about toggle gating without importing every stage module.
STAGE_CAPABILITIES: dict[str, StageCapability] = {
    "evidence_resolve": StageCapability("CAP-GEO-01", domain="geometry"),
    "evidence_quality": StageCapability("CAP-GEO-01", domain="geometry"),
    "reconstruct": StageCapability("CAP-GEO-01", domain="geometry"),
    "pose": StageCapability("CAP-GEO-01", domain="geometry"),
    "scale": StageCapability("CAP-GEO-01", domain="geometry"),
    "depth": StageCapability("CAP-GEO-06", domain="depth", depends_on=("CAP-GEO-01",)),
    "layout": StageCapability("CAP-GEO-01", domain="geometry"),
    "perception": StageCapability("CAP-OBJ-01", domain="objects", depends_on=("CAP-GEO-01",)),
    "mesh": StageCapability("CAP-GEO-01", domain="geometry"),
    "dense": StageCapability("CAP-GEO-01", domain="geometry"),
    "detail": StageCapability("CAP-GEO-01", domain="geometry"),
    "finalize": StageCapability("CAP-GEO-01", domain="geometry"),
    "quality_report": StageCapability("CAP-GEO-01", domain="geometry"),
    "compile_validate": StageCapability("CAP-GEO-01", domain="geometry"),
    "changeset_commit": StageCapability("CAP-GEO-01", domain="geometry"),
    "spatial_global": StageCapability("CAP-GEO-01", domain="geometry"),
}

#: Stage -> depth provider model id that must be B1-admitted for the stage to run.
REQUIRED_PROVIDERS: dict[str, str] = {"depth": "depth_anything_v2_small"}

#: Job types that require at least one evidence input to proceed.
EVIDENCE_REQUIRED_JOB_TYPES = frozenset({"RECONSTRUCT_SESSION", "PROCESS_EVIDENCE"})


@dataclass(frozen=True)
class StageVerdict:
    """The validated outcome for one pipeline stage."""

    stage: str
    required: bool
    run: bool
    skip_reason: str | None
    capability_id: str | None
    capability_enabled: bool
    dependency_disabled: str | None
    provider: str | None
    provider_admitted: bool | None
    provider_reasons: tuple[str, ...]


@dataclass(frozen=True)
class ValidationReport:
    """Detailed result of validating one job request against the pipeline."""

    job_type: str
    job_id: str | None
    valid: bool
    stage_verdicts: tuple[StageVerdict, ...]
    reasons: tuple[str, ...]
    missing_evidence: tuple[str, ...]
    inadmissible_providers: tuple[str, ...]
    evidence_count: int
    required_stage_failures: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_type": self.job_type,
            "job_id": self.job_id,
            "valid": self.valid,
            "evidence_count": self.evidence_count,
            "missing_evidence": list(self.missing_evidence),
            "inadmissible_providers": list(self.inadmissible_providers),
            "required_stage_failures": list(self.required_stage_failures),
            "reasons": list(self.reasons),
            "stage_verdicts": [
                {
                    "stage": v.stage,
                    "required": v.required,
                    "run": v.run,
                    "skip_reason": v.skip_reason,
                    "capability_id": v.capability_id,
                    "capability_enabled": v.capability_enabled,
                    "dependency_disabled": v.dependency_disabled,
                    "provider": v.provider,
                    "provider_admitted": v.provider_admitted,
                    "provider_reasons": list(v.provider_reasons),
                }
                for v in self.stage_verdicts
            ],
        }


def _path_exists(path: str) -> bool:
    try:
        return os.path.exists(path)
    except (OSError, ValueError, TypeError):
        return False


def _validate_evidence(evidence_inputs: Sequence[Mapping[str, Any]]) -> tuple[tuple[str, ...], int]:
    missing: list[str] = []
    for idx, ei in enumerate(evidence_inputs):
        eid = ei.get("id") or ei.get("evidence_id")
        if not eid:
            missing.append(f"evidence[{idx}] has no identifier")
            continue
        path = ei.get("path") or ei.get("artifact_uri")
        if path and not _path_exists(str(path)):
            missing.append(f"evidence {eid}: path does not exist: {path}")
    return tuple(missing), len(evidence_inputs)


def validate_job_for_pipeline(
    *,
    job_type: str,
    job_id: str | None = None,
    evidence_inputs: Sequence[Mapping[str, Any]] = (),
    stages: Sequence[StageSpec] = (),
    toggle: CapabilityToggleSystem | None = None,
    require_commercial_ok: bool = True,
    vram_ceiling_mb: int = VRAM_CEILING_MB,
) -> ValidationReport:
    """Validate ``job_type`` against ``stages`` before execution.

    Returns a :class:`ValidationReport`. ``valid`` is True only when every required
    stage can run (toggle-permitted and provider-admitted) and the evidence inputs
    exist. Skipped *optional* stages do not invalidate the job (they grade PARTIAL
    at runtime instead).
    """
    reasons: list[str] = []
    required_stage_failures: list[str] = []
    inadmissible_providers: list[str] = []

    missing_evidence, evidence_count = _validate_evidence(evidence_inputs)
    if missing_evidence:
        reasons.extend(f"evidence: {m}" for m in missing_evidence)

    if job_type in EVIDENCE_REQUIRED_JOB_TYPES and not evidence_inputs:
        msg = f"job {job_type} requires at least one evidence input"
        missing_evidence = (*missing_evidence, msg)
        reasons.append(f"evidence: {msg}")

    verdicts: list[StageVerdict] = []
    for spec in stages:
        cap = STAGE_CAPABILITIES.get(spec.name)
        run = True
        skip_reason: str | None = None
        capability_enabled = True
        dependency_disabled: str | None = None
        capability_id = cap.capability_id if cap else None

        # Toggle gating (A1): a disabled capability or dependency -> stage skipped.
        if cap is not None and toggle is not None:
            try:
                ctx = StageContext(
                    job_id=job_id or "validation",
                    workdir=Path(tempfile.gettempdir()),
                    artifacts={},
                    params={},
                )
                verdict = stage_toggle_verdict(toggle, cap, ctx)
                if not verdict.run:
                    run = False
                    skip_reason = verdict.skip_reason
                    capability_enabled = bool(verdict.state.enabled)
                    dependency_disabled = verdict.state.dependency_disabled
                    if spec.required:
                        required_stage_failures.append(
                            f"required stage {spec.name!r} will not run: {skip_reason} "
                            f"(capability {cap.capability_id})"
                        )
                        reasons.append(f"stage {spec.name!r} will not run: {skip_reason}")
            except UnknownCapability:
                # Capability not declared in the toggle system: no toggle record, treat as enabled.
                pass

        # Provider admission (B1): required providers must be admitted.
        provider: str | None = None
        provider_admitted: bool | None = None
        provider_reasons: tuple[str, ...] = ()
        required_provider = REQUIRED_PROVIDERS.get(spec.name)
        if required_provider is not None:
            provider = required_provider
            admission = check_provider_admission(
                required_provider,
                require_commercial_ok=require_commercial_ok,
                vram_ceiling_mb=vram_ceiling_mb,
            )
            provider_admitted = bool(admission.get("admitted"))
            provider_reasons = tuple(admission.get("reasons", ()))
            if not provider_admitted:
                inadmissible_providers.append(f"{spec.name}:{required_provider}")
                reasons.append(
                    f"stage {spec.name!r} requires provider {required_provider!r} but it is not admitted: "
                    + ("; ".join(provider_reasons) if provider_reasons else "admission refused")
                )
                if spec.required:
                    required_stage_failures.append(
                        f"required stage {spec.name!r} provider {required_provider!r} not admitted"
                    )

        verdicts.append(
            StageVerdict(
                stage=spec.name,
                required=spec.required,
                run=run,
                skip_reason=skip_reason,
                capability_id=capability_id,
                capability_enabled=capability_enabled,
                dependency_disabled=dependency_disabled,
                provider=provider,
                provider_admitted=provider_admitted,
                provider_reasons=provider_reasons,
            )
        )

    valid = (not required_stage_failures) and (not missing_evidence)

    return ValidationReport(
        job_type=job_type,
        job_id=job_id,
        valid=valid,
        stage_verdicts=tuple(verdicts),
        reasons=tuple(reasons),
        missing_evidence=missing_evidence,
        inadmissible_providers=tuple(inadmissible_providers),
        evidence_count=evidence_count,
        required_stage_failures=tuple(required_stage_failures),
    )
