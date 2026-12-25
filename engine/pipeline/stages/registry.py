"""Pipeline profiles and the segment adapter shared by the coarse stages (P106).

A "segment" is a callable the host (``apps/api/jobs.py``) supplies in ``ctx.state["segments"]`` keyed by stage
name. Each stage module is a thin wrapper that runs its segment and maps the outcome onto a ``StageResult``. The
runner and these modules stay free of ``apps.api`` imports; the host owns the DB/session objects.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from engine.pipeline.stages.base import Stage, StageContext, StageResult, StageSpec

PIPELINE_VERSION = "p108-ladder"
PROFILE_NAME = "interior_survey_standard"
SPATIAL_PROFILE_NAME = "interior_survey_spatial"

#: P108: the progressive ladder (``reconstruct``: multi-view, falling back to single-image) is kept; the fine stages run
#: inside its multi-view rung and are reported right after it (``ladder.LadderReport``), ``skipped`` with a reason when
#: the rung was not used. Order is DATA-FLOW order, which differs from plan section 3.4's listing: layout (the compile)
#: precedes perception, mesh and dense because they read the compiled world; ``detail`` (plan: part of perception)
#: follows dense because it reads the fused points; ``finalize`` assembles the result. ``frame`` runs inside ``scale``. P110 ``quality_report`` follows ``finalize``: it reads the
#: mesh the ladder produced (``ctx.state["ladder"]``), which exists once ``reconstruct`` has run, and precedes the tail.
PIPELINE_PROFILES: dict[str, list[str]] = {
    PROFILE_NAME: [
        "evidence_resolve", "evidence_quality", "reconstruct",
        "pose", "scale", "depth", "layout", "perception", "mesh", "dense", "detail", "finalize",
        "quality_report", "compile_validate", "changeset_commit",
    ],
    # NON-DEFAULT: the standard ladder plus the optional global spatial optimization before compile_validate. The host selects it
    # only when RE_SPATIAL_GLOBAL is on (see SPATIAL_PROFILE_NAME); the default profile above is unchanged.
    "interior_survey_spatial": [
        "evidence_resolve", "evidence_quality", "reconstruct",
        "pose", "scale", "depth", "layout", "perception", "mesh", "dense", "detail", "finalize",
        "quality_report", "spatial_global", "compile_validate", "changeset_commit",
    ],
}
SPATIAL_PROFILE_NAME = "interior_survey_spatial"


@dataclass
class SegmentReport:
    """What a segment reports back: any warnings make the stage ``degraded`` (graded PARTIAL)."""
    warnings: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)  # logical artifact name -> sha256, persisted with the stage result


class SegmentStage:
    spec: StageSpec

    def run(self, ctx: StageContext) -> StageResult:
        started = datetime.now(timezone.utc)
        ctx.check_cancel()  # an abandoned attempt must not start the (expensive) host segment
        try:
            report: SegmentReport = ctx.state["segments"][self.spec.name](ctx)
        except Exception as exc:
            # The runner records repr(exc) on the failed StageResult; the host re-raises the ORIGINAL exception
            # (type, message, failure_kind, retryable) so job error text stays byte-identical.
            ctx.state["stage_exc"] = exc
            raise
        ctx.check_cancel()  # abandoned while the segment ran: its report is never published as a result
        return StageResult(
            name=self.spec.name, status="degraded" if report.warnings else "succeeded", inputs_hash="",
            outputs=dict(report.outputs), metrics=dict(report.metrics), warnings=list(report.warnings), error=None,
            started_at=started, ended_at=datetime.now(timezone.utc), peak_rss_mb=None,
        )


def build_stages(profile: str = PROFILE_NAME) -> list[Stage]:
    from engine.pipeline.stages.ladder import LadderReport, fine_chain
    from engine.pipeline.stages.s01_evidence import EvidenceResolve
    from engine.pipeline.stages.s02_quality import EvidenceQuality
    from engine.pipeline.stages.s03_reconstruct import Reconstruct
    from engine.pipeline.stages.s11_compile_validate import CompileValidate
    from engine.pipeline.stages.s12_quality_report import QualityReport
    from engine.pipeline.stages.s13_changeset import ChangesetCommit
    from engine.pipeline.stages.s14_spatial_global import SpatialGlobal

    by_name: dict[str, Stage] = {c.spec.name: c() for c in (
        EvidenceResolve, EvidenceQuality, Reconstruct, QualityReport, CompileValidate, ChangesetCommit, SpatialGlobal)}
    by_name.update({c.spec.name: LadderReport(c.spec) for c in fine_chain()})
    return [by_name[n] for n in PIPELINE_PROFILES[profile]]
