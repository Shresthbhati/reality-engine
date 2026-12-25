"""P108.6: the fine stages inside the progressive ladder.

``apps/api/jobs.py`` runs ``progressive.run_progressive`` -- a fallback ladder: multi-view reconstruction, falling back
to the single-image bootstrap. That behaviour is kept. The ladder takes a ``vertical_slice_fn``; ``run_fine_stages`` is
that function: it runs the real stage objects (pose ... finalize) in data-flow order in-process, collecting each
``StageResult`` in a sink, and returns the ``VerticalSliceResult`` exactly as ``vertical_slice()`` does. Any stage
exception propagates unchanged, so a multi-view failure still makes the ladder fall back.

After the ladder returns, ``LadderReport`` stages (one per fine stage, in the registry profile) put those results into
the run manifest -- or, when the multi-view rung was not the one used (failed, or rejected as not credible), a
``skipped`` result with the ladder's reason. ``skipped`` never upgrades or downgrades the grade, so a fallback run grades
``partial`` through the ``reconstruct`` stage's degradation warnings, never ``failed``.
"""
from __future__ import annotations

import dataclasses
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from engine.pipeline.stages.base import StageContext, StageResult, StageSpec, current_cancel
from engine.pipeline.stages.runner import StageCancelled


@dataclass
class Ladder:
    """What the ``reconstruct`` segment leaves in ``ctx.state["ladder"]``: the ladder's ``ProgressiveResult`` and the
    results the multi-view rung's fine stages produced (empty when that rung never ran or was abandoned part-way)."""

    prog: object
    fine: dict


#: timing keys written after each stage; the same names ``vertical_slice()`` records in ``stage_timings_s``
_LAPS_AFTER = {
    "scale": ("scale", "scale_and_frame", "frame"),
    "perception": ("perception",),
    "mesh": ("mesh", "perception_and_mesh"),
    "detail": ("detail", "fusion_and_detail"),
}


def fine_chain() -> list:
    from engine.pipeline.stages.s04_pose import Pose
    from engine.pipeline.stages.s05_scale import Scale
    from engine.pipeline.stages.s06_depth import Depth
    from engine.pipeline.stages.s07_dense import Dense
    from engine.pipeline.stages.s08_mesh import Mesh
    from engine.pipeline.stages.s09_perception import Perception
    from engine.pipeline.stages.s10_detail import Detail
    from engine.pipeline.stages.s10_finalize import Finalize
    from engine.pipeline.stages.s10_layout import Layout

    # layout/compile precedes perception, mesh and dense: they read the compiled world
    return [Pose, Scale, Depth, Layout, Perception, Mesh, Dense, Detail, Finalize]


def _refused(stage, adm) -> StageResult:
    """The failed result of a stage admission refused. It is recorded (never a silent skip) and
    carries the measured numbers that caused the refusal."""
    now = datetime.now(timezone.utc)
    return StageResult(
        name=stage.spec.name, status="failed", inputs_hash="", outputs={},
        metrics={**adm.metrics, "admission_refused": 1.0}, warnings=[],
        error=f"admission refused: {adm.reason}", started_at=now, ended_at=now, peak_rss_mb=None,
    )


def run_fine_stages(evidence_items, options, sink: dict | None = None, admission=None, should_cancel=None):
    """The ladder's multi-view rung: ``vertical_slice(evidence_items, options)`` run as stages. Results land in ``sink``
    keyed by stage name as each stage finishes.

    ``admission`` (engine.hardware.admission.StageAdmission), when given, is applied to each fine stage
    with the measured fine-stage needs: a refused optional stage is recorded failed and the rung
    continues without it, a refused required stage raises so the ladder falls back, and a degraded
    decision is recorded with its quality effect (the stage becomes ``degraded``, never a silent
    weaker success)."""
    clock: dict[str, float] = {}
    mark = [time.perf_counter()]

    def lap(name: str) -> None:
        now = time.perf_counter()
        clock[name] = round(now - mark[0], 2)
        mark[0] = now

    # share the runner's cancel event for the stage attempt we run inside (bound to this thread), so abandoning `reconstruct`
    # stops the ladder at the next stage boundary; standalone callers get an unset event
    ctx = StageContext(job_id="", workdir=Path("."), artifacts={}, params={}, cancel=current_cancel() or threading.Event(),
                       state={"evidence_items": evidence_items, "vertical_slice_options": options,
                              "lap": lap, "clock": clock})
    for cls in fine_chain():
        stage = cls()
        ctx.check_cancel()  # never start the next fine stage once abandoned
        adm = admission.admit(stage.spec.name, should_cancel) if admission is not None else None
        if adm is not None and adm.decision == "cancelled":
            raise StageCancelled(f"cancelled while waiting for memory before fine stage {stage.spec.name!r}")
        try:
            if adm is not None and adm.decision == "fail":
                result = _refused(stage, adm)
                if sink is not None:
                    sink[stage.spec.name] = result
                if stage.spec.required:
                    raise RuntimeError(f"admission refused for required stage {stage.spec.name!r}: {adm.reason}")
                # The rung continues without the stage, so it must leave the state later stages read: a stage that
                # skipped without publishing its outcome made finalize die with KeyError and lost the whole rung.
                on_refused = getattr(stage, "on_refused", None)
                if on_refused is not None:
                    on_refused(ctx, f"admission refused: {adm.reason}")
                continue
            result = stage.run(ctx)
            ctx.check_cancel()  # a stage that finished after abandonment is not published
            if adm is not None and adm.decision == "degrade":
                result.warnings.append(
                    f"admission degraded to {adm.fallback!r}: {adm.quality_effect} ({adm.reason})")
                if result.status == "succeeded":
                    result.status = "degraded"
            if sink is not None:
                sink[stage.spec.name] = result
            for name in _LAPS_AFTER.get(stage.spec.name, ()):
                lap(name)
        finally:
            if adm is not None:
                adm.release()  # always: success, refusal, exception, cancellation
    return ctx.state["slice_result"]


def _why_not_used(ladder: Ladder | None) -> str:
    if ladder is None:
        return "multi-view reconstruction did not run"
    level2 = [a for a in getattr(ladder.prog, "attempts", []) if a.get("level") == 2]
    if not level2:
        return "multi-view reconstruction not attempted (needs >= 2 usable photographs); single-image bootstrap used"
    last = level2[-1]
    text = f"multi-view rung {last.get('outcome')}: {last.get('detail')}"
    # a failing tool's message is "<what failed>\ncommand: <very long>\nstderr tail:\n<the cause>": cutting the END hid the cause
    # (measured: the persisted reason showed only the command line), so keep the head AND the tail
    return text if len(text) <= 600 else f"{text[:260]} ... {text[-330:]}"  # head must reach "(exit N)" past the wrapper prefixes


class LadderReport:
    """Reports one fine stage's outcome from the ladder (see module docstring). Its spec is the fine stage's own."""

    def __init__(self, spec: StageSpec) -> None:
        self.spec = spec

    def run(self, ctx: StageContext) -> StageResult:
        ladder: Ladder | None = ctx.state.get("ladder")
        if ladder is not None and getattr(ladder.prog, "vs_result", None) is not None and self.spec.name in ladder.fine:
            return dataclasses.replace(ladder.fine[self.spec.name])
        now = datetime.now(timezone.utc)
        return StageResult(
            name=self.spec.name, status="skipped", inputs_hash="", outputs={}, metrics={},
            warnings=[_why_not_used(ladder)], error=None, started_at=now, ended_at=now, peak_rss_mb=None,
        )
