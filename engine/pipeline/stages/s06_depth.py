"""P108 stage `depth`: optional monocular / sidecar depth -> dense metric points, via ``vertical_slice.run_depth``.

Reads ``ctx.state["pose"]`` (the scaled + frame-canonical reconstruction), ``["scale"]`` and
``["vertical_slice_options"]``. Appends depth points to the reconstruction in place and sets
``ctx.state["depth"]`` (DepthOutcome: facts + the metricized depth maps the perception stage lifts against).
``skipped`` with the reason when the stage is disabled (``depth_model=None``), has no trusted intrinsics, or its
model/dependencies are unavailable; ``degraded`` when the depth backend itself failed or sidecars were unparseable.
"""
from __future__ import annotations

from datetime import datetime, timezone

from engine.capability.pipeline_integration import StageCapability
from engine.multiengine.depth_quality import evaluate_depth_quality
from engine.multiengine.depth_scale import estimate_scale_factor
from engine.pipeline.stages.base import StageContext, StageResult, StageSpec
from engine.pipeline.stages.facts import facts_status
from engine.pipeline.stages.rollback import rollback_on_abandon
from engine.pipeline.stages.toggle_wrapper import gate_stage
from provenance import Provenance
from world_ir.evidence_ledger import CONTRIBUTED, DISCARDED, REJECTED, EvidenceLedger

_CAPABILITY = StageCapability("CAP-GEO-06", domain="depth", depends_on=("CAP-GEO-01",))


def _match_depth_provider(depth_model: str) -> str | None:
    """Find the depth provider model_id matching ``depth_model`` (case-insensitive substring)."""
    from engine.multiengine.depth_providers import DEPTH_PROVIDERS

    lowered = depth_model.lower()
    for model_id in DEPTH_PROVIDERS:
        if model_id.lower() == lowered or lowered in model_id.lower() or model_id.lower() in lowered:
            return model_id
    return None


def refine_frame_from_dense(ctx: StageContext, result) -> dict | None:
    """The frame was fixed from the sparse cloud; dense monocular depth is systematically tilted against it, so its
    floors and ceilings can sit beyond the classifier's tolerance and be rejected. Re-fit "up" to the dense cloud's own
    floor/ceiling-like planes and, when the correction is real, rotate points and cameras in place and fold it into the
    recorded frame rotation (the dense MVS placement, world metadata and incremental updates all read that record).
    Returns the facts of the correction, or None when nothing was corrected."""
    import dataclasses

    import numpy as np

    from engine.compiler import CompileOptions
    from perception.geometry.planes import detect_planes
    from reconstruction.frame import refine_up_from_planes, rotate_in_place

    opts = CompileOptions()
    try:
        planes = detect_planes(result, seed=opts.seed, distance_tolerance_m=opts.distance_tolerance_m,
                               min_inliers=opts.min_inliers).planes
        found = refine_up_from_planes(planes)
    except Exception:  # noqa: BLE001 -- a refinement; never a reason to lose the depth stage
        return None
    if found is None:
        return None
    R_fix, angle = found
    rotate_in_place(result, R_fix)
    fr = ctx.state["frame"]
    rec = fr.frame_record
    composed = R_fix @ np.asarray(rec.rotation, dtype=float)
    ctx.state["frame"] = dataclasses.replace(fr, frame_record=dataclasses.replace(
        rec, rotation=tuple(tuple(float(v) for v in row) for row in composed), up_source=rec.up_source + "+dense_planes",
        note=rec.note + f" | up re-fitted {angle:.1f} deg to the dense cloud's floor/ceiling planes"))
    return {"correction_deg": round(angle, 2), "planes_used": len(planes), "up_source": rec.up_source + "+dense_planes"}


class Depth:
    spec = StageSpec(name="depth", version="1", resource_class="gpu", required=False)
    toggle_capability = StageCapability("CAP-GEO-06", domain="depth", depends_on=("CAP-GEO-01",))

    def on_refused(self, ctx: StageContext, reason: str) -> None:
        """Admission refused the stage: publish the skipped outcome the perception and finalize stages read."""
        from engine.pipeline.vertical_slice import DepthOutcome

        ctx.state["depth"] = DepthOutcome(facts={"status": "skipped", "note": reason}, metric_maps=[])

    def run(self, ctx: StageContext) -> StageResult:
        skipped = gate_stage(_CAPABILITY, ctx, self.spec)
        if skipped is not None:
            return skipped

        from engine.pipeline.vertical_slice import run_depth

        ctx.check_cancel()  # before the depth model runs

        options = ctx.state["vertical_slice_options"]
        depth_model = options.depth_model

        # Pose is required to run depth; skip if not available (e.g. unit tests calling
        # the stage directly). When pose is absent, the admission gate still applies.
        if "pose" not in ctx.state:
            if depth_model is not None:
                from engine.multiengine.depth_providers import check_provider_admission
                matched = _match_depth_provider(depth_model)
                if matched is None or not check_provider_admission(matched)["admitted"]:
                    started = datetime.now(timezone.utc)
                    self.on_refused(ctx, "no_admitted_provider")
                    return StageResult(
                        name=self.spec.name,
                        status="skipped",
                        inputs_hash="",
                        outputs={},
                        metrics={},
                        warnings=["no_admitted_provider"],
                        error=None,
                        started_at=started,
                        ended_at=datetime.now(timezone.utc),
                        peak_rss_mb=None,
                    )
            started = datetime.now(timezone.utc)
            return StageResult(
                name=self.spec.name,
                status="skipped",
                inputs_hash="",
                outputs={},
                metrics={},
                warnings=["no pose available for depth stage"],
                error=None,
                started_at=started,
                ended_at=datetime.now(timezone.utc),
                peak_rss_mb=None,
            )

        started = datetime.now(timezone.utc)
        pose = ctx.state["pose"]
        # Sparse points captured before run_depth appends dense points in place,
        # so the scale alignment can distinguish SfM reference from depth points.
        sparse_points_before = list(pose.result.points)
        with rollback_on_abandon(result=pose.result):  # run_depth appends dense points to the reconstruction in place
            outcome = run_depth(pose.result, pose.evidence_items, ctx.state["vertical_slice_options"],
                                ctx.state["scale"].scale_state)
            ctx.check_cancel()  # abandoned: the appended points are removed again, the frame refit and outcome never happen

        facts = outcome.facts or {}

        # run_depth() refuses to guess intrinsics; report that before any admission check.
        if "no trusted intrinsics" in str(facts.get("note", "")):
            return StageResult(
                name=self.spec.name,
                status="skipped",
                inputs_hash="",
                outputs={},
                metrics={},
                warnings=["no trusted intrinsics"],
                error=None,
                started_at=started,
                ended_at=datetime.now(timezone.utc),
                peak_rss_mb=None,
            )

        # Admission gate only applies when run_depth() skipped for backend reasons
        # (not intrinsics, not a monkeypatched "ran" result).
        if depth_model is not None and facts.get("status") == "skipped":
            from engine.multiengine.depth_providers import check_provider_admission

            matched = _match_depth_provider(depth_model)
            if matched is None or not check_provider_admission(matched)["admitted"]:
                self.on_refused(ctx, "no_admitted_provider")
                return StageResult(
                    name=self.spec.name,
                    status="skipped",
                    inputs_hash="",
                    outputs={},
                    metrics={},
                    warnings=["no_admitted_provider"],
                    error=None,
                    started_at=started,
                    ended_at=datetime.now(timezone.utc),
                    peak_rss_mb=None,
                )

        if outcome.facts and outcome.facts.get("dense_points"):
            try:
                refined = refine_frame_from_dense(ctx, pose.result)
                if refined is not None:
                    outcome.facts["frame_refined"] = refined
            except Exception:  # frame refinement is optional; never loses the depth stage
                pass
        # ---- optional scale alignment against sparse SfM reference (CAP-GEO-07) ----
        # Runs only when the depth stage produced dense points and the toggle is enabled.
        # Never silently fails: a missing reference or invalid input is recorded as a fact.
        dense_points_after = pose.result.points[len(sparse_points_before):]
        dense_depth_points = [p.position for p in dense_points_after]
        sparse_depth_points = [p.position for p in sparse_points_before]
        camera_poses = pose.result.camera_poses

        toggle = ctx.state.get("capability_toggle")
        if toggle is not None and toggle.is_enabled("CAP-GEO-07"):
            try:
                scale_result = estimate_scale_factor(
                    dense_depth_points, sparse_depth_points, camera_poses)
                if scale_result.scale_factor is not None:
                    outcome.facts["scale_factor"] = scale_result.scale_factor
                    outcome.facts["scale_uncertainty"] = scale_result.scale_uncertainty
                    outcome.facts["scale_alignment_quality"] = scale_result.quality
                    outcome.facts["scale_alignment_reason"] = scale_result.reason
                else:
                    outcome.facts["scale_alignment_reason"] = scale_result.reason
            except ValueError as exc:  # malformed input: recorded, never hidden
                outcome.facts["scale_alignment_error"] = str(exc)
        # ---- evidence ledger: record which depth engine contributed per view ----
        engine_id = f"depth:{options.depth_model}" if options.depth_model else "depth:skipped"
        ledger = EvidenceLedger()
        facts = outcome.facts or {}
        if facts.get("status") in ("ran",):
            for dm in outcome.metric_maps:
                entity_id = getattr(dm, "evidence_id", str(dm))
                ledger.record_contribution(
                    engine_id=engine_id,
                    entity_id=entity_id,
                    evidence_type="depth_map",
                    evidence_id=entity_id,
                    provenance=Provenance.RECONSTRUCTED,
                    confidence=None,
                    reason="metricized depth map contributed to dense points",
                    ordinal=0,
                )
            failed = int(facts.get("metricize_failed", 0) or 0)
            if failed:
                ledger.record_reject(
                    engine_id=engine_id,
                    entity_id="depth_stage",
                    evidence_type="depth_map",
                    evidence_id="metricize_failed",
                    reason=f"{failed} depth map(s) failed to metricize",
                    provenance=Provenance.UNKNOWN,
                    ordinal=0,
                )
        else:
            note = facts.get("note", "depth stage did not run")
            ledger.record_reject(
                engine_id=engine_id,
                entity_id="depth_stage",
                evidence_type="depth_map",
                evidence_id="stage",
                reason=f"depth stage skipped/rejected: {note}",
                provenance=Provenance.UNKNOWN,
                ordinal=0,
            )
        ctx.state["evidence_ledger"] = ledger
        ctx.state["depth"] = outcome
        status, warnings = facts_status(outcome.facts, "depth")
        facts = outcome.facts or {}
        metrics = {k: float(facts[k]) for k in ("maps", "metricized", "dense_points",
                                                 "scale_factor", "scale_uncertainty")
                   if isinstance(facts.get(k), (int, float))}
        return StageResult(
            name=self.spec.name, status=status, inputs_hash="", outputs={}, metrics=metrics, warnings=warnings,
            error=None, started_at=started, ended_at=datetime.now(timezone.utc), peak_rss_mb=None,
        )
