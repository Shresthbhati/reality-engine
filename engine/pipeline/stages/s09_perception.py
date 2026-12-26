"""P108 stage `perception`: Mask R-CNN instance masks lifted through metricized depth into world object entities, via
``vertical_slice.run_perception``.

Reads ``ctx.state`` ``pose`` / ``depth`` (the metricized depth maps) / ``layout`` / ``vertical_slice_options``;
promotes objects into the layout world in place and sets ``ctx.state["perception"]`` (PerceptionOutcome). ``skipped``
with the reason when perception is disabled (``perception_model=None``), there are no trusted intrinsics, no metric
depth survived, or the detector / its weights are unavailable. An invalid world after promotion is ``rejected``: the
objects this stage added are removed and the world is left as it was (an optional enhancement must never sink the
multi-view world -- on a real ten-photo room a single duplicate object made the ladder fall back to a single-image
model). ``perception_model="grounded"`` uses Grounding DINO (open vocabulary) instead of COCO Mask R-CNN.

Plan 3.4 also names the detail pass under perception. That pass runs AFTER dense fusion in ``vertical_slice()`` (it
reads the dense points and the fused world), so it cannot share a stage with perception without changing behaviour;
it stays in ``vertical_slice()`` as ``_detail_stage`` for now.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

from engine.pipeline.stages.base import StageContext, StageResult, StageSpec
from engine.pipeline.stages.facts import facts_status
from engine.pipeline.stages.rollback import rollback_on_abandon


def persist_observation_table(table) -> tuple[str, str]:
    """Store the observation table as a content-addressed ``.npz`` artifact. Returns ``(sha256, "sha256://<sha256>")``."""
    import tempfile
    from pathlib import Path

    from engine.pipeline.stages.content_store import store_bytes

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
        tmp_p = Path(tmp.name)
    try:
        table.save(tmp_p)
        sha, _path = store_bytes(tmp_p.read_bytes())
    finally:
        if tmp_p.exists():
            tmp_p.unlink()
    return sha, f"sha256://{sha}"


def _attribute_pass(table, evidence_items) -> dict:
    """Opt-in B05 pass (``perception_attributes``): fills ``table.attrs_json``. Any failure is returned as a fact, never raised
    into the stage and never reported as 'no attributes found'. OCR joins when Florence-2 is cached, else it is noted as off."""
    try:
        import numpy as np

        from engine.core.image_io import open_oriented
        from engine.pipeline.open_vocab_furniture import item_path
        from perception.detection.attribute_pass import grounded_scorer, run_attribute_pass

        paths = {getattr(i, "id", None) or i.evidence_id: item_path(i) for i in evidence_items}
        ocr_reader, ocr_state = None, "unavailable"
        try:
            from perception.detection.florence2_detector import Florence2Detector
            from perception.detection.ocr import read_text

            det = Florence2Detector()
            det._load()
            ocr_reader, ocr_state = (lambda crop: read_text(crop, detector=det)), "on"
        except Exception:  # noqa: BLE001 -- OCR is optional evidence; the visual pass still runs
            logging.getLogger(__name__).warning("OCR unavailable", exc_info=True)
        stats = run_attribute_pass(table, lambda iid: np.asarray(open_oriented(paths[iid]).convert("RGB")), grounded_scorer(),
                                   ocr_reader=ocr_reader)
        n_entities = len(stats.pop("entity_attributes"))
        return {**stats, "entities_with_attributes": n_entities, "ocr": ocr_state}
    except Exception as exc:  # noqa: BLE001
        return {"state": "failed", "reason": repr(exc)}


class Perception:
    spec =StageSpec(name="perception", version="1", resource_class="gpu", required=False)

    def on_refused(self, ctx: StageContext, reason: str) -> None:
        """Admission refused the stage: publish the skipped outcome the dense and finalize stages read."""
        from engine.pipeline.vertical_slice import PerceptionOutcome

        ctx.state["perception"] = PerceptionOutcome(facts={"status": "skipped", "note": reason})

    def run(self, ctx: StageContext) -> StageResult:
        from engine.pipeline.vertical_slice import run_perception

        ctx.check_cancel()  # before the detector loads
        started = datetime.now(timezone.utc)
        pose = ctx.state["pose"]
        world = ctx.state["layout"].world
        with rollback_on_abandon(world=world):  # promoted objects are added to the world in place
            outcome = run_perception(pose.result, world, pose.evidence_items,
                                     ctx.state["depth"].metric_maps, ctx.state["vertical_slice_options"])
            ctx.check_cancel()  # abandoned: promoted objects are removed; no outcome, attribute/OCR pass or artifact
        ctx.state["perception"] = outcome
        status, warnings = facts_status(outcome.facts, "perception")
        metrics = {k: float(v) for k, v in outcome.facts.items()
                   if k in ("views_segmented", "masks_considered", "hypotheses_lifted", "candidates_merged",
                            "entities_promoted") and isinstance(v, (int, float))}
        outputs = {}
        # B02: Persist ObservationTable artifact
        from world_ir.observation_table import ObservationTable
        table = getattr(outcome, "table", None)
        if table is None and hasattr(outcome, "observations") and outcome.observations:
            table = ObservationTable.from_observations(outcome.observations)
        if table is not None and getattr(ctx.state["vertical_slice_options"], "perception_attributes", False):
            outcome.facts["attributes"] = _attribute_pass(table, pose.evidence_items)
        if table is None and getattr(ctx.state["vertical_slice_options"], "perception_hierarchy", False) and status != "skipped":
            from engine.pipeline.hierarchy_record import observe_hierarchy

            table, outcome.facts["hierarchy"] = observe_hierarchy(pose.evidence_items)
        ctx.check_cancel()  # after the (model-heavy) attribute pass, before persisting an artifact
        if table is not None:
            sha, uri = persist_observation_table(table)
            outputs["observations"] = sha
            outcome.facts["observations_artifact_uri"] = uri

        return StageResult(
            name=self.spec.name, status=status, inputs_hash="", outputs=outputs, metrics=metrics, warnings=warnings,
            error=None, started_at=started, ended_at=datetime.now(timezone.utc), peak_rss_mb=None,
        )
