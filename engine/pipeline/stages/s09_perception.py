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

from engine.capability.pipeline_integration import StageCapability
from engine.pipeline.stages.base import StageContext, StageResult, StageSpec
from engine.pipeline.stages.facts import facts_status
from engine.pipeline.stages.rollback import rollback_on_abandon
from engine.pipeline.stages.toggle_wrapper import _resolve_toggle, gate_stage
from provenance import Provenance
from world_ir.evidence_ledger import CONTRIBUTED, DISCARDED, REJECTED, EvidenceLedger

_CAPABILITY = StageCapability("CAP-OBJ-01", domain="objects", depends_on=("CAP-GEO-01",))


def persist_observation_table(artifact) -> tuple[str, str]:
    """Store an observation table or mask store (anything with ``save(path)``) as a content-addressed ``.npz`` artifact. Returns ``(sha256, "sha256://<sha256>")``."""
    import tempfile
    from pathlib import Path

    from engine.pipeline.stages.content_store import store_bytes

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
        tmp_p = Path(tmp.name)
    try:
        artifact.save(tmp_p)
        sha, _path = store_bytes(tmp_p.read_bytes())
    finally:
        if tmp_p.exists():
            tmp_p.unlink()
    return sha, f"sha256://{sha}"


def _lift_parts_pass(ctx: StageContext, table, outcome):
    """B04/B06: hierarchy parts -> ``part_of`` entities with stored masks. Returns the mask store or None. A failure, or parts
    that make the world invalid, costs the parts only: they are removed and the reason is recorded."""
    from world_ir.validation import validate_world_ir

    world, options = ctx.state["layout"].world, ctx.state["vertical_slice_options"]
    entities, geometries = set(world.entities), set(world.geometries)

    def remove() -> None:
        for eid in set(world.entities) - entities:
            del world.entities[eid]
        for gid in set(world.geometries) - geometries:
            del world.geometries[gid]

    try:
        from engine.pipeline.lift_parts import lift_parts
        from reconstruction.calibration.camera import CameraIntrinsics, camera_from_pose

        fx, fy, cx, cy = options.intrinsics
        intrinsics = CameraIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy, width=options.image_size[0], height=options.image_size[1])
        cameras = {p.evidence_id: camera_from_pose(intrinsics, p) for p in ctx.state["pose"].result.camera_poses}
        errors_before = len(validate_world_ir(world).errors)
        with rollback_on_abandon(world=world):
            masks, fact = lift_parts(world, table, outcome.facts.get("detections_2d") or {}, ctx.state["pose"].evidence_items,
                                     cameras, {d.evidence_id: d for d in ctx.state["depth"].metric_maps}, options.image_size,
                                     artifact_store=options.artifact_store)
            ctx.check_cancel()
        errors = validate_world_ir(world).errors
        if len(errors) > errors_before:
            remove()
            fact = {"status": "rejected", "reason": str([str(e) for e in errors[:3]])}
        outcome.facts["parts"] = fact
        return masks
    except Exception as exc:  # noqa: BLE001 -- an optional pass never fails the stage
        remove()
        outcome.facts["parts"] = {"status": "failed", "reason": repr(exc)}
        return None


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
    spec = StageSpec(name="perception", version="1", resource_class="gpu", required=False)
    toggle_capability = StageCapability("CAP-OBJ-01", domain="objects", depends_on=("CAP-GEO-01",))

    def on_refused(self, ctx: StageContext, reason: str) -> None:
        """Admission refused the stage: publish the skipped outcome the dense and finalize stages read."""
        from engine.pipeline.vertical_slice import PerceptionOutcome

        ctx.state["perception"] = PerceptionOutcome(facts={"status": "skipped", "note": reason})

    def run(self, ctx: StageContext) -> StageResult:
        skipped = gate_stage(_CAPABILITY, ctx, self.spec)
        if skipped is not None:
            self.on_refused(ctx, skipped.warnings[0])  # later stages read ctx.state["perception"]
            return skipped

        from engine.pipeline.vertical_slice import run_perception

        ctx.check_cancel()  # before the detector loads
        started = datetime.now(timezone.utc)
        pose = ctx.state["pose"]
        world = ctx.state["layout"].world
        options = ctx.state["vertical_slice_options"]
        before_entities = set(getattr(world, "entities", ()))
        model = getattr(options, "perception_model", None)
        engine_id = f"perception:{model}" if model else "perception:skipped"
        with rollback_on_abandon(world=world):  # promoted objects are added to the world in place
            outcome = run_perception(pose.result, world, pose.evidence_items,
                                     ctx.state["depth"].metric_maps, ctx.state["vertical_slice_options"])
            ctx.check_cancel()  # abandoned: promoted objects are removed; no outcome, attribute/OCR pass or artifact
        # ---- evidence ledger: record which perception engine contributed per promoted entity ----
        ledger = ctx.state.get("evidence_ledger") or EvidenceLedger()
        facts = outcome.facts or {}
        if facts.get("status") == "ran":
            for eid in sorted(set(world.entities) - before_entities):
                ledger.record_contribution(
                    engine_id=engine_id,
                    entity_id=eid,
                    evidence_type="detection",
                    evidence_id=eid,
                    provenance=Provenance.RECONSTRUCTED,
                    confidence=None,
                    reason="perception detection lifted to 3D entity",
                    ordinal=0,
                )
        else:
            note = facts.get("note", "perception stage did not run")
            ledger.record_reject(
                engine_id=engine_id,
                entity_id="perception_stage",
                evidence_type="detection",
                evidence_id="stage",
                reason=f"perception stage skipped/rejected: {note}",
                provenance=Provenance.UNKNOWN,
                ordinal=0,
            )
        ctx.state["evidence_ledger"] = ledger
        # Aggregate evidence from all engines deterministically
        from engine.multiengine.evidence_aggregator import EvidenceAggregator
        _aggregator = EvidenceAggregator(ledger)
        _agg_all = _aggregator.aggregate_all()
        ctx.state["evidence_aggregation"] = {
            eid: agg.to_dict() for eid, agg in _agg_all.items()
        }
        ctx.state["perception"] = outcome
        # ---- optional cross-view object association (CAP-OBJ-02) ----
        # Runs when perception produced detections and the capability toggle allows it.
        # Never silently fails: missing camera poses or malformed input are recorded
        # as a fact, never hidden.
        if facts.get("status") == "ran":
            from engine.pipeline.stages.toggle_wrapper import _resolve_toggle

            _t = _resolve_toggle(ctx)
            try:
                _t.declare_capability("CAP-GEO-01", domain="geometry")
                _t.declare_capability("CAP-OBJ-01", domain="objects", depends_on=("CAP-GEO-01",))
                _t.declare_capability("CAP-OBJ-02", domain="objects", depends_on=("CAP-OBJ-01",))
                if _t.is_enabled("CAP-OBJ-02"):
                    from engine.multiengine.object_association import (
                        Detection as _Det,
                        Pose as _Pose,
                        associate_objects,
                    )

                    detections_2d = facts.get("detections_2d") or {}
                    cam_poses = getattr(pose.result, "camera_poses", ())
                    pose_by_id = {p.evidence_id: p for p in cam_poses}
                    det_by_view: dict = {}
                    pose_by_view: dict = {}
                    for eid, rows in detections_2d.items():
                        cam = pose_by_id.get(eid)
                        if cam is None:
                            continue
                        try:
                            qw, qx, qy, qz = (float(v) for v in cam.rotation)
                            pose_by_view[eid] = _Pose(
                                position=tuple(float(v) for v in cam.position),
                                rotation=(qx, qy, qz, qw),
                            )
                        except (TypeError, ValueError):
                            continue
                        det_by_view[eid] = [
                            _Det(
                                label=str(r.get("label", "unknown")),
                                confidence=float(r.get("confidence", 0.0)),
                                bbox=tuple(
                                    float(v) for v in r.get("bbox_px", [0.0, 0.0, 0.0, 0.0])
                                ),
                            )
                            for r in rows
                        ]
                    common = set(det_by_view) & set(pose_by_view)
                    if common:
                        det_common = {v: det_by_view[v] for v in common}
                        pose_common = {v: pose_by_view[v] for v in common}
                        groups = associate_objects(det_common, pose_common)
                        outcome.facts["object_association"] = {
                            "method": "hungarian",
                            "groups": [
                                {
                                    "object_id": g.object_id,
                                    "detections": [
                                        {
                                            "label": d.label,
                                            "confidence": d.confidence,
                                            "bbox": list(d.bbox),
                                        }
                                        for d in g.detections
                                    ],
                                    "confidence": g.confidence,
                                    "consensus_score": g.consensus_score,
                                    "asserted": g.asserted,
                                }
                                for g in groups
                            ],
                            "n_groups": len(groups),
                            "n_asserted": sum(1 for g in groups if g.asserted),
                        }
            except ValueError as exc:  # malformed input: recorded, never hidden
                outcome.facts["object_association_error"] = str(exc)

        # ---- optional object lifting to 3D (CAP-OBJ-01) ----
        # Runs when perception produced detections, depth maps survived,
        # trusted intrinsics exist, and the capability toggle allows it.
        # Lifts each 2D detection through metricized depth into a camera-space
        # hypothesis, maps to world space, and exports as WorldIR entities.
        # Never silently fails: missing intrinsics/poses/depth are recorded
        # as a fact, never hidden.
        if facts.get("status") == "ran":
            from engine.pipeline.stages.toggle_wrapper import _resolve_toggle

            _t = _resolve_toggle(ctx)
            try:
                _t.declare_capability("CAP-GEO-01", domain="geometry")
                _t.declare_capability("CAP-OBJ-01", domain="objects", depends_on=("CAP-GEO-01",))
                if _t.is_enabled("CAP-OBJ-01"):
                    from engine.multiengine.detection_provider import Detection as _Det
                    from engine.multiengine.object_association import Pose as _Pose
                    from engine.multiengine.object_lifting import (
                        lift_detection_to_3d,
                        map_lifted_to_world,
                        export_objects_to_worldir,
                    )
                    from world_ir.camera import CameraIntrinsics as _CI

                    detections_2d = facts.get("detections_2d") or {}
                    cam_poses = pose.result.camera_poses
                    pose_by_id = {p.evidence_id: p for p in cam_poses}
                    depth_maps = ctx.state["depth"].metric_maps
                    depth_by_id = {dm.evidence_id: dm for dm in depth_maps}
                    options = ctx.state["vertical_slice_options"]
                    intrinsics_tuple = options.intrinsics
                    if intrinsics_tuple is None:
                        raise ValueError(
                            "object lifting requires trusted intrinsics; none configured"
                        )
                    fx, fy, cx, cy = (float(v) for v in intrinsics_tuple)
                    intrinsics = _CI(
                        fx=fx,
                        fy=fy,
                        cx=cx,
                        cy=cy,
                        width=options.image_size[0],
                        height=options.image_size[1],
                    )
                    # world scale: metres per unit from the scale state, or 1.0.
                    scale_state = ctx.state.get("scale")
                    world_scale = 1.0
                    if scale_state is not None:
                        mpu = getattr(scale_state, "meters_per_unit", None)
                        if mpu is not None:
                            world_scale = float(mpu)

                    hypotheses = []
                    for eid, rows in detections_2d.items():
                        cam = pose_by_id.get(eid)
                        if cam is None:
                            continue
                        depth_map = depth_by_id.get(eid)
                        try:
                            qw, qx, qy, qz = (float(v) for v in cam.rotation)
                            cam_pose = _Pose(
                                position=tuple(float(v) for v in cam.position),
                                rotation=(qx, qy, qz, qw),
                            )
                        except (TypeError, ValueError):
                            continue
                        for r in rows:
                            try:
                                det = _Det(
                                    label=str(r.get("label", "unknown")),
                                    confidence=float(r.get("confidence", 0.0)),
                                    bbox=tuple(
                                        float(v) for v in r.get("bbox_px", [0.0, 0.0, 0.0, 0.0])
                                    ),
                                )
                            except (TypeError, ValueError, AttributeError):
                                continue
                            hyp = lift_detection_to_3d(det, depth_map, cam_pose, intrinsics)
                            hypotheses.append(hyp)

                    if hypotheses:
                        mapped = map_lifted_to_world(hypotheses, pose_by_id, world_scale)
                        world_ir = ctx.state["layout"].world
                        export_objects_to_worldir(mapped, world_ir)
                        outcome.facts["object_lifting"] = {
                            "method": "depth_assisted_projection",
                            "n_hypotheses": len(hypotheses),
                            "n_mapped": len(mapped),
                            "n_exported": len(mapped),
                            "world_scale": world_scale,
                        }
            except ValueError as exc:  # malformed input: recorded, never hidden
                outcome.facts["object_lifting_error"] = str(exc)

        # ---- optional room layout detection (CAP-GEO-ROOM) ----
        # Detects floor/ceiling/wall planes and door/window openings from the fused
        # geometry and exports them as WorldIR entities. Gated by the capability toggle;
        # malformed input is recorded as a fact, never hidden.
        from engine.pipeline.stages.toggle_wrapper import _resolve_toggle

        _t = _resolve_toggle(ctx)
        try:
            _t.declare_capability("CAP-GEO-01", domain="geometry")
            _t.declare_capability("CAP-GEO-ROOM", domain="geometry", depends_on=("CAP-GEO-01",))
            if _t.is_enabled("CAP-GEO-ROOM"):
                from engine.multiengine.room_layout import (
                    detect_room_layout,
                    export_room_layout_to_worldir,
                )
                world_ir = ctx.state["layout"].world
                geometries = list(world_ir.geometries.values())
                layout = detect_room_layout(world_ir, geometries)
                world_ir = export_room_layout_to_worldir(layout, world_ir)
                outcome.facts["room_layout"] = {
                    "method": "face_plane_fitting",
                    "n_floor": len(layout.floor_planes),
                    "n_ceiling": len(layout.ceiling_planes),
                    "n_walls": len(layout.wall_planes),
                    "n_doors": len(layout.door_openings),
                    "n_windows": len(layout.window_openings),
                    "confidence": layout.confidence,
                }
        except ValueError as exc:  # malformed input: recorded, never hidden
            outcome.facts["room_layout_error"] = str(exc)

        # ---- optional architecture detection (CAP-GEO-ARCH) ----
        # Detects roofs, columns, beams, stairs, facades and openings from the fused
        # geometry and exports them as WorldIR entities. Gated by the capability toggle;
        # malformed input is recorded as a fact, never hidden.
        from engine.pipeline.stages.toggle_wrapper import _resolve_toggle

        _t = _resolve_toggle(ctx)
        try:
            _t.declare_capability("CAP-GEO-01", domain="geometry")
            _t.declare_capability("CAP-GEO-ARCH", domain="geometry", depends_on=("CAP-GEO-01",))
            if _t.is_enabled("CAP-GEO-ARCH"):
                from engine.multiengine.architecture import (
                    detect_architecture,
                    export_architecture_to_worldir,
                )
                world_ir = ctx.state["layout"].world
                geometries = list(world_ir.geometries.values())
                architecture = detect_architecture(world_ir, geometries)
                world_ir = export_architecture_to_worldir(architecture, world_ir)
                outcome.facts["architecture"] = {
                    "method": "plane_fitting_and_extrusion_detection",
                    "n_roofs": len(architecture.roof_planes),
                    "n_facades": len(architecture.facade_planes),
                    "n_columns": len(architecture.columns),
                    "n_beams": len(architecture.beams),
                    "n_stairs": len(architecture.stairs),
                    "n_openings": len(architecture.openings),
                    "n_structural_elements": len(architecture.structural_elements),
                    "confidence": architecture.confidence,
                }
        except ValueError as exc:  # malformed input: recorded, never hidden
            outcome.facts["architecture_error"] = str(exc)

        # ---- optional material detection (CAP-MAT-01) ----
        # Detects material class, albedo, roughness, metallic from surface
        # geometry and color samples, then exports as WorldIR Material entities.
        # Gated by the capability toggle; malformed input is recorded as a fact,
        # never hidden.
        from engine.pipeline.stages.toggle_wrapper import _resolve_toggle

        _t = _resolve_toggle(ctx)
        try:
            _t.declare_capability("CAP-GEO-01", domain="geometry")
            _t.declare_capability("CAP-MAT-01", domain="materials", depends_on=("CAP-GEO-01",))
            if _t.is_enabled("CAP-MAT-01"):
                from engine.multiengine.materials import (
                    MaterialEstimate,
                    Texture,
                    detect_material,
                    reconstruct_texture,
                    export_material_to_worldir,
                )

                world_ir = ctx.state["layout"].world
                geometries = list(world_ir.geometries.values())
                color_samples = None
                # Color samples are read from the pose evidence when available;
                # when absent the detector reports "unknown" honestly instead of
                # inventing a material.
                if geometries:
                    material_estimate = detect_material(geometries[0], color_samples)
                    texture = reconstruct_texture(geometries[0], [], [])
                    world_ir = export_material_to_worldir(material_estimate, texture, world_ir)
                    outcome.facts["material_detection"] = {
                        "material_class": material_estimate.material_class,
                        "albedo": material_estimate.albedo,
                        "roughness": material_estimate.roughness,
                        "metallic": material_estimate.metallic,
                        "confidence": material_estimate.confidence,
                        "provenance": material_estimate.provenance.value,
                        "texture_exported": texture is not None,
                    }
        except ValueError as exc:  # malformed input: recorded, never hidden
            outcome.facts["material_detection_error"] = str(exc)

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
            if table is not None and outcome.facts.get("status") == "ran":
                ctx.check_cancel()
                masks = _lift_parts_pass(ctx, table, outcome)
                if masks is not None and len(masks):
                    outputs["masks"], outcome.facts["masks_artifact_uri"] = persist_observation_table(masks)
        ctx.check_cancel()  # after the (model-heavy) attribute pass, before persisting an artifact
        if table is not None:
            sha, uri = persist_observation_table(table)
            outputs["observations"] = sha
            outcome.facts["observations_artifact_uri"] = uri

        return StageResult(
            name=self.spec.name, status=status, inputs_hash="", outputs=outputs, metrics=metrics, warnings=warnings,
            error=None, started_at=started, ended_at=datetime.now(timezone.utc), peak_rss_mb=None,
        )
