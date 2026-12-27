"""B04/B06 wiring: hierarchy-detected parts become world entities ``part_of`` their whole.

Every table row gets a SAM 2 box-prompted mask (stored, ``mask_ref``, box tightened). A part is lifted through the metric
depth with that mask (depth-band cut when SAM 2 gives none, and then no mask is claimed). Its whole is the world entity
whose own detection in the same photograph overlaps the part's parent row; with no such entity the part is not promoted.
The wholes are never created here: the perception stage already did, and a second copy would be a duplicate object."""
from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext

import numpy as np

from engine.core.gpu_lock import gpu_lock
from engine.core.image_io import open_oriented
from engine.pipeline.dimension_record import fuse_entity_dimensions
from engine.pipeline.open_vocab_furniture import item_path
from evidence.promote_objects import promote_object_to_entity
from perception.detection.grounded_scene import depth_refined_mask, sam_refined_mask
from perception.instances.lifting import lift_region_to_3d
from perception.instances.object_resolution import MergedObjectCandidate, consensus_bounds
from perception.segmentation.interface import SegmentedRegion
from perception.segmentation.sam2_box_prompter import Sam2BoxPrompter, Sam2Unavailable
from provenance import Provenance
from world_ir import Relationship, RelationshipKind
from world_ir.geometry_data import OBSERVED_POINTS
from world_ir.mask_store import MaskStore

MATCH_IOU = 0.5  # same overlap the hierarchy pass calls one box (hierarchical.NMS_IOU)


def _iou(a, b) -> float:
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    return iw * ih / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih)


def _segment(table, items, prompter) -> tuple[MaskStore, dict, dict, str | None]:
    """``(store, row -> full-size mask, row -> photo (w, h), why SAM 2 was not used)``."""
    store, masks, sizes, why = MaskStore(), {}, {}, None
    with gpu_lock() if prompter is None else nullcontext():   # an injected prompter loads nothing here
        prompter = prompter or Sam2BoxPrompter()
        for image_id, rows in table.by_image.items():
            image = open_oriented(item_path(items[image_id])).convert("RGB")
            sizes.update({int(r): image.size for r in rows})
            if why:
                continue
            try:
                found = prompter.masks_for_boxes(image, [tuple(float(v) for v in table.bbox_px[r]) for r in rows])
            except Sam2Unavailable as exc:
                why = str(exc)
                continue
            for r, mask in zip(rows, found):
                if mask.any():
                    masks[int(r)] = mask
                    table.mask_ref[r] = store.add(mask)
        if hasattr(prompter, "unload"):
            prompter.unload()
    return store, masks, sizes, why


def lift_parts(world, table, detections_2d, evidence_items, cameras, depth_by_id, image_size, *,
               artifact_store=None, prompter=None) -> tuple[MaskStore, dict]:
    """Mutates ``world`` (part entities) and ``table`` (``mask_ref``, ``bbox_px``). ``image_size`` is the pixel size
    ``detections_2d`` boxes are expressed in. Returns the mask store and what happened."""
    # the table stores ids in fixed-width columns: look items up by the stored form
    width = table.image_id.dtype.itemsize // 4
    ids = {(getattr(i, "id", None) or i.evidence_id)[:width]: (getattr(i, "id", None) or i.evidence_id) for i in evidence_items}
    items = {(getattr(i, "id", None) or i.evidence_id)[:width]: i for i in evidence_items}
    if len(items) != len(evidence_items):
        return MaskStore(), {"status": "skipped", "reason": "evidence ids are not unique in the table's id width"}
    original = table.bbox_px.copy()  # matching uses the detector's boxes, not the tightened ones
    store, masks, sizes, why = _segment(table, items, prompter)
    for r, m in masks.items():
        ys, xs = np.nonzero(m)
        table.bbox_px[r] = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)

    entity_of_region = {}
    for eid, entity in world.entities.items():
        for gid in entity.geometry_ids:
            for obs in getattr(world.geometries.get(gid), "observations", None) or []:
                entity_of_region.update({rid: eid for rid in obs.metadata.get("region_ids", ())})

    def whole_of(row: int) -> str | None:
        image_id = str(table.image_id[row])
        w, h = sizes[row]
        box = original[row] * np.array([image_size[0] / w, image_size[1] / h] * 2)
        best = max(((_iou(box, d["bbox_px"]), entity_of_region[d["region_id"]])
                    for d in detections_2d.get(ids[image_id], ()) if d["region_id"] in entity_of_region), default=(0.0, None))
        return best[1] if best[0] >= MATCH_IOU else None

    lifted: dict = defaultdict(list)   # (whole, depth-in-tree, class path) -> [(row, hypothesis)]
    part_rows = [int(r) for r in np.flatnonzero(table.parent_obs >= 0)]
    no_whole = no_depth = 0
    for r in part_rows:
        parent = int(table.parent_obs[r])
        if table.parent_obs[parent] >= 0:
            continue   # sub-parts are handled after their part has an entity
        whole = whole_of(parent)
        if whole is None:
            no_whole += 1
        else:
            lifted[(whole, str(table.class_path[r]))].append(r)

    promoted: dict[int, str] = {}      # table row -> part entity id
    counts: dict[str, int] = defaultdict(int)

    def lift(row: int):
        image_id = str(table.image_id[row])
        eid = ids[image_id]
        depth, camera = depth_by_id.get(eid), cameras.get(eid)
        if depth is None or camera is None:
            return None
        values = np.asarray(depth.values, dtype=float)
        mask = sam_refined_mask(values, masks[row]) if row in masks else None
        if mask is None:
            box = original[row]
            xyxy = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
            mask = depth_refined_mask(values, xyxy, sizes[row])
        if mask is None:
            return None
        score = float(min(1.0, max(0.0, table.score[row])))
        return lift_region_to_3d(SegmentedRegion(region_id=f"part-{table.obs_id[row]}", evidence_id=eid,
                                                 label=str(table.class_path[row]).rsplit("/", 1)[-1], mask=mask.tolist(),
                                                 confidence=score), depth, camera)

    def promote(whole: str, class_path: str, rows: list[int]) -> None:
        nonlocal no_depth
        # ponytail: greedy centroid clustering, one part per photo per cluster; use the association resolver if parts confuse it
        clusters: list[list] = []
        for row in sorted(rows, key=lambda r: -float(table.score[r])):
            h = lift(row)
            if h is None:
                no_depth += 1
                continue
            for c in clusters:
                seed = c[0][1]
                size = max(seed.bounds_max.x - seed.bounds_min.x, seed.bounds_max.y - seed.bounds_min.y,
                           seed.bounds_max.z - seed.bounds_min.z)
                gap = np.linalg.norm([h.position.x - seed.position.x, h.position.y - seed.position.y,
                                      h.position.z - seed.position.z])
                if gap <= size and all(other.evidence_id != h.evidence_id for _, other in c):
                    c.append((row, h))
                    break
            else:
                clusters.append([(row, h)])
        label = class_path.rsplit("/", 1)[-1]
        for c in clusters:
            hyps = tuple(h for _, h in c)
            centre = type(hyps[0].position)(*(sum(getattr(h.position, a) for h in hyps) / len(hyps) for a in "xyz"))
            lo, hi = consensus_bounds(centre, [(h.bounds_min, h.bounds_max) for h in hyps])
            counts[label] += 1
            entity_id = f"entity-part-{label.replace(' ', '_')}-{counts[label]:02d}"
            candidate = MergedObjectCandidate(candidate_id=entity_id, label=label, position=centre, bounds_min=lo,
                                              bounds_max=hi, source_hypotheses=hyps,
                                              confidence=sum(h.confidence for h in hyps) / len(hyps))
            made = promote_object_to_entity(candidate, world, entity_id=entity_id, artifact_store=artifact_store)
            fuse_entity_dimensions(made.entity, candidate, made.geometry)
            if made.geometry.data_uri:
                made.geometry.quality_metrics = {"payload_role": OBSERVED_POINTS}
            made.entity.custom_properties["class_path"] = class_path
            made.entity.custom_properties["observation_rows"] = sorted(row for row, _ in c)
            made.entity.relationships.append(Relationship(RelationshipKind.PART_OF, whole, confidence=None, provenance=Provenance.INFERRED,
                                                          metadata={"source": "perception.detection.hierarchical"}))
            promoted.update({row: entity_id for row, _ in c})

    for (whole, class_path), rows in sorted(lifted.items()):
        promote(whole, class_path, rows)
    # deeper levels: rows are breadth-first, so one more pass per level finds every promoted parent
    pending = [r for r in part_rows if table.parent_obs[table.parent_obs[r]] >= 0]
    while pending:
        level: dict = defaultdict(list)
        for r in pending:
            if (p := promoted.get(int(table.parent_obs[r]))) is not None:
                level[(p, str(table.class_path[r]))].append(r)
        if not level:
            break
        pending = [r for r in pending if all(r not in rows for rows in level.values())]
        for (whole, class_path), rows in sorted(level.items()):
            promote(whole, class_path, rows)
    no_whole += len(pending)

    fact = {"status": "ran", "parts_promoted": len(set(promoted.values())), "parts_without_whole": no_whole,
            "parts_without_depth": no_depth, "masks": {"sam2": len(store)}}
    if why:
        fact["mask_fallback"] = why
    return store, fact
