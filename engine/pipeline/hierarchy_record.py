"""B04 wiring: run ``detect_hierarchy`` on every photograph and hand back one observations table (parts point at wholes).

Loads a model, so it is opt-in (``VerticalSliceOptions.perception_hierarchy``) and holds the GPU lock. A model that is
missing or fails is recorded as such, never as "nothing found"."""
from __future__ import annotations

import numpy as np

from engine.core.gpu_lock import gpu_lock
from engine.core.image_io import open_oriented
from engine.hardware.model_pool import ResourceUnavailable, default_pool, holds_models
from engine.pipeline.open_vocab_furniture import item_path, unload_open_vocab_furniture
from perception.detection.hierarchical import detect_hierarchy
from perception.ontology import get_default_ontology
from world_ir.observation_table import _SCHEMA, ObservationTable


def _default_detector():
    from perception.detection.grounded_small import GroundedSmallDetector

    return GroundedSmallDetector()


@holds_models
def observe_hierarchy(evidence_items, detector=None) -> tuple[ObservationTable | None, dict]:
    try:
        onto = get_default_ontology()
        roots = [p for p, n in onto.nodes.items() if n.components]
        with gpu_lock():
            if detector is None:
                default_pool().make_room("grounding_dino_tiny_fp16")
            det = detector or _default_detector()
            ok, why = det.available()
            if not ok:
                return None, {"status": "unavailable", "reason": why}
            try:
                tables, offset = [], 0
                for item in evidence_items:
                    image_id = getattr(item, "id", None) or item.evidence_id
                    t = detect_hierarchy(np.asarray(open_oriented(item_path(item)).convert("RGB")), image_id, det, onto, roots,
                                         model=f"{getattr(det, 'name', 'detector')}@local")
                    t.parent_obs[t.parent_obs >= 0] += offset   # parent rows index the joined table
                    offset += len(t)
                    tables.append(t)
            finally:
                unload_open_vocab_furniture()  # inside the lock: Grounding DINO is cached in a module global
        table = ObservationTable(**{k: np.concatenate([getattr(t, k) for t in tables]) for k in _SCHEMA}) if tables \
            else ObservationTable.empty()
        return table, {"status": "ran", "images": len(tables), "observations": len(table),
                       "parts": int((table.parent_obs >= 0).sum())}
    except ResourceUnavailable as exc:
        return None, {"status": "skipped", "reason": str(exc)}
    except Exception as exc:  # noqa: BLE001 -- an optional pass never fails the stage
        return None, {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
