"""B14 wiring: an object's width / height / depth come from ``reconstruction.fusion.measurements.fuse`` over what each
view measured, weighted by the 1-sigma the lifting step assigned to that view. Views of one photograph count once.

Nothing is changed when any view lacks a metric extent or a sigma, or there is only one view: the consensus-box values
written at promotion stay."""
from __future__ import annotations

from typing import Any

from reconstruction.fusion.measurements import fuse

_AXES = ("width_m", "height_m", "depth_m")


def fuse_entity_dimensions(entity, candidate, box) -> bool:
    """Mutates ``entity`` and its ``box`` geometry (same centre, fused size: exporters read the
    bounds); the used / rejected observation ids land in ``custom_properties["dimension_fusion"]``."""
    hyps = list(candidate.source_hypotheses)
    if len(hyps) < 2 or any(getattr(h, "metric_extents_m", None) is None or not getattr(h, "sigma_m", None) for h in hyps):
        return False
    ids = [f"{h.evidence_id}|{h.region_id}" for h in hyps]
    record: dict[str, dict[str, Any]] = {}
    for i, key in enumerate(_AXES):
        r = fuse([h.metric_extents_m[i] for h in hyps], [h.sigma_m for h in hyps], group=[h.evidence_id for h in hyps])
        record[key] = {"value": r.value, "sigma": r.sigma,
                       "used": [ids[j] for j in r.used], "rejected": [ids[j] for j in r.rejected]}
    values = {k: record[k]["value"] for k in _AXES}
    lo, hi = box.bounds_min, box.bounds_max
    centre = [(getattr(lo, a) + getattr(hi, a)) / 2.0 for a in "xyz"]
    half = [values[k] / 2.0 for k in _AXES]   # x, y, z: the frame stage puts up on +Y, so height_m is y
    box.bounds_min = type(lo)(*(c - h for c, h in zip(centre, half)))
    box.bounds_max = type(hi)(*(c + h for c, h in zip(centre, half)))
    values["volume_m3"] = values["width_m"] * values["height_m"] * values["depth_m"]
    entity.custom_properties.update(values, dimension_fusion=record)
    for obs in entity.observations:
        obs.metadata.update({k: v for k, v in values.items() if k in obs.metadata})
    return True
