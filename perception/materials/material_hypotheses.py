"""M3 & Task 6.10: ranked material HYPOTHESES from a surface's measured colour and texture.

A colour is weak evidence of a material: warm brown does not prove wood, and off-white does not prove paint. So this module
only ever produces hypotheses -- ``state="ESTIMATED"``, ``asserted=False``, confidence capped at ``CONFIDENCE_CAP`` -- and
nothing at all when the surface colour was not measured (``not_measured``/missing: no hypothesis is invented). Each carries
the evidence it came from. The result is stored beside, never in place of, the measured colour.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from perception.materials.classifier import (
    CONFIDENCE_CAP_COLOR_ONLY,
    CONFIDENCE_CAP_WITH_TEXTURE,
    MaterialEvidence,
    classify_material,
)

STATE = "ESTIMATED"
CONFIDENCE_CAP = CONFIDENCE_CAP_COLOR_ONLY
NOTE = "hypothesis from measured color and texture statistics; not verified by physical contact"
UNIFORM_DELTA_E = 6.0


def hypothesize_materials(
    color_rgb: Optional[Sequence[float]],
    kind: str,
    *,
    spread_delta_e: Optional[float] = None,
    color_state: str = "measured_approximate",
    texture_roughness: Optional[float] = None,
    specular_sheen: Optional[float] = None,
    is_translucent: bool = False,
) -> List[dict]:
    """Ranked (best first) hypotheses for a surface; ``[]`` when the colour was not measured."""
    if color_rgb is None or color_state == "not_measured":
        return []

    ev = MaterialEvidence(
        color_rgb=color_rgb,
        spread_delta_e=spread_delta_e,
        texture_roughness=texture_roughness,
        specular_sheen=specular_sheen,
        surface_kind=kind,
        is_translucent=is_translucent,
        color_state=color_state,
    )
    hypotheses = [c.to_dict() for c in classify_material(ev)]
    for h in hypotheses:
        del h["pbr_parameters"]        # category defaults (roughness, metallic, ior), not anything this photo showed
    return hypotheses


def attach_material_hypotheses(entity, allow_unprojected: bool = False) -> Optional[List[dict]]:
    """Store ``custom_properties['material_hypotheses']`` and finish labels for an entity."""
    cp = entity.custom_properties
    app = cp.get("appearance") or {}
    if not cp.get("mean_color_rgb"):
        return None
    if cp.get("color_source") != "image_projected" and not allow_unprojected:
        return None
    kind = entity.type.value if hasattr(entity.type, "value") else str(entity.type)
    hyps = hypothesize_materials(
        cp["mean_color_rgb"],
        kind,
        spread_delta_e=app.get("spread_delta_e"),
        color_state=app.get("color_state") or cp.get("color_state") or "measured_approximate",
        texture_roughness=app.get("texture_roughness"),
        specular_sheen=app.get("specular_sheen"),
    )
    if hyps:
        cp["material_hypotheses"] = hyps
        top_cat = hyps[0]["category"]
        finish_label = "paint" if top_cat in ("plaster", "paint") else top_cat
        cp["material_label"] = finish_label
        cp["material_name"] = hyps[0].get("material_name", finish_label)
        cp["finish"] = finish_label
    return hyps
