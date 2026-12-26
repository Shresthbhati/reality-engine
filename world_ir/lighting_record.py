"""Lighting record: what was photographed, what was estimated, and what a user changed, kept apart."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

from perception.materials.lighting_estimator import LightingEstimate, sun_from_photo
from world_ir.world_v1 import WorldIR

KEY = "lighting_record"


def build_lighting_record(photos: Mapping[str, bytes], fit: LightingEstimate | None = None) -> dict[str, Any]:
    """``photos`` maps photo id to file bytes. ``fit`` is an optional spherical-harmonics estimate."""
    sh = None
    if fit is not None:
        sh = fit.to_dict()
        if fit.diagnostics.dominant_direction_confidence == 0.0:
            sh["dominant_light_direction"] = None  # the fit's +Z placeholder is not an observation
        sh["assumption"] = "uniform diffuse albedo: surface colour and light are not separated"
    return {
        # the photos as captured, with the light baked in; referenced by hash, never rewritten
        "captured_appearance": {
            photo_id: {"sha256": hashlib.sha256(data).hexdigest()} for photo_id, data in photos.items()
        },
        "estimated_illumination": {
            "sun": {photo_id: sun_from_photo(data) for photo_id, data in photos.items()},
            "spherical_harmonics": sh,
        },
        # user edits only; no estimator writes here
        "relighting": {},
    }


def attach_lighting_record(
    world: WorldIR, photos: Mapping[str, bytes], fit: LightingEstimate | None = None
) -> dict[str, Any]:
    """Stores the record in ``world.environment``; existing relighting edits are kept."""
    record = build_lighting_record(photos, fit)
    record["relighting"] = world.environment.get(KEY, {}).get("relighting", {})
    world.environment[KEY] = record
    return record
