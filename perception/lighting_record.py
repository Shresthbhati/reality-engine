"""Builds a lighting record from photo bytes and an optional spherical-harmonics fit.

The record itself is stored by ``world_ir.lighting_record`` (``world_ir`` must not
import ``perception``, so the storage half is dependency-light and this module does
the estimating). Captured appearance, estimated illumination and editable
relighting stay in separate fields: re-estimating never overwrites user relighting
edits, and relighting edits never touch the captured part.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

from perception.materials.lighting_estimator import (
    LightingEstimate,
    sun_from_photo,
    validate_lighting_dict,
)
from world_ir.lighting_record import KEY
from world_ir.lighting_record import attach_lighting_record as _store_attach
from world_ir.lighting_record import build_lighting_record as _store_build
from world_ir.world_v1 import WorldIR

__all__ = ["KEY", "attach_lighting_record", "build_lighting_record"]


def build_lighting_record(
    photos: Mapping[str, bytes], fit: LightingEstimate | None = None
) -> dict[str, Any]:
    """``photos`` maps photo id to file bytes. ``fit`` is an optional spherical-harmonics estimate."""
    sh = None
    if fit is not None:
        sh = fit.to_dict()
        if fit.diagnostics.dominant_direction_confidence == 0.0:
            sh["dominant_light_direction"] = None  # the fit's +Z placeholder is not an observation
        sh["assumption"] = "uniform diffuse albedo: surface colour and light are not separated"
        # Provenance is carried by to_dict() (basis/estimated); validate the record before storing.
        sh["basis_detail"] = {"assumption": sh["assumption"]}
        errors = validate_lighting_dict(sh)
        if errors:
            raise ValueError("invalid lighting estimate record: " + "; ".join(errors))
    captured = {
        photo_id: {"sha256": hashlib.sha256(data).hexdigest()} for photo_id, data in photos.items()
    }
    estimated = {
        "sun": {photo_id: sun_from_photo(data) for photo_id, data in photos.items()},
        "spherical_harmonics": sh,
    }
    return _store_build(captured, estimated)


def attach_lighting_record(
    world: WorldIR, photos: Mapping[str, bytes], fit: LightingEstimate | None = None
) -> dict[str, Any]:
    """Stores a freshly estimated record; existing relighting edits are preserved."""
    record = build_lighting_record(photos, fit)
    return _store_attach(world, record["captured_appearance"], record["estimated_illumination"])
