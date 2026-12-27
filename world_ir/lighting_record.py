"""Lighting record storage: captured appearance, estimated illumination and user relighting, kept apart.

This module is deliberately dependency-light (stdlib + ``world_ir`` only): it stores
plain mappings handed to it. Computing sun directions or spherical-harmonics fits
needs photo bytes and estimators, so that lives in ``perception.lighting_record``;
``world_ir`` must not import ``perception`` (see ``tests/test_import_boundaries.py``).
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from world_ir.world_v1 import WorldIR

KEY = "lighting_record"


def build_lighting_record(
    captured_appearance: Mapping[str, Any],
    estimated_illumination: Mapping[str, Any],
) -> dict[str, Any]:
    """Assemble the three-part record. ``relighting`` starts empty: only user edits go there."""
    return {
        # the photos as captured, with the light baked in; referenced by hash, never rewritten
        "captured_appearance": copy.deepcopy(dict(captured_appearance)),
        "estimated_illumination": copy.deepcopy(dict(estimated_illumination)),
        "relighting": {},
    }


def attach_lighting_record(
    world: WorldIR,
    captured_appearance: Mapping[str, Any],
    estimated_illumination: Mapping[str, Any],
) -> dict[str, Any]:
    """Stores the record in ``world.environment``; existing relighting edits are kept (copied)."""
    record = build_lighting_record(captured_appearance, estimated_illumination)
    previous = world.environment.get(KEY, {})
    if isinstance(previous, Mapping):
        prior_edits = previous.get("relighting", {})
        if isinstance(prior_edits, Mapping):
            record["relighting"] = copy.deepcopy(dict(prior_edits))
    world.environment[KEY] = record
    return record


def set_relighting(world: WorldIR, edits: Mapping[str, Any]) -> dict[str, Any]:
    """Merges ``edits`` into the record's ``relighting`` part only.

    Captured appearance and estimated illumination are never touched by this
    function. Creates a skeleton record (empty captured/estimated parts) when
    the world has none yet, so the three-key shape always holds.
    """
    record = world.environment.get(KEY)
    if not isinstance(record, dict):
        record = build_lighting_record({}, {})
        world.environment[KEY] = record
    relighting = record.get("relighting")
    if not isinstance(relighting, dict):
        relighting = {}
        record["relighting"] = relighting
    relighting.update(copy.deepcopy(dict(edits)))
    return record
