"""World records the job runner builds from its photos (apps.api may not import perception). Never fails the job."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from world_ir.lighting_record import attach_lighting_record
from world_ir.world_v1 import WorldIR


def record_lighting(world: WorldIR, photos: Mapping[str, Path]) -> None:
    """``photos`` maps evidence id to the stored original file."""
    try:
        # ponytail: all originals in memory at once; hand over a lazy mapping if captures reach gigabytes
        attach_lighting_record(world, {photo_id: path.read_bytes() for photo_id, path in photos.items()})
    except Exception as exc:  # noqa: BLE001 -- the world stands; the failure is on the record
        world.metadata["lighting_record_error"] = f"{type(exc).__name__}: {exc}"
