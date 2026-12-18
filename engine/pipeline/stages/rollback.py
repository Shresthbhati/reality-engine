"""Isolate the in-place mutations a fine stage makes, so an ABANDONED stage cannot contaminate later stages or a retry.

Several vertical-slice steps append to ``result.points`` and add entities / geometries / metadata to the world IN PLACE (they are
documented that way). That is fine while a stage completes, but a stage abandoned half-way would leave those objects altered. The
context manager snapshots the cheap handles (list length, key sets, a shallow metadata copy) and, if ``StageAbandoned`` leaves the
block, restores them before the exception propagates. Any other exception keeps today's behaviour (the stage's own handling).
"""
from __future__ import annotations

import contextlib

from engine.core.cancel import StageAbandoned


@contextlib.contextmanager
def rollback_on_abandon(result=None, world=None):
    n_points = len(result.points) if result is not None and hasattr(result, "points") else None
    ents = set(world.entities) if world is not None and hasattr(world, "entities") else None
    geoms = set(world.geometries) if world is not None and hasattr(world, "geometries") else None
    meta = dict(world.metadata) if world is not None and isinstance(getattr(world, "metadata", None), dict) else None
    try:
        yield
    except StageAbandoned:
        if n_points is not None:
            del result.points[n_points:]
        if ents is not None:
            for eid in set(world.entities) - ents:
                del world.entities[eid]
        if geoms is not None:
            for gid in set(world.geometries) - geoms:
                del world.geometries[gid]
        if meta is not None:
            world.metadata.clear()
            world.metadata.update(meta)
        raise
