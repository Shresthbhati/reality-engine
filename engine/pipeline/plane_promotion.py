"""Fit planes on a world's first stored mesh and add them to the world. Best effort: never blocks persistence."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def promote_mesh_planes(world: Any, artifact_store: Any) -> list[str]:
    """Returns the promoted entity ids; [] when there is no mesh or fitting failed (logged)."""
    mesh_geom = next((g for g in world.geometries.values()
                      if getattr(getattr(g, "type", None), "value", None) == "mesh" and getattr(g, "data_uri", None)), None)
    if mesh_geom is None:
        return []
    try:
        from reconstruction.plane_detection import fit_planes_on_mesh
        from world_ir.geometry_data import MeshData
        from world_ir.plane_integration import promote_planes_to_worldir

        mesh = MeshData.from_bytes(artifact_store.get(mesh_geom.data_uri))
        verts = np.asarray(mesh.vertices, dtype=float)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        return promote_planes_to_worldir(world, fit_planes_on_mesh(verts, faces, seed=0), verts, faces)
    except Exception:  # noqa: BLE001 -- plane promotion must not block persistence
        logger.warning("plane promotion failed for world %s", world.id, exc_info=True)
        return []
