"""Candidate -> base entity matching for adoption proposals.

Replaces the legacy per-entity linear scan (O(candidates x base)) with one cKDTree per entity type.
Position extraction and the distance bands are the legacy ones (apps/api/routes_adoptions.py), so the
change set stays comparable; what is new is that ambiguity and contention are explicit instead of
silently resolved.

Rules, in order:
* id match: a candidate whose id exists in the base is matched to that base entity (authoritative).
* spatial match: otherwise the nearest same-type base entity within ``SPATIAL_SEARCH_M``. If a second
  base entity is within ``AMBIGUITY_MARGIN_M`` of the nearest, nothing is picked (``ambiguous``).
* one-to-one: a base entity is the target of at most one candidate. An id match always wins; among
  spatial claimants the nearer wins (ties by candidate id); the rest are ``contended`` (base_id None).
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

#: distance (m) up to which a candidate is "the same place" as its base entity
MATCHED_M = 0.02
#: distance (m) up to which a candidate is an update of its base entity (beyond: geometric clash)
UPDATED_M = 0.05
#: spatial search radius (m); a spatial match between UPDATED_M and this is an ambiguous proximity
SPATIAL_SEARCH_M = 0.15
#: two base entities whose distances to a candidate differ by at most this (m) are not told apart
AMBIGUITY_MARGIN_M = 0.005


@dataclass(frozen=True)
class EntityMatch:
    candidate_id: str
    base_id: str | None
    method: str  # "id" | "spatial" | "none"
    distance_m: float | None
    same_type: bool
    ambiguous: bool = False
    runner_up_distance_m: float | None = None
    contended: bool = False


def entity_position(entity: Any) -> tuple[float, float, float] | None:
    """(x, y, z) from transform.position (dict or list), else custom_properties; same order as the legacy code."""
    tf = getattr(entity, "transform", None)
    if isinstance(tf, dict) and "position" in tf:
        p = tf["position"]
        if isinstance(p, dict):
            return (float(p.get("x", 0)), float(p.get("y", 0)), float(p.get("z", 0)))
        if isinstance(p, (list, tuple)) and len(p) >= 3:
            return (float(p[0]), float(p[1]), float(p[2]))
    cp = entity.custom_properties or {}
    for key in ("position_m", "position", "start_xyz_m"):
        pos = cp.get(key)
        if isinstance(pos, (list, tuple)) and len(pos) >= 3:
            return (float(pos[0]), float(pos[1]), float(pos[2]))
    return None


def match_entities(
    base_world: Any,
    candidate_world: Any,
    *,
    search_radius_m: float = SPATIAL_SEARCH_M,
    ambiguity_margin_m: float = AMBIGUITY_MARGIN_M,
) -> tuple[EntityMatch, ...]:
    """One ``EntityMatch`` per candidate entity, sorted by candidate id (independent of input order)."""
    base = base_world.entities
    cands = candidate_world.entities
    out: dict[str, EntityMatch] = {}
    pending: dict[Any, list[tuple[str, tuple[float, float, float]]]] = defaultdict(list)

    for cid in sorted(cands):
        c = cands[cid]
        b = base.get(cid)
        if b is not None:
            bp, cp = entity_position(b), entity_position(c)
            d = math.dist(bp, cp) if bp is not None and cp is not None else None
            out[cid] = EntityMatch(cid, cid, "id", d, b.type == c.type)
            continue
        pos = entity_position(c)
        if pos is None:
            out[cid] = EntityMatch(cid, None, "none", None, False)
        else:
            pending[c.type].append((cid, pos))

    base_by_type: dict[Any, list[tuple[str, tuple[float, float, float]]]] = defaultdict(list)
    for bid in sorted(base):
        p = entity_position(base[bid])
        if p is not None:
            base_by_type[base[bid].type].append((bid, p))

    claims: dict[str, list[tuple[float, str, float | None]]] = defaultdict(list)  # base id -> (dist, cand, runner-up)
    for etype, cand_list in pending.items():
        bs = base_by_type.get(etype)
        if not bs:
            for cid, _ in cand_list:
                out[cid] = EntityMatch(cid, None, "none", None, False)
            continue
        tree = cKDTree(np.array([p for _, p in bs]))
        k = min(2, len(bs))
        dd, ii = tree.query(np.array([p for _, p in cand_list]), k=k)
        dd, ii = dd.reshape(len(cand_list), k), ii.reshape(len(cand_list), k)
        for r, (cid, cpos) in enumerate(cand_list):
            bid, bpos = bs[int(ii[r, 0])]
            d = math.dist(cpos, bpos)  # recomputed so the band edges compare exactly as the legacy code did
            if d > search_radius_m:
                out[cid] = EntityMatch(cid, None, "none", None, False)
                continue
            runner = float(dd[r, 1]) if k == 2 else None
            if runner is not None and runner - float(dd[r, 0]) <= ambiguity_margin_m:
                out[cid] = EntityMatch(cid, None, "none", d, True, ambiguous=True, runner_up_distance_m=runner)
            else:
                claims[bid].append((d, cid, runner))

    for bid, claimants in claims.items():
        claimants.sort(key=lambda t: (t[0], t[1]))
        for rank, (d, cid, runner) in enumerate(claimants):
            if rank == 0 and bid not in cands:  # an id match on this base always wins
                out[cid] = EntityMatch(cid, bid, "spatial", d, True, runner_up_distance_m=runner)
            else:
                out[cid] = EntityMatch(cid, None, "none", d, True, runner_up_distance_m=runner, contended=True)
    return tuple(out[k] for k in sorted(out))
