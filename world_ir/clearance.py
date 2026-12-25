"""Clearance between object pairs: surface-to-surface gap and centre distance, read from a committed WorldIR.

Geometry is world_ir.spatial_geometry's; this adds the pairing, the unit and the uncertainty. Nothing is invented:
a missing footprint, position, scale or sigma stays None. The unit is "m" only with a recorded metric scale,
otherwise "relative".
"""

from __future__ import annotations

import math
from itertools import combinations

from world_ir.measure import scale_state_of
from world_ir.spatial_geometry import comparable, footprint_of, separation_lower_bound
from world_ir.validation import _up_axis

MAX_ROWS = 50
_STRUCTURE = {"room", "wall", "floor", "ceiling", "structure", "building", "storey", "corridor", "terrain", "road"}


def _norm(s) -> str:
    return " ".join(str(getattr(s, "value", s)).lower().replace("_", " ").replace("/", " ").replace("-", " ").split())


def match_entities(world, q: str) -> list:
    """Exact id, else whole-word match on name / type / label / attribute value ("bed" never matches "bedroom")."""
    if q in world.entities:
        return [world.entities[q]]
    needle = f" {_norm(q)} "
    if not needle.strip():
        return []

    def words(e):
        attrs = (getattr(e, "extra_fields", None) or {}).get("attributes") or {}
        return [e.name, e.type, *e.semantic_labels, *(a["value"] for a in attrs.values() if a.get("value"))]

    return [e for _, e in sorted(world.entities.items()) if any(needle in f" {_norm(w)} " for w in words(e))]


def _sigma(u):
    """One scalar 1-sigma (the largest axis) from any shape the producers record; None when not recorded."""
    if isinstance(u, dict):
        cov = u.get("covariance")
        if isinstance(cov, list):
            return math.sqrt(max(cov[i][i] for i in range(len(cov))))
        u = u.get("sigma_m")
    if isinstance(u, (list, tuple)):
        parts = [_sigma(x) for x in u]
        return None if not parts or None in parts else max(parts)
    return float(u) if isinstance(u, (int, float)) and not isinstance(u, bool) else None


def _quad(*vals):
    return None if None in vals else math.hypot(*vals)


def _facts(world, e, v_axis):
    fp = footprint_of(world, e, v_axis)  # ponytail: boxes only; pass the artifact store for tighter payload hulls
    geoms = [g for g in (world.geometries.get(i) for i in e.geometry_ids) if g is not None]
    boxes = [g for g in geoms if g.bounds_min is not None and g.bounds_max is not None]
    t = e.transform or {}
    centre = None
    if boxes:
        lo = [min(getattr(g.bounds_min, k) for g in boxes) for k in "xyz"]
        hi = [max(getattr(g.bounds_max, k) for g in boxes) for k in "xyz"]
        centre = tuple((a + b) / 2 for a, b in zip(lo, hi))
    else:
        p = t.get("position")
        if isinstance(p, dict) and all(isinstance(p.get(k), (int, float)) for k in "xyz"):
            centre = tuple(float(p[k]) for k in "xyz")
    qm = [g.quality_metrics or {} for g in geoms]
    frames = {f for f in [t.get("frame_id"), *(q.get("frame_id") for q in qm), *(g.frame for g in geoms)] if f}
    unc = (qm[0].get("uncertainty") or {}) if len(qm) == 1 else {}
    pos, dims = _sigma(unc.get("position")), _sigma(unc.get("dimensions"))
    return {"e": e, "fp": fp, "centre": centre, "frames": frames, "pos_sigma": pos,
            "surface_sigma": _quad(pos, None if dims is None else dims / 2)}


def _row(a, b, metric_world: bool) -> dict:
    fa, fb = a["fp"], b["fp"]
    statuses = [f.metric_status for f in (fa, fb) if f]
    metric = "relative" not in statuses and (metric_world or statuses == ["metric", "metric"])
    row = {k: {"id": s["e"].id, "name": s["e"].name, "type": str(getattr(s["e"].type, "value", s["e"].type))}
           for k, s in (("a", a), ("b", b))}
    row.update(gap=None, gap_bound=None, gap_uncertainty=None, centre_distance=None, centre_uncertainty=None,
               unit="m" if metric else "relative", reason="")
    why = "different coordinate frames" if len(a["frames"] | b["frames"]) > 1 else (comparable(fa, fb) if fa and fb else None)
    if why:
        row["reason"] = why
        return row
    if fa and fb:
        row["gap"] = separation_lower_bound(fa, fb)
        row["gap_bound"] = "exact" if fa.exact and fb.exact and None not in (fa.zlo, fb.zlo) else "lower_bound"
        row["gap_uncertainty"] = _quad(a["surface_sigma"], b["surface_sigma"])
    else:
        row["reason"] = "no geometry for " + ", ".join(s["e"].id for s in (a, b) if not s["fp"])
    if a["centre"] and b["centre"]:
        row["centre_distance"] = math.dist(a["centre"], b["centre"])
        row["centre_uncertainty"] = _quad(a["pos_sigma"], b["pos_sigma"])
    return row


def clearance_table(world, a: str | None = None, b: str | None = None, limit: int = MAX_ROWS) -> dict:
    """Pairs between the matches of ``a`` and ``b``; a missing side means every object that is not room structure."""
    objects = [e for _, e in sorted(world.entities.items())
               if not _STRUCTURE & set(_norm(e.type).split())]
    unmatched = []

    def side(q):
        if q is None:
            return objects
        hits = match_entities(world, q)
        if not hits:
            unmatched.append(q)
        return hits

    if a is None:
        a, b = b, None
    left = side(a)
    pairs = combinations(left, 2) if a is None else ((x, y) for x in left for y in side(b) if x.id != y.id)
    seen, unique = set(), []
    for x, y in pairs:
        if frozenset((x.id, y.id)) not in seen:
            seen.add(frozenset((x.id, y.id)))
            unique.append((x, y))
    v_axis = _up_axis(world)
    metric = scale_state_of(world.metadata) == "metric"
    facts = {e.id: _facts(world, e, v_axis) for p in unique for e in p}
    rows = [_row(facts[x.id], facts[y.id], metric) for x, y in unique]
    rows.sort(key=lambda r: (r["gap"] is None, r["gap"] or 0.0, r["a"]["id"], r["b"]["id"]))
    units = {r["unit"] for r in rows} or {"m" if metric else "relative"}
    scale = (world.metadata or {}).get("scale") or {}
    return {"unit": units.pop() if len(units) == 1 else "relative", "dimension_state": scale.get("dimension_state"),
            "total": len(rows), "truncated": len(rows) > limit, "unmatched": unmatched, "rows": rows[:limit]}
