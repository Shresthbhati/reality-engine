"""Uniform-grid broadphase over axis-aligned boxes.

This is DERIVED data, never a source of truth: it is built on demand from the boxes the caller hands it (entity
geometry bounds or footprint extents), holds nothing that is not in them, and `verify` rebuilds it from the world and
reports any difference. A candidate pair is a pair whose boxes, inflated by `margin`, overlap -- a superset of every
pair a relation could hold for, so using the index changes cost, never results (tests compare against brute force).

Boxes spanning more than `MAX_CELLS` cells (a whole-building box) go to a short `large` list that is tested against
everything, instead of being registered in thousands of cells.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

Box = Tuple[Sequence[float], Sequence[float]]   # (lo, hi), 2 or 3 coordinates
MAX_CELLS = 64


def _finite(box: Box) -> bool:
    return all(math.isfinite(c) for c in (*box[0], *box[1])) and all(h >= l for l, h in zip(*box))


class GridIndex:
    def __init__(self, boxes: Mapping[str, Box], cell: Optional[float] = None):
        self.boxes: Dict[str, Box] = {k: (tuple(map(float, b[0])), tuple(map(float, b[1]))) for k, b in boxes.items() if _finite(b)}
        self.skipped: List[str] = sorted(set(boxes) - set(self.boxes))     # non-finite/inverted boxes are not indexed, and say so
        self.dim = len(next(iter(self.boxes.values()))[0]) if self.boxes else 2
        self.cell = cell if cell else self._auto_cell()
        self._cells: Dict[Tuple[int, ...], List[str]] = {}
        self._large: List[str] = []
        for k in sorted(self.boxes):
            cells = self._cells_of(self.boxes[k], 0.0)
            if cells is None:
                self._large.append(k)
            else:
                for c in cells:
                    self._cells.setdefault(c, []).append(k)

    def _auto_cell(self) -> float:
        ext = sorted(max(h - l for l, h in zip(*b)) for b in self.boxes.values())
        med = ext[len(ext) // 2] if ext else 1.0
        return max(med * 2.0, 1e-6)

    def _cells_of(self, box: Box, margin: float):
        lo = [int(math.floor((c - margin) / self.cell)) for c in box[0]]
        hi = [int(math.floor((c + margin) / self.cell)) for c in box[1]]
        n = 1
        for a, b in zip(lo, hi):
            n *= b - a + 1
            if n > MAX_CELLS:
                return None
        out: List[Tuple[int, ...]] = [()]
        for a, b in zip(lo, hi):
            out = [t + (i,) for t in out for i in range(a, b + 1)]
        return out

    def query(self, box: Box, margin: float = 0.0) -> Set[str]:
        """Ids whose boxes overlap `box` inflated by `margin`."""
        q = ((tuple(c - margin for c in box[0]), tuple(c + margin for c in box[1])))
        out: Set[str] = set()
        cells = self._cells_of(q, 0.0)
        cand = list(self.boxes) if cells is None else sorted({k for c in cells for k in self._cells.get(c, ())} | set(self._large))
        for k in cand:
            b = self.boxes[k]
            if all(b[0][i] <= q[1][i] and q[0][i] <= b[1][i] for i in range(self.dim)):
                out.add(k)
        return out

    def candidate_pairs(self, margin: float = 0.0) -> List[Tuple[str, str]]:
        """Sorted unique (a, b) with a < b whose boxes, each inflated by margin/2, overlap (i.e. gap <= margin)."""
        pairs: Set[Tuple[str, str]] = set()
        for k in sorted(self.boxes):
            for o in self.query(self.boxes[k], margin):
                if o != k:
                    pairs.add((k, o) if k < o else (o, k))
        return sorted(pairs)

    def verify(self, boxes: Mapping[str, Box]) -> List[str]:
        """Problems if this index no longer matches `boxes` (the canonical data): missing/extra/changed ids, or a box
        not registered in every cell it spans. Empty list = consistent."""
        fresh = GridIndex(boxes, self.cell)
        problems: List[str] = []
        for k in sorted(set(fresh.boxes) | set(self.boxes)):
            if k not in self.boxes:
                problems.append(f"{k}: in the data but not in the index")
            elif k not in fresh.boxes:
                problems.append(f"{k}: in the index but not in the data")
            elif self.boxes[k] != fresh.boxes[k]:
                problems.append(f"{k}: box changed since the index was built")
        for k, b in self.boxes.items():
            cells = self._cells_of(b, 0.0)
            if cells is None:
                if k not in self._large:
                    problems.append(f"{k}: large box missing from the large list")
            else:
                problems += [f"{k}: not registered in cell {c}" for c in cells if k not in self._cells.get(c, ())]
        return problems


def world_boxes(world, ids: Optional[Iterable[str]] = None, v_axis: Optional[int] = None) -> Dict[str, Box]:
    """Entity id -> (lo, hi) of the union of its finite geometry bounds (3-D), from the canonical geometry records."""
    out: Dict[str, Box] = {}
    for eid in (ids if ids is not None else world.entities):
        e = world.entities.get(eid)
        if e is None:
            continue
        lo = hi = None
        for gid in e.geometry_ids:
            g = world.geometries.get(gid)
            if g is None or g.bounds_min is None or g.bounds_max is None:
                continue
            gl, gh = (g.bounds_min.x, g.bounds_min.y, g.bounds_min.z), (g.bounds_max.x, g.bounds_max.y, g.bounds_max.z)
            if not _finite((gl, gh)):
                continue
            lo = gl if lo is None else tuple(min(a, b) for a, b in zip(lo, gl))
            hi = gh if hi is None else tuple(max(a, b) for a, b in zip(hi, gh))
        if lo is not None and hi is not None:
            out[eid] = (lo, hi)
    return out
