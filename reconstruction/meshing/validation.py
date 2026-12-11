"""Mesh quality validation (P6-03): honest measurement, not a pass/fail gate.

`MeshData` existing (mesh.py) is not the same claim as the mesh being
GOOD -- degenerate triangles, non-manifold edges, bad normals, holes,
disconnected junk, and self-intersections all produce a structurally
valid `MeshData` that is still garbage for downstream use. This module
computes real counts for each of those checks and returns them in a
frozen `MeshQualityReport`. It never collapses them into a boolean --
callers decide what counts matter for their use case.

Explicitly OUT OF SCOPE (see task ledger P6-03):
  - Mesh REPAIR (removing degenerate triangles, closing holes, etc.) --
    this module only measures.
  - Exact/robust self-intersection testing (e.g. Moller-Trumbore over
    all triangle pairs, or a BVH-accelerated exact test). We do a
    scoped-down, documented approximation: bounding-box overlap between
    non-adjacent triangles, which is a cheap necessary-but-not-sufficient
    proxy (flags candidate overlapping regions, will have false
    positives, will miss thin/edge-case exact intersections). Good
    enough to catch gross overlap (e.g. two blobs pushed into each
    other); not a substitute for a real intersection test.
  - Scale INFERENCE. The bad-scale check only runs when the caller
    DECLARES an expected extent (e.g. the surveyed room size); the module
    never guesses what the mesh "should" measure. The check compares the
    measured per-axis extent against the expectation and reports the
    per-axis ratios measured/expected plus whether they fit inside the
    declared multiplicative tolerance (recorded in the report so any
    verdict is reproducible, same discipline as `degenerate_area_eps`).
    A ratio far from 1.0 is the signature of a real failure mode: a
    mm-vs-m unit mixup (ratio ~1000) or a half-scale reconstruction
    (ratio ~0.5). It never silently converts units -- the expectation is
    interpreted in the mesh's declared `units`.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .mesh import MeshData, Vert

_Edge = Tuple[int, int]


def _edge_key(a: int, b: int) -> _Edge:
    return (a, b) if a < b else (b, a)


def _sub(u: Vert, v: Vert) -> Vert:
    return (u[0] - v[0], u[1] - v[1], u[2] - v[2])


def _cross(u: Vert, v: Vert) -> Vert:
    return (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )


def _norm(u: Vert) -> float:
    return (u[0] ** 2 + u[1] ** 2 + u[2] ** 2) ** 0.5


@dataclass(frozen=True)
class MeshQualityReport:
    """Measured facts about a mesh's structural quality. Every field is a
    real count/list, never a fabricated pass/fail. `degenerate_area_eps`
    records the threshold actually used, so a report is reproducible."""

    n_triangles: int
    n_vertices: int
    degenerate_area_eps: float
    degenerate_triangle_indices: Tuple[int, ...]
    non_manifold_edges: Tuple[_Edge, ...]
    boundary_edges: Tuple[_Edge, ...]
    bad_normal_vertex_indices: Tuple[int, ...]
    n_connected_components: int
    candidate_self_intersection_pairs: Tuple[Tuple[int, int], ...]
    extent_m: Tuple[float, float, float]
    #: True when the pair list hit the enumeration cap: the list is a SAMPLE of the candidates, not all of them.
    #: The scan stops at the cap instead of running for hours on a production-sized mesh (measured: 1,463,773
    #: triangles = ~1.07e12 pairs, which never finished in the previous O(n^2) scan).
    self_intersection_pairs_truncated: bool = False
    #: The cap that was actually used (None = no cap requested, the old unbounded behaviour).
    self_intersection_pairs_cap: int | None = None
    # -- bad-scale check (only populated when the caller declares an
    #    expected extent; None = no expectation given, never guessed):
    expected_extent_m: Optional[Tuple[float, float, float]] = None
    scale_ratio_per_axis: Optional[Tuple[float, float, float]] = None
    scale_tolerance: Optional[float] = None  # multiplicative factor actually used
    scale_within_tolerance: Optional[bool] = None

    @property
    def n_degenerate_triangles(self) -> int:
        return len(self.degenerate_triangle_indices)

    @property
    def n_non_manifold_edges(self) -> int:
        return len(self.non_manifold_edges)

    @property
    def n_boundary_edges(self) -> int:
        return len(self.boundary_edges)

    @property
    def n_bad_normals(self) -> int:
        return len(self.bad_normal_vertex_indices)

    @property
    def has_holes(self) -> bool:
        return self.n_boundary_edges > 0

    def to_dict(self) -> dict:
        return {
            "n_triangles": self.n_triangles,
            "n_vertices": self.n_vertices,
            "degenerate_area_eps": self.degenerate_area_eps,
            "n_degenerate_triangles": self.n_degenerate_triangles,
            "degenerate_triangle_indices": list(self.degenerate_triangle_indices),
            "n_non_manifold_edges": self.n_non_manifold_edges,
            "non_manifold_edges": [list(e) for e in self.non_manifold_edges],
            "n_boundary_edges": self.n_boundary_edges,
            "boundary_edges": [list(e) for e in self.boundary_edges],
            "has_holes": self.has_holes,
            "n_bad_normals": self.n_bad_normals,
            "bad_normal_vertex_indices": list(self.bad_normal_vertex_indices),
            "n_connected_components": self.n_connected_components,
            "n_candidate_self_intersection_pairs": len(self.candidate_self_intersection_pairs),
            "candidate_self_intersection_pairs": [
                list(p) for p in self.candidate_self_intersection_pairs
            ],
            "self_intersection_pairs_truncated": self.self_intersection_pairs_truncated,
            "self_intersection_pairs_cap": self.self_intersection_pairs_cap,
            "extent_m": list(self.extent_m),
            "expected_extent_m": (
                list(self.expected_extent_m) if self.expected_extent_m else None
            ),
            "scale_ratio_per_axis": (
                list(self.scale_ratio_per_axis) if self.scale_ratio_per_axis else None
            ),
            "scale_tolerance": self.scale_tolerance,
            "scale_within_tolerance": self.scale_within_tolerance,
        }


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def _candidate_pairs(
    verts, faces, max_pairs: int | None = 20000
) -> tuple[list[tuple[int, int]], bool]:
    """Bounding-box-overlap candidates between non-adjacent triangles, without the O(n^2) scan.

    A uniform grid over the triangle bounding boxes replaces the all-pairs loop: two boxes can only overlap when
    they share a grid cell, so testing pairs inside each cell is EXACT for the AABB test this module defines (no
    candidate is missed). A triangle too large for the grid (it would sit in more than ``_MAX_CELLS_PER_TRIANGLE``
    cells) is tested against every triangle instead -- correct, and rare on real surface meshes.

    ``max_pairs`` bounds the enumeration. On a production mesh the candidate list itself can be enormous (adjacent
    surface patches overlap in their boxes), and storing or printing it is worthless; the caller gets a flagged
    sample instead. Returns ``(pairs, truncated)``.
    """
    n_tri = len(faces)
    if n_tri < 2:
        return [], False
    boxes: List[Tuple[Vert, Vert]] = []
    for a, b, c in faces:
        xs = (verts[a][0], verts[b][0], verts[c][0])
        ys = (verts[a][1], verts[b][1], verts[c][1])
        zs = (verts[a][2], verts[b][2], verts[c][2])
        boxes.append(((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))))

    spans = [max(hi[k] - lo[k] for k in range(3)) for lo, hi in boxes]
    nonzero = sorted(s for s in spans if s > 0.0)
    cell = nonzero[len(nonzero) // 2] if nonzero else 1.0   # median box size: surface meshes are locally uniform

    def _cells(lo, hi):
        i0 = [int(lo[k] // cell) for k in range(3)]
        i1 = [int(hi[k] // cell) for k in range(3)]
        return i0, i1

    grid: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
    oversized: List[int] = []
    for i, (lo, hi) in enumerate(boxes):
        i0, i1 = _cells(lo, hi)
        nx, ny, nz = i1[0] - i0[0] + 1, i1[1] - i0[1] + 1, i1[2] - i0[2] + 1
        if nx * ny * nz > _MAX_CELLS_PER_TRIANGLE:
            oversized.append(i)
            continue
        for x in range(i0[0], i1[0] + 1):
            for y in range(i0[1], i1[1] + 1):
                for z in range(i0[2], i1[2] + 1):
                    grid[(x, y, z)].append(i)

    seen: set = set()
    pairs: List[Tuple[int, int]] = []
    truncated = False

    def _test(i: int, j: int) -> bool:
        """Record the pair; True when the cap was reached."""
        nonlocal truncated
        if i > j:
            i, j = j, i
        if (i, j) in seen or set(faces[i]) & set(faces[j]):
            return False
        (lo1, hi1), (lo2, hi2) = boxes[i], boxes[j]
        if not all(lo1[k] <= hi2[k] and lo2[k] <= hi1[k] for k in range(3)):
            return False
        seen.add((i, j))
        pairs.append((i, j))
        if max_pairs is not None and len(pairs) >= max_pairs:
            truncated = True
            return True
        return False

    for bucket in grid.values():
        for a in range(len(bucket)):
            for b in range(a + 1, len(bucket)):
                if _test(bucket[a], bucket[b]):
                    return sorted(pairs), True
    for i in oversized:
        for j in range(n_tri):
            if _test(i, j):
                return sorted(pairs), True
    return sorted(pairs), truncated


#: A triangle whose box spans more grid cells than this is tested against every triangle instead (rare).
_MAX_CELLS_PER_TRIANGLE = 4096


def validate_mesh(
    mesh: MeshData,
    degenerate_area_eps: float = 1e-12,
    expected_extent_m: Optional[Tuple[float, float, float]] = None,
    scale_tolerance: float = 1.10,
    max_self_intersection_pairs: int | None = 20000,
) -> MeshQualityReport:
    """Compute a `MeshQualityReport` for `mesh`.

    `degenerate_area_eps` is the minimum triangle area (in mesh units^2)
    below which a triangle is counted degenerate; the default is a
    near-zero floor (catches coincident/collinear vertices, not "small
    but real" triangles).

    When `expected_extent_m` is declared (per-axis, in the mesh's units),
    the bad-scale check measures the per-axis ratio measured/expected and
    reports whether every axis fits within the multiplicative
    `scale_tolerance` (default 1.10, i.e. ±10%). Without a declared
    expectation the check is honestly absent (all scale fields None) --
    scale is never inferred or invented here.
    """
    verts = mesh.vertices
    faces = mesh.faces
    n_tri = len(faces)
    n_vert = len(verts)

    # -- degenerate triangles (zero/near-zero area) -------------------------
    degenerate: List[int] = []
    tri_normals: List[Vert] = []  # face normal, unnormalized cross product
    for fi, (a, b, c) in enumerate(faces):
        e1 = _sub(verts[b], verts[a])
        e2 = _sub(verts[c], verts[a])
        cr = _cross(e1, e2)
        area = _norm(cr) * 0.5
        tri_normals.append(cr)
        if area < degenerate_area_eps:
            degenerate.append(fi)

    # -- edge -> triangle count (non-manifold / boundary) --------------------
    edge_faces: Dict[_Edge, List[int]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(faces):
        for u, v in ((a, b), (b, c), (c, a)):
            edge_faces[_edge_key(u, v)].append(fi)

    non_manifold = tuple(sorted(e for e, fs in edge_faces.items() if len(fs) > 2))
    boundary = tuple(sorted(e for e, fs in edge_faces.items() if len(fs) == 1))

    # -- bad/missing normals --------------------------------------------------
    bad_normals: List[int] = []
    if mesh.normals is not None:
        for vi, n in enumerate(mesh.normals):
            length = _norm(n)
            if not (length == length) or length < 1e-9:  # NaN check + near-zero
                bad_normals.append(vi)

    # -- connected components (triangle adjacency via shared vertices) -------
    uf = _UnionFind(n_vert)
    for a, b, c in faces:
        uf.union(a, b)
        uf.union(b, c)
    touched_verts = {v for tri in faces for v in tri}
    n_components = len({uf.find(v) for v in touched_verts}) if touched_verts else 0

    # -- candidate self-intersections: AABB overlap of non-adjacent tris -----
    # Grid broadphase (see _candidate_pairs): the previous all-pairs scan could not finish on a production mesh.
    candidates, truncated = _candidate_pairs(verts, faces, max_self_intersection_pairs)

    (mnx, mny, mnz), (mxx, mxy, mxz) = mesh.bounds() if verts else ((0.0,) * 3, (0.0,) * 3)
    extent = (mxx - mnx, mxy - mny, mxz - mnz)

    # -- bad-scale check (declared expectation only; never inferred) --------
    expected_extent: Optional[Tuple[float, float, float]] = None
    ratios: Optional[Tuple[float, float, float]] = None
    tol_used: Optional[float] = None
    within: Optional[bool] = None
    if expected_extent_m is not None:
        if len(expected_extent_m) != 3:
            raise ValueError(
                f"expected_extent_m must be a 3-tuple, got {expected_extent_m!r}"
            )
        if scale_tolerance <= 0:
            raise ValueError(f"scale_tolerance must be > 0, got {scale_tolerance}")
        expected_extent = tuple(float(v) for v in expected_extent_m)
        for axis, (meas, exp) in enumerate(zip(extent, expected_extent)):
            if exp <= 0:
                raise ValueError(
                    f"expected_extent_m[{axis}] must be > 0, got {exp}"
                )
        ratios = tuple(m / e for m, e in zip(extent, expected_extent))
        tol_used = float(scale_tolerance)
        within = all(1.0 / tol_used <= r <= tol_used for r in ratios)

    return MeshQualityReport(
        n_triangles=n_tri,
        n_vertices=n_vert,
        degenerate_area_eps=degenerate_area_eps,
        degenerate_triangle_indices=tuple(degenerate),
        non_manifold_edges=non_manifold,
        boundary_edges=boundary,
        bad_normal_vertex_indices=tuple(bad_normals),
        n_connected_components=n_components,
        candidate_self_intersection_pairs=tuple(candidates),
        extent_m=extent,
        self_intersection_pairs_truncated=truncated,
        self_intersection_pairs_cap=max_self_intersection_pairs,
        expected_extent_m=expected_extent,
        scale_ratio_per_axis=ratios,
        scale_tolerance=tol_used,
        scale_within_tolerance=within,
    )
