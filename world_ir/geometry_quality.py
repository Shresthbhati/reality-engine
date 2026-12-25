"""Payload-level geometry quality for WorldIR geometries.

`world_ir.validation._check_geometry` only sees a Geometry's declared bounds. A geometry whose artifact is
missing, whose bytes no longer match `data_hash`, whose coordinates are NaN, or whose mesh is degenerate or
in pieces still passes that check. This module opens the artifact (through the ArtifactStore the world was
written with) and MEASURES it. Every number is a real count; nothing is repaired or defaulted, and a payload
that cannot be read is reported as such rather than skipped.

Linear-time (hash-map edge table + union-find): safe for production-sized meshes, unlike the O(n^2)
bbox-pair scan in reconstruction/meshing/validation.py, which this deliberately does not call.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

from world_ir.geometry_data import (
    _MAGIC,
    _MESH_MAGIC,
    MeshData,
    PointCloudData,
    payload_is_observations,
)
from world_ir.schema_v1 import Geometry

Issue = Tuple[str, str, str]  # (severity "error"|"warning", code, message)

# Declared-vs-payload bounds tolerance: absolute + relative to the payload extent. Declared bounds are
# written from the same float64 payload, so a real disagreement is far above this.
_BOUNDS_ABS_TOL = 1e-6
_BOUNDS_REL_TOL = 1e-6


@dataclass(frozen=True)
class GeometryQuality:
    geometry_id: str
    status: str  # ok | no_payload | missing_artifact | hash_mismatch | undecodable | unsupported_payload
    detail: str = ""
    n_vertices: Optional[int] = None
    n_triangles: Optional[int] = None
    non_finite_vertices: int = 0
    degenerate_triangles: int = 0
    duplicate_triangles: int = 0
    unreferenced_vertices: int = 0
    non_manifold_edges: int = 0
    boundary_edges: int = 0
    inconsistent_winding_edges: int = 0
    bad_normals: int = 0
    connected_components: Optional[int] = None
    # 1 - boundary/total edges: the fraction of edges closed by a second face. None for a non-mesh payload;
    # a reconstructed room shell is legitimately < 1.0 -- this reports, it never gates.
    surface_closure: Optional[float] = None
    declared_count_mismatch: bool = False
    bounds_mismatch: bool = False
    units: Optional[str] = None
    frame: Optional[str] = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def assess_mesh(mesh: MeshData, degenerate_area_eps: float = 1e-12) -> dict:
    """Measure one mesh. Returns the GeometryQuality mesh fields as a dict."""
    verts, faces = mesh.vertices, mesh.faces
    finite = [all(math.isfinite(c) for c in v) for v in verts]
    seen_tri: set = set()
    duplicate = degenerate = 0
    edge_dirs: dict = defaultdict(list)  # undirected edge -> list of traversal directions (+1/-1)
    parent = list(range(len(verts)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    referenced: set[int] = set()
    for a, b, c in faces:
        referenced.update((a, b, c))
        key = tuple(sorted((a, b, c)))
        if key in seen_tri:
            duplicate += 1
        seen_tri.add(key)
        if len({a, b, c}) < 3:
            degenerate += 1
        elif finite[a] and finite[b] and finite[c]:
            ux, uy, uz = (verts[b][i] - verts[a][i] for i in range(3))
            vx, vy, vz = (verts[c][i] - verts[a][i] for i in range(3))
            cx, cy, cz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
            if 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz) < degenerate_area_eps:
                degenerate += 1
        for u, v in ((a, b), (b, c), (c, a)):
            edge_dirs[(u, v) if u < v else (v, u)].append(1 if u < v else -1)
        for x, y in ((a, b), (b, c)):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[rx] = ry

    non_manifold = sum(1 for d in edge_dirs.values() if len(d) > 2)
    boundary = sum(1 for d in edge_dirs.values() if len(d) == 1)
    # Two faces sharing an edge must traverse it in opposite directions for a consistent orientation.
    inconsistent = sum(1 for d in edge_dirs.values() if len(d) == 2 and d[0] == d[1])
    bad_normals = 0
    if mesh.normals is not None:
        bad_normals = sum(
            1 for n in mesh.normals
            if not all(math.isfinite(c) for c in n) or math.sqrt(sum(c * c for c in n)) < 1e-9
        )
    return {
        "n_vertices": len(verts),
        "n_triangles": len(faces),
        "non_finite_vertices": finite.count(False),
        "degenerate_triangles": degenerate,
        "duplicate_triangles": duplicate,
        "unreferenced_vertices": len(verts) - len(referenced),
        "non_manifold_edges": non_manifold,
        "boundary_edges": boundary,
        "inconsistent_winding_edges": inconsistent,
        "bad_normals": bad_normals,
        "connected_components": len({find(v) for v in referenced}),
        "surface_closure": (1.0 - boundary / len(edge_dirs)) if edge_dirs else None,
    }


def _payload_bounds(points: Iterable[Tuple[float, float, float]]):
    pts = [p for p in points if all(math.isfinite(c) for c in p)]
    if not pts:
        return None
    xs, ys, zs = zip(*pts)
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def _bounds_disagree(g: Geometry, measured) -> bool:
    if measured is None or g.bounds_min is None or g.bounds_max is None:
        return False
    lo, hi = measured
    declared = ((g.bounds_min.x, g.bounds_min.y, g.bounds_min.z), (g.bounds_max.x, g.bounds_max.y, g.bounds_max.z))
    for i in range(3):
        tol = _BOUNDS_ABS_TOL + _BOUNDS_REL_TOL * max(1.0, abs(hi[i] - lo[i]))
        if abs(declared[0][i] - lo[i]) > tol or abs(declared[1][i] - hi[i]) > tol:
            return True
    return False


def assess_geometry(g: Geometry, store) -> GeometryQuality:
    """Open `g`'s artifact in `store` and measure it. Never raises on a bad payload."""
    if not g.data_uri:
        return GeometryQuality(g.id, "no_payload", "geometry declares bounds only (no data_uri)")
    try:
        data = store.get(g.data_uri)
    except Exception as exc:  # unknown artifact, malformed uri, backend error: all mean "cannot verify"
        return GeometryQuality(g.id, "missing_artifact", f"{type(exc).__name__}: {exc}")
    digest = hashlib.sha256(data).hexdigest()
    expected = g.data_hash or g.data_uri.rsplit("://", 1)[-1]
    if digest != expected:
        return GeometryQuality(g.id, "hash_mismatch", f"payload sha256 {digest[:12]}.. != recorded {expected[:12]}..")
    try:
        if data[:8] == _MESH_MAGIC:
            mesh = MeshData.from_bytes(data)
            m = assess_mesh(mesh)
            measured = _payload_bounds(mesh.vertices)
            mismatch = (
                (g.vertex_count is not None and g.vertex_count != m["n_vertices"])
                or (g.triangle_count is not None and g.triangle_count != m["n_triangles"])
            )
            return GeometryQuality(
                g.id, "ok", declared_count_mismatch=mismatch, bounds_mismatch=_bounds_disagree(g, measured),
                units=mesh.units, frame=mesh.frame, **m,
            )
        if data[:8] == _MAGIC:
            cloud = PointCloudData.from_bytes(data)
            measured = _payload_bounds(cloud.points)
            return GeometryQuality(
                g.id, "ok", n_vertices=len(cloud.points),
                non_finite_vertices=sum(1 for p in cloud.points if not all(math.isfinite(c) for c in p)),
                declared_count_mismatch=g.vertex_count is not None and g.vertex_count != len(cloud.points),
                bounds_mismatch=not payload_is_observations(g) and _bounds_disagree(g, measured),
            )
    except Exception as exc:
        return GeometryQuality(g.id, "undecodable", f"{type(exc).__name__}: {exc}")
    return GeometryQuality(g.id, "unsupported_payload", "hash verified; payload format has no quality reader")


def assess_world_geometry(world, store) -> List[GeometryQuality]:
    return [assess_geometry(world.geometries[gid], store) for gid in sorted(world.geometries)]


def quality_issues(world, store) -> List[Issue]:
    """Map measurements to validation issues. Errors only for facts that make the payload unusable or
    contradict the world's own record; shape defects a reconstruction can legitimately have are warnings."""
    out: List[Issue] = []
    for q in assess_world_geometry(world, store):
        gid = q.geometry_id
        if q.status in ("missing_artifact", "hash_mismatch", "undecodable"):
            out.append(("error", f"geometry_payload_{q.status}", f"geometry {gid}: {q.detail}"))
            continue
        if q.status != "ok":
            continue
        if q.non_finite_vertices:
            out.append(("error", "geometry_payload_non_finite", f"geometry {gid} has {q.non_finite_vertices} non-finite vertices"))
        if q.declared_count_mismatch:
            g = world.geometries[gid]
            out.append(("error", "geometry_payload_count_mismatch",
                        f"geometry {gid} declares {g.vertex_count} vertices/{g.triangle_count} triangles "
                        f"but the payload has {q.n_vertices}/{q.n_triangles}"))
        if q.bounds_mismatch:
            out.append(("error", "geometry_payload_bounds_mismatch", f"geometry {gid} declared bounds do not match its payload"))
        g = world.geometries[gid]
        if q.units is not None and g.units and g.units != q.units:
            out.append(("error", "geometry_payload_units_mismatch",
                        f"geometry {gid} records units {g.units!r} but its payload says {q.units!r}"))
        if q.frame is not None and g.frame and g.frame != q.frame:
            out.append(("error", "geometry_payload_frame_mismatch",
                        f"geometry {gid} records frame {g.frame!r} but its payload says {q.frame!r}"))
        for count, code, what in (
            (q.degenerate_triangles, "geometry_degenerate_triangles", "degenerate triangles"),
            (q.duplicate_triangles, "geometry_duplicate_triangles", "duplicate triangles"),
            (q.non_manifold_edges, "geometry_non_manifold_edges", "non-manifold edges"),
            (q.inconsistent_winding_edges, "geometry_inconsistent_winding", "edges with inconsistent winding"),
            (q.bad_normals, "geometry_bad_normals", "zero/non-finite normals"),
            (q.unreferenced_vertices, "geometry_unreferenced_vertices", "vertices used by no triangle"),
        ):
            if count:
                out.append(("warning", code, f"geometry {gid} has {count} {what}"))
        if q.connected_components is not None and q.connected_components > 1:
            out.append(("warning", "geometry_disconnected_components",
                        f"geometry {gid} mesh is {q.connected_components} disconnected pieces"))
    return out
