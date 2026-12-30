"""Polygon File Format (PLY) mesh exporter for WorldIR (Task 9.3).

Exports vertices, faces, and vertex colors in binary or ASCII PLY format.
"""

from __future__ import annotations

import struct
import uuid
from typing import List, Optional, Tuple

from exporters.boxes import _EXPORTABLE, MIN_DIMENSION_M
from exporters.report import ExportReport, content_hash
from world_ir.artifact_store import ArtifactNotFoundError, ArtifactStore
from world_ir.geometry_data import MeshData
from world_ir.schema_v1 import (
    Entity,
    EntityType,
    Geometry,
    GeometryType,
    Material,
    Provenance,
    Vector3,
)
from world_ir.world_v1 import WorldIR

_CUBE_FACES = (
    (0, 2, 1), (0, 3, 2),  # bottom (-Z)
    (4, 5, 6), (4, 6, 7),  # top (+Z)
    (0, 1, 5), (0, 5, 4),  # front (-Y)
    (2, 3, 7), (2, 7, 6),  # back (+Y)
    (0, 4, 7), (0, 7, 3),  # left (-X)
    (1, 2, 6), (1, 6, 5),  # right (+X)
)


def _box_vertices(bmin: Tuple[float, float, float], bmax: Tuple[float, float, float]) -> List[Tuple[float, float, float]]:
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    return [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]


def _resolve_real_mesh(artifact_store: Optional[ArtifactStore], geometry) -> Optional[Tuple[list, list]]:
    if artifact_store is None or not getattr(geometry, "data_uri", None):
        return None
    if getattr(geometry, "type", None) is not GeometryType.MESH:
        return None
    try:
        payload = artifact_store.get(geometry.data_uri)
    except ArtifactNotFoundError:
        return None
    from world_ir.geometry_data import MeshData
    try:
        mesh = MeshData.from_bytes(payload)
        return list(mesh.vertices), list(mesh.faces)
    except Exception:
        return None


def export_to_ply(
    world: WorldIR,
    artifact_store: Optional[ArtifactStore] = None,
    binary: bool = True,
) -> bytes:
    """Export world to PLY format (binary or ASCII)."""
    all_vertices: List[Tuple[float, float, float]] = []
    all_colors: List[Tuple[int, int, int]] = []
    all_faces: List[Tuple[int, int, int]] = []

    for entity_id in sorted(world.entities):
        entity = world.entities[entity_id]
        pos = (entity.transform or {}).get("position") if isinstance(entity.transform, dict) else None
        if not pos:
            continue

        # 1. Resolve mesh
        verts = None
        faces = None
        for gid in entity.geometry_ids:
            g = world.geometries.get(gid)
            if g and g.type is GeometryType.MESH:
                real = _resolve_real_mesh(artifact_store, g)
                if real:
                    verts, faces = real
                    break

        # 2. Fall back to bounds
        if verts is None or faces is None:
            geom = next((world.geometries[gid] for gid in entity.geometry_ids
                         if gid in world.geometries and world.geometries[gid].type in _EXPORTABLE), None)
            if geom and geom.bounds_min is not None and geom.bounds_max is not None:
                bmin = (
                    geom.bounds_min.x,
                    geom.bounds_min.y,
                    geom.bounds_min.z,
                )
                bmax = (
                    max(geom.bounds_min.x + MIN_DIMENSION_M, geom.bounds_max.x),
                    max(geom.bounds_min.y + MIN_DIMENSION_M, geom.bounds_max.y),
                    max(geom.bounds_min.z + MIN_DIMENSION_M, geom.bounds_max.z),
                )
                verts = _box_vertices(bmin, bmax)
                faces = list(_CUBE_FACES)

        if not verts or not faces:
            continue

        # Color
        color = (200, 200, 200)
        mat_id = getattr(entity, "material_id", None)
        if not mat_id and getattr(entity, "material_ids", None):
            mat_id = entity.material_ids[0]
        if not mat_id and hasattr(entity, "custom_properties") and isinstance(entity.custom_properties, dict):
            mat_id = entity.custom_properties.get("material_id") or entity.custom_properties.get("material")

        if mat_id and hasattr(world, "materials") and mat_id in world.materials:
            m = world.materials[mat_id]
            if m.color_rgb:
                rgb = m.color_rgb
                if all(c <= 1.0 for c in rgb):
                    color = (int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255))
                else:
                    color = (int(rgb[0]), int(rgb[1]), int(rgb[2]))
        elif isinstance(entity.custom_properties, dict):
            app = entity.custom_properties.get("appearance")
            if isinstance(app, dict) and "color_rgb" in app:
                rgb = app["color_rgb"]
                if isinstance(rgb, (list, tuple)) and len(rgb) >= 3:
                    if all(c <= 1.0 for c in rgb[:3]):
                        color = (int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255))
                    else:
                        color = (int(rgb[0]), int(rgb[1]), int(rgb[2]))

        base_idx = len(all_vertices)
        all_vertices.extend(verts)
        all_colors.extend([color] * len(verts))
        for f in faces:
            all_faces.append((f[0] + base_idx, f[1] + base_idx, f[2] + base_idx))

    if binary:
        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"comment Reality Engine World {world.id}\n"
            f"element vertex {len(all_vertices)}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            f"element face {len(all_faces)}\n"
            "property list uchar int vertex_indices\n"
            "end_header\n"
        ).encode("ascii")

        body_parts = []
        for v, c in zip(all_vertices, all_colors):
            body_parts.append(struct.pack("<fffBBB", v[0], v[1], v[2], c[0], c[1], c[2]))
        for f in all_faces:
            body_parts.append(struct.pack("<Biii", 3, f[0], f[1], f[2]))

        return header + b"".join(body_parts)
    else:
        header_text: str = (
            "ply\n"
            "format ascii 1.0\n"
            f"comment Reality Engine World {world.id}\n"
            f"element vertex {len(all_vertices)}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            f"element face {len(all_faces)}\n"
            "property list uchar int vertex_indices\n"
            "end_header\n"
        )
        lines = [header_text]
        for v, c in zip(all_vertices, all_colors):
            lines.append(f"{v[0]:.4f} {v[1]:.4f} {v[2]:.4f} {c[0]} {c[1]} {c[2]}\n")
        for f in all_faces:
            lines.append(f"3 {f[0]} {f[1]} {f[2]}\n")
        return "".join(lines).encode("utf-8")


def export_to_ply_with_report(
    world: WorldIR, artifact_store: Optional[ArtifactStore] = None
) -> Tuple[bytes, ExportReport]:
    """Export to PLY bytes and return structured report."""
    ply_bytes = export_to_ply(world, artifact_store, binary=True)
    exported = []
    skipped = []
    reasons = []

    for entity_id in sorted(world.entities):
        entity = world.entities[entity_id]
        pos = (entity.transform or {}).get("position") if isinstance(entity.transform, dict) else None
        if not pos:
            skipped.append(entity_id)
            reasons.append("no transform position")
            continue

        has_geom = any(world.geometries.get(gid) and (
            (world.geometries[gid].type is GeometryType.MESH
                and _resolve_real_mesh(artifact_store, world.geometries[gid])) or (
                world.geometries[gid].type in _EXPORTABLE and
                world.geometries[gid].bounds_min and
                world.geometries[gid].bounds_max
            )
        ) for gid in entity.geometry_ids)

        if has_geom:
            exported.append(entity_id)
        else:
            skipped.append(entity_id)
            reasons.append("no exportable MESH, BOX, or PLANE geometry")

    report = ExportReport(
        format="ply",
        world_id=world.id,
        world_version=world.version,
        entities_exported=tuple(exported),
        entities_skipped=tuple(skipped),
        skip_reasons=tuple(reasons),
        content_hash=content_hash(ply_bytes),
    )
    return ply_bytes, report


_PLY_SCALAR = {
    "char": ("b", 1), "uchar": ("B", 1), "int8": ("b", 1), "uint8": ("B", 1),
    "short": ("h", 2), "ushort": ("H", 2), "int16": ("h", 2), "uint16": ("H", 2),
    "int": ("i", 4), "uint": ("I", 4), "int32": ("i", 4), "uint32": ("I", 4),
    "float": ("f", 4), "double": ("d", 8), "float32": ("f", 4), "float64": ("d", 8),
}


def _parse_ply_header(text_lines: List[str]) -> Tuple[str, List[dict]]:
    """Parse PLY header lines (everything after the leading ``ply``) into
    ``(format, elements)`` where each element is
    ``{name, count, props: [(kind, ...), ...]}``."""
    fmt: Optional[str] = None
    elements: List[dict] = []
    current: Optional[dict] = None
    for raw in text_lines:
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        key = parts[0]
        if key == "format":
            if len(parts) < 3:
                raise ValueError("malformed PLY format line")
            fmt = parts[1]
        elif key == "element":
            if len(parts) < 3:
                raise ValueError("malformed PLY element line")
            current = {"name": parts[1], "count": int(parts[2]), "props": []}
            elements.append(current)
        elif key == "property" and current is not None:
            if parts[1] == "list":
                if len(parts) < 5:
                    raise ValueError("malformed PLY list property")
                current["props"].append(("list", parts[2], parts[3], parts[4]))
            else:
                if len(parts) < 3:
                    raise ValueError("malformed PLY scalar property")
                current["props"].append(("scalar", parts[1], parts[2]))
        elif key == "end_header":
            break
    if fmt not in ("ascii", "binary_little_endian"):
        raise ValueError(f"unsupported PLY format: {fmt!r}")
    return fmt, elements


def _scalar_fmt(typ: str) -> Tuple[str, int]:
    if typ not in _PLY_SCALAR:
        raise ValueError(f"unsupported PLY scalar type: {typ!r}")
    return _PLY_SCALAR[typ]


def _read_ply_ascii(body_lines: List[str], elements: List[dict]) -> Tuple[List[Tuple[float, float, float]], List[Tuple[int, ...]], List[Optional[Tuple[int, int, int]]]]:
    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, ...]] = []
    colors: List[Optional[Tuple[int, int, int]]] = []
    idx = 0
    for el in elements:
        name = el["name"]
        count = el["count"]
        props = el["props"]
        if name == "vertex":
            pnames = [p[2] for p in props if p[0] == "scalar"]
            for _ in range(count):
                toks = body_lines[idx].split()
                idx += 1
                pos = {pnames[i]: float(toks[i]) for i in range(len(pnames)) if i < len(toks)}
                verts.append((pos["x"], pos["y"], pos["z"]))
                if all(c in pos for c in ("red", "green", "blue")):
                    colors.append((int(pos["red"]), int(pos["green"]), int(pos["blue"])))
                else:
                    colors.append(None)
        elif name == "face":
            # property list <count_type> <item_type> vertex_indices
            for _ in range(count):
                toks = body_lines[idx].split()
                idx += 1
                n = int(toks[0])
                faces.append(tuple(int(toks[1 + i]) for i in range(n)))
    return verts, faces, colors


def _read_ply_binary(body: bytes, elements: List[dict]) -> Tuple[List[Tuple[float, float, float]], List[Tuple[int, ...]], List[Optional[Tuple[int, int, int]]]]:
    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, ...]] = []
    colors: List[Optional[Tuple[int, int, int]]] = []
    offset = 0
    for el in elements:
        name = el["name"]
        count = el["count"]
        props = el["props"]
        if name == "vertex":
            scalar = [p for p in props if p[0] == "scalar"]
            fmt_chars = "".join(_scalar_fmt(p[1])[0] for p in scalar)
            sizes = [_scalar_fmt(p[1])[1] for p in scalar]
            pnames = [p[2] for p in scalar]
            struct_fmt = "<" + fmt_chars
            struct_size = sum(sizes)
            for _ in range(count):
                vals = struct.unpack_from(struct_fmt, body, offset)
                offset += struct_size
                pos = dict(zip(pnames, vals))
                verts.append((pos["x"], pos["y"], pos["z"]))
                if all(c in pos for c in ("red", "green", "blue")):
                    colors.append((int(pos["red"]), int(pos["green"]), int(pos["blue"])))
                else:
                    colors.append(None)
        elif name == "face":
            list_props = [p for p in props if p[0] == "list"]
            for _ in range(count):
                if not list_props:
                    break
                _, count_t, item_t, _ = list_props[0]
                _, csize = _scalar_fmt(count_t)
                _, isize = _scalar_fmt(item_t)
                n = struct.unpack_from("<" + _scalar_fmt(count_t)[0], body, offset)[0]
                offset += csize
                face = struct.unpack_from("<" + _scalar_fmt(item_t)[0] * n, body, offset)
                offset += isize * n
                faces.append(face)
    return verts, faces, colors


def import_ply_to_world(
    data: bytes,
    *,
    world_id: str = "imported-ply",
    artifact_store: Optional[ArtifactStore] = None,
) -> WorldIR:
    """Import an ASCII or binary PLY file into a WorldIR.

    Reads the PLY header to determine format and element layout, then the
    vertex (x, y, z, optional red/green/blue) and face (vertex_indices)
    elements. Produces one Entity with GeometryType.MESH geometry whose real
    vertex/index payload is stored in ``artifact_store`` (when given) and
    referenced via Geometry.data_uri/data_hash; without a store the geometry
    carries bounds + counts only. Coordinates are taken verbatim (WorldIR
    metres); PLY states no length unit, so the file carries no unit
    declaration -- see exporters/report.py FORMAT_FIDELITY row "ply".

    A file with no vertex or face element is rejected explicitly rather
    than producing an empty world.
    """
    world = WorldIR(id=world_id)

    marker = b"end_header"
    pos = data.find(marker)
    if pos < 0:
        raise ValueError("not a PLY file: missing 'end_header' header terminator")
    header_end = pos + len(marker)
    # consume the newline(s) terminating the header line
    while header_end < len(data) and data[header_end:header_end + 1] in (b"\n", b"\r"):
        header_end += 1
    header_text = data[:pos].decode("ascii", errors="replace")
    body = data[header_end:]

    header_lines = [line for line in header_text.splitlines() if line.strip()]
    if not header_lines or header_lines[0].strip() != "ply":
        raise ValueError("not a PLY file: missing 'ply' magic")

    fmt, elements = _parse_ply_header(header_lines)

    if fmt == "ascii":
        body_lines = body.decode("ascii", errors="replace").splitlines()
        verts, faces, colors = _read_ply_ascii(body_lines, elements)
    else:
        verts, faces, colors = _read_ply_binary(body, elements)

    if not verts:
        raise ValueError("PLY file has no vertex element -- nothing to import")

    xs = [v[0] for v in verts]
    ys = [v[1] for v in verts]
    zs = [v[2] for v in verts]
    bounds_min = Vector3(min(xs), min(ys), min(zs))
    bounds_max = Vector3(max(xs), max(ys), max(zs))

    # Vertex colours: PLY stores per-vertex colour; WorldIR's Material is a
    # single colour per entity. When every vertex shares one colour we can
    # round-trip it as a material; otherwise we record the loss explicitly.
    colour = None
    if colors and all(c is not None for c in colors):
        first = colors[0]
        assert first is not None  # narrowed by the all(...) check above
        if all(c == first for c in colors):
            colour = tuple(c / 255.0 for c in first)

    mat_id: Optional[str] = None
    if colour is not None:
        mat = Material(id=f"mat-{uuid.uuid4().hex[:8]}", name="ply_vertex_colour", color_rgb=colour, provenance=Provenance.OBSERVED)
        world.materials[mat.id] = mat
        mat_id = mat.id

    data_uri = data_hash = ""
    if artifact_store is not None:
        lfaces = [tuple(f) for f in faces]
        mesh = MeshData.from_arrays(verts, lfaces)
        data_uri, data_hash = artifact_store.put(mesh.to_bytes())

    geom_id = "geom-ply"
    world.geometries[geom_id] = Geometry(
        id=geom_id,
        type=GeometryType.MESH,
        vertex_count=len(verts),
        triangle_count=len(faces),
        bounds_min=bounds_min,
        bounds_max=bounds_max,
        data_uri=data_uri,
        data_hash=data_hash,
        provenance=Provenance.OBSERVED,
    )

    ent = Entity(
        id="ply-mesh",
        name="ply-mesh",
        type=EntityType.STRUCTURE,
        geometry_ids=[geom_id],
        material_ids=[mat_id] if mat_id else [],
        provenance=Provenance.OBSERVED,
        custom_properties={
            "source_format": "ply",
            "ply_format": fmt,
            "vertex_colour_uniform": colour is not None,
        },
    )
    ent.transform = {
        "position": {
            "x": (bounds_min.x + bounds_max.x) / 2.0,
            "y": (bounds_min.y + bounds_max.y) / 2.0,
            "z": (bounds_min.z + bounds_max.z) / 2.0,
        }
    }
    world.entities["ply-mesh"] = ent

    return world
