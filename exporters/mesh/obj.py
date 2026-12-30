"""Wavefront OBJ and MTL mesh exporter for WorldIR (Task 9.3).

Exports real reconstructed meshes (MeshData) or bounding geometries (BOX/PLANE)
with materials, preserving entity hierarchy and naming.
"""

from __future__ import annotations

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


def export_to_obj(
    world: WorldIR,
    artifact_store: Optional[ArtifactStore] = None,
    mtl_filename: str = "world.mtl",
) -> Tuple[str, str]:
    """Export world to Wavefront (obj_string, mtl_string)."""
    obj_lines = [
        "# Reality Engine Wavefront OBJ Export",
        f"# World: {world.name or world.id} (version {world.version})",
        f"mtllib {mtl_filename}",
        "",
    ]
    mtl_lines = [
        "# Reality Engine Material Library",
        f"# World: {world.name or world.id}",
        "",
    ]

    materials_defined = set()
    current_vert_offset = 1

    for entity_id in sorted(world.entities):
        entity = world.entities[entity_id]
        pos = (entity.transform or {}).get("position") if isinstance(entity.transform, dict) else None
        if not pos:
            continue

        # 1. Check for real MESH
        verts = None
        faces = None
        for gid in entity.geometry_ids:
            g = world.geometries.get(gid)
            if g and g.type is GeometryType.MESH:
                real = _resolve_real_mesh(artifact_store, g)
                if real:
                    verts, faces = real
                    break

        # 2. Fall back to BOX / PLANE bounds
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

        if verts is None or faces is None or not verts or not faces:
            continue

        # Material resolution
        mat_id = getattr(entity, "material_id", None)
        if not mat_id and getattr(entity, "material_ids", None):
            mat_id = entity.material_ids[0]
        if not mat_id and hasattr(entity, "custom_properties") and isinstance(entity.custom_properties, dict):
            mat_id = entity.custom_properties.get("material_id") or entity.custom_properties.get("material")

        mat_name = "default_material"
        color = (0.8, 0.8, 0.8)
        if mat_id and hasattr(world, "materials") and mat_id in world.materials:
            m = world.materials[mat_id]
            mat_name = m.name or m.id
            if m.color_rgb:
                rgb = m.color_rgb
                if any(c > 1.0 for c in rgb):
                    color = (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
                else:
                    color = (float(rgb[0]), float(rgb[1]), float(rgb[2]))
        elif isinstance(entity.custom_properties, dict):
            app = entity.custom_properties.get("appearance")
            if isinstance(app, dict) and "color_rgb" in app:
                rgb = app["color_rgb"]
                if isinstance(rgb, (list, tuple)) and len(rgb) >= 3:
                    mat_name = f"mat_{entity.id}"
                    c_rgb = [float(c) for c in rgb[:3]]
                    if any(c > 1.0 for c in c_rgb):
                        c_rgb = [c / 255.0 for c in c_rgb]
                    color = (c_rgb[0], c_rgb[1], c_rgb[2])

        if mat_name == "default_material":  # no authored material: name it by surface type (same defaults as the glTF export)
            from exporters.gltf.exporter import _SURFACE_DEFAULTS

            kind = getattr(entity.type, "value", None)
            if kind in _SURFACE_DEFAULTS:
                _surface_color = _SURFACE_DEFAULTS[kind][0]
                mat_name = f"surface_{kind}"
                color = (_surface_color[0], _surface_color[1], _surface_color[2])

        if mat_name not in materials_defined:
            materials_defined.add(mat_name)
            mtl_lines.extend([
                f"newmtl {mat_name}",
                f"Ka {color[0]:.4f} {color[1]:.4f} {color[2]:.4f}",
                f"Kd {color[0]:.4f} {color[1]:.4f} {color[2]:.4f}",
                "Ks 0.2000 0.2000 0.2000",
                "Ns 32.0",
                "d 1.0",
                "illum 2",
                "",
            ])

        obj_lines.append(f"o {entity.name or entity.id}")
        obj_lines.append(f"g {entity.type.value if hasattr(entity.type, 'value') else str(entity.type)}")
        obj_lines.append(f"usemtl {mat_name}")

        for v in verts:
            obj_lines.append(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}")

        for f in faces:
            obj_lines.append(f"f {f[0] + current_vert_offset} {f[1] + current_vert_offset} {f[2] + current_vert_offset}")

        current_vert_offset += len(verts)
        obj_lines.append("")

    return "\n".join(obj_lines), "\n".join(mtl_lines)


def export_to_obj_with_report(
    world: WorldIR, artifact_store: Optional[ArtifactStore] = None
) -> Tuple[str, ExportReport]:
    """Export to OBJ text and return structured report."""
    obj_str, _ = export_to_obj(world, artifact_store)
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

        has_geom = False
        for gid in entity.geometry_ids:
            g = world.geometries.get(gid)
            if g and ((g.type is GeometryType.MESH and _resolve_real_mesh(artifact_store, g)) or (g.type in _EXPORTABLE and g.bounds_min and g.bounds_max)):
                has_geom = True
                break

        if has_geom:
            exported.append(entity_id)
        else:
            skipped.append(entity_id)
            reasons.append("no exportable MESH, BOX, or PLANE geometry")

    report = ExportReport(
        format="obj",
        world_id=world.id,
        world_version=world.version,
        entities_exported=tuple(exported),
        entities_skipped=tuple(skipped),
        skip_reasons=tuple(reasons),
        content_hash=content_hash(obj_str.encode("utf-8")),
    )
    return obj_str, report


def _parse_mtl(mtl_text: Optional[str]) -> dict[str, Material]:
    """Parse an MTL material library into ``{name: Material}``.

    Colours are sRGB 0-1. A missing/unreadable MTL yields no materials --
    entities referencing a material that was never defined are still
    exported (import side names them), never silently dropped.
    """
    materials: dict[str, Material] = {}
    if not mtl_text:
        return materials
    current: Optional[Material] = None
    for raw in mtl_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if not parts:
            continue
        key = parts[0]
        if key == "newmtl":
            name = parts[1] if len(parts) > 1 else ""
            current = Material(id=name or f"mat-{uuid.uuid4().hex[:8]}", name=name, provenance=Provenance.OBSERVED)
            materials[name] = current
        elif key == "Kd" and current is not None and len(parts) >= 4:
            try:
                current.color_rgb = (float(parts[1]), float(parts[2]), float(parts[3]))
            except ValueError:
                pass  # keep the default grey; a bad Kd is not a reason to drop the material
    return materials


def _obj_face_index(token: str) -> Optional[int]:
    """OBJ face vertex reference (1-based), supporting v, v/vt, v//vn, v/vt/vn."""
    v = token.split("/")[0]
    try:
        return int(v) - 1
    except ValueError:
        return None


def _triangulate(indices: List[int]) -> List[Tuple[int, int, int]]:
    """Fan-triangulate a polygon face into triangles."""
    return [(indices[0], indices[i], indices[i + 1]) for i in range(1, len(indices) - 1)]


def import_obj_to_world(
    obj_text: str,
    mtl_text: Optional[str] = None,
    *,
    world_id: str = "imported-obj",
    artifact_store: Optional[ArtifactStore] = None,
) -> WorldIR:
    """Import a Wavefront OBJ (+ optional MTL) into a WorldIR.

    Parses ``v`` vertices and ``f`` faces, fan-triangulates polygons, groups
    geometry by object/``usemtl`` material, and writes one Entity per
    (object, material) bucket with GeometryType.MESH geometry. The real
    vertex/index payload is stored in ``artifact_store`` (when given) and
    referenced via Geometry.data_uri/data_hash; without a store the geometry
    carries bounds + counts only (a valid, bounds-based WorldIR statement).

    Nothing is invented: entities without vertices or faces are skipped
    with an explicit reason recorded on the returned world's metadata
    (``import_skipped``). Coordinates are taken verbatim from the file
    (WorldIR metres); the OBJ format states no length unit, so the file
    itself carries no unit declaration -- see exporters/report.py
    FORMAT_FIDELITY row "obj".
    """
    world = WorldIR(id=world_id)
    for mat in _parse_mtl(mtl_text).values():
        world.materials[mat.id] = mat

    all_verts: List[Tuple[float, float, float]] = []
    buckets: dict[Tuple[str, Optional[str]], List[Tuple[int, int, int]]] = {}
    current_obj: Optional[str] = None
    current_mat: Optional[str] = None
    skipped: List[Tuple[str, str]] = []

    def key() -> Tuple[str, Optional[str]]:
        return (current_obj or "object", current_mat)

    for raw in obj_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if not parts:
            continue
        token = parts[0]
        if token == "v" and len(parts) >= 4:
            try:
                all_verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            except ValueError:
                continue
        elif token == "o":
            current_obj = parts[1] if len(parts) > 1 else current_obj
        elif token == "usemtl":
            current_mat = parts[1] if len(parts) > 1 else None
        elif token == "f" and len(parts) >= 4:
            refs: List[int] = []
            for tok in parts[1:]:
                ref = _obj_face_index(tok)
                if ref is not None:
                    refs.append(ref)
            if len(refs) >= 3:
                buckets.setdefault(key(), []).extend(_triangulate(refs))

    for (obj_name, mat_name), faces in buckets.items():
        used = sorted({i for f in faces for i in f})
        if not used:
            skipped.append((obj_name or "object", "face references no vertices"))
            continue
        remap = {g: n for n, g in enumerate(used)}
        verts = [all_verts[g] for g in used]
        lfaces = [tuple(remap[i] for i in f) for f in faces]

        xs = [v[0] for v in verts]
        ys = [v[1] for v in verts]
        zs = [v[2] for v in verts]
        bounds_min = Vector3(min(xs), min(ys), min(zs))
        bounds_max = Vector3(max(xs), max(ys), max(zs))

        data_uri = data_hash = ""
        if artifact_store is not None:
            mesh = MeshData.from_arrays(verts, lfaces)
            data_uri, data_hash = artifact_store.put(mesh.to_bytes())

        geom_id = f"geom-{obj_name}"
        world.geometries[geom_id] = Geometry(
            id=geom_id,
            type=GeometryType.MESH,
            vertex_count=len(verts),
            triangle_count=len(lfaces),
            bounds_min=bounds_min,
            bounds_max=bounds_max,
            data_uri=data_uri,
            data_hash=data_hash,
            provenance=Provenance.OBSERVED,
        )

        mat_id: Optional[str] = None
        if mat_name:
            match = next((m for m in world.materials.values() if m.name == mat_name), None)
            if match is not None:
                mat_id = match.id

        ent = Entity(
            id=obj_name or "object",
            name=obj_name or "object",
            type=EntityType.STRUCTURE,
            geometry_ids=[geom_id],
            material_ids=[mat_id] if mat_id else [],
            provenance=Provenance.OBSERVED,
            custom_properties={"source_format": "obj", "material_name": mat_name or ""},
        )
        ent.transform = {
            "position": {
                "x": (bounds_min.x + bounds_max.x) / 2.0,
                "y": (bounds_min.y + bounds_max.y) / 2.0,
                "z": (bounds_min.z + bounds_max.z) / 2.0,
            }
        }
        world.entities[obj_name or "object"] = ent

    if skipped:
        world.metadata = dict(world.metadata or {})
        world.metadata["import_skipped"] = {eid: reason for eid, reason in skipped}

    return world
