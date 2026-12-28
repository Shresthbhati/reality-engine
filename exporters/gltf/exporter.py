"""Minimal glTF 2.0 exporter for WorldIR.

Scope (deliberately narrow — see docs/REALITY_ENGINE_AUDIT.md item 34):
  Exports one glTF node + unit-cube mesh primitive for every WorldIR Entity
  that has BOTH a transform with a position AND at least one Geometry of
  type BOX or PLANE (PLANE added 2026-09-13: evidence/promote_planes.py
  always sets bounds_min/bounds_max from real inlier points, same kind of
  data a BOX geometry would carry). The entity's transform position
  becomes the node's `translation`.

Real geometry (2026-09-13, P0.10/P0.11): pass an `artifact_store`
(world_ir/artifact_store.py) and any entity whose geometry has a
`data_uri` this store can resolve (a `PointCloudData` payload, written
by evidence/promote_planes.py when it was given the same store) gets
its own real mesh, built from actual reconstructed point positions, as
a POINTS-mode primitive — not the placeholder cube. Nothing is
fabricated: an entity with no resolvable real data (no store passed,
no data_uri set, or the store doesn't have that artifact) falls back to
the cube exactly as before.

What is intentionally NOT exported, and why:
  - Entities with no transform: glTF nodes need a placement; there is
    nothing to place them at, so they are skipped rather than guessed.
  - Entities whose geometry is POINTCLOUD (or anything else without a
    resolvable real payload): still skipped in this pass — real-data
    support covers BOX/PLANE (points artifact) and now MESH (real
    triangle mesh artifact, `_EXPORTABLE_GEOMETRY_TYPES`).
  - Without an artifact_store (or for a geometry with no real payload),
    BOX/PLANE entities still get the placeholder unit cube; their real
    AABB size (`bounds_min`/`bounds_max`) is not yet used to scale it
    here (see exporters/blender/exporter.py, which does use it).
  - Skinning and animation: out of scope; WorldIR's Entity/Geometry model
    does not yet carry the data these would need either.

A surface with a photo atlas (``custom_properties["appearance"]["texture"]``)
and a real triangle mesh carries that image; texels no photo saw are cut out
(alphaMode MASK). An authored material wins over the photo. A surface nobody
photographed keeps the neutral colour and says ``color_state: not_measured``.

Output is a single-file .gltf: all buffer data (the shared unit cube,
plus any real per-entity point-cloud data) is embedded as one base64
data URI in `buffers[0].uri`, so no separate .bin file is produced.
"""

from __future__ import annotations

import base64
import io
import json
import struct
from dataclasses import dataclass
from typing import Any, Optional, TYPE_CHECKING, cast

import numpy as np
from PIL import Image

from world_ir.artifact_store import ArtifactNotFoundError, ArtifactStore
from world_ir.geometry_data import PointCloudData, payload_is_observations
from world_ir.schema_v1 import GeometryType, RelationshipKind

from exporters.report import ExportReport, content_hash

if TYPE_CHECKING:
    from world_ir.world_v1 import WorldIR

# Unit cube (centered on origin, side length 1) — the only geometry this
# exporter knows how to emit, since it is the only shape WorldIR's BOX
# GeometryType requires no extra data to represent.
_CUBE_POSITIONS: list[tuple[float, float, float]] = [
    (-0.5, -0.5, -0.5),
    (0.5, -0.5, -0.5),
    (0.5, 0.5, -0.5),
    (-0.5, 0.5, -0.5),
    (-0.5, -0.5, 0.5),
    (0.5, -0.5, 0.5),
    (0.5, 0.5, 0.5),
    (-0.5, 0.5, 0.5),
]

_CUBE_INDICES: list[int] = [
    0, 1, 2, 0, 2, 3,  # back
    4, 6, 5, 4, 7, 6,  # front
    0, 3, 7, 0, 7, 4,  # left
    1, 5, 6, 1, 6, 2,  # right
    0, 4, 5, 0, 5, 1,  # bottom
    3, 2, 6, 3, 6, 7,  # top
]

_COMPONENT_TYPE_FLOAT = 5126
_COMPONENT_TYPE_USHORT = 5123
_COMPONENT_TYPE_UINT = 5125


#: PLANE carries a real inlier AABB (evidence/promote_planes.py always
#: sets bounds_min/bounds_max), same as BOX -- both get the placeholder
#: unit cube since neither stores real vertex data, but skipping PLANE
#: would silently drop every promoted wall/floor/ceiling entity.
_EXPORTABLE_GEOMETRY_TYPES = frozenset(
    {GeometryType.BOX, GeometryType.PLANE, GeometryType.MESH}
)


def _entity_box_geometry(world: "WorldIR", entity) -> bool:
    """True iff `entity` has at least one BOX/PLANE/MESH geometry attached."""
    return _entity_exportable_geometry(world, entity) is not None


def _entity_exportable_geometry(world: "WorldIR", entity):
    for gid in entity.geometry_ids:
        geom = world.geometries.get(gid)
        if geom is not None and geom.type in _EXPORTABLE_GEOMETRY_TYPES:
            return geom
    return None


def _node_position(entity, geometry) -> "dict | None":
    """Where the entity's node goes: its own position, else the centre of its geometry's bounds."""
    if entity.transform and isinstance(entity.transform, dict) and "position" in entity.transform:
        return entity.transform["position"]
    lo, hi = getattr(geometry, "bounds_min", None), getattr(geometry, "bounds_max", None)
    if lo is None or hi is None:
        return None
    return {k: float((getattr(lo, k) + getattr(hi, k)) / 2.0) for k in "xyz"}


#: smallest side a bounds-sized cube may have, so a flat plane (zero thickness) still renders as a thin slab
_MIN_CUBE_SIDE_M = 0.02


def _cube_from_bounds(geometry):
    """(translation, scale) that turn the shared unit cube into the geometry's real axis-aligned box, or None when the
    geometry records no bounds (then the cube stays a 1 m placeholder, never an invented size)."""
    lo, hi = getattr(geometry, "bounds_min", None), getattr(geometry, "bounds_max", None)
    if lo is None or hi is None:
        return None
    centre = [(lo.x + hi.x) / 2.0, (lo.y + hi.y) / 2.0, (lo.z + hi.z) / 2.0]
    size = [max(_MIN_CUBE_SIDE_M, hi.x - lo.x), max(_MIN_CUBE_SIDE_M, hi.y - lo.y), max(_MIN_CUBE_SIDE_M, hi.z - lo.z)]
    return [float(v) for v in centre], [float(v) for v in size]


def _real_points_mesh(
    points: "list[tuple[float, float, float]]", origin: "tuple[float, float, float]",
) -> dict:
    """A real glTF mesh primitive (POINTS mode, no indices) from actual
    geometry-artifact positions, translated into the entity's local
    space (the node's own `translation` already places the origin)."""
    local = [(x - origin[0], y - origin[1], z - origin[2]) for x, y, z in points]
    position_bytes = b"".join(struct.pack("<fff", *v) for v in local)
    xs, ys, zs = [v[0] for v in local], [v[1] for v in local], [v[2] for v in local]
    return {
        "buffer_bytes": position_bytes,
        "accessor": {
            "componentType": _COMPONENT_TYPE_FLOAT,
            "count": len(local),
            "type": "VEC3",
            "min": [min(xs), min(ys), min(zs)],
            "max": [max(xs), max(ys), max(zs)],
        },
        "mode": 0,  # POINTS
    }


#: neutral defaults by surface type: (rgb 0-1, roughness, alpha). Authored materials and measured colours always win.
def _authored_factor(props: dict, name: str, default: float) -> tuple[float, bool]:
    """(value, authored?) for one PBR factor: a missing/None/mapping value was never authored, so the viewer
    default applies and the material extras must say so."""
    raw = props.get(name)
    if raw is None or isinstance(raw, dict):
        return default, False
    return float(raw), True


_SURFACE_DEFAULTS = {
    "floor": ((0.62, 0.55, 0.47), 0.8, 1.0),
    "ceiling": ((0.93, 0.93, 0.92), 0.9, 1.0),
    "wall": ((0.88, 0.87, 0.84), 0.9, 1.0),
    "window": ((0.62, 0.78, 0.9), 0.1, 0.35),
    "door": ((0.55, 0.42, 0.3), 0.6, 1.0),
    "furniture": ((0.7, 0.66, 0.6), 0.7, 1.0),
}


def _authored_material(world: WorldIR, entity):
    """The WorldIR material the entity names, or None."""
    mat_id = getattr(entity, "material_id", None)
    if not mat_id and getattr(entity, "material_ids", None):
        mat_id = entity.material_ids[0]
    if not mat_id and hasattr(entity, "custom_properties") and isinstance(entity.custom_properties, dict):
        mat_id = entity.custom_properties.get("material_id") or entity.custom_properties.get("material")
    return world.materials.get(mat_id) if (mat_id and hasattr(world, "materials") and mat_id in world.materials) else None


#: glTF sampler 0 tiles authored textures; sampler 1 clamps photo atlases, which cover their surface exactly once
_SAMPLERS = [{"magFilter": 9729, "minFilter": 9987, "wrapS": wrap, "wrapT": wrap} for wrap in (10497, 33071)]


def _embed_texture(gltf: dict, tail_buffer: bytearray, base_buffer_len: int, img_bytes: bytes, mime: str,
                   sampler: int = 0) -> int:
    """Append an image to the binary buffer and return the index of a new texture using it."""
    # 4-byte pad
    pad = (-len(tail_buffer)) % 4
    tail_buffer.extend(b"\x00" * pad)
    img_offset = base_buffer_len + len(tail_buffer)
    tail_buffer.extend(img_bytes)
    img_bv_idx = len(gltf["bufferViews"])
    gltf["bufferViews"].append({
        "buffer": 0,
        "byteOffset": img_offset,
        "byteLength": len(img_bytes),
    })
    img_idx = len(gltf.setdefault("images", []))
    gltf["images"].append({
        "bufferView": img_bv_idx,
        "mimeType": mime,
    })
    gltf["samplers"] = [dict(x) for x in _SAMPLERS[:max(sampler + 1, len(gltf.get("samplers", ())))]]
    tex_idx = len(gltf.setdefault("textures", []))
    gltf["textures"].append({"sampler": sampler, "source": img_idx})
    tail_buffer.extend(b"\x00" * ((-len(tail_buffer)) % 4))  # accessors written after the image stay aligned
    return tex_idx


def _photo_atlas(texture: dict, artifact_store: ArtifactStore | None, vertices) -> tuple[str, bytes, list]:
    """(uri, png, one UV per vertex) for a surface's photo atlas. ``vertices`` are WORLD positions, the space the atlas
    frame is recorded in. Raises when the reference cannot be used."""
    if vertices is None:
        raise ValueError("there is no surface mesh to map it on")
    if artifact_store is None:
        raise ValueError("no artifact store was given")
    frame = texture["frame"]
    (u0, u1), (v0, v1) = frame["u_range_m"], frame["v_range_m"]
    if not (u1 > u0 and v1 > v0):
        raise ValueError(f"frame has an empty range: u {u0}..{u1}, v {v0}..{v1}")
    png = artifact_store.get(texture["uri"])
    with Image.open(io.BytesIO(png)) as image:
        if image.format != "PNG":
            raise ValueError(f"atlas is {image.format}, not PNG")
        image.load()  # a truncated file opens fine and only fails here
    p = np.asarray(vertices, float) - np.asarray(frame["origin"], float)
    s = (p @ np.asarray(frame["u_axis"], float) - u0) / (u1 - u0)
    t = (p @ np.asarray(frame["v_axis"], float) - v0) / (v1 - v0)
    uv = np.stack([s, 1.0 - t], axis=1)  # glTF V runs down from the image's top row
    if not np.isfinite(uv).all():
        raise ValueError("frame gives non-finite texture coordinates")
    return texture["uri"], png, uv.tolist()


def _furniture_faces(cp: dict, geometry, artifact_store: ArtifactStore | None, vertices, faces, entity_id: str,
                     warnings: list | None) -> tuple[list, list]:
    """Split a fitted furniture mesh (8 vertices per box part) into ``(plain triangles, textured faces)``, each textured
    face being ``(key, its 4 world vertices, its triangles, atlas)``. A face with no usable photo stays plain."""
    record = cp.get("furniture_appearance")
    if not isinstance(record, dict) or record.get("geometry_id") != geometry.id \
            or len(vertices) != 8 * len(record.get("parts") or ()):
        return faces, []                                  # no texture, or it was made for another shape
    plain, textured = list(faces), []
    for key, face in (record.get("faces") or {}).items():
        texture = face.get("texture")
        if not texture:
            continue
        try:
            part, side = key.removeprefix("part").split("/")
            axis, high = "xyz".index(side[0]), int(side[1])
            corners = [8 * int(part) + i for i in range(8) if i >> axis & 1 == high]
            index = {v: k for k, v in enumerate(corners)}
            own = [f for f in plain if all(i in index for i in f)]
            if not own:
                raise ValueError("the mesh has no triangle on this face")
            quad = [vertices[i] for i in corners]
            atlas = _photo_atlas(texture, artifact_store, quad)
        except Exception as exc:  # noqa: BLE001 -- a bad photo must not cost the model; it is reported instead
            if warnings is not None:
                warnings.append(f"{entity_id}: photo texture of {key} not exported ({type(exc).__name__}: {exc})")
            continue
        textured.append((key, quad, [tuple(index[i] for i in f) for f in own], atlas))
        plain = [f for f in plain if not all(i in index for i in f)]
    return plain, textured


def _add_triangles(gltf: dict, tail_buffer: bytearray, base_buffer_len: int, tri: dict) -> dict:
    """Append a ``_real_triangles_mesh`` result to the binary buffer and return its glTF primitive."""

    def accessor(data: bytes, spec: dict, target: int) -> int:
        offset = base_buffer_len + len(tail_buffer)
        tail_buffer.extend(data)
        gltf["bufferViews"].append({"buffer": 0, "byteOffset": offset, "byteLength": len(data), "target": target})
        gltf["accessors"].append({"bufferView": len(gltf["bufferViews"]) - 1, "byteOffset": 0, **spec})
        return len(gltf["accessors"]) - 1

    attributes = {"POSITION": accessor(tri["position_bytes"], tri["accessor"], 34962)}
    indices = accessor(tri["index_bytes"], tri["index_accessor"], 34963)
    if tri.get("uv_bytes") and tri.get("uv_accessor"):
        tail_buffer.extend(b"\x00" * ((-len(tail_buffer)) % 4))
        attributes["TEXCOORD_0"] = accessor(tri["uv_bytes"], tri["uv_accessor"], 34962)
    tail_buffer.extend(b"\x00" * ((-len(tail_buffer)) % 4))        # keep the next accessor 4-byte aligned
    return {"attributes": attributes, "indices": indices, "mode": 4}


def _unmeasured(*names: str) -> dict:
    """Material extras naming the PBR factors that are exporter defaults, not measurements (viewers still need a value)."""
    return {"unmeasured": list(names or ("metallicFactor", "roughnessFactor"))}


def _resolve_material(
    world: "WorldIR",
    entity,
    gltf: dict,
    material_map: dict[str, int],
    artifact_store: Optional[ArtifactStore] = None,
    tail_buffer: Optional[bytearray] = None,
    base_buffer_len: int = 0,
    atlas: tuple[str, bytes, list] | None = None,
) -> Optional[int]:
    """Resolve or create a glTF PBR material for an entity (Task 9.1)."""
    mat = _authored_material(world, entity)

    if mat is not None:
        if mat.id in material_map:
            return material_map[mat.id]
        rgb = list(mat.color_rgb) if mat.color_rgb is not None else [0.8, 0.8, 0.8]
        if any(c > 1.0 for c in rgb):
            rgb = [c / 255.0 for c in rgb]
        props = mat.properties if isinstance(mat.properties, dict) else {}
        metallic, metallic_authored = _authored_factor(props, "metallic", 0.0)
        roughness, roughness_authored = _authored_factor(props, "roughness", 0.7)
        mat_def = {
            "name": mat.name or mat.id,
            "pbrMetallicRoughness": {
                "baseColorFactor": [float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0],
                "metallicFactor": metallic,
                "roughnessFactor": roughness,
            },
        }
        missing = [f"{k}Factor" for k, ok in (("metallic", metallic_authored), ("roughness", roughness_authored))
                   if not ok]
        if missing:
            mat_def["extras"] = _unmeasured(*missing)
        # Embed texture if available
        if tail_buffer is not None:
            img_bytes: Optional[bytes] = None
            if "texture_bytes" in props and isinstance(props["texture_bytes"], (bytes, bytearray)):
                img_bytes = bytes(props["texture_bytes"])
            elif "texture_base64" in props and isinstance(props["texture_base64"], str):
                try:
                    img_bytes = base64.b64decode(props["texture_base64"])
                except Exception:
                    pass
            elif "texture_uri" in props and artifact_store:
                try:
                    img_bytes = artifact_store.get(props["texture_uri"])
                except Exception:
                    pass

            if img_bytes:
                tex_idx = _embed_texture(gltf, tail_buffer, base_buffer_len, img_bytes, props.get("texture_mime", "image/png"))
                _pbr = cast(dict[str, Any], mat_def["pbrMetallicRoughness"])
                _pbr["baseColorTexture"] = {"index": tex_idx}

        gltf.setdefault("materials", []).append(mat_def)
        mat_idx = len(gltf["materials"]) - 1
        material_map[mat.id] = mat_idx
        return mat_idx

    # Photo atlas: one material and one image per atlas, shared by every surface that references it
    if atlas is not None and tail_buffer is not None:
        uri, png, _uvs = atlas
        key = f"atlas:{uri}"
        if key not in material_map:
            tex_idx = _embed_texture(gltf, tail_buffer, base_buffer_len, png, "image/png", sampler=1)
            gltf.setdefault("materials", []).append({
                "name": f"photo_{uri.rsplit('/', 1)[-1][:12]}",
                "pbrMetallicRoughness": {"baseColorTexture": {"index": tex_idx}, "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                         "metallicFactor": 0.0, "roughnessFactor": 0.7},
                "extras": _unmeasured(),
                "alphaMode": "MASK",  # alpha=0 texels were seen by no photo
            })
            material_map[key] = len(gltf["materials"]) - 1
        return material_map[key]

    # Check appearance in custom_properties
    cp = getattr(entity, "custom_properties", None)
    if isinstance(cp, dict):
        app = cp.get("appearance")
        if isinstance(app, dict) and "color_rgb" in app:
            rgb_raw = app["color_rgb"]
            if isinstance(rgb_raw, (list, tuple)) and len(rgb_raw) >= 3:
                key = f"anon_{entity.id}"
                if key in material_map:
                    return material_map[key]
                rgb2: list[float] = [float(c) for c in rgb_raw[:3]]
                if any(c > 1.0 for c in rgb2):
                    rgb2 = [c / 255.0 for c in rgb2]
                mat_def = {
                    "name": f"Material_{entity.id}",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [rgb2[0], rgb2[1], rgb2[2], 1.0],
                        "metallicFactor": 0.0,
                        "roughnessFactor": 0.7,
                    },
                    "extras": _unmeasured(),
                }
                gltf.setdefault("materials", []).append(mat_def)
                mat_idx = len(gltf["materials"]) - 1
                material_map[key] = mat_idx
                return mat_idx

    # No authored material: a default named by surface type, shared by every element of that type, so downstream tools
    # (SketchUp, 3ds Max, Blender) get floor / wall / window ... materials instead of one anonymous grey.
    kind = getattr(getattr(entity, "type", None), "value", None)
    default = _SURFACE_DEFAULTS.get(kind) if isinstance(kind, str) else None
    if default is not None:
        key = f"surface:{kind}"
        if key in material_map:
            return material_map[key]
        surf_rgb, rough, alpha = default
        mat_def = {
            "name": f"surface_{kind}",
            "pbrMetallicRoughness": {"baseColorFactor": [surf_rgb[0], surf_rgb[1], surf_rgb[2], alpha], "metallicFactor": 0.0, "roughnessFactor": rough},
            "extras": _unmeasured(),
        }
        if alpha < 1.0:
            mat_def["alphaMode"] = "BLEND"
        gltf.setdefault("materials", []).append(mat_def)
        material_map[key] = len(gltf["materials"]) - 1
        return material_map[key]

    return None


def _scale_extras(world: "WorldIR") -> dict:
    from engine.multiengine.world_scale import scale_block

    sb = scale_block(world)
    return {k: sb[k] for k in ("units", "scale_kind", "physically_measured", "calibration_status", "dimension_state", "scale_m_per_gauge", "scale_sigma_rel", "warnings")}
def export_to_gltf(world: "WorldIR", artifact_store: Optional[ArtifactStore] = None,
                   _unresolved: list | None = None, _warnings: list | None = None) -> dict:
    """Build a glTF 2.0 JSON structure (as a plain dict) from `world`.

    Only entities with a transform position AND a BOX/PLANE/MESH
    geometry produce a node — see module docstring for exactly what is
    skipped and why. When `artifact_store` is given and an entity's geometry
    carries a `data_uri` this store can resolve (world_ir/geometry_data.py's
    PointCloudData, written by evidence/promote_planes.py when it was
    given a store), that entity gets its OWN mesh built from real,
    reconstructed point positions (a POINTS-mode primitive) instead of
    the shared placeholder unit cube. Entities with no resolvable real
    data keep using the cube exactly as before — this is additive, never
    a behavior change for existing callers that omit `artifact_store`.
    """
    # Shared unit-cube buffer data: positions (float32 xyz) then indices
    # (uint16), both already 4-byte aligned (24 floats = 96 bytes,
    # 36 ushorts = 72 bytes).
    position_bytes = b"".join(struct.pack("<fff", *v) for v in _CUBE_POSITIONS)
    index_bytes = b"".join(struct.pack("<H", i) for i in _CUBE_INDICES)
    buffer_bytes = position_bytes + index_bytes
    buffer_uri = "data:application/octet-stream;base64," + base64.b64encode(buffer_bytes).decode("ascii")

    xs = [v[0] for v in _CUBE_POSITIONS]
    ys = [v[1] for v in _CUBE_POSITIONS]
    zs = [v[2] for v in _CUBE_POSITIONS]

    gltf: dict = {
        # what the lengths in this file are (metres vs model units, and on what evidence): glTF itself is unitless, so the file must say it
        "asset": {"version": "2.0", "generator": "reality-engine gltf exporter", "extras": {"scale": _scale_extras(world)}},
        "scene": 0,
        "scenes": [{"nodes": []}],
        "nodes": [],
        "meshes": [
            {
                "primitives": [
                    {"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}
                ]
            }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "byteOffset": 0,
                "componentType": _COMPONENT_TYPE_FLOAT,
                "count": len(_CUBE_POSITIONS),
                "type": "VEC3",
                "min": [min(xs), min(ys), min(zs)],
                "max": [max(xs), max(ys), max(zs)],
            },
            {
                "bufferView": 1,
                "byteOffset": 0,
                "componentType": _COMPONENT_TYPE_USHORT,
                "count": len(_CUBE_INDICES),
                "type": "SCALAR",
            },
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(position_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": len(position_bytes), "byteLength": len(index_bytes), "target": 34963},
        ],
        "buffers": [{"byteLength": len(buffer_bytes), "uri": buffer_uri}],
    }

    tail_buffer = bytearray()  # additional real-mesh bytes, appended after the cube buffer
    material_map: dict[str, int] = {}
    entity_id_to_node_idx: dict[str, int] = {}
    cube_mesh_by_mat: dict[Optional[int], int] = {}

    for entity in world.entities.values():
        geometry = _entity_exportable_geometry(world, entity)
        if geometry is None:
            fan = entity.custom_properties or {}
            if fan.get("entity_class") == "electrical.fan" and (entity.transform or {}).get("position"):
                # a fan of unknown size still exists: an empty node at its axis, no invented shape
                entity_id_to_node_idx[entity.id] = len(gltf["nodes"])
                gltf["nodes"].append({
                    "name": entity.name or entity.id,
                    "translation": [float(cast("dict", entity.transform)["position"][k]) for k in "xyz"],
                    "extras": {k: fan[k] for k in ("rotation_axis", "source", "dimensions") if k in fan}})
            continue  # nothing real to export (see module docstring)

        pos = _node_position(entity, geometry)
        if pos is None:
            continue  # no placement to export the node with
        mesh_index = 0  # default: shared placeholder cube
        points_mesh_index = None

        expects_payload = artifact_store is not None and bool(getattr(geometry, "data_uri", None)) and not payload_is_observations(geometry)
        real_mesh = _resolve_real_mesh(artifact_store, geometry)
        if expects_payload and not (real_mesh is not None and real_mesh[0] and real_mesh[1]):
            # The geometry names a payload this store cannot resolve (missing, truncated or corrupt). Drawing the
            # placeholder cube would put a fabricated box where the reconstruction's real surface belongs, so the
            # entity is skipped and named instead. A geometry with NO data_uri is an abstract box/plane: the cube is
            # its documented AABB proxy, not a substitute for a payload.
            if _resolve_real_points(artifact_store, geometry) is None:
                if _unresolved is not None:
                    _unresolved.append({"entity_id": entity.id, "geometry_id": getattr(geometry, "id", None),
                                        "data_uri": getattr(geometry, "data_uri", None),
                                        "reason": "geometry payload could not be resolved from the artifact store"})
                continue
        cp = entity.custom_properties if isinstance(entity.custom_properties, dict) else {}
        recorded = cp.get("appearance")
        appearance = recorded if isinstance(recorded, dict) else {}
        authored = _authored_material(world, entity)
        unmeasured = appearance.get("color_state") == "not_measured"
        atlas = None
        if authored is None and not unmeasured and appearance.get("texture"):
            try:
                atlas = _photo_atlas(appearance["texture"], artifact_store,
                                     real_mesh[0] if real_mesh is not None and real_mesh[1] else None)
            except Exception as exc:  # noqa: BLE001 -- a bad photo must not cost the model; it is reported instead
                if _warnings is not None:
                    _warnings.append(f"{entity.id}: photo texture not exported ({type(exc).__name__}: {exc})")
        textured: list = []
        if real_mesh is not None and real_mesh[0] and real_mesh[1]:
            vertices, faces = real_mesh[0], real_mesh[1]
            uvs = atlas[2] if atlas else real_mesh[2] if len(real_mesh) > 2 else None
            origin = (pos["x"], pos["y"], pos["z"])
            faces, textured = (faces, []) if authored is not None else \
                _furniture_faces(cp, geometry, artifact_store, vertices, faces, entity.id, _warnings)
            prims = []
            if faces:
                prims.append(_add_triangles(gltf, tail_buffer, len(buffer_bytes),
                                            _real_triangles_mesh(vertices, faces, origin, uvs=uvs)))
            for _key, face_vertices, face_triangles, face_atlas in textured:
                prim = _add_triangles(gltf, tail_buffer, len(buffer_bytes), _real_triangles_mesh(
                    face_vertices, face_triangles, origin, uvs=face_atlas[2]))
                prim["material"] = _resolve_material(world, entity, gltf, material_map, tail_buffer=tail_buffer,
                                                     base_buffer_len=len(buffer_bytes), atlas=face_atlas)
                prims.append(prim)
            mesh_index = len(gltf["meshes"])
            gltf["meshes"].append({"primitives": prims})
        else:
            real_points = _resolve_real_points(artifact_store, geometry)
            if real_points is not None and len(real_points) >= 1:
                real = _real_points_mesh(real_points, (pos["x"], pos["y"], pos["z"]))
                buffer_view_index = len(gltf["bufferViews"])
                byte_offset = len(buffer_bytes) + len(tail_buffer)
                tail_buffer.extend(real["buffer_bytes"])
                gltf["bufferViews"].append({
                    "buffer": 0, "byteOffset": byte_offset,
                    "byteLength": len(real["buffer_bytes"]), "target": 34962,
                })
                accessor_index = len(gltf["accessors"])
                gltf["accessors"].append({"bufferView": buffer_view_index, "byteOffset": 0, **real["accessor"]})
                mesh_index = len(gltf["meshes"])
                gltf["meshes"].append({
                    "primitives": [{"attributes": {"POSITION": accessor_index}, "mode": real["mode"]}]
                })
                # keep the next accessor 4-byte aligned
                tail_buffer.extend(b"\x00" * ((-len(tail_buffer)) % 4))
                if _cube_from_bounds(geometry) is not None:
                    # POINTS primitives are drawn as nothing by most viewers: the entity itself becomes its real AABB
                    # box, and the real points ride along as a sibling node (added below)
                    points_mesh_index, mesh_index = mesh_index, 0

        has_real_mesh = mesh_index != 0  # False -> this node will be the shared unit cube
        # Material binding (Task 9.1)
        mat_idx = _resolve_material(world, entity, gltf, material_map, artifact_store=artifact_store, tail_buffer=tail_buffer, base_buffer_len=len(buffer_bytes), atlas=atlas)
        if mesh_index == 0:
            if mat_idx in cube_mesh_by_mat:
                mesh_index = cube_mesh_by_mat[mat_idx]
            else:
                if not cube_mesh_by_mat:
                    # Claim the initial placeholder cube mesh 0 so it is not an orphan
                    if mat_idx is not None:
                        gltf["meshes"][0]["primitives"][0]["material"] = mat_idx
                    cube_mesh_by_mat[mat_idx] = 0
                    mesh_index = 0
                else:
                    new_idx = len(gltf["meshes"])
                    cube_prim = {"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}
                    if mat_idx is not None:
                        cube_prim["material"] = mat_idx
                    gltf["meshes"].append({"primitives": [cube_prim]})
                    cube_mesh_by_mat[mat_idx] = new_idx
                    mesh_index = new_idx
        elif mat_idx is not None:
            for prim in gltf["meshes"][mesh_index]["primitives"]:
                prim.setdefault("material", mat_idx)        # a textured face keeps its photo

        node_entry = {
            "name": entity.name or entity.id,
            "mesh": mesh_index,
            "translation": [float(pos["x"]), float(pos["y"]), float(pos["z"])],
        }

        # a room surface with no appearance record was never photographed either: its neutral colour is not a measurement
        surface = getattr(entity.type, "value", None) in ("wall", "floor", "ceiling")
        if authored is None and (unmeasured or (surface and not appearance)):
            node_entry["extras"] = {"color_state": "not_measured"}
        if textured:
            cast(dict[str, Any], node_entry.setdefault("extras", {}))["furniture_appearance"] = {
                "shape": "estimated", "textured_faces": [t[0] for t in textured],
                "note": "the photo texture lies on an estimated shape (a furniture template, not a scan)"}

        # assembly parts (ceiling fan, switchboard) carry what a viewer needs to tell them apart and spin them
        for key in ("part", "assembly_id", "rotation_axis", "source"):
            if key in cp and (key != "source" or cp[key] == "user-specified"):
                cast("dict", node_entry.setdefault("extras", {}))[key] = cp[key]
        # Export attributes to glTF extras (BUILD_SPEC B19)
        attrs = (getattr(entity, "extra_fields", None) or {}).get("attributes")
        if not attrs and isinstance(getattr(entity, "custom_properties", None), dict):
            attrs = entity.custom_properties.get("attributes")

        if isinstance(attrs, dict) and attrs:
            extras_attrs = {}
            for attr_name, attr_data in attrs.items():
                entry: dict[str, Any] = {}
                conf = None
                if isinstance(attr_data, dict):
                    val = attr_data.get("value")
                    basis = str(attr_data.get("basis") or ("visual" if val is not None else "unknown"))
                    conf = attr_data.get("p") if attr_data.get("p") is not None else attr_data.get("confidence")
                    # Unknown attributes export as absent with Basis = "unknown", never a default
                    if val is not None and basis != "unknown":
                        entry["value"] = val
                    entry["basis"] = basis if "value" in entry else "unknown"
                elif attr_data is not None:
                    entry = {"value": attr_data, "basis": "user_stated"}
                else:
                    entry = {"basis": "unknown"}
                if conf is not None:  # a confidence nobody recorded is not stated
                    entry["confidence"] = float(round(float(conf), 3))
                extras_attrs[attr_name] = entry
            if extras_attrs:
                _extras = cast(dict[str, Any], node_entry.setdefault("extras", {}))
                _extras["attributes"] = extras_attrs
                node_entry["extras"] = _extras
        authored_scale = isinstance(entity.transform, dict) and isinstance(entity.transform.get("scale"), dict) \
            and all(k in entity.transform["scale"] for k in ("x", "y", "z"))
        sized = None if (has_real_mesh or authored_scale) else _cube_from_bounds(geometry)
        if sized is not None:
            # a unit cube is 1 m on every side whatever the entity is: size and place it by the real AABB instead, so a
            # wall is a wall-sized slab and a sofa a sofa-sized block (the AABB is world-axis-aligned: no rotation)
            node_entry["translation"], node_entry["scale"] = sized
        elif isinstance(entity.transform, dict):
            rot = entity.transform.get("rotation")
            if isinstance(rot, dict) and all(k in rot for k in ("x", "y", "z", "w")):
                node_entry["rotation"] = [float(rot["x"]), float(rot["y"]), float(rot["z"]), float(rot["w"])]
            scale = entity.transform.get("scale")
            if isinstance(scale, dict) and all(k in scale for k in ("x", "y", "z")):
                node_entry["scale"] = [float(scale["x"]), float(scale["y"]), float(scale["z"])]

        node_index = len(gltf["nodes"])
        gltf["nodes"].append(node_entry)
        entity_id_to_node_idx[entity.id] = node_index
        if points_mesh_index is not None:
            if mat_idx is not None:
                for prim in gltf["meshes"][points_mesh_index]["primitives"]:
                    prim["material"] = mat_idx
            gltf["nodes"].append({
                "name": f"{entity.name or entity.id} (points)", "mesh": points_mesh_index,
                "translation": [float(pos["x"]), float(pos["y"]), float(pos["z"])],
            })

    # Build hierarchy: parent-child links (Task 9.1). Every node TRS above is WORLD-space (AABB-sized, axis-aligned) but
    # glTF reads a child's TRS relative to its parent, so a nested child is re-expressed in its parent's frame (otherwise a
    # 4.9 x 4 x 2.6 room node multiplied every wall's position by its scale). A child that frame cannot express exactly
    # stays at the root and names its parent in extras: nesting never changes where anything is.
    world_trs = [(list(n.get("translation", (0.0, 0.0, 0.0))), n.get("rotation"), list(n.get("scale", (1.0, 1.0, 1.0))))
                 for n in gltf["nodes"]]
    child_node_indices: set[int] = set()
    for eid, n_idx in entity_id_to_node_idx.items():
        e = world.entities[eid]
        pid = getattr(e, "parent_id", None)
        if not pid:
            for rel in getattr(e, "relationships", ()):
                kind = getattr(rel, "kind", None)
                if (kind in (RelationshipKind.PART_OF, "part_of") or str(kind).endswith("PART_OF")) and rel.target_id in entity_id_to_node_idx:
                    pid = rel.target_id
                    break
        if pid and pid in entity_id_to_node_idx:
            parent_idx = entity_id_to_node_idx[pid]
            if parent_idx != n_idx:
                local = _local_in_parent(world_trs[n_idx], world_trs[parent_idx])
                if local is None:
                    gltf["nodes"][n_idx].setdefault("extras", {})["parent_entity_id"] = pid
                    continue
                node = gltf["nodes"][n_idx]
                if "translation" in node or any(local[0]):
                    node["translation"] = local[0]
                if "scale" in node or any(abs(x - 1.0) > 1e-12 for x in local[1]):
                    node["scale"] = local[1]
                gltf["nodes"][parent_idx].setdefault("children", []).append(n_idx)
                child_node_indices.add(n_idx)

    # Top-level root nodes
    root_nodes = [idx for idx in range(len(gltf["nodes"])) if idx not in child_node_indices]
    gltf["scenes"][0]["nodes"] = root_nodes

    # Lighting extension (KHR_lights_punctual): real captured / estimated lighting
    # from world.environment.lighting. Ambient has no punctual equivalent, so it is
    # recorded in extras alongside the directional light.
    env = getattr(world, "environment", None) or {}
    lighting = env.get("lighting") if isinstance(env, dict) else None
    if lighting:
        dir_rgb = lighting.get("directional_intensity_rgb")
        dir_vec = lighting.get("dominant_light_direction")
        amb_rgb = lighting.get("ambient_irradiance_rgb")
        if dir_rgb and dir_vec and all(isinstance(c, (int, float)) for c in dir_rgb) and len(dir_vec) == 3:
            intensity = sum(dir_rgb) / 3.0
            gltf.setdefault("extensions_used", [])
            if "KHR_lights_punctual" not in gltf["extensions_used"]:
                gltf["extensions_used"].append("KHR_lights_punctual")
            gltf.setdefault("extensions_required", [])
            if "KHR_lights_punctual" not in gltf["extensions_required"]:
                gltf["extensions_required"].append("KHR_lights_punctual")
            gltf.setdefault("extensions", {}).setdefault("KHR_lights_punctual", {}).setdefault("lights", [])
            gltf["extensions"]["KHR_lights_punctual"]["lights"].append({
                "name": "captured_dominant_light",
                "type": "directional",
                "directional": {
                    "color": [float(dir_rgb[0]), float(dir_rgb[1]), float(dir_rgb[2])],
                    "intensity": max(0.0, min(10.0, intensity)),
                },
                "direction": [float(dir_vec[0]), float(dir_vec[1]), float(dir_vec[2])],
            })
        if amb_rgb and all(isinstance(c, (int, float)) for c in amb_rgb) and len(amb_rgb) == 3:
            gltf.setdefault("extensions", {}).setdefault("KHR_lights_punctual", {}).setdefault("lights", [])
            gltf["extensions"]["KHR_lights_punctual"]["lights"].append({
                "name": "captured_ambient_light",
                "type": "directional",
                "directional": {
                    "color": [float(amb_rgb[0]), float(amb_rgb[1]), float(amb_rgb[2])],
                    "intensity": max(0.0, min(5.0, sum(amb_rgb) / 3.0)),
                },
                "direction": [0.0, -1.0, 0.0],
                "extras": {"kind": "ambient_irradiance", "note": "KHR_lights_punctual has no ambient type; this directional light carries the captured ambient colour"},
            })

    if tail_buffer:
        full_bytes = buffer_bytes + bytes(tail_buffer)
        gltf["buffers"][0] = {
            "byteLength": len(full_bytes),
            "uri": "data:application/octet-stream;base64," + base64.b64encode(full_bytes).decode("ascii"),
        }

    return gltf


def _identity_rotation(q) -> bool:
    return q is None or (abs(q[0]) < 1e-9 and abs(q[1]) < 1e-9 and abs(q[2]) < 1e-9 and abs(abs(q[3]) - 1.0) < 1e-9)


def _local_in_parent(child: tuple, parent: tuple) -> "tuple[list, list] | None":
    """``(translation, scale)`` of a child, given as world-space ``(translation, rotation, scale)``, in its parent's frame;
    None when that frame cannot express it exactly: a rotated parent, a zero scale, or a rotated child under a
    non-uniformly scaled parent (the result would be sheared, which glTF cannot represent)."""
    (tc, rc, sc), (tp, rp, sp) = child, parent
    if not _identity_rotation(rp) or min(abs(x) for x in sp) < 1e-9:
        return None
    if not _identity_rotation(rc) and max(sp) - min(sp) > 1e-9 * max(sp):
        return None
    return [(tc[i] - tp[i]) / sp[i] for i in range(3)], [sc[i] / sp[i] for i in range(3)]


def _resolve_real_points(artifact_store: Optional[ArtifactStore], geometry) -> Optional[list]:
    """Real point positions for `geometry`, or None if there is no
    resolvable real data (no store, no data_uri, or the store doesn't
    have this artifact) -- never fabricated, the caller falls back to
    the placeholder cube."""
    if artifact_store is None or not geometry.data_uri or payload_is_observations(geometry):
        return None
    try:
        payload = artifact_store.get(geometry.data_uri)
    except ArtifactNotFoundError:
        return None
    try:
        return list(PointCloudData.from_bytes(payload).points)
    except (ValueError, struct.error):
        return None  # not a PointCloudData payload this exporter understands


def _resolve_real_mesh(artifact_store: Optional[ArtifactStore], geometry) -> "tuple | None":
    """Real (vertices, faces) for a MESH-type geometry whose data_uri
    resolves to a reconstruction/meshing MeshData payload, or None --
    never fabricated, the caller falls back to the placeholder cube."""
    if artifact_store is None or not geometry.data_uri:
        return None
    if geometry.type is not GeometryType.MESH:
        return None
    try:
        payload = artifact_store.get(geometry.data_uri)
    except ArtifactNotFoundError:
        return None
    from world_ir import MeshData as _MeshData

    try:
        mesh = _MeshData.from_bytes(payload)
    except (ValueError, struct.error):
        # PLY is what the evidence-to-world surfaces stage stores (Open3D marching-cubes / ball-pivoting output). Without this
        # fallback a real reconstructed surface is not "unresolvable" to the caller -- it silently becomes the placeholder cube.
        try:
            mesh = _MeshData.from_ply_bytes(payload)
        except (ValueError, struct.error):
            return None  # not a payload this exporter understands
    return mesh.vertices, mesh.faces, getattr(mesh, "uvs", None)


def _real_triangles_mesh(
    vertices: "list[tuple[float, float, float]]",
    faces: "list[tuple[int, int, int]]",
    origin: "tuple[float, float, float]",
    uvs: "list[tuple[float, float]] | tuple | None" = None,
) -> dict:
    """A real glTF TRIANGLES primitive from a reconstructed mesh,
    translated into the entity's local space. Index width follows the
    vertex count: uint16 up to 65535 vertices, uint32 beyond (a real
    indoor Poisson mesh reached 240k vertices -- uint16 overflowed)."""
    local = [(x - origin[0], y - origin[1], z - origin[2]) for x, y, z in vertices]
    position_bytes = b"".join(struct.pack("<fff", *v) for v in local)
    use_uint32 = len(local) > 0xFFFF
    index_fmt = "<I" if use_uint32 else "<H"
    index_bytes = b"".join(
        struct.pack(index_fmt, i) for f in faces for i in f
    )
    xs, ys, zs = [v[0] for v in local], [v[1] for v in local], [v[2] for v in local]
    uv_bytes = b""
    uv_accessor = None
    if uvs is not None and len(uvs) == len(local):
        uv_bytes = b"".join(struct.pack("<2f", float(u), float(v)) for u, v in uvs)
        u_vals = [float(u) for u, v in uvs]
        v_vals = [float(v) for u, v in uvs]
        uv_accessor = {
            "componentType": _COMPONENT_TYPE_FLOAT,
            "count": len(uvs),
            "type": "VEC2",
            "min": [min(u_vals), min(v_vals)],
            "max": [max(u_vals), max(v_vals)],
        }

    return {
        "position_bytes": position_bytes,
        "index_bytes": index_bytes,
        "uv_bytes": uv_bytes,
        "accessor": {
            "componentType": _COMPONENT_TYPE_FLOAT,
            "count": len(local),
            "type": "VEC3",
            "min": [min(xs), min(ys), min(zs)],
            "max": [max(xs), max(ys), max(zs)],
        },
        "index_accessor": {
            "componentType": (
                _COMPONENT_TYPE_UINT if use_uint32 else _COMPONENT_TYPE_USHORT
            ),
            "count": len(faces) * 3,
            "type": "SCALAR",
        },
        "uv_accessor": uv_accessor,
    }


def write_gltf_file(world: "WorldIR", path: str, artifact_store: Optional[ArtifactStore] = None) -> None:
    """Export `world` to glTF 2.0 JSON and write it to `path`."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(export_to_gltf(world, artifact_store), f)


def _classify_entities(world: "WorldIR", unresolved: Optional[dict] = None):
    """(exported_ids, skipped_ids, reasons) in sorted-id order, matching
    export_to_gltf()'s own per-entity skip conditions exactly."""
    exported, skipped, reasons = [], [], []
    for entity_id in sorted(world.entities):
        entity = world.entities[entity_id]
        geometry = _entity_exportable_geometry(world, entity)
        if geometry is None:
            skipped.append(entity_id)
            reasons.append("no BOX/PLANE/MESH geometry to export")
        elif _node_position(entity, geometry) is None:
            skipped.append(entity_id)
            reasons.append("no transform.position to place a node at")
        elif unresolved and entity_id in unresolved:
            skipped.append(entity_id)
            reasons.append(unresolved[entity_id])
        else:
            exported.append(entity_id)
    return tuple(exported), tuple(skipped), tuple(reasons)


@dataclass(frozen=True)
class GltfExportReport(ExportReport):
    #: exported entities that lost something on the way (e.g. an unreadable photo atlas)
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {**super().to_dict(), "warnings": list(self.warnings)}


def export_to_gltf_with_report(
    world: "WorldIR", artifact_store: Optional[ArtifactStore] = None,
) -> tuple[dict, GltfExportReport]:
    """Same as export_to_gltf(), plus a structured ExportReport naming
    exactly which entities were exported/skipped and why, and a
    deterministic content hash of the resulting JSON."""
    unresolved_rows: list = []
    warnings: list = []
    gltf = export_to_gltf(world, artifact_store, _unresolved=unresolved_rows, _warnings=warnings)
    exported, skipped, reasons = _classify_entities(
        world, {r["entity_id"]: f"{r['reason']} ({r['data_uri']})" for r in unresolved_rows})
    report = GltfExportReport(
        warnings=tuple(warnings),
        format="gltf",
        world_id=world.id,
        world_version=world.version,
        entities_exported=exported,
        entities_skipped=skipped,
        skip_reasons=reasons,
        content_hash=content_hash(json.dumps(gltf, sort_keys=True)),
    )
    return gltf, report


def export_to_glb(world: "WorldIR", artifact_store: Optional[ArtifactStore] = None) -> bytes:
    """Export world to binary glTF 2.0 (GLB) container with embedded JSON and BIN chunks (Task 9.1)."""
    gltf = export_to_gltf(world, artifact_store)
    uri = gltf["buffers"][0]["uri"]
    raw_bin = base64.b64decode(uri.split(",", 1)[1])
    gltf_glb = json.loads(json.dumps(gltf))
    del gltf_glb["buffers"][0]["uri"]
    json_bytes = json.dumps(gltf_glb, separators=(",", ":")).encode("utf-8")

    json_pad = (-len(json_bytes)) % 4
    json_bytes += b" " * json_pad

    bin_pad = (-len(raw_bin)) % 4
    bin_bytes = raw_bin + b"\x00" * bin_pad

    total_len = 12 + (8 + len(json_bytes)) + (8 + len(bin_bytes))

    header = struct.pack("<4sII", b"glTF", 2, total_len)
    chunk0_hdr = struct.pack("<II", len(json_bytes), 0x4E4F534A)
    chunk1_hdr = struct.pack("<II", len(bin_bytes), 0x004E4942)

    return header + chunk0_hdr + json_bytes + chunk1_hdr + bin_bytes


def write_glb_file(world: "WorldIR", path: str, artifact_store: Optional[ArtifactStore] = None) -> None:
    """Export `world` to binary GLB 2.0 and write to `path`."""
    with open(path, "wb") as f:
        f.write(export_to_glb(world, artifact_store))
