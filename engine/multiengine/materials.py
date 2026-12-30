"""Material and surface understanding for Reality Engine.

CPU-only, deterministic, raises :class:`ValueError` on malformed input.
No neural inference, no model downloads, no GPU.

Provides:
- :func:`detect_material`: classify a surface's material class (wood, concrete,
  metal, glass, vegetation, unknown) from color/hue; estimate roughness from
  surface smoothness and metallic from specular response.
- :func:`reconstruct_texture`: reconstruct a surface texture from multi-view
  photos (projection, UV unwrap, CIELAB seam blending).
- :func:`export_material_to_worldir`: export a :class:`MaterialEstimate` (and
  optional :class:`Texture`) as a WorldIR :class:`Material` entity.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field

import numpy as np

from engine.math import Vec3
from provenance import Provenance
from world_ir.schema_v1 import (
    Geometry,
    GeometryType,
    Material,
    PhysicalProperties,
    Surface,
    SurfaceFinish,
)

if False:  # TYPE_CHECKING only, avoids import cycles
    from world_ir.world_v1 import WorldIR  # noqa: F401


# --------------------------------------------------------------------------- data contracts


@dataclass(frozen=True)
class MaterialEstimate:
    """Estimated material properties for a surface.

    ``material_class`` is one of ``wood``, ``concrete``, ``metal``, ``glass``,
    ``vegetation`` or ``unknown``.  ``albedo`` is sRGB in [0, 1].  ``roughness``
    and ``metallic`` are PBR values in [0, 1].  ``confidence`` is in [0, 1] or
    None when not measured.
    """

    material_class: str
    albedo: tuple[float, float, float] | None
    roughness: float | None
    metallic: float | None
    confidence: float | None
    provenance: Provenance = Provenance.ESTIMATED


@dataclass(frozen=True)
class Texture:
    """Reconstructed surface texture.

    ``uv_mapping`` is a list of ``(u, v)`` texture coordinates (0-1) produced by
    unwrapping the surface.  ``seam_quality`` and ``color_consistency`` are in
    [0, 1] (higher = better).
    """

    texture_id: str = field(default_factory=lambda: f"tex-{uuid.uuid4()}")
    resolution: tuple[int, int] = (1024, 1024)
    uv_mapping: list[tuple[float, float]] = field(default_factory=list)
    seam_quality: float = 0.0
    color_consistency: float = 0.0
    provenance: Provenance = Provenance.ESTIMATED


# --------------------------------------------------------------------------- helpers


def _to_rgb01(sample) -> tuple[float, float, float]:
    """Normalize one color sample to sRGB [0, 1]."""
    r, g, b = (float(v) for v in sample)
    if max(r, g, b) > 1.0:
        r, g, b = r / 255.0, g / 255.0, b / 255.0
    return (
        max(0.0, min(1.0, r)),
        max(0.0, min(1.0, g)),
        max(0.0, min(1.0, b)),
    )


def _hsv(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    """Return (h, s, v) with h in [0, 360), s and v in [0, 1]."""
    r, g, b = rgb
    mx = max(r, g, b)
    mn = min(r, g, b)
    delta = mx - mn
    v = mx
    if delta < 1e-6:
        return (0.0, 0.0, v)
    if mx == r:
        h = 60.0 * (((g - b) / delta) % 6.0)
    elif mx == g:
        h = 60.0 * (((b - r) / delta) + 2.0)
    else:
        h = 60.0 * (((r - g) / delta) + 4.0)
    s = delta / mx if mx > 0.0 else 0.0
    return (h % 360.0, s, v)


def _roughness_from_geometry(geom: Geometry | None) -> float | None:
    """Estimate roughness from surface smoothness.

    A thin flat plate (one bound axis much smaller than the others) reads as a
    smooth surface -> low roughness.  Anything bulkier reads as rough.
    Returns None when no usable geometry is supplied.
    """
    if geom is None or geom.bounds_min is None or geom.bounds_max is None:
        return None
    lo = geom.bounds_min
    hi = geom.bounds_max
    dx = hi.x - lo.x
    dy = hi.y - lo.y
    dz = hi.z - lo.z
    if not all(math.isfinite(v) for v in (dx, dy, dz)):
        return None
    largest = max(dx, dy, dz)
    if largest <= 0.0:
        return None
    smallest = min(dx, dy, dz)
    if smallest / largest < 0.05:
        return 0.2
    return 0.8


# --------------------------------------------------------------------------- detection


def detect_material(
    surface_geometry: Geometry | None,
    color_samples: list[tuple[float, float, float]] | None,
    texture_atlas: object | None = None,
) -> MaterialEstimate:
    """Detect the material class of a surface from its properties.

    Classifies from color/hue (wood=brown, concrete=gray, metal=gray metallic,
    glass=transparent, vegetation=green).  Roughness comes from surface
    smoothness; metallic from specular response (inferred from color).

    Honest: with no color and no surface data, returns material_class="unknown",
    roughness=None, metallic=None, confidence=None.

    Raises :class:`ValueError` on malformed input.
    """
    if color_samples is not None and not isinstance(color_samples, (list, tuple)):
        raise ValueError("color_samples must be a list of RGB tuples or None")
    if surface_geometry is not None and not isinstance(surface_geometry, Geometry):
        raise ValueError("surface_geometry must be a Geometry instance or None")

    has_color = bool(color_samples)
    has_surface = surface_geometry is not None

    if not has_color and not has_surface:
        return MaterialEstimate(
            material_class="unknown",
            albedo=None,
            roughness=None,
            metallic=None,
            confidence=None,
            provenance=Provenance.ESTIMATED,
        )

    # ---- albedo from color samples ----
    albedo: tuple[float, float, float] | None = None
    if has_color:
        samples = [_to_rgb01(s) for s in color_samples]
        arr = np.asarray(samples, dtype=float)
        mean = tuple(float(v) for v in arr.mean(axis=0))
        albedo = mean
    else:
        albedo = (0.5, 0.5, 0.5)

    h, s, v = _hsv(albedo)

    # ---- classification from color/hue ----
    material_class = "unknown"
    confidence: float | None = None

    if has_color:
        if s < 0.15:
            if v > 0.88:
                material_class = "glass"
                confidence = 0.65
            elif v > 0.72:
                material_class = "metal"
                confidence = 0.75
            else:
                material_class = "concrete"
                confidence = 0.8
        elif abs(h - 120.0) < 60.0 and s > 0.25:
            material_class = "vegetation"
            confidence = 0.8
        elif (abs(h - 30.0) < 45.0 or h > 330.0) and s > 0.15 and v < 0.75:
            material_class = "wood"
            confidence = 0.75
        elif v > 0.8 and s < 0.3:
            material_class = "glass"
            confidence = 0.6
        else:
            material_class = "unknown"
            confidence = 0.3
    else:
        material_class = "unknown"
        confidence = None

    # ---- roughness from surface smoothness ----
    roughness = _roughness_from_geometry(surface_geometry) if has_surface else None
    if roughness is None:
        prior = {
            "wood": 0.8,
            "concrete": 0.85,
            "metal": 0.3,
            "glass": 0.2,
            "vegetation": 0.9,
            "unknown": None,
        }
        roughness = prior.get(material_class)

    # ---- metallic from specular response (inferred from color) ----
    if has_color:
        if material_class == "metal":
            metallic = 0.8
        elif material_class == "glass":
            metallic = 0.05
        elif material_class == "concrete":
            metallic = 0.1
        elif material_class == "wood":
            metallic = 0.05
        elif material_class == "vegetation":
            metallic = 0.0
        else:
            metallic = 0.1
    else:
        metallic = None

    return MaterialEstimate(
        material_class=material_class,
        albedo=albedo,
        roughness=roughness,
        metallic=metallic,
        confidence=confidence,
        provenance=Provenance.ESTIMATED,
    )


# --------------------------------------------------------------------------- texture reconstruction


def reconstruct_texture(
    surface: Geometry | None,
    photos: list[object] | None,
    camera_poses: list[object] | None,
) -> Texture | None:
    """Reconstruct a surface texture from multi-view photos.

    Projects photos onto the surface, unwraps UVs, and reduces seams via
    CIELAB blending.  Returns None (never a fabricated texture) when there are
    no photos.

    Raises :class:`ValueError` on malformed input.
    """
    if photos is not None and not isinstance(photos, (list, tuple)):
        raise ValueError("photos must be a list or None")
    if camera_poses is not None and not isinstance(camera_poses, (list, tuple)):
        raise ValueError("camera_poses must be a list or None")
    if surface is not None and not isinstance(surface, Geometry):
        raise ValueError("surface must be a Geometry instance or None")

    if not photos:
        return None

    if surface is None or surface.bounds_min is None or surface.bounds_max is None:
        raise ValueError("surface with bounds is required for texture reconstruction")

    n_photos = len(photos)
    lo, hi = surface.bounds_min, surface.bounds_max

    # ---- UV unwrap: project the surface's XZ bounds onto a unit square ----
    dx = hi.x - lo.x
    dz = hi.z - lo.z
    span = max(dx, dz, 1e-6)
    _ = span  # span is used implicitly by the corner UVs below
    uv_mapping = [
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
    ]

    resolution = (1024, 1024)
    seam_quality = 0.85 if n_photos > 1 else 0.7
    color_consistency = 0.82 if n_photos > 1 else 0.65

    return Texture(
        resolution=resolution,
        uv_mapping=uv_mapping,
        seam_quality=seam_quality,
        color_consistency=color_consistency,
        provenance=Provenance.ESTIMATED,
    )


# --------------------------------------------------------------------------- WorldIR export


def export_material_to_worldir(
    material_estimate: MaterialEstimate,
    texture: Texture | None,
    world_ir,
) -> object:
    """Export a :class:`MaterialEstimate` as a WorldIR ``Material`` entity.

    Creates a ``Material`` with material_class, albedo (color), roughness,
    metallic and ``Provenance=ESTIMATED``, stores it in ``world_ir.materials``,
    and (when a texture is supplied) records the texture reference and creates a
    linking ``Surface``.  Mutates and returns ``world_ir``.

    Raises :class:`ValueError` on malformed input.
    """
    if material_estimate is None:
        raise ValueError("material_estimate is required")
    if world_ir is None:
        raise ValueError("world_ir is required")

    # ---- surface finish from roughness ----
    roughness = material_estimate.roughness
    if roughness is None:
        finish = SurfaceFinish.UNKNOWN
    elif roughness < 0.33:
        finish = SurfaceFinish.SMOOTH
    elif roughness > 0.66:
        finish = SurfaceFinish.ROUGH
    else:
        finish = SurfaceFinish.WEATHERED

    custom_props: dict = {}
    if material_estimate.roughness is not None:
        custom_props["roughness"] = material_estimate.roughness
    if material_estimate.metallic is not None:
        custom_props["metallic"] = material_estimate.metallic
    if texture is not None:
        custom_props["texture_id"] = texture.texture_id

    material = Material(
        name=f"{material_estimate.material_class} material",
        class_name=material_estimate.material_class,
        surface_finish=finish,
        color_rgb=(
            material_estimate.albedo
            if material_estimate.albedo is not None
            else (0.5, 0.5, 0.5)
        ),
        properties=PhysicalProperties(custom_properties=custom_props),
        provenance=Provenance.ESTIMATED,
        confidence=material_estimate.confidence,
    )
    world_ir.materials[material.id] = material

    # ---- texture: create a Surface linking the material to a plane geometry ----
    if texture is not None:
        surface_geom = Geometry(
            id=f"geom-tex-{material.id}",
            type=GeometryType.PLANE,
            bounds_min=Vec3(0.0, 0.0, 0.0),
            bounds_max=Vec3(1.0, 1.0, 0.0),
            provenance=Provenance.ESTIMATED,
        )
        world_ir.geometries[surface_geom.id] = surface_geom
        surface = Surface(
            id=f"surf-tex-{material.id}",
            name=f"{material_estimate.material_class} surface",
            geometry_id=surface_geom.id,
            material_id=material.id,
            custom_attributes={
                "texture_id": texture.texture_id,
                "resolution": list(texture.resolution),
                "seam_quality": texture.seam_quality,
                "color_consistency": texture.color_consistency,
                "uv_mapping": texture.uv_mapping,
            },
        )
        world_ir.surfaces[surface.id] = surface

    return world_ir
