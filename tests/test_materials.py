"""Unit tests for ``engine.multiengine.materials``: material detection, texture
reconstruction, and WorldIR export.

CPU-only: no neural inference, no model downloads, no GPU. Synthetic fixtures
only -- Geometry objects and hand-built color samples. Every assertion is a
contract check against the honesty rules.
"""

from __future__ import annotations

import pytest

from engine.math import Vec3
from engine.multiengine.materials import (
    MaterialEstimate,
    Texture,
    detect_material,
    export_material_to_worldir,
    reconstruct_texture,
)
from provenance import Provenance
from world_ir.schema_v1 import (
    Geometry,
    GeometryType,
    Material,
    Surface,
    SurfaceFinish,
)
from world_ir.world_v1 import WorldIR


def _box(bmin, bmax, gid) -> Geometry:
    return Geometry(
        id=gid,
        type=GeometryType.BOX,
        bounds_min=Vec3(*bmin),
        bounds_max=Vec3(*bmax),
    )


# --------------------------------------------------------------------------- detect_material


def test_wood_brown_high_roughness_low_metallic():
    color = [(139, 69, 19)]  # brown -> sRGB ~(0.55, 0.27, 0.07)
    est = detect_material(None, color)
    assert est.material_class == "wood"
    assert est.roughness is not None and est.roughness > 0.5  # high
    assert est.metallic is not None and est.metallic < 0.3  # low
    assert est.confidence is not None and est.confidence > 0.0
    assert est.provenance is Provenance.ESTIMATED
    assert est.albedo is not None


def test_concrete_gray_high_roughness_low_metallic():
    color = [(128, 128, 128)]  # gray -> sRGB (0.5, 0.5, 0.5)
    est = detect_material(None, color)
    assert est.material_class == "concrete"
    assert est.roughness is not None and est.roughness > 0.5  # high
    assert est.metallic is not None and est.metallic < 0.3  # low
    assert est.confidence is not None and est.confidence > 0.0


def test_glass_transparent_low_metallic():
    color = [(240, 240, 250)]  # bright near-white -> transparent glass
    est = detect_material(None, color)
    assert est.material_class == "glass"
    assert est.metallic is not None and est.metallic < 0.3  # low
    assert est.confidence is not None and est.confidence > 0.0


def test_no_color_no_surface_unknown_none_values():
    est = detect_material(None, None)
    assert est.material_class == "unknown"
    assert est.roughness is None
    assert est.metallic is None
    assert est.confidence is None
    assert est.albedo is None
    assert est.provenance is Provenance.ESTIMATED


def test_empty_color_list_is_no_color():
    est = detect_material(None, [])
    assert est.material_class == "unknown"
    assert est.roughness is None
    assert est.metallic is None
    assert est.confidence is None


def test_vegetation_green():
    color = [(34, 139, 34)]  # forest green
    est = detect_material(None, color)
    assert est.material_class == "vegetation"
    assert est.metallic is not None and est.metallic < 0.3


def test_metal_bright_gray_high_metallic():
    color = [(200, 200, 210)]  # bright gray -> metal
    est = detect_material(None, color)
    assert est.material_class == "metal"
    assert est.metallic is not None and est.metallic > 0.5


def test_roughness_from_smooth_geometry_is_low():
    # Thin flat plate: one bound axis much smaller than the others.
    geom = _box((0.0, 0.0, 0.0), (4.0, 0.02, 3.0), "plate")
    color = [(200, 200, 200)]
    est = detect_material(geom, color)
    assert est.roughness is not None and est.roughness < 0.5  # smooth


def test_detect_material_malformed_geometry_raises():
    with pytest.raises(ValueError):
        detect_material("not-a-geometry", [(128, 128, 128)])


def test_detect_material_malformed_color_raises():
    geom = _box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), "cube")
    with pytest.raises(ValueError):
        detect_material(geom, "not-a-list")


# --------------------------------------------------------------------------- reconstruct_texture


def test_reconstruct_texture_photos_surface_returns_texture_with_uv():
    geom = _box((0.0, 0.0, 0.0), (4.0, 3.0, 0.1), "wall")
    photos = [object(), object()]  # two photos
    poses = [object(), object()]
    tex = reconstruct_texture(geom, photos, poses)
    assert isinstance(tex, Texture)
    assert tex.texture_id.startswith("tex-")
    assert tex.resolution == (1024, 1024)
    assert len(tex.uv_mapping) == 4
    assert all(0.0 <= u <= 1.0 and 0.0 <= v <= 1.0 for u, v in tex.uv_mapping)
    assert 0.0 <= tex.seam_quality <= 1.0
    assert 0.0 <= tex.color_consistency <= 1.0
    assert tex.provenance is Provenance.ESTIMATED


def test_reconstruct_texture_no_photos_returns_none():
    geom = _box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), "cube")
    tex = reconstruct_texture(geom, None, None)
    assert tex is None
    tex = reconstruct_texture(geom, [], [])
    assert tex is None


def test_reconstruct_texture_malformed_surface_raises():
    with pytest.raises(ValueError):
        reconstruct_texture("not-a-geometry", [object()], [object()])


def test_reconstruct_texture_malformed_photos_raises():
    geom = _box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), "cube")
    with pytest.raises(ValueError):
        reconstruct_texture(geom, "not-a-list", [object()])


# --------------------------------------------------------------------------- export_material_to_worldir


def test_export_material_creates_worldir_material_entity():
    est = MaterialEstimate(
        material_class="concrete",
        albedo=(0.5, 0.5, 0.5),
        roughness=0.85,
        metallic=0.1,
        confidence=0.8,
        provenance=Provenance.ESTIMATED,
    )
    world = WorldIR()
    out = export_material_to_worldir(est, None, world)
    assert out is world
    assert len(world.materials) == 1
    mat = next(iter(world.materials.values()))
    assert isinstance(mat, Material)
    assert mat.class_name == "concrete"
    assert mat.color_rgb == (0.5, 0.5, 0.5)
    assert mat.provenance is Provenance.ESTIMATED
    assert mat.confidence == 0.8
    assert mat.surface_finish is SurfaceFinish.ROUGH  # roughness 0.85 > 0.66
    assert mat.properties.custom_properties["roughness"] == 0.85
    assert mat.properties.custom_properties["metallic"] == 0.1


def test_export_material_with_texture_creates_surface():
    est = MaterialEstimate(
        material_class="wood",
        albedo=(0.55, 0.27, 0.07),
        roughness=0.8,
        metallic=0.05,
        confidence=0.75,
        provenance=Provenance.ESTIMATED,
    )
    tex = Texture(resolution=(512, 512), uv_mapping=[(0, 0), (1, 0), (1, 1), (0, 1)])
    world = WorldIR()
    export_material_to_worldir(est, tex, world)
    assert len(world.materials) == 1
    assert len(world.surfaces) == 1
    surf = next(iter(world.surfaces.values()))
    assert isinstance(surf, Surface)
    assert surf.material_id == next(iter(world.materials.keys()))
    assert surf.custom_attributes["texture_id"] == tex.texture_id
    assert surf.custom_attributes["resolution"] == [512, 512]
    assert len(surf.custom_attributes["uv_mapping"]) == 4


def test_export_unknown_material_has_unknown_finish():
    est = MaterialEstimate(
        material_class="unknown",
        albedo=None,
        roughness=None,
        metallic=None,
        confidence=None,
        provenance=Provenance.ESTIMATED,
    )
    world = WorldIR()
    export_material_to_worldir(est, None, world)
    mat = next(iter(world.materials.values()))
    assert mat.class_name == "unknown"
    assert mat.surface_finish is SurfaceFinish.UNKNOWN
    assert mat.color_rgb == (0.5, 0.5, 0.5)  # neutral placeholder
    assert "roughness" not in mat.properties.custom_properties
    assert "metallic" not in mat.properties.custom_properties


def test_export_material_malformed_raises():
    est = MaterialEstimate(
        material_class="wood",
        albedo=(0.5, 0.5, 0.5),
        roughness=0.8,
        metallic=0.05,
        confidence=0.7,
        provenance=Provenance.ESTIMATED,
    )
    with pytest.raises(ValueError):
        export_material_to_worldir(est, None, None)
    with pytest.raises(ValueError):
        export_material_to_worldir(None, None, WorldIR())
