"""GE04: import one user-supplied GeoTIFF elevation tile into the terrain grid.

The tile format chosen for GE04 is single-band GeoTIFF, read with Pillow
(already a declared core dependency in pyproject.toml; rasterio/GDAL/tifffile
are not declared and are not used). Heights must land on
``TerrainElevationGrid`` unchanged, the caller-supplied provenance
(source / licence / year / stated vertical accuracy) must be stored on the
grid, and missing cells (the file's nodata value, NaN, or non-finite) must
stay missing -- never filled with 0.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from PIL.TiffImagePlugin import ImageFileDirectory_v2

from geo.terrain import TerrainElevationGrid, import_elevation_tile_geotiff

# (10.5, sentinel, 12) / (30, 40.25, NaN): two missing cells, neither is 0.
ARR = np.array([[10.5, -9999.0, 12.0], [30.0, 40.25, np.nan]], dtype=np.float32)
META = {
    "source": "Synthetic DEM tile (test fixture)",
    "licence": "CC0-1.0 (test fixture)",
    "year": 2020,
    "vertical_accuracy_m": 2.5,
}


def _write_geotiff(path, arr=ARR, *, with_geotags=True, with_crs=True, nodata="-9999",
                   scale=(30.0, 30.0, 0.0), mode="F", raster_type=None, epsg=32633):
    # Pillow infers an unknown TIFF tag type as UNDEFINED, which cannot carry
    # the DOUBLE pixel-scale / tiepoint values, so set the tag types
    # explicitly (12 = DOUBLE, 3 = SHORT, 2 = ASCII in the TIFF spec).
    ifd = ImageFileDirectory_v2()
    if with_geotags:
        ifd[33550] = scale  # ModelPixelScaleTag
        ifd.tagtype[33550] = 12
        ifd[33922] = (0, 0, 0, 500000.0, 4000000.0, 0)  # ModelTiepointTag
        ifd.tagtype[33922] = 12
    if with_crs:
        if raster_type is None:
            ifd[34735] = (1, 1, 0, 1, 3072, 0, 1, epsg)  # GeoKeyDirectory: EPSG:32633
        else:
            # Second key: RasterTypeGeoKey 1025 (1=PixelIsArea, 2=PixelIsPoint).
            ifd[34735] = (1, 1, 0, 2, 3072, 0, 1, 32633, 1025, 0, 1, raster_type)
        ifd.tagtype[34735] = 3
    if nodata is not None:
        ifd[42113] = str(nodata)  # GDAL_NODATA
        ifd.tagtype[42113] = 2
    Image.fromarray(arr, mode=mode).save(str(path), tiffinfo=ifd)
    return path


def test_heights_land_on_grid_with_file_bounds_and_crs(tmp_path):
    path = _write_geotiff(tmp_path / "tile.tif")

    grid = import_elevation_tile_geotiff(path, **META)

    assert isinstance(grid, TerrainElevationGrid)
    # Raster order preserved exactly as written in the file.
    assert grid.elevation[0, 0] == pytest.approx(10.5)
    assert grid.elevation[0, 2] == pytest.approx(12.0)
    assert grid.elevation[1, 0] == pytest.approx(30.0)
    assert grid.elevation[1, 1] == pytest.approx(40.25)
    # Bounds from tiepoint (500000, 4000000) at 30 m over a 3x2 raster.
    assert grid.bounds == pytest.approx((500000.0, 3999940.0, 500090.0, 4000000.0))
    assert grid.resolution_m == pytest.approx(30.0)
    assert grid.crs == "EPSG:32633"
    assert grid.nodata == pytest.approx(-9999.0)


def test_missing_cells_stay_missing_and_are_counted(tmp_path):
    path = _write_geotiff(tmp_path / "tile.tif")

    grid = import_elevation_tile_geotiff(path, **META)

    # The nodata sentinel cell keeps its file value -- it is not swapped for 0.
    assert grid.elevation[0, 1] == pytest.approx(-9999.0)
    assert grid.elevation[0, 1] != 0.0
    # The NaN cell stays NaN -- also not swapped for 0.
    assert np.isnan(grid.elevation[1, 2])
    # One sentinel + one NaN = two missing cells.
    assert grid.missing_cell_count == 2
    assert grid.valid_cell_count == 4


def test_supplied_provenance_is_stored_on_grid(tmp_path):
    path = _write_geotiff(tmp_path / "tile.tif")

    grid = import_elevation_tile_geotiff(path, **META)

    assert grid.elevation_source == "Synthetic DEM tile (test fixture)"
    assert grid.elevation_licence == "CC0-1.0 (test fixture)"
    assert grid.elevation_year == 2020
    assert grid.vertical_accuracy_m == pytest.approx(2.5)


@pytest.mark.parametrize(
    "override",
    [
        {"source": ""},
        {"source": "   "},
        {"licence": ""},
        {"licence": None},
        {"year": 0},
        {"year": "2020"},
        {"year": 2020.5},
        {"year": True},
        {"vertical_accuracy_m": 0},
        {"vertical_accuracy_m": -1.0},
        {"vertical_accuracy_m": float("nan")},
        {"vertical_accuracy_m": float("inf")},
        {"vertical_accuracy_m": "2.5"},
    ],
)
def test_invalid_metadata_is_refused(tmp_path, override):
    path = _write_geotiff(tmp_path / "tile.tif")
    meta = {**META, **override}

    with pytest.raises(ValueError):
        import_elevation_tile_geotiff(path, **meta)


def test_tile_without_georeferencing_is_refused(tmp_path):
    path = _write_geotiff(tmp_path / "plain.tif", with_geotags=False)

    with pytest.raises(ValueError, match="georeferenc|tiepoint|pixel"):
        import_elevation_tile_geotiff(path, **META)


def test_tile_without_stated_crs_is_refused(tmp_path):
    path = _write_geotiff(tmp_path / "nocrs.tif", with_crs=False)

    with pytest.raises(ValueError, match="CRS"):
        import_elevation_tile_geotiff(path, **META)


def test_tile_without_nodata_value_is_refused(tmp_path):
    path = _write_geotiff(tmp_path / "nonodata.tif", nodata=None)

    with pytest.raises(ValueError, match="nodata"):
        import_elevation_tile_geotiff(path, **META)


def test_tile_with_unequal_pixel_scale_is_refused(tmp_path):
    path = _write_geotiff(tmp_path / "stretched.tif", scale=(30.0, 15.0, 0.0))

    with pytest.raises(ValueError, match="pixel"):
        import_elevation_tile_geotiff(path, **META)


def test_multiband_tile_is_refused(tmp_path):
    path = tmp_path / "rgb.tif"
    Image.fromarray(np.zeros((2, 3, 3), dtype=np.uint8)).save(str(path))

    with pytest.raises(ValueError):
        import_elevation_tile_geotiff(path, **META)


def test_non_tiff_tile_is_refused(tmp_path):
    path = tmp_path / "tile.png"
    Image.fromarray(np.zeros((2, 3), dtype=np.uint8)).save(str(path))

    with pytest.raises(ValueError):
        import_elevation_tile_geotiff(path, **META)


def test_palette_mode_tile_is_refused(tmp_path):
    # Mode "P" values are palette indices (0..5 here), not heights; importing
    # them as elevations would be silent corruption.
    arr = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint8)
    path = _write_geotiff(tmp_path / "palette.tif", arr=arr, mode="P")

    with pytest.raises(ValueError, match="mode"):
        import_elevation_tile_geotiff(path, **META)


def test_pixel_is_point_tile_is_refused(tmp_path):
    # RasterTypeGeoKey 1025 = 2 (PixelIsPoint): tiepoint refers to a pixel
    # centre, not a pixel corner, so PixelIsArea bounds would be off by
    # half a cell. Refused rather than silently misplacing the tile.
    path = _write_geotiff(tmp_path / "point.tif", raster_type=2)

    with pytest.raises(ValueError, match="PixelIsPoint|1025"):
        import_elevation_tile_geotiff(path, **META)


@pytest.mark.parametrize("epsg", [4326, 2263, 1])  # degrees; US survey feet; not a CRS
def test_tile_not_measured_in_metres_is_refused(tmp_path, epsg):
    """``resolution_m`` feeds slopes: a degree or foot cell size stored there would make them wrong."""
    path = _write_geotiff(tmp_path / "tile.tif", epsg=epsg)

    with pytest.raises(ValueError, match="metres"):
        import_elevation_tile_geotiff(path, **META)


def test_missing_heights_never_become_slopes_or_spread_through_the_mesh(tmp_path):
    from geo.terrain import generate_terrain_mesh_from_grid
    from geo.terrain_analysis import analyze_terrain_hydrology

    grid = import_elevation_tile_geotiff(_write_geotiff(tmp_path / "tile.tif"), **META)

    with pytest.raises(ValueError, match="2 cells have no height"):
        analyze_terrain_hydrology(grid)
    assert np.isfinite(generate_terrain_mesh_from_grid(grid).vertices).all()
