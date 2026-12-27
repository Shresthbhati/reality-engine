"""GeoJSON (GIS) exporter: one Polygon FEATURE per box entity -- its plan-view (XY) footprint.

Honesty rules:
  - WorldIR carries no georeference. By default the coordinates are the world's own LOCAL METRES and the document says
    so (top-level "worldir.frame", a named non-geographic "crs"). That is NOT RFC 7946 (which requires WGS84 lon/lat):
    a GIS must be told where the world is.
  - When the caller supplies ``origin_lonlat`` (the lon/lat of local (0, 0)) the footprints are projected to WGS84
    (EPSG:4326) with ``pyproj`` using an azimuthal equidistant (``aeqd``, WGS84) projection centred on the origin,
    ASSUMING local +x = east and +y = north (only the caller knows that); the document records both the assumption
    and the projection.
  - Height and base elevation are properties, not geometry (GeoJSON footprints are 2-D here).
  - Entities without a position or real bounds are skipped with a reason (see exporters/boxes.py).
"""

from __future__ import annotations

import json
import math

from exporters.boxes import collect_boxes, make_report
from exporters.report import scale_statement


def _validate_origin(origin_lonlat: tuple[float, float]) -> tuple[float, float]:
    if isinstance(origin_lonlat, (str, bytes)):
        raise ValueError(f"origin_lonlat {origin_lonlat!r} is not a valid (lon, lat)")
    try:
        items = list(origin_lonlat)
    except TypeError as exc:
        raise ValueError(f"origin_lonlat {origin_lonlat!r} is not a valid (lon, lat)") from exc
    if len(items) != 2 or isinstance(items[0], bool) or isinstance(items[1], bool):
        raise ValueError(f"origin_lonlat {origin_lonlat!r} is not a valid (lon, lat)")
    try:
        lon0, lat0 = float(items[0]), float(items[1])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"origin_lonlat {origin_lonlat!r} is not a valid (lon, lat)") from exc
    if not (math.isfinite(lon0) and math.isfinite(lat0)):
        raise ValueError(f"origin_lonlat {origin_lonlat!r} is not a valid (lon, lat)")
    if not (-180.0 <= lon0 <= 180.0 and -90.0 <= lat0 <= 90.0):
        raise ValueError(f"origin_lonlat {origin_lonlat!r} is not a valid (lon, lat)")
    return lon0, lat0


def _make_transformer(origin: tuple[float, float]):
    try:
        from pyproj import CRS, Transformer
    except ImportError as exc:
        raise RuntimeError("pyproj is required to project GeoJSON export coordinates to WGS84") from exc
    lon0, lat0 = origin
    aeqd_crs = CRS.from_proj4(f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m +no_defs")
    return Transformer.from_crs(aeqd_crs, "EPSG:4326", always_xy=True)


def _project_xy(x: float, y: float, transformer) -> list:
    lon, lat = transformer.transform(x, y)
    if not (math.isfinite(lon) and math.isfinite(lat)):
        raise ValueError(f"projected coordinate ({lon!r}, {lat!r}) for local ({x!r}, {y!r}) is not finite")
    return [round(float(lon), 9), round(float(lat), 9)]


def export_to_geojson(world, origin_lonlat: tuple[float, float] | None = None) -> dict:
    return _build(world, origin_lonlat)[0]


def _build(world, origin_lonlat):
    boxes, skipped, reasons = collect_boxes(world)
    origin = _validate_origin(origin_lonlat) if origin_lonlat is not None else None
    transformer = _make_transformer(origin) if origin is not None else None
    features = []
    for b in boxes:
        (x0, y0, z0), (x1, y1, z1) = b.min, b.max
        ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]       # counter-clockwise, closed
        coords = [_project_xy(x, y, transformer) if transformer is not None else [round(x, 6), round(y, 6)]
                  for x, y in ring]
        features.append({
            "type": "Feature", "id": b.id,
            "geometry": {"type": "Polygon", "coordinates": [coords]},
            "properties": {"name": b.name, "worldir_type": b.type, "worldir_provenance": b.provenance,
                           "worldir_confidence": b.confidence, "base_elevation_m": round(z0, 6),
                           "height_m": round(z1 - z0, 6)},
        })
    if origin is None:
        meta = {"frame": "local metres, Z-up; NOT georeferenced",
                "note": "coordinates are the world's own local metres, not WGS84 lon/lat; supply origin_lonlat to project"}
        doc = {"type": "FeatureCollection",
               "crs": {"type": "name", "properties": {"name": "urn:worldir:crs:local-metres"}},
               "worldir": meta, "features": features}
    else:
        doc = {"type": "FeatureCollection",
               "worldir": {"frame": "WGS84 lon/lat (EPSG:4326)", "origin_lonlat": list(origin),
                           "assumption": "local +x = east, +y = north",
                           "projection": "pyproj azimuthal equidistant (aeqd, WGS84) to EPSG:4326"},
               "features": features}
    doc["worldir"]["scale"] = scale_statement(world)
    return doc, boxes, skipped, reasons


def export_to_geojson_with_report(world, artifact_store=None, origin_lonlat: tuple[float, float] | None = None):
    doc, boxes, skipped, reasons = _build(world, origin_lonlat)
    content = json.dumps(doc, sort_keys=True, indent=1)
    return content, make_report("geojson", world, content, boxes, skipped, reasons)
