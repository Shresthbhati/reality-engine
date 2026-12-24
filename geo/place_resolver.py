"""Which administrative places hold a position? (docs/BUILD_SPEC.md section 16).

A position is "inside" a place only when it is farther from that place's border
than its own accuracy and no other place at the level claims it. Everything
else is "uncertain" (with the candidates) or "none". Shapes are WGS84 degrees,
x = longitude, y = latitude. Shapes crossing the antimeridian are not handled.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import shapely
from pyproj import Proj
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

from world_ir.places import Place

# An edge is straight in degrees, not in the local projection: cut long edges
# (0.01 degree is at most about 1.1 km) before projecting, so they keep their line.
_DENSIFY_DEG = 0.01
# Least metres in one degree of latitude; used only to pad the box filter generously.
_MIN_M_PER_DEG = 110_000.0


@dataclass(frozen=True)
class PlaceIndex:
    """The places to search, each with its shape. Every level held here has data."""

    entries: tuple[tuple[Place, BaseGeometry], ...]

    def has_level(self, level: int) -> bool:
        return any(place.level == level for place, _ in self.entries)

    def near(
        self, level: int, lat: float, lon: float, pad_m: float
    ) -> list[tuple[Place, BaseGeometry]]:
        """Box filter: entries of a level whose bounding box is within `pad_m`."""
        pad_lat = pad_m / _MIN_M_PER_DEG
        widest = math.cos(math.radians(min(abs(lat) + pad_lat, 90.0)))
        pad_lon = pad_lat / widest if widest > 1e-6 else 360.0
        found = []
        for place, shape in self.entries:
            if place.level != level:
                continue
            min_lon, min_lat, max_lon, max_lat = shape.bounds
            if (
                min_lat - pad_lat <= lat <= max_lat + pad_lat
                and min_lon - pad_lon <= lon <= max_lon + pad_lon
            ):
                found.append((place, shape))
        return found


@dataclass(frozen=True)
class PlaceMatch:
    level: int
    status: Literal["inside", "uncertain", "none"]
    place: Place | None  # only when status == "inside"
    candidates: tuple[Place, ...]  # when uncertain
    distance_to_border_m: float | None  # to the nearest border of those places
    reason: str


def _border_distance_m(shape: BaseGeometry, to_local: Proj) -> float:
    """Metres from the position (the projection's origin) to the shape's border."""
    border = shapely.segmentize(shape.boundary, _DENSIFY_DEG)
    return shapely.transform(border, to_local, interleaved=False).distance(Point(0.0, 0.0))


def _resolve_level(
    level: int, point: Point, accuracy_m: float | None, index: PlaceIndex, to_local: Proj
) -> PlaceMatch:
    def none(reason: str) -> PlaceMatch:
        return PlaceMatch(level, "none", None, (), None, reason)

    if not index.has_level(level):
        return none("no boundary data imported")

    hits: list[tuple[Place, float, bool]] = []  # place, metres to border, strictly inside
    for place, shape in index.near(level, point.y, point.x, accuracy_m or 0.0):
        covered = shape.covers(point)  # includes the border itself
        distance = _border_distance_m(shape, to_local)
        if covered or (accuracy_m is not None and distance <= accuracy_m):
            hits.append((place, distance, shape.contains(point)))
    if not hits:
        return none("no boundary contains the point")

    hits.sort(key=lambda hit: hit[0].id)
    nearest = min(distance for _, distance, _ in hits)
    if accuracy_m is None:
        reason = "position accuracy unknown"
    elif nearest <= accuracy_m or not all(inside for _, _, inside in hits):
        reason = "within position accuracy of a border"
    elif len(hits) > 1:
        reason = "more than one boundary contains the point"
    else:
        return PlaceMatch(
            level,
            "inside",
            hits[0][0],
            (),
            nearest,
            "farther from the border than the position accuracy",
        )
    candidates = tuple(place for place, _, _ in hits)
    return PlaceMatch(level, "uncertain", None, candidates, nearest, reason)


def resolve(
    lat: float, lon: float, accuracy_m: float | None, index: PlaceIndex, levels: Sequence[int]
) -> list[PlaceMatch]:
    """One match for each level asked, in that order.

    `lat` and `lon` are WGS84 degrees; `accuracy_m` is the radius in metres the
    position is good to, or None when that is not known.
    """
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise ValueError(f"not a position: lat={lat}, lon={lon}")
    if accuracy_m is not None and not (math.isfinite(accuracy_m) and accuracy_m >= 0):
        raise ValueError(f"accuracy_m must be a distance in metres or None, not {accuracy_m}")
    # Azimuthal equidistant about the position: distances from it are true metres.
    to_local = Proj(proj="aeqd", lat_0=lat, lon_0=lon, datum="WGS84")
    point = Point(lon, lat)
    return [_resolve_level(level, point, accuracy_m, index, to_local) for level in levels]
