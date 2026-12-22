"""Administrative and informal places (docs/BUILD_SPEC.md section 16).

Places are not world entities: physical objects stay `Entity`, and places are
joined to a building only by location. Level numbers are stored; their names
come from a country file in config/places/.

Shapes are shapely geometries in WGS84 degrees, x = longitude, y = latitude.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import shapely
import yaml
from pyproj import Transformer
from shapely.geometry.base import BaseGeometry

_CONFIG_DIR = Path(__file__).resolve().parent.parent / "config" / "places"

# Shares this small are floating-point noise on a shared edge, not an overlap.
_NOISE_FRACTION = 1e-9


@dataclass(frozen=True)
class BoundarySource:
    id: str
    name: str
    url: str
    licence: str
    attribution: str
    year: int | None
    retrieved_at: str


@dataclass(frozen=True)
class Place:
    id: str  # "<source id>:<source's own id>"
    name: str
    system: Literal["administrative", "informal"]
    level: int | None  # 0 country ... 5; None for informal
    country: str  # ISO 3166-1 alpha-3
    source_id: str
    valid_from: str | None = None
    valid_to: str | None = None


@dataclass(frozen=True)
class PlaceRelation:
    child_id: str
    parent_id: str
    kind: Literal["within", "overlaps"]
    overlap_fraction: float  # share of the child's area inside the parent
    source_id: str  # the child's source


@lru_cache(maxsize=1)
def _level_names() -> dict[str, dict[int, str]]:
    names: dict[str, dict[int, str]] = {}
    for path in sorted(_CONFIG_DIR.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        names[data["country"]] = data["levels"]
    return names


def level_name(country: str, level: int) -> str | None:
    """What `country` calls this level, or None when that is not known."""
    return _level_names().get(country, {}).get(level)


@lru_cache(maxsize=1)
def _equal_area() -> Transformer:
    return Transformer.from_crs("EPSG:4326", "EPSG:6933", always_xy=True)


def _projected(place: Place, shape: BaseGeometry) -> BaseGeometry:
    """The shape in equal-area metres. An unmeasurable shape is refused."""
    projected = shapely.transform(shape, _equal_area().transform, interleaved=False)
    if not projected.is_valid or not projected.area > 0:
        raise ValueError(f"place {place.id}: shape is invalid or has no area")
    return projected


def relations_from_geometry(
    children: Sequence[tuple[Place, BaseGeometry]],
    parents: Sequence[tuple[Place, BaseGeometry]],
    *,
    within_at: float = 0.98,
) -> list[PlaceRelation]:
    """Relate each child to every parent that holds part of its area.

    A share of `within_at` or more is "within", less is "overlaps". Places that
    only touch are not related.
    """
    projected_parents = [(place, _projected(place, shape)) for place, shape in parents]
    relations: list[PlaceRelation] = []
    for child, child_shape in children:
        area = _projected(child, child_shape)
        for parent, parent_area in projected_parents:
            fraction = min(area.intersection(parent_area).area / area.area, 1.0)
            if fraction <= _NOISE_FRACTION:
                continue
            kind: Literal["within", "overlaps"] = "within" if fraction >= within_at else "overlaps"
            relations.append(PlaceRelation(child.id, parent.id, kind, fraction, child.source_id))
    return relations
