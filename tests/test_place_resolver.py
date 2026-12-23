"""PL03: which place is a position in? (docs/BUILD_SPEC.md section 16).

Two square districts share the meridian 77 E. Test positions are laid out in
metres with a geodesic, independently of the projection the resolver uses.
"""

import pytest
from pyproj import Geod
from shapely.geometry import box

from geo.place_resolver import PlaceIndex, resolve
from world_ir.places import Place

_GEOD = Geod(ellps="WGS84")
_NORTH, _WEST, _EAST = 0, 270, 90


def _district(name: str, source: str = "src") -> Place:
    return Place(f"{source}:{name}", name, "administrative", 2, "IND", source)


WEST = _district("west")
EAST = _district("east")
INDEX = PlaceIndex(((WEST, box(76.0, 28.0, 77.0, 29.0)), (EAST, box(77.0, 28.0, 78.0, 29.0))))


def _from_border(metres: float, azimuth: float = _WEST) -> tuple[float, float]:
    """(lat, lon) this far from the shared border, half way along it."""
    lon, lat, _ = _GEOD.fwd(77.0, 28.5, azimuth, metres)
    return lat, lon


def _one(lat, lon, accuracy_m, index=INDEX, level=2):
    (match,) = resolve(lat, lon, accuracy_m, index, [level])
    assert match.level == level
    return match


def test_far_from_the_border_is_inside():
    match = _one(*_from_border(5000), accuracy_m=10)
    assert (match.status, match.place, match.candidates) == ("inside", WEST, ())
    assert match.distance_to_border_m == pytest.approx(5000, abs=1)


def test_closer_to_the_border_than_the_accuracy_is_uncertain():
    match = _one(*_from_border(5), accuracy_m=10)
    assert (match.status, match.place) == ("uncertain", None)
    assert match.candidates == (EAST, WEST)
    assert match.distance_to_border_m == pytest.approx(5, abs=0.1)


def test_unknown_accuracy_is_uncertain():
    match = _one(*_from_border(5000), accuracy_m=None)
    assert (match.status, match.place, match.candidates) == ("uncertain", None, (WEST,))
    assert match.reason == "position accuracy unknown"


def test_in_the_sea_is_none():
    match = _one(15.0, 65.0, accuracy_m=10)
    assert (match.status, match.place, match.candidates) == ("none", None, ())
    assert match.distance_to_border_m is None


@pytest.mark.parametrize("accuracy_m", [10, 0, None])
def test_exactly_on_the_border_is_uncertain(accuracy_m):
    match = _one(28.5, 77.0, accuracy_m)
    assert match.status == "uncertain"
    assert match.candidates == (EAST, WEST)


def test_a_level_with_no_data_says_so():
    match = _one(28.5, 76.5, 10, level=3)
    assert (match.status, match.reason) == ("none", "no boundary data imported")


def test_one_match_per_level_in_the_order_asked():
    matches = resolve(*_from_border(5000), 10, INDEX, [3, 2])
    assert [(m.level, m.status) for m in matches] == [(3, "none"), (2, "inside")]


def test_just_outside_every_border_but_within_accuracy_is_uncertain():
    lon, lat, _ = _GEOD.fwd(78.0, 28.5, _EAST, 5)
    match = _one(lat, lon, accuracy_m=10)
    assert (match.status, match.candidates) == ("uncertain", (EAST,))


def test_disagreeing_sources_are_both_candidates():
    other = _district("west-again", source="other")
    index = PlaceIndex(INDEX.entries + ((other, box(76.0, 28.0, 76.99, 29.0)),))
    match = _one(*_from_border(5000), accuracy_m=10, index=index)
    assert (match.status, match.place) == ("uncertain", None)
    assert match.candidates == (other, WEST)


def test_distance_follows_a_long_parallel_border_not_a_chord():
    # A 2 degree wide edge along 28 N: joining only its projected ends would
    # put the border hundreds of metres from where the shape says it is.
    place = _district("wide")
    index = PlaceIndex(((place, box(76.0, 28.0, 78.0, 29.0)),))
    lon, lat, _ = _GEOD.fwd(77.0, 28.0, _NORTH, 20)
    match = _one(lat, lon, accuracy_m=10, index=index)
    assert match.status == "inside"
    assert match.distance_to_border_m == pytest.approx(20, abs=0.5)


@pytest.mark.parametrize(
    "lat, lon, accuracy_m",
    [(91, 0, 1), (0, 181, 1), (0, 0, -1), (0, 0, float("nan"))],
)
def test_impossible_positions_are_refused(lat, lon, accuracy_m):
    with pytest.raises(ValueError):
        resolve(lat, lon, accuracy_m, INDEX, [2])
