"""Administrative borders from geoBoundaries (docs/BUILD_SPEC.md section 16).

Rows go to `boundary_sources`, `places` and `place_relations`; shapes to
``<WORLDSTORE_ROOT>/boundaries/<source>/<content hash>/<n>.geojson``. A changed download gets a new
directory, the database moves to it in one transaction, and only then is the old one removed. If the commit
fails the old rows still point at the old files; the new directory is unused and the next successful import
removes it. Every file is compared before it is referenced and put in place by rename, so what an
interrupted run left behind is never trusted. Shapes are WGS84 degrees, x = longitude, y = latitude.

A replaced source's relations are removed with its places, including relations other sources made to them;
only administrative relations are rebuilt here.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import httpx
import shapely
from shapely.geometry import mapping, shape
from shapely.geometry.base import BaseGeometry
from sqlalchemy import and_, delete, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.models import BoundarySourceRow, PlaceRelationRow, PlaceRow
from world_ir.places import BoundarySource, Place, relations_from_geometry

if os.name == "nt":
    import msvcrt
else:
    import fcntl

API = "https://www.geoboundaries.org/api/current/gbOpen/{country}/ADM{level}/"
#: every hop of every request must be https to exactly one of these (geoBoundaries, and GitHub where it redirects)
ALLOWED_HOSTS = frozenset({
    "www.geoboundaries.org", "geoboundaries.org", "github.com", "raw.githubusercontent.com",
    "media.githubusercontent.com", "objects.githubusercontent.com",
})
MAX_BYTES = 500 * 1024 * 1024
_MAX_REPLY = 1024 * 1024
_MAX_HOPS = 5


class BoundaryError(Exception):
    """An import that must not happen; the message says why."""


@dataclass(frozen=True)
class Level:
    """What the API says about one country and level, before anything is downloaded."""

    country: str
    level: int
    source: BoundarySource
    unusable_year: str = ""  # what the reply said, when it was not a year


@dataclass
class Report:
    places: dict[str, int] = field(default_factory=dict)  # source id -> imported
    repaired: int = 0
    skipped: int = 0  # no usable polygon, or no name
    relations: int = 0
    unrelatable: int = 0  # pairs whose area could not be measured


def check_request(country: str, level: int) -> None:
    """Both reach a URL and a directory name, so nothing but these forms is accepted."""
    if not re.fullmatch(r"[A-Z]{3}", country):
        raise BoundaryError(f"country must be an ISO 3166-1 alpha-3 code such as IND, not {country!r}")
    if level not in range(6):
        raise BoundaryError(f"level must be 0 to 5, not {level!r}")


@contextmanager
def import_lock(root: Path) -> Iterator[None]:
    """One import at a time per WORLDSTORE_ROOT; a second one fails at once. The operating system drops the lock
    when its process dies, so the file left behind blocks nothing."""
    path = Path(root) / "boundaries" / ".import.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:  # closing it releases the lock
        try:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise BoundaryError(f"another import is running (it holds {path}); try again when it has ended") from exc
        yield


# -- network -----------------------------------------------------------------


def _checked(url: httpx.URL) -> httpx.URL:
    if url.scheme != "https" or url.host not in ALLOWED_HOSTS or url.userinfo or url.port not in (None, 443):
        raise BoundaryError(f"refused address: {url}")
    return url


def http_client() -> httpx.Client:
    """No proxies, netrc or certificate overrides from the environment, and no redirects the check does not see."""
    return httpx.Client(timeout=60.0, trust_env=False, follow_redirects=False,
                        headers={"User-Agent": "reality-engine-boundary-import"})


@contextmanager
def _follow(client: httpx.Client, method: str, url: str) -> Iterator[httpx.Response]:
    """The final 200 response; every address is checked before it is requested."""
    try:
        target = httpx.URL(url)
        for _ in range(_MAX_HOPS):
            with client.stream(method, _checked(target), follow_redirects=False) as response:
                if response.is_redirect:
                    target = target.join(response.headers["location"])
                    continue
                if response.status_code != 200:
                    raise BoundaryError(f"HTTP {response.status_code} from {target}")
                yield response
                return
    except (httpx.HTTPError, httpx.InvalidURL, KeyError, UnicodeError) as exc:
        raise BoundaryError(f"download failed for {url}: {type(exc).__name__}: {exc}") from exc
    raise BoundaryError(f"too many redirects from {url}")


def fetch(client: httpx.Client, url: str, *, limit: int = MAX_BYTES) -> bytes:
    body = bytearray()
    with _follow(client, "GET", url) as response:
        for chunk in response.iter_bytes():
            body += chunk
            if len(body) > limit:
                raise BoundaryError(f"over the size limit of {limit} bytes: {url}")
    return bytes(body)


def download_size(client: httpx.Client, url: str) -> int | None:
    with _follow(client, "HEAD", url) as response:
        value = response.headers.get("content-length", "")
    return int(value) if value.isdigit() else None


def describe(client: httpx.Client, country: str, level: int) -> Level:
    check_request(country, level)
    url = API.format(country=country, level=level)
    try:
        meta = json.loads(fetch(client, url, limit=_MAX_REPLY))
    except ValueError as exc:
        raise BoundaryError(f"not JSON: {url}") from exc

    def text(key: str) -> str:
        value = meta.get(key) if isinstance(meta, dict) else None
        return value.strip() if isinstance(value, str) else ""

    if not text("boundaryLicense"):
        raise BoundaryError(f"no licence in the reply for {country} ADM{level}: refused")
    if text("boundaryISO") != country or text("boundaryType") != f"ADM{level}":
        raise BoundaryError(f"the reply is not about {country} ADM{level}")
    if not text("gjDownloadURL"):
        raise BoundaryError(f"no GeoJSON address in the reply for {country} ADM{level}")
    sent = meta.get("boundaryYearRepresented")
    year = str(sent).strip() if type(sent) in (int, str) else ""  # not bool, float or list
    year = year if re.fullmatch(r"[0-9]{4}", year) else ""
    provider = text("boundarySource")
    source = BoundarySource(
        id=f"geoboundaries-{country}-ADM{level}",
        name=f"geoBoundaries gbOpen {country} ADM{level}",
        url=text("gjDownloadURL"),
        licence=text("boundaryLicense"),
        attribution=f"{provider}, via geoBoundaries" if provider else "geoBoundaries",
        year=int(year) if year else None,
        retrieved_at=datetime.now(timezone.utc).isoformat(),
    )
    return Level(country, level, source, "" if year or sent is None else repr(sent)[:80])


# -- shapes ------------------------------------------------------------------


def _polygons(geometry: BaseGeometry) -> BaseGeometry:
    """Only the parts that have an area (make_valid can leave lines and points behind)."""
    parts, stack = [], [geometry]
    while stack:
        part = stack.pop()
        if part.geom_type == "Polygon":
            parts.append(part)
        else:
            stack.extend(getattr(part, "geoms", ()))
    return shapely.union_all(parts)


def _parse(level: Level, data: bytes, report: Report) -> list[tuple[str, str, BaseGeometry]]:
    """(own id, name, valid polygon) for each usable feature."""
    label = level.source.name
    try:
        features = [(f["properties"], f["geometry"]) for f in json.loads(data)["features"]]
    except (ValueError, KeyError, TypeError) as exc:
        raise BoundaryError(f"{label}: not a GeoJSON FeatureCollection") from exc
    found: list[tuple[str, str, BaseGeometry]] = []
    seen: set[str] = set()
    for props, raw in features:
        sent_id = props.get("shapeID") if isinstance(props, dict) else None
        own_id = sent_id.strip() if isinstance(sent_id, str) else ""
        if not own_id or own_id in seen or len(own_id) > 100:
            raise BoundaryError(f"{label}: missing, non-text, repeated or oversized shapeID {repr(sent_id)[:100]}")
        seen.add(own_id)
        sent_name = props.get("shapeName")
        name = sent_name.strip() if isinstance(sent_name, str) else ""  # no name: skipped and counted below
        try:
            geometry = shape(raw)
            repaired = not geometry.is_valid
            if repaired:
                geometry = shapely.make_valid(geometry)
            geometry = _polygons(geometry)
        except (AttributeError, KeyError, IndexError, TypeError, ValueError, shapely.errors.ShapelyError):
            report.skipped += 1
            continue
        if geometry.is_empty or not geometry.area > 0 or not name:
            report.skipped += 1
            continue
        west, south, east, north = geometry.bounds
        if not (-180 <= west <= east <= 180 and -90 <= south <= north <= 90):
            raise BoundaryError(f"{label}: coordinates are not longitude/latitude")
        report.repaired += repaired
        found.append((own_id, name, geometry))
    if not found:
        raise BoundaryError(f"{label}: no usable shapes")
    return found


def load_shape(root: Path, geometry_path: str) -> BaseGeometry:
    """The shape a `places.geometry_path` names (relative to WORLDSTORE_ROOT)."""
    base = (Path(root) / "boundaries").resolve()
    path = (Path(root) / geometry_path).resolve()
    if not path.is_relative_to(base):
        raise BoundaryError(f"not a boundary file: {geometry_path}")
    return shape(json.loads(path.read_text(encoding="utf-8")))


def to_place(row: PlaceRow) -> Place:
    return Place(row.id, row.name, row.system, row.level, row.country, row.source_id, row.valid_from, row.valid_to)


def _write(root: Path, source_id: str, digest: str, shapes: list[BaseGeometry]) -> list[str]:
    """Make the directory hold exactly these shapes, each put in place by rename. Returns paths under `root`."""
    folder = root / "boundaries" / source_id / digest
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for n, geometry in enumerate(shapes):
        path = folder / f"{n:06d}.geojson"
        content = json.dumps(mapping(geometry)).encode("utf-8")
        if not (path.is_file() and path.read_bytes() == content):
            temporary = folder / f"{path.name}.tmp-{os.getpid()}"
            temporary.write_bytes(content)
            os.replace(temporary, path)
        paths.append(path.relative_to(root).as_posix())
    return paths


# -- database ----------------------------------------------------------------


async def _relate(session: AsyncSession, root: Path, country: str, report: Report) -> None:
    """Each level's places against the nearest level above that has data."""
    rows = (await session.scalars(
        select(PlaceRow).where(PlaceRow.country == country, PlaceRow.system == "administrative",
                               PlaceRow.level.is_not(None)).order_by(PlaceRow.id))).all()
    by_level: dict[int, list[tuple[Place, BaseGeometry]]] = {}
    for row in rows:
        by_level.setdefault(row.level, []).append((to_place(row), load_shape(root, row.geometry_path)))
    levels = sorted(by_level)
    for above, below in zip(levels, levels[1:]):
        parents = by_level[above]
        tree = shapely.STRtree([geometry for _, geometry in parents])
        for child in by_level[below]:
            # ponytail: the child is reprojected once per nearby parent; cache projections if imports get slow
            for index in sorted(tree.query(child[1], predicate="intersects")):
                try:
                    found = relations_from_geometry([child], [parents[index]])
                except ValueError:
                    report.unrelatable += 1
                    continue
                for r in found:
                    session.add(PlaceRelationRow(child_id=r.child_id, parent_id=r.parent_id, kind=r.kind,
                                                 overlap_fraction=r.overlap_fraction, source_id=r.source_id))
                    report.relations += 1


async def import_levels(session: AsyncSession, root: Path, downloads: list[tuple[Level, bytes]], *,
                        locked: bool = False) -> Report:
    """Replace the given sources with these downloads, in one transaction (committed here), under `import_lock`
    from the first read to the last removed folder. `locked`: the caller already holds it."""
    with nullcontext() if locked else import_lock(root):
        return await _import(session, Path(root), downloads)


async def _import(session: AsyncSession, root: Path, downloads: list[tuple[Level, bytes]]) -> Report:
    report = Report()
    parsed = [(level, hashlib.sha256(data).hexdigest()[:16], _parse(level, data, report))
              for level, data in downloads]
    countries = sorted({level.country for level, _, _ in parsed})
    sources = [level.source.id for level, _, _ in parsed]

    # Relations go first, so no row ever points at a missing place (nothing relies on the database for that: SQLite
    # does not enforce foreign keys). Dropped: whatever touches a replaced place, and the countries'
    # administrative relations, which are rebuilt below from the levels then present.
    replaced = select(PlaceRow.id).where(PlaceRow.source_id.in_(sources))
    rebuilt = select(PlaceRow.id).where(PlaceRow.country.in_(countries), PlaceRow.system == "administrative")
    await session.execute(delete(PlaceRelationRow).where(or_(
        PlaceRelationRow.child_id.in_(replaced), PlaceRelationRow.parent_id.in_(replaced),
        and_(PlaceRelationRow.child_id.in_(rebuilt), PlaceRelationRow.parent_id.in_(rebuilt)))))
    await session.execute(delete(PlaceRow).where(PlaceRow.source_id.in_(sources)))
    await session.execute(delete(BoundarySourceRow).where(BoundarySourceRow.id.in_(sources)))

    for level, digest, features in parsed:
        source = level.source
        session.add(BoundarySourceRow(**vars(source)))
        await session.flush()
        paths = _write(root, source.id, digest, [geometry for _, _, geometry in features])
        for (own_id, name, geometry), path in zip(features, paths):
            west, south, east, north = geometry.bounds
            session.add(PlaceRow(
                id=f"{source.id}:{own_id}", name=name, system="administrative", level=level.level,
                country=level.country, source_id=source.id, min_lat=south, max_lat=north, min_lon=west,
                max_lon=east, geometry_path=path))
        report.places[source.id] = len(features)
        await session.flush()
    for country in countries:
        await _relate(session, root, country, report)
    await session.commit()

    for level, digest, _ in parsed:  # only now is the previous version unused
        for old in (root / "boundaries" / level.source.id).iterdir():
            if old.name != digest:
                shutil.rmtree(old, ignore_errors=True)
    return report
