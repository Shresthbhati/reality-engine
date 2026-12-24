#!/usr/bin/env python3
"""Import administrative borders from geoBoundaries (docs/BUILD_SPEC.md section 16).

    python scripts/import_boundaries.py --country IND --levels 1,2          # shows source, licence, year, size
    python scripts/import_boundaries.py --country IND --levels 1,2 --yes    # downloads and imports

Run from the repo root. Writes to DATABASE_URL and WORLDSTORE_ROOT (same defaults as the API).
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402

from apps.api.db import dispose_db, get_sessionmaker, init_db  # noqa: E402
from geo import boundaries  # noqa: E402


def _country(value: str) -> str:
    try:
        boundaries.check_request(value, 0)
    except boundaries.BoundaryError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return value


def _levels(value: str) -> list[int]:
    parts = value.split(",")
    if not all(p in ("0", "1", "2", "3", "4", "5") for p in parts):
        raise argparse.ArgumentTypeError(f"levels are numbers 0 to 5 separated by commas, not {value!r}")
    return sorted({int(p) for p in parts})


async def _import(root: Path, downloads):
    try:
        await init_db()
        async with get_sessionmaker()() as session:
            return await boundaries.import_levels(session, root, downloads, locked=True)
    finally:
        await dispose_db()


def main(argv: list[str] | None = None, *, client: httpx.Client | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import administrative borders from geoBoundaries.")
    parser.add_argument("--country", required=True, type=_country, help="ISO 3166-1 alpha-3, e.g. IND")
    parser.add_argument("--levels", required=True, type=_levels, help="comma separated, e.g. 1,2")
    parser.add_argument("--yes", action="store_true", help="download and write; without it, only show what would happen")
    args = parser.parse_args(argv)
    client = client or boundaries.http_client()
    root = Path(os.environ.get("WORLDSTORE_ROOT", "./data/worldstore"))
    try:
        levels = [boundaries.describe(client, args.country, n) for n in args.levels]
        for level in levels:
            source = level.source
            size = boundaries.download_size(client, source.url)
            print(f"{source.name}\n  source:  {source.attribution}\n  licence: {source.licence}\n"
                  f"  year:    {source.year if source.year is not None else 'unknown'}"
                  f"{f' (the reply said {level.unusable_year}, not a year)' if level.unusable_year else ''}\n"
                  f"  size:    {f'{size / 1e6:.1f} MB' if size is not None else 'unknown'}\n  address: {source.url}")
        if not args.yes:
            print("Nothing was written. Add --yes to download and import.")
            return 0
        with boundaries.import_lock(root):  # taken before the download, so a second run stops early
            downloads = [(level, boundaries.fetch(client, level.source.url)) for level in levels]
            report = asyncio.run(_import(root, downloads))
    except Exception as exc:  # whatever went wrong, the transaction did not commit
        print(f"import failed, the old data is kept: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    for source_id, count in report.places.items():
        print(f"{source_id}: {count} places")
    print(f"repaired {report.repaired}, skipped {report.skipped}, relations {report.relations}, "
          f"not measurable {report.unrelatable}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
