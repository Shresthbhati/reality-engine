"""Split EVERY test file into N balanced shards, so CI can run the whole suite instead of a hand-kept allowlist.

    python scripts/ci_shard_tests.py --shard 3 --of 8      # prints shard 3's test files, one per line
    python scripts/ci_shard_tests.py --of 8 --check        # verifies the shards partition the test files exactly
    python scripts/ci_shard_tests.py --tier cpu --of 4 --shard 2   # shard 2 of the cpu tier only
    python scripts/ci_shard_tests.py --tier gpu --check      # verify the gpu tier partitions cleanly

Deterministic (size-weighted greedy, ties broken by path) so a shard's content is the same on every runner. A new
``test_*.py`` file under ``TEST_ROOTS`` is picked up automatically: nothing can be forgotten by omission.

Tier filtering uses the registry produced by ``ci_test_registry.py`` (each file's ``tier`` field: cpu / gpu /
integration). When ``--tier`` is given, only files of that tier are sharded; ``--check`` then verifies that tier's
partition.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TEST_ROOTS = ("tests", "engine_groups")

REGISTRY_JSON = Path("docs/engineering/ci_test_registry.json")


def _tier_of(files, tier: str) -> list[str]:
    """Filter ``files`` to those whose registry entry has the given ``tier``."""
    if not REGISTRY_JSON.exists():
        return files
    try:
        reg = json.loads(REGISTRY_JSON.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return files
    tier_files = {e["file"] for e in reg.get("entries", []) if e.get("tier") == tier}
    return [f for f in files if f in tier_files]


def all_test_files(base: Path = Path(".")) -> list[str]:
    """Every test file under ``TEST_ROOTS``, as posix paths relative to ``base``."""
    return sorted(p.relative_to(base).as_posix() for r in TEST_ROOTS for p in (base / r).rglob("test_*.py"))


def shards(files: list[str], n: int, base: Path = Path("."), tier: str | None = None) -> list[list[str]]:
    """Greedy balance by file size (a cheap proxy for run time): biggest first, always onto the lightest shard.

    ``files`` are posix paths relative to ``base``. When ``tier`` is given, only files of that registry tier are
    sharded (the rest are dropped).
    """
    if n < 1:
        raise ValueError("need at least one shard")
    if tier is not None:
        files = _tier_of(files, tier)
    size = {f: max((base / f).stat().st_size, 1) for f in files}
    loads = [0] * n
    out: list[list[str]] = [[] for _ in range(n)]
    for f in sorted(files, key=lambda f: (-size[f], f)):
        i = min(range(n), key=lambda k: (loads[k], k))
        out[i].append(f)
        loads[i] += size[f]
    return [sorted(s) for s in out]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--of", type=int, required=True, help="number of shards")
    ap.add_argument("--shard", type=int, help="1-based shard to print")
    ap.add_argument("--tier", choices=("cpu", "gpu", "integration"), help="shard only this tier (requires the registry)")
    ap.add_argument("--check", action="store_true", help="verify the shards cover every test file exactly once")
    args = ap.parse_args(argv)
    files = all_test_files()
    parts = shards(files, args.of, tier=args.tier)
    if args.check:
        flat = [f for s in parts for f in s]
        expected = files if args.tier is None else _tier_of(files, args.tier)
        if sorted(flat) != sorted(expected) or len(flat) != len(set(flat)):
            label = f"tier {args.tier} " if args.tier else ""
            print(f"shards do not partition the {label}test files exactly", file=sys.stderr)
            return 1
        label = f"tier {args.tier} " if args.tier else ""
        print(f"OK: {len(flat)} {label}test files in {args.of} shards ({', '.join(str(len(s)) for s in parts)})")
        return 0
    if not args.shard or not 1 <= args.shard <= args.of:
        ap.error("--shard must be between 1 and --of")
    # Not print(): on Windows it would emit "\r\n" and leave a stray "\r" on every path in the manifest.
    sys.stdout.buffer.write(("\n".join(parts[args.shard - 1]) + "\n").encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
