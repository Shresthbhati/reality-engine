"""Per-file peak RSS for one CI shard -- the measurement a shard killed with exit 137 does not give you.

    python scripts/ci_shard_rss.py --shard 8 --of 8 --json-out ci_rss_8.json
    python scripts/ci_shard_rss.py --files-from shard_files.txt --json-out ci_rss_8.json -- --timeout=600

Runs the shard in ONE pytest process (the way CI does) with scripts/ci_rss_sample_plugin.py attached, then prints, per
test file: RSS when the file started, peak while it ran, RSS after its last test, and how many tests ran. Read it as:

* start RSS climbs file after file and never comes back  -> accumulation (nothing is released between files)
* one file's peak is far above its start and its siblings -> a spike in that file
* every column flat but the shard was still killed         -> runner pressure, not the tests

Exit status is pytest's, so a failing shard still writes its measurement.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from ci_shard_tests import all_test_files, shards  # noqa: E402

_MIB = 1024 * 1024


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--of", type=int, default=8)
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--files-from", type=Path, default=None, help="a manifest (one test path per line) to run instead")
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--interval", type=float, default=0.1, help="sampling interval in seconds")
    ap.add_argument("pytest_args", nargs="*", help="extra pytest arguments (after --)")
    args = ap.parse_args(argv)

    if args.files_from is not None:
        files = [line.strip() for line in args.files_from.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        if args.shard is None:
            ap.error("give --shard (with --of) or --files-from")
        files = shards(all_test_files(ROOT / "tests"), args.of, ROOT)[args.shard - 1]
    missing = [f for f in files if not (ROOT / f).is_file()]
    if missing:
        print(f"ERROR: {len(missing)} manifest entries do not exist, e.g. {missing[0]}", file=sys.stderr)
        return 2

    out = args.json_out or Path(f"ci_rss_{args.shard or 'manifest'}.json")
    env = dict(os.environ)
    env["REALITY_RSS_OUT"] = str((ROOT / out).resolve())
    env["REALITY_RSS_INTERVAL"] = str(args.interval)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "scripts"), env.get("PYTHONPATH", "")]))
    cmd = [sys.executable, "-m", "pytest", *files, "-m", "not slow", "-q", "-p", "ci_rss_sample_plugin",
           *args.pytest_args]
    print(f"measuring {len(files)} test files -> {out}", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
    if not (ROOT / out).exists():
        print("ERROR: the sampler wrote no measurement (did pytest start?)", file=sys.stderr)
        return proc.returncode or 2

    data = json.loads((ROOT / out).read_text(encoding="utf-8"))
    rows = data["by_file"]
    print(f"\n{'file':<62} {'tests':>5} {'start':>8} {'peak':>8} {'end':>8}  (MiB)")
    for path, row in sorted(rows.items(), key=lambda kv: kv[1]["peak"], reverse=True):
        print(f"{path:<62} {row['tests']:>5} {row['first'] / _MIB:>8.1f} "
              f"{row['peak'] / _MIB:>8.1f} {row['last'] / _MIB:>8.1f}")
    print(f"\nprocess peak RSS: {data['peak_rss_bytes'] / _MIB:.1f} MiB over {len(rows)} files "
          f"(pytest exit {proc.returncode})")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
