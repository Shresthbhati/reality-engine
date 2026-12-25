"""Run one shard's files under the RSS sampler and print the memory profile.

    python scripts/ci_shard_rss.py --shard 8 --of 8 --out rss-shard8.json
    python scripts/ci_shard_rss.py --files a.py b.py --out rss.json

This is diagnostics, not a gate: the command exits with pytest's status (0 = the
sampled run passed). The sampler is `scripts/ci_rss_sample_plugin.py`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent


def shard_files(shard: int, num: int) -> list[str]:
    out = subprocess.run(
        [sys.executable, str(SCRIPT_DIR / "ci_shard_tests.py"), "--shard", str(shard), "--of", str(num)],
        cwd=str(ROOT), capture_output=True, text=True, check=True,
    )
    return [ln for ln in out.stdout.splitlines() if ln.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--shard", type=int)
    ap.add_argument("--of", type=int, default=8)
    ap.add_argument("--files", nargs="*", default=[])
    ap.add_argument("--out", default="rss.json")
    ap.add_argument("--", dest="sep", action="store_true", help="pass the rest to pytest")
    args, extra = ap.parse_known_args(argv)
    files = args.files or (shard_files(args.shard, args.of) if args.shard else [])
    if not files:
        ap.error("give --shard/--of or --files")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SCRIPT_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [sys.executable, "-m", "pytest", *files, "-p", "ci_rss_sample_plugin", "--rss-out", args.out, "-m",
           "not slow", "-q", *extra]
    print("rss-sampler:", " ".join(cmd))
    rc = subprocess.run(cmd, cwd=str(ROOT), env=env).returncode
    path = ROOT / args.out
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        print(f"start {data['start_mib']} MiB, process peak {data['process_peak_mib']} MiB")
        for name, row in list(data["files"].items())[:15]:
            print(f"  {row['peak_mib']:>8.1f} MiB  {name}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
