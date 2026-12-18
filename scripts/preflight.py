"""Machine preflight: ``python scripts/preflight.py [--json] [--allow-noncommercial] [--min-free-gb N]``.

Reports OS, Python, GPU/VRAM, disk, packages and, for every registered engine, whether it is eligible on THIS machine and
if not why (not installed / licence / unsupported hardware / probe failed). Nothing is downloaded or loaded.
Exit 1 only when a required check fails (Python too old); a missing GPU or engine is information, not an error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.hardware.preflight import MIN_FREE_DISK_GB, run_preflight  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--allow-noncommercial", action="store_true",
                    help="judge licences for personal/research use (default: commercial 1.0)")
    ap.add_argument("--min-free-gb", type=float, default=MIN_FREE_DISK_GB)
    args = ap.parse_args(argv)
    report = run_preflight(commercial=not args.allow_noncommercial, min_free_gb=args.min_free_gb)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, default=str))
        return 0 if report.ok else 1
    m = report.machine
    gpu = m["gpu"]
    print(f"OS      {m['os']['system']} {m['os']['release']} ({m['os']['machine']})")
    print(f"Python  {m['python']['version']}  venv={m['python']['virtualenv']}")
    ram = m["ram_mb"]
    print(f"RAM     {ram / 1024:.1f} GiB" if ram else "RAM     unknown")
    print(f"GPU     {gpu['status']}: {gpu['name'] or gpu['detail']}"
          + (f"  {gpu['free_mb']:.0f}/{gpu['total_mb']:.0f} MB free" if gpu["total_mb"] else ""))
    for label, d in m["disk"].items():
        print(f"Disk    {label}: " + (f"{d['free_gb']} GB free ({d['path']})" if "free_gb" in d else d["error"]))
    print("\nEngines")
    for e in report.engines:
        print(f"  [{e.state.value:<20}] {e.engine_id:<22} {e.reason}")
    print()
    for w in report.warnings:
        print(f"WARN  {w}")
    for p in report.problems:
        print(f"FAIL  {p}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
