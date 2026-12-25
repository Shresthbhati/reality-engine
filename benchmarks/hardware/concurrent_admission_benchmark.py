"""Repeatable concurrent-admission benchmark for the reservation ledger.

Runs N workers that try to start the same heavy workload at the same instant and
compares two policies on ONE reported reading (exactly the overcommit scenario):

* ``naive``  -- every worker compares only the reported free memory (what
  admission did before reservations): all of them pass.
* ``governed`` -- the workers share one process-wide ``ReservationBook``: only as
  many as the reading can fund pass, the rest are refused with the numbers.

No model is loaded and no work is started: the benchmark measures the admission
decision itself. It records the machine readings and their SCOPE, the workload
(its measured need and where that need comes from), the quality profile, and the
per-round timing variability.

    python benchmarks/hardware/concurrent_admission_benchmark.py --workers 6 --rounds 5
    python benchmarks/hardware/concurrent_admission_benchmark.py --simulate-ram-mb 8192 --simulate-vram-mb 6141
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
import time
from collections import Counter
from pathlib import Path

# Run from the repository this file lives in, not an editable install of another checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from engine.hardware.admission import (  # noqa: E402
    MemorySnapshot,
    StageAdmission,
    _shortfall,
    fine_stage_needs,
    read_available_ram_mb,
    read_free_vram_mb,
    read_rss_mb,
)
from engine.hardware.reservations import ReservationBook  # noqa: E402

RESERVE_RAM_MB = 768.0
RESERVE_VRAM_MB = 512.0


def _reading(sim_ram: float | None, sim_vram: float | None) -> tuple[MemorySnapshot, dict]:
    """One machine reading plus the scope of each number (never a bare figure)."""
    if sim_ram is None:
        avail_ram, ram_source = read_available_ram_mb(), "live"
    else:
        avail_ram, ram_source = float(sim_ram), "simulated"
    if sim_vram is None:
        free_vram, vram_source = read_free_vram_mb()
    else:
        free_vram, vram_source = float(sim_vram), "simulated"
    snap = MemorySnapshot(avail_ram_mb=avail_ram, rss_mb=read_rss_mb(), free_vram_mb=free_vram, vram_source=vram_source)
    scope = {
        "ram_mb": avail_ram,
        "ram_scope": "system-wide available RAM (all processes excluded already)" if ram_source == "live" else "simulated",
        "vram_mb": free_vram,
        "vram_scope": (
            f"whole-device free VRAM via {vram_source} (all processes excluded already)"
            if vram_source not in ("simulated",) else "simulated"
        ),
    }
    return snap, scope


def _quality_profile() -> dict:
    dense = (os.environ.get("REALITY_DENSE_QUALITY") or "").strip().lower()
    return {
        "dense_display_tier": "full (COLMAP defaults)" if dense == "full" else "fast (product default)",
        "REALITY_DENSE_QUALITY": dense or None,
        "RE_MEMORY_ADMISSION": (os.environ.get("RE_MEMORY_ADMISSION") or "enforce").strip().lower(),
        "note": "admission needs do not depend on this tier; it is recorded so results are comparable",
    }


def _one_round(workload: str, need, workers: int, use_book: bool, snap: MemorySnapshot, hold_ms: float) -> dict:
    book = ReservationBook() if use_book else None
    barrier = threading.Barrier(workers)
    outcomes: list[dict] = []
    lock = threading.Lock()

    def worker() -> None:
        policy = StageAdmission(needs={workload: need}, book=book, max_wait_s=0.0, poll_s=0.05, reader=lambda: snap)
        barrier.wait()  # all workers act on the same reported reading
        t0 = time.perf_counter()
        if use_book:
            adm = policy.admit(workload, owner=f"bench:{workload}")
            decision = adm.decision
            # The claim is held while the (simulated) work runs -- that overlap is
            # exactly what makes simultaneous jobs contend.
            time.sleep(hold_ms / 1000.0)
            if adm.reservation is not None:
                adm.release()
        else:
            decision = "admit" if not _shortfall(need.ram_mb, need.vram_mb, snap, RESERVE_RAM_MB, RESERVE_VRAM_MB) else "fail"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with lock:
            outcomes.append({"decision": decision, "ms": elapsed_ms})

    threads = [threading.Thread(target=worker, name=f"admission-{i}") for i in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    granted = sum(1 for o in outcomes if o["decision"] == "admit")
    times = [o["ms"] for o in outcomes]
    return {
        "granted": granted,
        "refused": workers - granted,
        "decisions": dict(Counter(o["decision"] for o in outcomes)),
        "latency_ms": {
            "min": round(min(times), 3),
            "median": round(statistics.median(times), 3),
            "max": round(max(times), 3),
            "stdev": round(statistics.stdev(times), 3) if len(times) > 1 else 0.0,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--hold-ms", type=float, default=50.0, help="how long a granted claim is held (simulated work)")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--workload", choices=sorted(fine_stage_needs()) + ["mixed"], default="perception")
    ap.add_argument("--simulate-ram-mb", type=float, default=None, help="override the RAM reading (repeatable runs)")
    ap.add_argument("--simulate-vram-mb", type=float, default=None, help="override the VRAM reading (repeatable runs)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    needs = fine_stage_needs()
    rounds = []
    for i in range(args.rounds):
        workload = args.workload if args.workload != "mixed" else sorted(needs)[i % len(needs)]
        need = needs[workload]
        snap, scope = _reading(args.simulate_ram_mb, args.simulate_vram_mb)
        rounds.append({
            "round": i,
            "workload": workload,
            "need": {"ram_mb": need.ram_mb, "vram_mb": need.vram_mb},
            "reading": scope,
            "governed": _one_round(workload, need, args.workers, True, snap, args.hold_ms),
            "naive": _one_round(workload, need, args.workers, False, snap, args.hold_ms),
        })

    governed = [r["governed"]["granted"] for r in rounds]
    naive = [r["naive"]["granted"] for r in rounds]
    report = {
        "benchmark": "concurrent_admission",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "workers": args.workers,
        "rounds": args.rounds,
        "workload": args.workload,
        "quality_profile": _quality_profile(),
        "need_source": "engine.hardware.admission.fine_stage_needs() -> MEASURED_VRAM_MB + RTX 4050 dense-MVS audit",
        "rounds_data": rounds,
        "summary": {
            "governed_granted_mean": round(statistics.mean(governed), 3),
            "naive_granted_mean": round(statistics.mean(naive), 3),
            "overcommit_prevented_mean": round(statistics.mean(naive) - statistics.mean(governed), 3),
            "governed_granted_range": [min(governed), max(governed)],
            "timing_variability_ms": {
                "governed_stdev_by_round": [r["governed"]["latency_ms"]["stdev"] for r in rounds],
                "naive_stdev_by_round": [r["naive"]["latency_ms"]["stdev"] for r in rounds],
            },
        },
    }
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
