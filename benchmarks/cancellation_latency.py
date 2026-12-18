"""Cancellation latency / resource-release benchmark.

``python benchmarks/cancellation_latency.py [--repeats N]`` prints one JSON document. It measures, on THIS machine:

* ``checkpoint_ns``: cost of one ``checkpoint()`` call (bound, not cancelled) over an empty loop iteration.
* ``cooperative_stage_release_ms``: time from the runner's deadline firing to the abandoned stage thread actually finishing,
  for a stage that polls ``checkpoint()`` every 1 ms.
* ``subprocess_graceful_ms`` / ``subprocess_forced_ms``: time from ``cancel.set()`` to the owned child being gone, for a child
  that honours a graceful stop and for one that ignores it (the latter includes the grace period, set to 0.5 s here).
* ``leaked_children`` / ``leaked_threads``: processes / ``stage-*`` threads still alive afterwards (must be 0).

Only processes this script spawned are ever signalled (exact handles through ``reconstruction.proc.run_owned``); nothing is matched by
name and no unrelated process is touched or throttled. Numbers are machine- and load-dependent: a regression guard, not a spec.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.core.cancel import StageAbandoned, bind_cancel, checkpoint  # noqa: E402
from engine.pipeline.stages.base import StageContext, StageSpec  # noqa: E402
from engine.pipeline.stages.runner import run_stages  # noqa: E402
from reconstruction.proc import run_owned  # noqa: E402

WRITER = "import os,sys,time\nopen(sys.argv[1],'w').write(str(os.getpid()))\ntime.sleep(120)\n"
IGNORER = ("import os,signal,sys,time\n"
           "for n in ('SIGTERM','SIGBREAK'):\n    getattr(signal,n,None) and signal.signal(getattr(signal,n), signal.SIG_IGN)\n"
           "open(sys.argv[1],'w').write(str(os.getpid()))\ntime.sleep(120)\n")


def _ms(xs):
    return {"median": round(statistics.median(xs), 1), "max": round(max(xs), 1), "n": len(xs)}


def checkpoint_cost(n=500_000):
    with bind_cancel(threading.Event()):
        t0 = time.perf_counter()
        for _ in range(n):
            checkpoint()
        with_cp = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(n):
        pass
    base = time.perf_counter() - t0
    return {"per_call_ns": round((with_cp - base) / n * 1e9, 1), "n": n}


def cooperative_release(repeats):
    out = []
    for _ in range(repeats):
        finished = {}

        class S:
            spec = StageSpec("loop", "1", "cpu", False)

            def run(self, ctx):
                try:
                    while True:
                        checkpoint("bench")
                        time.sleep(0.001)
                finally:
                    finished["t"] = time.perf_counter()

        run_stages([S()], StageContext(job_id="b", workdir=Path("."), artifacts={}, params={}), stage_timeouts={"loop": 0.2})
        t_deadline = time.perf_counter()  # run_stages returns right after the deadline fired and the stage was abandoned
        for _ in range(1000):
            if "t" in finished:
                break
            time.sleep(0.002)
        out.append((finished["t"] - t_deadline) * 1000 if "t" in finished else float("inf"))
    return _ms(out)


def subprocess_cancel(script, repeats, grace):
    os.environ["RE_PROC_GRACE_S"] = str(grace)
    out = []
    for _ in range(repeats):
        with tempfile.TemporaryDirectory() as d:
            ready, ev, box = Path(d) / "pid", threading.Event(), {}

            def go():
                try:
                    run_owned([sys.executable, "-c", script, str(ready)], cancel=ev, capture_output=True)
                except BaseException as exc:  # noqa: BLE001
                    box["exc"] = exc

            t = threading.Thread(target=go)
            t.start()
            while not (ready.exists() and ready.read_text().strip()):
                time.sleep(0.01)
            pid = int(ready.read_text())
            t0 = time.perf_counter()
            ev.set()
            t.join(60)
            while psutil.pid_exists(pid):
                time.sleep(0.005)
            out.append((time.perf_counter() - t0) * 1000)
            assert isinstance(box.get("exc"), StageAbandoned)
    return _ms(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()
    before_children = {p.pid for p in psutil.Process().children(recursive=True)}
    res = {
        "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": {"platform": platform.platform(), "python": platform.python_version(), "cpus": os.cpu_count(),
                    "load_note": "developer machine with other processes running; nothing throttled or paused"},
        "checkpoint_ns": checkpoint_cost(),
        "cooperative_stage_release_ms": cooperative_release(a.repeats),
        "subprocess_graceful_ms": subprocess_cancel(WRITER, a.repeats, grace=5.0),
        "subprocess_forced_ms": subprocess_cancel(IGNORER, a.repeats, grace=0.5),
    }
    time.sleep(0.3)
    res["leaked_children"] = len({p.pid for p in psutil.Process().children(recursive=True)} - before_children)
    res["leaked_threads"] = len([t for t in threading.enumerate() if t.name.startswith("stage-") and t.is_alive()])
    print(json.dumps(res, indent=2))
    return 0 if res["leaked_children"] == 0 and res["leaked_threads"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
