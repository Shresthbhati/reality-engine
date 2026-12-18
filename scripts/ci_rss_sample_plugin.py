"""pytest plugin: attribute peak resident memory (RSS) to each test file.

The CI shard runners are occasionally SIGKILLed. Before changing limits or shard
assignments we need evidence of *where* the memory goes: one heavy test, slow
accumulation across a file, or the runner itself (baseline RSS before the first
test). This plugin samples the harness process RSS on a short interval and keeps
the peak seen while each test runs, plus the peak per file.

Usage (CI or local):

    PYTHONPATH=scripts pytest <files> -p ci_rss_sample_plugin \
        --rss-out rss.json -q

It writes JSON: process_peak_mib, start_mib, and per-file peak/end. It never
changes test behavior and never fails a run; a missing psutil degrades to
/proc/self/status (Linux) or resource.getrusage (POSIX).
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import pytest

MiB = 1024 * 1024


def _read_rss() -> int | None:
    try:
        import psutil

        return psutil.Process(os.getpid()).memory_info().rss
    except Exception:
        pass
    try:  # Linux fallback
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:  # POSIX fallback: max RSS of the process so far (not current)
        import resource

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except Exception:
        return None


class _Sampler:
    def __init__(self, path: Path, interval_s: float = 0.05) -> None:
        self.path = path
        self.interval_s = interval_s
        self.process_peak = 0
        self.start = 0
        self.file_peak: dict[str, int] = {}
        self.file_end: dict[str, int] = {}
        self.test_peak: dict[str, int] = {}
        self.current_test: str | None = None
        self.current_file: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            rss = _read_rss()
            if rss:
                self._sample(rss)
            self._stop.wait(self.interval_s)

    def _sample(self, rss: int) -> None:
        self.process_peak = max(self.process_peak, rss)
        if self.current_test:
            self.test_peak[self.current_test] = max(self.test_peak.get(self.current_test, 0), rss)
        if self.current_file:
            self.file_peak[self.current_file] = max(self.file_peak.get(self.current_file, 0), rss)

    def start_thread(self) -> None:
        self.start = _read_rss() or 0
        self._thread.start()

    def stop_thread(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)

    def write(self) -> None:
        rss = _read_rss()
        if self.current_file and rss:
            self.file_end[self.current_file] = rss
        payload = {
            "start_mib": round(self.start / MiB, 1),
            "process_peak_mib": round(self.process_peak / MiB, 1),
            "files": {
                f: {
                    "peak_mib": round(p / MiB, 1),
                    "end_mib": round(self.file_end.get(f, 0) / MiB, 1) if f in self.file_end else None,
                }
                for f, p in sorted(self.file_peak.items(), key=lambda kv: -kv[1])
            },
            "tests": {
                t: round(p / MiB, 1)
                for t, p in sorted(self.test_peak.items(), key=lambda kv: -kv[1])[:15]
            },
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


_SAMPLER: _Sampler | None = None


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--rss-out", action="store", default="", help="write per-file peak RSS JSON here")


def pytest_configure(config: pytest.Config) -> None:
    global _SAMPLER
    out = config.getoption("--rss-out")
    if not out:
        return
    _SAMPLER = _Sampler(Path(out))
    _SAMPLER.start_thread()


def pytest_runtest_logstart(nodeid: str, location: tuple[str, int | None, str]) -> None:
    if _SAMPLER is None:
        return
    _SAMPLER.current_test = nodeid
    _SAMPLER.current_file = location[0].replace("\\", "/")
    rss = _read_rss()
    if rss:
        _SAMPLER._sample(rss)


def pytest_runtest_logfinish(nodeid: str, location: tuple[str, int | None, str]) -> None:
    if _SAMPLER is None:
        return
    _SAMPLER.current_test = None
    _SAMPLER.current_file = None


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if _SAMPLER is None:
        return
    _SAMPLER.stop_thread()
    _SAMPLER.write()
