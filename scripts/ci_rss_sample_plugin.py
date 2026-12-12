"""pytest plugin: sample the test process's RSS while a shard runs and attribute the peak to the test file.

WHY: a shard that dies with exit 137 (SIGKILL) names the test that was RUNNING, not the test that used the memory.
This plugin records, per test file, the RSS when the file started, the peak while it ran, and the RSS after its last
test. That separates the three causes: a spike inside one file (leak), a start-RSS that climbs file after file
(accumulation: something is never released), and a run that stays flat and is killed anyway (runner pressure).

Loaded by scripts/ci_shard_rss.py as `-p ci_rss_sample_plugin`; it does nothing unless REALITY_RSS_OUT is set.
"""

from __future__ import annotations

import json
import os
import threading

_interval = float(os.environ.get("REALITY_RSS_INTERVAL", "0.1"))
_out = os.environ.get("REALITY_RSS_OUT")
_current: dict[str, str | None] = {"nodeid": None, "file": None}
_by_file: dict[str, dict[str, int]] = {}
_by_test: dict[str, int] = {}
_peaks: dict[str, int] = {"overall": 0}
_lock = threading.Lock()
_stop = threading.Event()
_sampler: threading.Thread | None = None


def _rss() -> int | None:
    try:
        import psutil
    except Exception:  # psutil is an optional extra: no measurement is better than a wrong one
        return None
    try:
        return psutil.Process().memory_info().rss
    except Exception:
        return None


def _row(path: str) -> dict[str, int]:
    return _by_file.setdefault(path, {"first": 0, "peak": 0, "last": 0, "tests": 0})


def _sample() -> None:
    while not _stop.wait(_interval):
        rss = _rss()
        if rss is None:
            continue
        with _lock:
            _peaks["overall"] = max(_peaks["overall"], rss)
            path = _current["file"]
            if path is None:
                continue
            row = _row(path)
            row["peak"] = max(row["peak"], rss)
            if _current["nodeid"] is not None:
                nodeid = _current["nodeid"]
                _by_test[nodeid] = max(_by_test.get(nodeid, 0), rss)


def pytest_configure(config):
    global _sampler
    if not _out:
        return
    _sampler = threading.Thread(target=_sample, name="rss-sampler", daemon=True)
    _sampler.start()


def pytest_runtest_logstart(nodeid, location):
    path = (location or (None,))[0] or nodeid.split("::")[0]
    path = str(path).replace("\\", "/")
    with _lock:
        row = _row(path)
        if row["tests"] == 0:
            row["first"] = _rss() or 0
        row["tests"] += 1
        _current["file"] = path
        _current["nodeid"] = nodeid


def pytest_runtest_logfinish(nodeid, location):
    path = _current["file"]
    rss = _rss()
    with _lock:
        _current["nodeid"] = None
        if path is not None and rss:
            _row(path)["last"] = rss


def pytest_sessionfinish(session, exitstatus):
    if not _out:
        return
    _stop.set()
    if _sampler is not None:
        _sampler.join(timeout=2)
    payload = {
        "interval_seconds": _interval,
        "exitstatus": exitstatus,
        "peak_rss_bytes": _peaks["overall"],
        "by_file": dict(sorted(_by_file.items())),
        "by_test_top": dict(sorted(_by_test.items(), key=lambda kv: kv[1], reverse=True)[:25]),
    }
    with open(_out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=1, sort_keys=True)
        fh.write("\n")
