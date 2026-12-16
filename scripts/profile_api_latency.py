#!/usr/bin/env python3
"""Measure real API latency and SQL statement volume per endpoint.

A read-mostly profiling harness: it drives the REAL FastAPI app against a
temporary file-backed SQLite database with the deterministic reconstruction
seam (no model weights), records wall time and SQL statement count per request,
and writes a JSON report. It does not fabricate numbers and does not start a
worker (REALITY_DISABLE_IN_PROCESS_WORKER=1).

Usage:
    python scripts/profile_api_latency.py [--out DIR] [--rounds 3]
"""
from __future__ import annotations

import argparse
import asyncio
import importlib
import io
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _setup(root: Path):
    os.environ.update({
        "DATABASE_URL": f"sqlite+aiosqlite:///{(root / 'app.db').as_posix()}",
        "STORAGE_ROOT": str(root / "artifacts"),
        "WORLDSTORE_ROOT": str(root / "ws"),
        "REALITY_ENV": "test",
        "REALITY_TEST_BACKEND": "tests.test_cli_compile:_TwoViewBackend",
        "REALITY_DISABLE_IN_PROCESS_WORKER": "1",
        "REALITY_API_TOKEN": "latency-profile-token",
        "REALITY_SIGNING_KEY": "latency-profile-signing-secret",
        "RE_MEMORY_ADMISSION": "record",
    })
    from fastapi.testclient import TestClient
    import apps.api.db as db_mod
    import apps.api.main as main_mod
    import apps.api.worldstore_service as ws
    importlib.reload(db_mod)
    importlib.reload(main_mod)
    ws._store = None
    from apps.api.auth import Role, issue_scoped_token
    token = issue_scoped_token("profile", "profile-user", Role.SYSTEM_ADMIN,
                               secret=os.environ["REALITY_SIGNING_KEY"])
    client = TestClient(main_mod.app, headers={"Authorization": f"Bearer {token}"})
    return client, db_mod


def _jpeg() -> bytes:
    from PIL import Image, ImageDraw
    buf = io.BytesIO()
    img = Image.new("RGB", (96, 96), (180, 190, 200))
    ImageDraw.Draw(img).rectangle([10, 10, 80, 70], outline=(20, 20, 20), width=3)
    img.save(buf, format="JPEG")
    return buf.getvalue()


class _Counter:
    def __init__(self):
        self.n = 0

    def before_cursor(self, conn, cursor, statement, parameters, context, executemany):
        self.n += 1


def _measure(client, counter: _Counter, name: str, fn, rounds: int) -> dict:
    times, queries = [], []
    for _ in range(rounds):
        counter.n = 0
        t0 = time.perf_counter()
        r = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
        queries.append(counter.n)
        if r.status_code >= 500:
            raise RuntimeError(f"{name} returned {r.status_code}: {r.text[:300]}")
    return {
        "endpoint": name,
        "rounds": rounds,
        "status": r.status_code,
        "latency_ms_min": round(min(times), 2),
        "latency_ms_median": round(statistics.median(times), 2),
        "latency_ms_max": round(max(times), 2),
        "sql_statements_per_call": queries,
    }


def run(root: Path, rounds: int) -> dict:
    from sqlalchemy import event
    client, db_mod = _setup(root)
    engine = db_mod.get_engine()
    counter = _Counter()
    event.listen(engine.sync_engine, "before_cursor_execute", counter.before_cursor)

    with client:
        sid = client.post("/api/sessions", json={"name": "Latency profile"}).json()["id"]
        wid = client.post("/api/worlds", json={"name": "Latency profile world"}).json()["id"]
        client.post(f"/api/worlds/{wid}/attach/{sid}")
        job = client.post(f"/api/sessions/{sid}/reconstruct").json()["job_id"]

        cases = [
            ("GET /health", lambda: client.get("/health")),
            ("POST /api/sessions", lambda: client.post("/api/sessions", json={"name": "prof"})),
            ("GET /api/worlds/{id}/status", lambda: client.get(f"/api/worlds/{wid}/status")),
            ("GET /api/jobs", lambda: client.get("/api/jobs")),
            ("GET /api/jobs/{id}", lambda: client.get(f"/api/jobs/{job}")),
            ("GET /api/jobs/{id}/stages", lambda: client.get(f"/api/jobs/{job}/stages")),
            ("GET /api/jobs/{id}/diagnostics", lambda: client.get(f"/api/jobs/{job}/diagnostics")),
            ("GET /api/system/workers", lambda: client.get("/api/system/workers")),
            ("POST /api/uploads", lambda: client.post(
                f"/api/uploads?session_id={sid}", files={"file": ("p.jpg", _jpeg(), "image/jpeg")})),
        ]
        results = [_measure(client, counter, name, fn, rounds) for name, fn in cases]
    event.remove(engine.sync_engine, "before_cursor_execute", counter.before_cursor)
    return {"rounds": rounds, "identifiers": {"session_id": sid, "world_id": wid, "job_id": job},
            "endpoints": results}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args(argv)
    try:
        import PIL  # noqa: F401
    except ImportError:
        print("profiler needs Pillow", file=sys.stderr)
        return 2
    root = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="reality_latency_"))
    root.mkdir(parents=True, exist_ok=True)
    try:
        report = run(root, args.rounds)
    except Exception as exc:
        (root / "latency_profile.json").write_text(
            json.dumps({"ok": False, "error": repr(exc)}, indent=2), encoding="utf-8")
        print(f"PROFILE FAILED: {exc!r}", file=sys.stderr)
        return 1
    (root / "latency_profile.json").write_text(
        json.dumps({"ok": True, **report}, indent=2), encoding="utf-8")
    for row in report["endpoints"]:
        print(f"{row['endpoint']:38} median={row['latency_ms_median']:8.2f}ms  "
              f"min={row['latency_ms_min']:8.2f}  max={row['latency_ms_max']:8.2f}  "
              f"SQL={row['sql_statements_per_call']}")
    print(f"report: {root / 'latency_profile.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
