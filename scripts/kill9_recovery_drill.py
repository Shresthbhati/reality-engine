#!/usr/bin/env python3
"""Real kill -9 worker recovery drill for the durable job system.

This is an operational diagnostic, not a test double: it starts a REAL worker
subprocess against a file-backed SQLite database, submits a durable job through
the REAL FastAPI entry point, kills the worker with SIGKILL/TerminateProcess,
restarts a fresh worker (simulating a process restart), and verifies that the
job settles exactly once with no duplicate world version.

Usage:
    python scripts/kill9_recovery_drill.py [--out DIR]
    python scripts/kill9_recovery_drill.py --worker     # internal worker mode

Exit 0 = recovery verified; 1 = drill failed; 2 = prerequisites missing.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib
import io
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _configure(root: Path) -> None:
    os.environ.update({
        "DATABASE_URL": f"sqlite+aiosqlite:///{(root / 'app.db').as_posix()}",
        "STORAGE_ROOT": str(root / "artifacts"),
        "WORLDSTORE_ROOT": str(root / "ws"),
        "REALITY_ENV": "test",
        "REALITY_TEST_BACKEND": "tests.test_cli_compile:_TwoViewBackend",
        "REALITY_API_TOKEN": "kill9-drill-token",
        "REALITY_SIGNING_KEY": "kill9-drill-signing-secret",
        "REALITY_DISABLE_IN_PROCESS_WORKER": "1",
        "JOB_STALE_AFTER_SECONDS": "3",
        "JOB_HEARTBEAT_INTERVAL_SECONDS": "0.5",
        # Isolate crash recovery from host memory pressure: the drill proves
        # lease/requeue behaviour, not resource admission. The decision is
        # still measured and recorded (never silently skipped).
        "RE_MEMORY_ADMISSION": "record",
    })


def _client():
    from fastapi.testclient import TestClient
    import apps.api.db as db_mod
    import apps.api.main as main_mod
    import apps.api.worldstore_service as ws
    importlib.reload(db_mod)
    importlib.reload(main_mod)
    ws._store = None
    from apps.api.auth import Role, issue_scoped_token
    token = issue_scoped_token("drill", "drill-user", Role.SYSTEM_ADMIN,
                               secret=os.environ["REALITY_SIGNING_KEY"])
    return TestClient(main_mod.app, headers={"Authorization": f"Bearer {token}"})


def _worker() -> None:
    from apps.api.jobs import worker_loop
    asyncio.run(worker_loop(poll_seconds=0.2))


def _kill(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, timeout=20)
    else:
        os.kill(pid, signal.SIGKILL)


def _jpeg(index: int) -> bytes:
    from PIL import Image, ImageDraw
    buf = io.BytesIO()
    img = Image.new("RGB", (96, 96), color=(200 + index, 200, 200))
    ImageDraw.Draw(img).rectangle([10, 10, 80, 80], outline=(20, 20, 20), width=3)
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _wait_job(c, job_id: str, predicate, timeout: float = 180.0) -> dict:
    end = time.time() + timeout
    last = {}
    while time.time() < end:
        r = c.get(f"/api/jobs/{job_id}")
        if r.status_code == 200:
            last = r.json()
            if predicate(last):
                return last
        time.sleep(0.2)
    raise RuntimeError(f"job {job_id} never satisfied condition; last={json.dumps(last)[:500]}")


def run(root: Path) -> dict:
    _configure(root)
    started = time.time()
    with _client() as c:
        sid = c.post("/api/sessions", json={"name": "Kill9 drill"}).json()["id"]
        wid = c.post("/api/worlds", json={"name": "Kill9 drill world"}).json()["id"]
        assert c.post(f"/api/worlds/{wid}/attach/{sid}").status_code == 200
        for i in range(2):
            r = c.post(f"/api/uploads?session_id={sid}",
                       files={"file": (f"f{i}.jpg", _jpeg(i), "image/jpeg")})
            assert r.status_code == 201, r.text
        job = c.post(f"/api/sessions/{sid}/reconstruct").json()
        job_id = job["job_id"]

        worker = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--worker"],
            cwd=str(ROOT), env=os.environ.copy(),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            running = _wait_job(c, job_id, lambda d: d["status"] == "running" and bool(d.get("worker_id")))
            _kill(worker.pid)
            worker.wait(timeout=20)
            killed = True
        finally:
            if worker.poll() is None:
                _kill(worker.pid)
                worker.wait(timeout=20)

        # Fresh process: restart the worker, as a supervisor would.
        worker2 = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--worker"],
            cwd=str(ROOT), env=os.environ.copy(),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            settled = _wait_job(
                c, job_id,
                lambda d: d["status"] in ("succeeded", "partial", "failed", "cancelled"),
                timeout=240.0,
            )
        finally:
            worker2.terminate()
            try:
                worker2.wait(timeout=20)
            except subprocess.TimeoutExpired:
                _kill(worker2.pid)
                worker2.wait(timeout=20)

        status = c.get(f"/api/worlds/{wid}/status").json()
        report = {
            "job_id": job_id,
            "world_id": wid,
            "session_id": sid,
            "status_after_kill": running["status"],
            "worker_pid_killed": worker.pid,
            "killed": killed,
            "final_status": settled["status"],
            "attempts": settled.get("attempts"),
            "error": settled.get("error"),
            "version_count": len(status.get("versions") or []),
            "version_ids": [v.get("id") for v in (status.get("versions") or [])],
            "elapsed_s": round(time.time() - started, 2),
        }
        # A single registered photo honestly grades PARTIAL -- that is a
        # valid terminal outcome. What the drill proves is recovery: the job
        # was requeued (attempts >= 2), settled, created exactly one version,
        # and reported no error/duplicate after the worker was killed.
        assert settled["status"] in ("succeeded", "partial"), report
        assert (settled.get("attempts") or 0) >= 2, report
        assert report["version_count"] == 1, report
        assert settled.get("error") is None, report
        return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.worker:
        _worker()
        return 0
    try:
        import PIL  # noqa: F401
    except ImportError:
        print("kill9 drill needs Pillow", file=sys.stderr)
        return 2
    root = Path(args.out) if args.out else Path(__import__("tempfile").mkdtemp(prefix="reality_kill9_"))
    root.mkdir(parents=True, exist_ok=True)
    try:
        report = run(root)
    except Exception as exc:
        (root / "kill9_report.json").write_text(
            json.dumps({"ok": False, "error": repr(exc), "out": str(root)}, indent=2), encoding="utf-8")
        print(f"KILL9 DRILL FAILED: {exc!r}", file=sys.stderr)
        return 1
    (root / "kill9_report.json").write_text(
        json.dumps({"ok": True, **report}, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, **report}, indent=2))
    print(f"report: {root / 'kill9_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
