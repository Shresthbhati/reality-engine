"""Job-scoped external-process ownership for reconstruction backends.

Problem: backends (COLMAP, VIO tools, dense/meshing helpers) are
synchronous -- they block inside ``subprocess.run`` with no abort hook.
A job timeout or operator cancel could therefore strand the child
process: the job row said FAILED/CANCELLED while COLMAP kept crunching
for hours, holding GPU/CPU and temp space.

Model (minimal, no orchestration framework):

* :func:`run_owned` replaces ``subprocess.run`` at every backend launch
  site. It spawns via :class:`~subprocess.Popen`, registers the handle
  against the current job (see :func:`set_current_job`), waits with a
  timeout, unregisters, and returns a :class:`CompletedProcess`.
* On timeout it kills the whole process TREE (not just the direct
  child) and raises :exc:`subprocess.TimeoutExpired`, exactly like
  ``subprocess.run`` does -- existing handlers keep working unchanged.
* :func:`terminate_job_procs` kills a job's registered trees on demand
  (cancel endpoint, timeout path). It also records a kill order so a
  spawn that has not happened yet is refused instead of started
  (:exc:`ProcessKilledError`) -- this closes the cancel-before-start
  race deterministically. A kill order racing an in-flight spawn still
  converges safely: the endpoint sets the job flag first, so the
  handler grades CANCELLED at its next boundary, and the per-process
  timeout bounds the child regardless.
* :func:`discard_job` drops all state for a job; the worker calls it
  for every terminal outcome, so the registry is bounded by the number
  of in-flight jobs, never growing.
* :func:`recover_orphaned_jobs` scans for jobs with dead workers and
  cleans up their state/processes on startup.

Platforms: POSIX kills the process group (children are spawned with
``start_new_session``); Windows uses ``taskkill /T`` on a fresh process
group. No shell anywhere: argv stays a list end to end.

Without a job context (CLI, tests calling backends directly) every
function degrades to plain bounded ``subprocess.run`` semantics.
"""

from __future__ import annotations

import contextvars
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

log = logging.getLogger("reality.proc")

_current_job: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "reconstruction_job_id", default=None
)

_lock = threading.Lock()
_owned: dict[str, set[subprocess.Popen]] = {}
_kill_orders: set[str] = set()
_worker_pids: dict[str, int] = {}  # job_id -> worker PID
_worker_heartbeats: dict[str, float] = {}  # job_id -> last heartbeat timestamp


class ProcessKilledError(RuntimeError):
    """A spawn was refused (or a wait aborted) because the owning job
    was cancelled/timed out. Handlers translate this into CANCELLED via
    the job's cancel flag -- never SUCCESS."""


def set_current_job(job_id: str | None) -> None:
    """Bind (or unbind, with None) the calling context to a job. The job
    runner sets this around handler execution; it propagates into worker
    threads, so synchronous backends inherit ownership transparently."""
    _current_job.set(job_id)
    if job_id is not None:
        register_worker(job_id)


def owned_pids(job_id: str) -> list[int]:
    """PIDs currently owned by a job (observability for logs/tests)."""
    with _lock:
        return sorted(p.pid for p in _owned.get(job_id, set()) if p.poll() is None)


def register_worker(job_id: str, worker_pid: int | None = None) -> None:
    """Register the worker process PID for a job. Used for crash detection.
    If worker_pid is not provided, uses the current process PID."""
    if worker_pid is None:
        worker_pid = os.getpid()
    with _lock:
        _worker_pids[job_id] = worker_pid
        _worker_heartbeats[job_id] = time.time()


def unregister_worker(job_id: str) -> None:
    """Unregister worker when job completes/terminates."""
    with _lock:
        _worker_pids.pop(job_id, None)
        _worker_heartbeats.pop(job_id, None)


def is_worker_alive(job_id: str) -> bool:
    """Check if the worker process for a job is still alive."""
    with _lock:
        pid = _worker_pids.get(job_id)
        if pid is None:
            return False
    try:
        if os.name == "nt":
            out = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV"],
                capture_output=True, text=True, timeout=5,
            )
            return f'"{pid}"' in (out.stdout or "")
        else:
            os.kill(pid, 0)
        return True
    except (ProcessLookupError, subprocess.TimeoutExpired):
        return False
    except PermissionError:
        # Process exists but we can't signal it
        return True
    except Exception:
        return False


def get_dead_worker_jobs() -> list[str]:
    """Get list of job_ids whose worker processes have died."""
    with _lock:
        job_ids = list(_worker_pids.keys())
    dead_jobs = []
    for job_id in job_ids:
        if not is_worker_alive(job_id):
            dead_jobs.append(job_id)
    return dead_jobs


async def recover_orphaned_jobs(db, job_id: str | None = None) -> int:
    """
    Recover jobs whose worker processes have died.
    If job_id is provided, recover only that job.
    Otherwise, scan all jobs with dead workers.
    Returns number of jobs recovered.
    """
    if job_id is not None:
        dead_jobs = [job_id] if not is_worker_alive(job_id) else []
    else:
        dead_jobs = get_dead_worker_jobs()
    
    recovered = 0
    for job_id in dead_jobs:
        # Kill any remaining processes for this job
        killed = terminate_job_procs(job_id)
        log.warning("Killed %d orphaned processes for dead worker job %s", killed, job_id)
        
        # Clean up registry state
        discard_job(job_id)
        unregister_worker(job_id)
        recovered += 1
    
    return recovered


def worker_heartbeat(job_id: str) -> None:
    """Update worker heartbeat timestamp."""
    with _lock:
        _worker_heartbeats[job_id] = time.time()


def check_stale_heartbeats(cutoff_seconds: float = 300) -> list[str]:
    """Get list of job_ids with stale heartbeats."""
    with _lock:
        now = time.time()
        stale = [
            job_id for job_id, hb in _worker_heartbeats.items()
            if now - hb > cutoff_seconds
        ]
    return stale


def _kill_tree(proc: subprocess.Popen) -> None:
    """Terminate a process and its descendants. Best-effort: a dead PID
    is success, not an error."""
    try:
        if sys.platform == "win32":
            # On Windows, use taskkill with /T to kill the process tree.
            # The process was started with CREATE_NEW_PROCESS_GROUP so
            # it's the root of a process group.
            result = subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode not in (0, 128, 255):  # 128/255 can mean "not found"
                log.warning("taskkill returned %d for pid %s: %s", result.returncode, proc.pid, result.stderr)
        else:
            pgid = os.getpgid(proc.pid)
            if pgid == os.getpgid(0):
                # Defence in depth: never SIGKILL our own group (that kills the
                # caller -- pytest, a worker, a CLI). Fall back to the child.
                log.warning("refusing to kill our own process group %s; killing pid %s only", pgid, proc.pid)
                proc.kill()
            else:
                os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError) as exc:
        log.debug("tree-kill for pid %s already gone: %s", proc.pid, exc)
    except Exception:
        log.exception("tree-kill for pid %s failed", proc.pid)


def _grace_s() -> float:
    try:
        return max(0.0, float(os.environ.get("RE_PROC_GRACE_S", "5")))
    except ValueError:
        return 5.0


def _terminate_gracefully(proc: subprocess.Popen, grace_s: float) -> str:
    """Ask THIS process (tree) to stop, wait ``grace_s``, then force-stop it. Targets the exact handle only: POSIX signals the
    process group we created for it (``start_new_session``), Windows sends CTRL_BREAK to its own new process group and falls back
    to ``taskkill /PID <pid> /T /F``. Never matches by name. Returns "graceful", "forced" or "gone"."""
    if proc.poll() is not None:
        return "gone"
    try:
        if sys.platform == "win32":
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError, ValueError) as exc:
        log.debug("graceful stop of pid %s not delivered: %s", proc.pid, exc)
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return "graceful"
        time.sleep(0.02)
    if proc.poll() is not None:
        return "graceful"
    _kill_tree(proc)
    return "forced"


def terminate_job_procs(job_id: str) -> int:
    """Kill every process tree owned by `job_id` and refuse future spawns
    for it until :func:`discard_job`. Returns the kill count. Safe to
    call with nothing registered (e.g. cancel before start)."""
    with _lock:
        _kill_orders.add(job_id)
        procs = list(_owned.get(job_id, set()))
    killed = 0
    for proc in procs:
        if proc.poll() is None:
            _kill_tree(proc)
            killed += 1
    log.info("terminated %d owned process(es) for job %s", killed, job_id)
    return killed


def discard_job(job_id: str) -> None:
    """Forget all registry state for a job (terminal outcomes call this
    unconditionally). Pending kill orders are dropped with it."""
    with _lock:
        _owned.pop(job_id, None)
        _kill_orders.discard(job_id)


def run_owned(
    cmd: list[str],
    *,
    timeout: float | None = None,
    job_id: str | None = None,
    **kwargs,
) -> subprocess.CompletedProcess:
    """Drop-in bounded replacement for ``subprocess.run`` at backend
    launch sites. Registers the child against the current job (or the
    explicit `job_id`), waits with `timeout`, unregisters, and returns
    the completed process. Raises :exc:`subprocess.TimeoutExpired`
    (after tree-killing) like ``subprocess.run`` does, or
    :exc:`ProcessKilledError` if the job was cancelled before/during
    the spawn."""
    owner = job_id if job_id is not None else _current_job.get()
    # Stage-attempt cancellation (engine.core.cancel): the runner's event for the attempt running on this thread. Distinct from the
    # job-level kill order above: it fires on a stage deadline / abort, when the JOB may well continue (an optional stage).
    cancel = kwargs.pop("cancel", None)
    if cancel is None:
        from engine.core.cancel import current_cancel

        cancel = current_cancel()
    if cancel is not None and cancel.is_set():
        from engine.core.cancel import StageAbandoned

        raise StageAbandoned(f"stage abandoned; refusing to spawn {cmd[0] if cmd else '?'}")
    if owner is not None:
        with _lock:
            if owner in _kill_orders:
                raise ProcessKilledError(
                    f"job {owner} was cancelled; refusing to spawn {cmd[0] if cmd else '?'}"
                )
    popen_kwargs = dict(kwargs)
    # capture_output is a subprocess.run convenience, not a Popen
    # argument: translate it exactly the way run() does, so migrated
    # call sites keep working byte-for-byte.
    if popen_kwargs.pop("capture_output", False):
        popen_kwargs.setdefault("stdout", subprocess.PIPE)
        popen_kwargs.setdefault("stderr", subprocess.PIPE)
    # ALWAYS isolate the child in its own session/process group, whether or not a
    # job owns it. Without this, a timeout on the no-job path (tests, CLI) made
    # _kill_tree's killpg() signal the CALLER's group: a 1 s timeout in a test
    # killed pytest itself (seen as a SIGKILL/lost runner on shard 8).
    if os.name == "nt":
        popen_kwargs.setdefault("creationflags", subprocess.CREATE_NEW_PROCESS_GROUP)
    else:
        popen_kwargs.setdefault("start_new_session", True)
    proc = subprocess.Popen(cmd, **popen_kwargs)
    if owner is not None:
        # (Job-level crash-detection registration is done once by
        # set_current_job. Calling register_worker here, under _lock,
        # self-deadlocked: _lock is a non-reentrant threading.Lock and
        # register_worker takes it again.)
        with _lock:
            _owned.setdefault(owner, set()).add(proc)
    try:
        # Wait in short communicate() slices, NOT poll()+sleep: a child
        # that writes more than the OS pipe buffer (~64 KB; COLMAP logs
        # far more) to a captured stdout/stderr blocks forever on write
        # while we spin on poll(), and never exits -- a deadlock measured
        # on every real COLMAP run. communicate() drains the pipes while
        # it waits; a slice that expires resumes where it left off.
        started = time.time()
        last_heartbeat = started
        while True:
            try:
                stdout, stderr = proc.communicate(timeout=0.1 if cancel is not None else 0.5)
                if cancel is not None and cancel.is_set():
                    # cancellation raced the child's own completion: cancellation wins, so its output is never taken as a result
                    from engine.core.cancel import StageAbandoned

                    raise StageAbandoned(f"stage abandoned as {cmd[0] if cmd else '?'} finished")
                break
            except subprocess.TimeoutExpired:
                if cancel is not None and cancel.is_set():
                    from engine.core.cancel import StageAbandoned

                    how = _terminate_gracefully(proc, _grace_s())
                    try:
                        proc.communicate(timeout=10)  # drain the pipes and reap
                    except Exception:  # noqa: BLE001
                        pass
                    log.info("stage abandoned: stopped owned pid %s (%s)", proc.pid, how)
                    raise StageAbandoned(f"stage abandoned; {cmd[0] if cmd else '?'} stopped ({how})") from None
                now = time.time()
                if timeout is not None and now - started > timeout:
                    raise subprocess.TimeoutExpired(cmd, timeout) from None
                if owner is not None and now - last_heartbeat > 30:
                    worker_heartbeat(owner)
                    last_heartbeat = now
        return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        try:
            proc.wait(timeout=10)
        except Exception:
            pass
        raise
    finally:
        if owner is not None:
            with _lock:
                live = _owned.get(owner)
                if live is not None:
                    live.discard(proc)
                    if not live:
                        _owned.pop(owner, None)


class WorkerSandbox:
    """Isolated execution sandbox for worker jobs (Task E12-1).

    Guarantees:
    1. Scoped ephemeral workspace per job under a designated sandbox root.
    2. Path traversal protection: rejects any relative or absolute paths escaping the sandbox root.
    3. Deterministic cleanup upon exit or failure.
    """

    def __init__(self, job_id: str, base_dir: str | None = None):
        from pathlib import Path
        self.job_id = job_id
        root = Path(base_dir or os.environ.get("REALITY_SANDBOX_ROOT", "./data/sandboxes")).resolve()
        self.sandbox_dir = root / job_id
        self._active = False

    def __enter__(self) -> WorkerSandbox:
        self.sandbox_dir.mkdir(parents=True, exist_ok=True)
        self._active = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()

    def resolve_path(self, rel_path: str) -> Path:
        """Safely resolve path within sandbox; raises ValueError if path escapes."""
        # A backslash is a path separator on Windows but an ordinary filename character on POSIX, so "..\\..\\x" would
        # escape on one OS and stay inside on the other. Treat it as a separator everywhere: the same input is refused
        # on every platform (and a path that later reaches a Windows consumer cannot smuggle a traversal).
        candidate = (self.sandbox_dir / rel_path.replace("\\", "/")).resolve()
        try:
            candidate.relative_to(self.sandbox_dir)
        except ValueError:
            raise ValueError(f"Path traversal detected: {rel_path} escapes sandbox {self.sandbox_dir}")
        return candidate

    def cleanup(self) -> None:
        if self.sandbox_dir.exists():
            import shutil
            try:
                shutil.rmtree(self.sandbox_dir, ignore_errors=True)
            except Exception as e:
                log.warning("Failed to clean up sandbox %s: %s", self.sandbox_dir, e)
        self._active = False