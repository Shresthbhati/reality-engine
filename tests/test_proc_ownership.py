"""Process ownership proofs (P0 mission §5): cooperative cancellation of
owned subprocesses with tree termination, kill orders, and timeouts.

Uses deterministic stub children (the interpreter itself sleeping) --
never COLMAP/ORB-SLAM. No shell anywhere: every spawn is list-argv.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

import pytest

from reconstruction.proc import (
    ProcessKilledError,
    discard_job,
    owned_pids,
    run_owned,
    set_current_job,
    terminate_job_procs,
)

SLEEPER = [sys.executable, "-c", "import time; time.sleep(120)"]


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    for job in ("j-basic", "j-kill", "j-tree", "j-order", "j-timeout", "j-plain", "j-isolated"):
        discard_job(job)
    set_current_job(None)


def test_plain_run_without_job_context():
    """No job bound: plain bounded subprocess.run semantics, nothing
    registered, nothing to clean."""
    proc = run_owned(
        [sys.executable, "-c", "print('hi')"],
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == "hi"
    assert owned_pids("anyone") == []


def test_kill_running_child_marks_completed_process():
    """Terminate a live owned child: the waiter returns a nonzero
    completion (no hang, no exception type change), the child is dead,
    and the registry is empty afterwards."""
    results = []

    def _run():
        # threading.Thread (unlike asyncio.to_thread, which the worker
        # uses in production) does not inherit context: bind explicitly
        # to simulate the inherited job context faithfully.
        set_current_job("j-kill")
        results.append(run_owned(SLEEPER, capture_output=True, text=True, timeout=120))

    t = threading.Thread(target=_run)
    t.start()
    deadline = time.time() + 15.0
    while not owned_pids("j-kill"):
        assert time.time() < deadline, "child never registered"
        time.sleep(0.05)
    (pid,) = owned_pids("j-kill")
    assert terminate_job_procs("j-kill") == 1
    t.join(timeout=30)
    assert not t.is_alive()
    assert results and results[0].returncode != 0
    assert owned_pids("j-kill") == []
    # The OS-level process is really gone, not just forgotten.
    assert not _alive(pid)


def _alive(pid: int) -> bool:
    if os.name == "nt":
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV"],
            capture_output=True, text=True, timeout=15,
        )
        return f'"{pid}"' in (out.stdout or "")
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


_GRANDCHILD_SCRIPT = (
    "import subprocess, sys, time; "
    "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); "
    "print(p.pid, flush=True); "
    "p.wait()"
)


def test_descendant_tree_terminated(tmp_path):
    """A grandchild outlives naive child-only kills: the tree kill must
    take descendants too, on this platform's strategy."""
    set_current_job("j-tree")
    grandchild_pids: list[int] = []

    def _run():
        proc = subprocess.Popen(
            [sys.executable, "-c", _GRANDCHILD_SCRIPT],
            stdout=subprocess.PIPE, text=True,
            **({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
               if os.name == "nt" else {"start_new_session": True}),
        )
        # NOTE: raw Popen here (not run_owned) so the test observes the
        # exact tree semantics run_owned relies on: new session/group +
        # group kill. run_owned itself is covered by test_kill_running.
        import reconstruction.proc as _proc

        with _proc._lock:
            _proc._owned.setdefault("j-tree", set()).add(proc)
        try:
            line = proc.stdout.readline()
            grandchild_pids.append(int(line.strip()))
            proc.wait(timeout=120)
        finally:
            with _proc._lock:
                live = _proc._owned.get("j-tree")
                if live is not None:
                    live.discard(proc)

    t = threading.Thread(target=_run)
    t.start()
    deadline = time.time() + 20.0
    while not grandchild_pids:
        assert time.time() < deadline, "grandchild pid never reported"
        time.sleep(0.05)
    assert terminate_job_procs("j-tree") == 1
    t.join(timeout=30)
    assert not t.is_alive()
    assert not _alive(grandchild_pids[0]), "grandchild survived the tree kill"


def test_kill_order_refuses_late_spawn():
    """Cancel-before-start: a kill order with nothing registered makes
    the next spawn raise instead of starting doomed work."""
    assert terminate_job_procs("j-order") == 0
    with pytest.raises(ProcessKilledError):
        run_owned(SLEEPER, capture_output=True, text=True, timeout=30, job_id="j-order")
    # Orders clear with the job: a later incarnation may spawn again.
    discard_job("j-order")
    proc = run_owned(
        [sys.executable, "-c", "print('again')"],
        capture_output=True, text=True, timeout=30, job_id="j-order",
    )
    assert proc.returncode == 0


def test_timeout_kills_and_reaps():
    """Timeout propagates as TimeoutExpired (subprocess.run contract),
    the timed-out child is really dead (not leaked), and the registry
    is empty afterwards."""
    outcome: list = []

    def _run():
        set_current_job("j-timeout")
        try:
            run_owned(SLEEPER, capture_output=True, text=True, timeout=2)
            outcome.append("returned")
        except subprocess.TimeoutExpired:
            outcome.append("timeout")

    t = threading.Thread(target=_run)
    t.start()
    deadline = time.time() + 15.0
    pids = []
    while not pids:
        assert time.time() < deadline, "child never registered"
        time.sleep(0.05)
        pids = owned_pids("j-timeout")
    t.join(timeout=30)
    assert not t.is_alive()
    assert outcome == ["timeout"]
    assert owned_pids("j-timeout") == []
    assert not _alive(pids[0]), "timed-out child still alive"


def _child_identity_script(pid_file: str, pgid_file: str) -> str:
    return (
        "import os, sys, time\n"
        "open(sys.argv[1], 'w').write(str(os.getpid()))\n"
        "pgid = os.getpgid(0) if hasattr(os, 'getpgid') else -1\n"
        "open(sys.argv[2], 'w').write(str(pgid))\n"
        "time.sleep(60)\n"
    )


def _wait_dead(pid: int, timeout: float = 15.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return False


@pytest.mark.parametrize("owner", [None, "j-isolated"])
def test_timeout_isolates_child_and_never_signals_own_group(tmp_path, owner):
    """Timeout cleanup must terminate the child, raise TimeoutExpired, and
    leave the caller (pytest) alive -- with or without a job owner.

    Regression: when no job owned the child it inherited pytest's process
    group, so _kill_tree's killpg() SIGKILLed pytest itself (shard 8 was
    killed during the trajectory tests).
    """
    pid_file = tmp_path / "pid"
    pgid_file = tmp_path / "pgid"
    cmd = [sys.executable, "-c", _child_identity_script(str(pid_file), str(pgid_file)),
           str(pid_file), str(pgid_file)]

    with pytest.raises(subprocess.TimeoutExpired):
        run_owned(cmd, capture_output=True, text=True, timeout=2, job_id=owner)

    # If killpg had signalled our group, this process would be gone and the
    # assertions below would never run; reaching them is part of the proof.
    pid = int(pid_file.read_text())
    assert _wait_dead(pid), "timed-out child still alive"
    if os.name != "nt":
        assert int(pgid_file.read_text()) != os.getpgid(0), (
            "child was not isolated in its own process group"
        )


def test_kill_tree_refuses_to_signal_own_group(monkeypatch):
    """Defence in depth: if a child somehow shares our group, _kill_tree
    must not killpg() it -- it falls back to killing that pid only."""
    if os.name == "nt":
        pytest.skip("POSIX process groups")
    import reconstruction.proc as proc_mod

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        monkeypatch.setattr(proc_mod.os, "getpgid", lambda _pid: 4242)
        calls: list = []
        monkeypatch.setattr(proc_mod.os, "killpg", lambda *args: calls.append(args))
        proc_mod._kill_tree(proc)
        assert calls == [], "killpg was called on our own group"
        assert proc.wait(timeout=15) is not None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=15)


def test_large_captured_output_does_not_deadlock():
    """Regression: a child writing far more than the OS pipe buffer to a
    captured stdout/stderr used to block on write while run_owned spun on
    poll(), so it never exited (measured: every real COLMAP run hung with
    ~0 CPU). It must finish, return all output, and keep its exit code."""
    code = (
        "import sys\n"
        "sys.stdout.write('o' * 1_000_000)\n"
        "sys.stderr.write('e' * 1_000_000)\n"
        "sys.exit(3)\n"
    )
    result = run_owned([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert result.returncode == 3
    assert len(result.stdout) == 1_000_000
    assert len(result.stderr) == 1_000_000
