# Shard 8: RSS attribution and the SIGKILL

Measured 2026-12-14 on `origin/main` (`d764edf2`), branch `ci/main-reliability`.
Tools added by this change: `scripts/ci_rss_sample_plugin.py` (per-test-file peak
RSS sampler) and `scripts/ci_shard_rss.py` (runner). The shard job now runs with
`-p ci_rss_sample_plugin --rss-out rss-shardN.json` and uploads that file, so a
killed or lost runner leaves memory evidence instead of "logs lost".

## 1. Per-file RSS (full shard 8, `-m "not slow"`, Python 3.14.7, Windows)

Result: **1000 passed, 8 skipped, 8m05s, exit 0**. Process start 82.5 MiB; process
peak **2620.9 MiB**. Peak, and the file it occurred in, per test file:

| peak MiB | file |
|---:|---|
| 2620.9 | tests/test_sequential_maximum_fidelity.py |
| 1665.6 | tests/test_studio_browser_e2e.py |
| 1665.6 | tests/test_stacked_storey_reconstruction.py |
| 1665.5 | tests/test_space_graph.py |
| 1665.5 | tests/test_spatial_adapter_adversarial.py |
| 1665.5 | tests/test_spatial_tiling.py |
| 1665.5 | tests/test_shared_evidence_matrix.py |
| 1490.6 | tests/test_room_fidelity_report.py |
| 1475.4 | tests/test_scene_identity.py |
| 1467.7 | tests/test_reconstruction_validation.py |
| 1456.7 | tests/test_room_geometry_validator.py |
| 1455.8 | tests/test_runtime_foundation.py |
| 1424.0 | tests/test_security_audit.py |
| 1423.5 | tests/test_scene_scale.py |
| 1410.6 | tests/test_request_tracing.py |

The single heaviest test is
`tests/test_sequential_maximum_fidelity.py::test_api_routes_engines_endpoints`
(2620.9 MiB peak; the full pipeline test in the same file peaks at 2421.1 MiB).
The trajectory file itself is small:
`tests/test_trajectory_backend.py` peaks at **113.6 MiB**, 22 passed in 8.5 s.

**Conclusion: not memory exhaustion and not slow accumulation.** One test file
(`test_sequential_maximum_fidelity.py`) accounts for the maximum (2.62 GB peak),
inside a 7 GB GitHub runner; after it the process settles around 1.4-1.7 GB.
Raising the memory limit or moving the trajectory file to another shard would not
change anything.

## 2. Why the shard is SIGKILLed

The trajectory timeout test is deterministic and does not need a real VIO binary:

`tests/test_trajectory_backend.py::TestSubprocessAdapterContract::test_hung_binary_times_out_explicitly`
sets `TRAJECTORY_SUBPROCESS_TIMEOUT_SECONDS=1`, starts a normal subprocess and
expects a 1 s timeout.

That path reaches `trajectories/backend/subprocess_backend.py` ->
`reconstruction.proc.run_owned`. In `reconstruction/proc.py`:

* the child gets its own session/process group **only when `owner is not None`**
  (lines in `run_owned`: `if owner is not None: ... start_new_session=True`);
* tests and CLI callers have no job context, so `owner` is `None` and the child
  stays in the **pytest process's own group**;
* on timeout, `_kill_tree` does `os.killpg(os.getpgid(proc.pid), SIGKILL)`.

`os.getpgid(proc.pid)` therefore returns **pytest's** group, and `os.killpg`
SIGKILLs pytest (and the step shell). On GitHub this appears as the shard step
being cancelled / the runner lost, not as an OOM or a test failure. It is a
specific test that triggers a product defect in process ownership geometry; it
is not runner pressure.

This was an **observed** CI symptom (the 40-minute job, the step and job
timeouts that never fire, the cancelled job with no log) plus a **code-path
diagnosis**. It has now been confirmed on a Linux runner: on PR #491 the shard
completed in **107.5 s** (previously 40 min then cancelled), with no SIGKILL and
no hang, and `tests/test_trajectory_backend.py` passed. That run also produced
Linux per-file RSS: start 44.4 MiB, process peak **756.3 MiB**
(`tests/test_two_view_geometry.py`); the trajectory file peaked at 640.2 MiB
(accumulated imports, not runaway growth). Memory is not the constraint.

Applied fix in `reconstruction/proc.py`:

```python
# run_owned: ALWAYS isolate the child, not only when a job owns it
if os.name == "nt":
    popen_kwargs.setdefault("creationflags", subprocess.CREATE_NEW_PROCESS_GROUP)
else:
    popen_kwargs.setdefault("start_new_session", True)

# _kill_tree: never signal our own group (defence in depth)
pgid = os.getpgid(proc.pid)
if pgid == os.getpgid(0):
    log.warning("refusing to kill our own process group %s; killing pid %s only", pgid, proc.pid)
    proc.kill()
else:
    os.killpg(pgid, signal.SIGKILL)
```

Focused tests added to `tests/test_proc_ownership.py`:
`test_timeout_isolates_child_and_never_signals_own_group` (parametrised over
no owner / job owner: timeout still raises, the child is dead, pytest is alive,
and on POSIX the child's process group differs from ours) and
`test_kill_tree_refuses_to_signal_own_group` (POSIX only: with a forced shared
group, `killpg` is never called and the child is still killed).

### Verification status of the fix

* Windows local: `tests/test_proc_ownership.py` + `tests/test_trajectory_backend.py`
  -> **30 passed, 1 skipped** (the POSIX-only guard test skips on Windows).
* Linux (PR #491, run 49270406758): shard 8 -> 1066 tests, **107.5 s**, no kill.
  Two failures remain and are unrelated to this fix:
  `tests/test_colmap_gpu_and_stage_report.py::test_mixed_sizes_share_one_camera_per_size_folder`
  (`ImportError: cannot import name '_size_folders' from reconstruction.backend.colmap_backend`,
  a product symbol missing on main) and
  `tests/test_deployment_and_docs.py::test_committed_openapi_lists_every_route`
  (`docs/openapi.json` is stale). Both belong to their product/docs owners.

## 3. Nightly slow tests

Nightly run 49137437850 failed in 2m39s with:
`monocular depth unavailable: Missing perception dependencies: torch, torchvision.
Install with: pip install -e .[perception]`. The `slow` job installed only
`.[dev]`, so the real-photo acceptance journey could not run. The job now runs
`pip install -e ".[dev,perception]"`; the test itself is unchanged and not skipped.

## 4. Static-analysis coordination (baseline not raised)

Measured on `origin/main`: Ruff **4329** against the committed baseline
**4314**; the gate stays `--fail-on-regression`. Three files are over their
per-file budget; the rest of the tree is under budget (net +15):

| file | now (budget) | delta | introduced by |
|---|---:|---:|---|
| reconstruction/dense_pipeline.py | 15 (8) | +7 | #489 |
| reconstruction/backend/locate.py | 6 (0) | +6 | #451 (preserve import) |
| perception/quality/spatial_budget.py | 6 (0) | +6 | #490 |

Owner for all three is the `reconstruction` / `perception` owners
(`.github/CODEOWNERS`: `@Shresthbhati`). These are not fixed here because this
branch owns CI workflow and test tooling, not product code; the baseline is not
raised, so the gate stays red until the owners clean their files.
