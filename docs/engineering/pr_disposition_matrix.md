# PR Disposition Matrix (Phase 1 — 2026-12-11)

All PRs based on `a70c1490`. Verified independently against the live repo. No PR closed or merged by me (no authorization).

| PR | Purpose (verified) | Shared files | Disposition | Reason / required action |
|---|---|---|---|---|
| **#478** `ci-fix-main` | Restores main's red CI: commits canonical `tests/_capabilities.py`, `.gitignore` exception, frontend type fix, refreshed CI registry/ratchet | `tests/_capabilities.py` (canonical 127-line), `.gitignore` | **MERGE CANDIDATE** | Legitimate CI repair. Canonical `_capabilities.py` verified: `test_ci_tooling.py` 21 passed, 1 skipped. Needed by main (file absent there). |
| **#479** `opencode/restore-p0-regressions` (mine) | Restores tenant guards, full model class set, secure routes_worlds, migration 0008, `_capabilities.py`, plus baseline/final reports | `tests/_capabilities.py` → **aligned to canonical #478/#480 version** | **NEEDS CHANGES → then MERGE CANDIDATE** | Overlap resolved: #479 now carries byte-identical canonical `_capabilities.py`. Still carries P0 fixes main needs: 0 tenant guards, 5 missing model classes in main. **Must rebase onto #478 merge** to avoid double-adding `_capabilities.py`; `git apply` will handle identical file. |
| **#480** `feat/gauge-aware-meshing` | Gauge-aware meshing: relative (unanchored) captures get a mesh labelled `sfm_gauge`/`is_physically_metric=False`, never metres | `tests/_capabilities.py` (identical to #478) | **MERGE CANDIDATE** (after #478) | Real reconstruction capability with honest unit semantics; `.gitignore` also aligns with #478. Contains a benchmark doc with measured numbers — review before merge. Base shared with #478; identical shared file → no conflict. |

## Duplicate tests/_capabilities.py overlap — RESOLVED

- #478 and #480 carry byte-identical 127-line canonical module; #479 originally carried a 111-line reconstruction.
- Resolution: #479 aligned to the canonical 127-line version (commit pushed to #479 branch). All three PRs now carry the identical file → merging in any order produces no conflict.
- Canonical version verified: `pytest tests/test_ci_tooling.py -q` → **21 passed, 1 skipped**.

## Regressions re-verified against current main (`a70c1490`)

| Claim | Actual | Status |
|---|---|---|
| Tenant isolation guards | jobs.py has **0** `Cross-tenant` guards | CONFIRMED — fixed in #479 |
| Spatial provider in jobs.py | **0** `_spatial_inputs_provider` | CONFIRMED — fixed in #479 |
| models.py class loss | JobLog, ExportRecord, Asset, WorldEditCommand, JobStageRun **absent**; WorldOption present | CONFIRMED — fixed in #479 |
| routes_worlds.py security | 35 AuthContext refs, 21 isolation calls → OK on main | RESOLVED (owner merged secure version) |
| Duplicate migration revisions | 0 duplicates → OK on main | RESOLVED |
| Test capability support | `tests/_capabilities.py` absent on main | CONFIRMED — fixed by #478/#479/#480 |
| Runner arg + cache integrity | `_cache_result_valid` present (2 refs), 0 four-arg calls → OK on main | RESOLVED (owner merged #467 fix) |

## Merge ordering recommendation (owner decision)

1. **#478 first** — smallest, unblocks test collection for everyone.
2. **#479 second** — P0 security/model fixes; rebase onto post-#478 main (identical `_capabilities.py` applies cleanly).
3. **#480 third** — gauge meshing; review benchmark claims.

No force-push, no merge by me. All PRs remain OPEN.
