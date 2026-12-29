# A1 swarm live state

Launch environment: Freebuff with `spawn_agents` (web-researcher agents available), plus `bash`/`python` on the local machine.
Session date: 2026-12-28.

## What actually launched

Only `researcher-web` agents could be started from this environment. Four launched and returned reports:

- A1-S1 — CI / Release / Test Infrastructure (web researcher)
- A1-S5 — Capability System Production Integration (web researcher)
- A1-S6 — API / Security / Data Integrity (web researcher)
- A1-S10 — Independent Integration Auditor (web researcher)

A subagent counts as launched only when the execution environment confirms it started. The four above are confirmed launched because `spawn_agents` returned their reports.

## What did not launch

The following were prepared in the swarm register but NOT launched from this environment:

- A1-S2 — Pipeline and Job Lifecycle Engineer
- A1-S3 — Engine Registry and Provider Integration Engineer
- A1-S4 — WorldIR / WorldStore / Spatial Data Engineer
- A1-S7 — Reality Studio / User Experience Engineer
- A1-S8 — Multi-Scale World and Geographic Architecture Engineer
- A1-S9 — Export / Interoperability / Performance Engineer

A1-S3, A1-S7, A1-S8, A1-S9 are GPU-dependent and must wait for the GPU lock to be released anyway.

## Why the rest did not launch

The local machine cannot confirm a started subagent for the remaining roles from this environment. The launch gate helpers confirm:
- GPU lock exists: `~/.reality_engine/gpu.lock`, owned by `shres`, created 2026-12-28 18:22.
- Branch: `feat/studio-visual-intelligence`
- HEAD: `bb5a37186b3fcee45345d3ad15cf61acbe53076e`
- Dirty working tree with pre-existing and A1-local edits.

So the swarm is not full. This document exists to record that fact honestly rather than pretend a full nine-agent swarm ran.

## Launch gate summary

- GPU lock held: yes.
- CPU-only verification/audit agents: launched 4 of the available web-researcher roles.
- Remaining CPU agent work: deferred until the launch environment can start them.
- GPU agent work: reserved; not started.

## Immediate next actions

1. Diagnose the live `/api/worlds?store=...` failure from the actual capture/log before treating the current 400 guard as a fix. This is the one P0 integration defect that gates API reliability and it is still unresolved in the source.
2. Confirm real production consumers for `stage_toggle_verdict` / `capability_metadata` before claiming the capability system is integrated.
3. Repair the `routes_worlds.py` line-ending / import-position churn introduced by `2bbf0424` and `bb5a371` before further work lands on that file.
4. Re-run CI registry and shard checks from the local machine on this HEAD and record the real exit state.
