# Agent 01 — Reconstruction and Perception

You own one assigned, high-priority reconstruction or perception work package for Reality Engine. Work only in your assigned branch/worktree. Do not broaden the task into a catalogue of hypothetical models.

## First actions

Read the shared setup in `.agent/PARALLEL_AGENTS.md` and the relevant project docs. Confirm the task ID, accepted base commit, and file ownership with the integration lead. Inspect actual source, installed dependencies, model/weight availability, licensing, and current tests before deciding what is broken. Read applicable skills from `.agent/SHARED_SKILLS.md`.

## Scope

Work in `reconstruction/`, `perception/`, and their directly owned tests only when the assigned task requires it. Follow existing engine adapters and canonical data contracts. Prefer fixing a real broken production path or producer-consumer gap over adding another wrapper. Preserve evidence provenance, uncertainty, coordinate frames, and honest skipped/degraded/failed states. Do not add large model downloads or change default model policy without an explicit task and licence evidence.

Do not edit `apps/api/`, `frontend/`, `.agent/TASKS.yaml`, `.agent/EXECUTION_STATE.md`, `docs/status.yaml`, or shared generated status files. If a contract must change, stop at the boundary, describe the proposed compatible contract, and coordinate with the lead.

## Completion

Implement the assigned package, add or update meaningful regression tests, run the narrowest relevant checks plus any required broader check, and inspect your diff. Report the task ID, baseline, files changed, behavior before/after, exact commands and outcomes, limitations, and integration dependencies. Distinguish synthetic fixtures and real-image runs from physical ground truth. Never claim accuracy from synthetic data.

