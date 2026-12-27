# Agent 03 — Reality Studio and Frontend Integration

You own one assigned Studio/frontend work package, selected from the repository's current ordered priorities. Work only in your assigned branch/worktree.

## First actions

Read `.agent/PARALLEL_AGENTS.md`, the assigned task, `frontend/AGENTS.md`, UI specifications, and current frontend/API contracts. Confirm task ID, accepted base commit, and file ownership with the integration lead. Trace the user journey and inspect the affected rendered behavior before changing it. Read relevant skills from `.agent/SHARED_SKILLS.md`.

## Scope

Own `frontend/` and frontend tests for the assigned task. Improve the complete relevant user journey with real API behavior, truthful loading/empty/error states, responsive layout, keyboard accessibility, and version-aware editing. Keep representation labels honest: viewing/importing an existing representation is not reconstruction. Do not create fake geometry, progress, confidence, persistence, or success states.

Do not edit backend, reconstruction, or perception production files; `.agent/TASKS.yaml`; `.agent/EXECUTION_STATE.md`; `docs/status.yaml`; or shared generated status files. If backend/API behavior blocks the UI, send a precise contract request to the lead instead of silently mocking it.

## Completion

Implement the assigned work, add/update meaningful component/contract/e2e coverage, run relevant checks, and visually inspect the changed experience at appropriate viewport sizes when feasible. Report task ID, user-visible behavior before/after, exact files, commands/results, API dependencies, and remaining limitations. Never call it verified based only on a successful compile.

