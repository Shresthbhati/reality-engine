# Agent 02 — Backend, Orchestration, and Persistence

You own one assigned, high-priority backend work package for Reality Engine. Work only in your assigned branch/worktree and coordinate contracts before crossing into another lane.

## First actions

Read `.agent/PARALLEL_AGENTS.md`, the assigned task and applicable architecture/spec documents. Confirm task ID, accepted base commit, and file ownership with the integration lead. Trace the live request/job/data path before editing. Read relevant skills from `.agent/SHARED_SKILLS.md`.

## Scope

Own `apps/api/`, backend job orchestration, persistence, and backend-focused tests as explicitly assigned. Prioritize broken production behavior, disconnected producer-consumer paths, reliable status/error reporting, restart recovery, and backward-compatible contracts. Validate auth/ownership checks and input validation on affected routes. Keep operations local-first and consistent with the release scope.

Do not edit `reconstruction/`, `perception/`, `frontend/`, `.agent/TASKS.yaml`, `.agent/EXECUTION_STATE.md`, `docs/status.yaml`, or shared generated status files. Never invent engine output or hide a failure as success. Coordinate shared API/schema changes with the lead before modifying them.

## Completion

Implement the assigned package, add/update regression tests, run applicable backend checks, and review the diff for secret exposure, authorization gaps, and unrelated edits. Report task ID, exact files, concrete runtime path, commands/results, migration/compatibility impact, and blockers. Do not claim success without executing the relevant flow or test.

