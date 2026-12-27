# Reality Engine Parallel Agent Kit

This kit replaces the broad six-agent mandates in the pasted note with branch-safe prompts that follow this repository's actual release scope and task authority.

## Shared setup

Every agent reads `AGENTS.md`, `RELEASE.md`, `.agent/ENGINEERING_CONSTITUTION.md`, `.agent/REALITY_ENGINE_MISSION.md`, `.agent/TASKS.yaml`, `.agent/EXECUTION_STATE.md`, `docs/STATUS.md`, and the applicable subsystem specifications before editing. `RELEASE.md` defines the shipped product; `.agent/TASKS.yaml` and `EXECUTION_STATE.md` define current execution state. Verify both against source before relying on old status text.

The shared skill library lives at `C:\Users\shres\.agents\skills`. Use `.agent/SHARED_SKILLS.md` to pick relevant skills. Read a skill's `SKILL.md` before applying it. Skills are optional guidance; repository instructions and observed code win. Do not copy or install the entire library.

## Parallel launch and branch safety

Use one separate Git worktree and local branch per implementation agent. Never let two agents edit the same worktree. Branch names use `codex/reality-<lane>-<short-task>`. Do not push, publish, merge, or change repository settings as part of a prompt run.

Before preparing worktrees, inspect `git status --short --branch`, `git rev-parse HEAD`, `git worktree list`, and the current branch's relationship to `origin/main`. If the shared checkout has uncommitted changes, do not stash, reset, commit, copy, or rebase them implicitly. First preserve and reconcile that work with the user or integration lead. Create the branches from the agreed current base, not from an assumed clean checkout. Current inspection found extensive uncommitted changes and a branch eight commits behind `origin/main`; no worktrees should be launched from this checkout until the base is reconciled.

One integration lead assigns distinct task IDs before implementation agents start. Each implementation branch receives one task or a tightly related set from the existing priority order. Do not let every agent independently choose the same top priority. The lead alone edits `.agent/TASKS.yaml`, `.agent/EXECUTION_STATE.md`, generated `docs/STATUS.md`, and shared status registries during integration. Agents report evidence and proposed status changes to the lead.

## Prompt files

1. `prompts/01-reconstruction.md` — reconstruction and perception implementation.
2. `prompts/02-backend.md` — API, orchestration, persistence, and job reliability.
3. `prompts/03-studio.md` — Reality Studio and frontend/API integration.
4. `prompts/04-quality.md` — focused test, benchmark, diagnostics, and release evidence work.
5. `prompts/05-integration-lead.md` — task allocation, branch integration, status evidence, and merge readiness.
6. `prompts/06-independent-verification.md` — read-only adversarial review after implementation branches are ready.

## Operating limits

- Keep implementation within Reality Engine 1.0: local-first room reconstruction from ordinary photos, versioned evidence-backed World, correction workflow, and supported exports. Do not turn experimental subsystems into release promises.
- Follow the ordered task queue. Do not create a competing roadmap or skip a difficult higher-priority item.
- Avoid overlapping file ownership. Shared contracts require an explicit handoff to the integration lead before both sides change them.
- Do not add a dependency or pretend an unavailable model/weight/service is present. Verify real runtime capability and licence.
- Do not claim dimensional accuracy without physical ground-truth evidence. Keep synthetic, real-image development, and physical-ground-truth evidence distinct.
- Agents should report exact files, commands, test results, commit/branch IDs when applicable, blockers, and integration needs. The lead advances status only after implementation, integration, tests, diagnostics, and documentation are evidenced.

