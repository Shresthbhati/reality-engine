# Swarm Execution Audit — OpenCode v2.2.5

Date: 2026-12-28. Orchestrator session: OpenCode Rune (`hy4-flash-free`). Evidence files: `C:\Users\shres\AppData\Local\Temp\opencode\swarm_probe_{A..I}.json`.

## 1. Actual installation and configuration

| Item | Observed |
|---|---|
| CLI | `C:\Users\shres\AppData\Roaming\npm\opencode.cmd --version` → `opencode v2.2.5` |
| CLI subcommands | `opencode run`, `session`, `api`, `models`, `mcp`, `plugin`, `serve`, `service`, `debug`, `acp`, `auth`, `reload` (no `agents` subcommand in v2.2.5; `opencode agents` interprets `agents` as a directory and fails `ENOENT`) |
| `~/.config/opencode/opencode.json` | `{"$schema": ..., "plugin": ["./plugins/claude-mem.js"]}` — no permission block, no model/agent block |
| `~/.config/opencode/opencode.jsonc` | two OpenAI-compatible providers `omniroute` and `omni1route` at `http://localhost:20128/v1`: `auto/best-coding`, `opencode-zen/gpt-5.5`, `oc/deepseek-v4-flash-free`; no top-level model or agent assignment, no permission block |
| `~/.config/opencode/service.json` | `password` and `remote.route` (redacted); no permission block |
| Agent definitions | `~/.config/opencode/agents/*.md`: **162 markdown files**, all `mode: subagent`, **0 declare `model:` explicitly** (they inherit the session model) |
| Permissions | No `permission` key in any JSON config under `~/.config/opencode`; no permission-based block on delegation observed |
| Harness subagent registry | 150+ named agents available to the orchestrator's `subagent` tool (display names such as `general`, `explore`, `Codebase Onboarding Engineer`) |

## 2. Invocation repair (real defect found and fixed)

First parallel batch: `subagent(agent="codebase-onboarding")` failed with `Unknown agent: codebase-onboarding`; `general` and `explore` succeeded. The harness resolves **display names** (`Codebase Onboarding Engineer`) from agent frontmatter `name:`, not markdown filename slugs (`codebase-onboarding.md`). Re-invoking with `"Codebase Onboarding Engineer"` succeeded. No config file needed editing; existing agent definitions and user settings preserved. Models were not changed.

## 3. Controlled parallel execution proof

Each probe recorded real `datetime.now(timezone.utc).isoformat()` at start and finish, wrote its own distinct JSON file, and reported task, files read/modified and commands.

| Batch | Agent | Started UTC | Finished UTC | Duration |
|---|---|---|---|---|
| 1 | C (`explore`) | 07:38:45.347 | 07:38:56.902 | 11.55 s |
| 1 | A (`general`) | 07:39:13.735 | 07:40:03.550 | 49.81 s |
| 1 | B (`general`) | 07:39:26.119 | 07:40:08.206 | 42.09 s |
| 2 | F (`Codebase Onboarding Engineer`) | 07:41:49.286 | 07:41:55.288 | 6.00 s |
| 2 | E (`explore`) | 07:41:56.100 | 07:42:02.101 | 6.00 s |
| 2 | D (`general`) | 07:42:38.550 | 07:42:44.550 | 6.00 s |
| 3 | H (`explore`) | 07:43:36.035 | 07:44:11.036 | 35.00 s |
| 3 | I (`Codebase Onboarding Engineer`) | 07:44:07.813 | 07:44:42.815 | 35.00 s |
| 3 | G (`general`) | 07:44:14.666 | 07:44:49.667 | 35.00 s |

**Observed pairwise overlaps (computed from recorded timestamps):**
- A ∩ B = **37.43 s** (genuine simultaneous execution)
- H ∩ I = **3.22 s**
- I ∩ G = **28.15 s**
- No triple intersection: H ends 07:44:11.036 before G starts 07:44:14.666.

**Conclusion:** subagents ARE enabled and return results to the orchestrator, and genuine parallelism exists, but **effective concurrency cap = 2 subagents**, with dispatch stagger of roughly 3–30 s. Short 6 s tasks were queued strictly serially (F → E → D), so a burst of three short agents does not overlap. There is no evidence of silent fallback to sequential execution of a single agent — the sequential appearance is a dispatch-queue/concurrency-limit effect. No configurable concurrency limit key was found in `~/.config/opencode/*.json*`; the cap appears to be enforced by the harness/runtime, not user config.

## 4. Permanent swarm protocol (adopted for this mission)

- **Dispatch ≤2 concurrent subagents per batch**; issue tasks in batches of two and integrate between batches.
- **Use exact registered agent display names** (`general`, `explore`, `Codebase Onboarding Engineer`, …), never filename slugs.
- **One bounded task / one file ownership boundary per agent**; agents write only their own probe/report files in temp or their assigned deliverables; never edit another agent's files.
- **Every task states:** responsible agent, scope, file boundary, required inputs, acceptance criteria, required tests, and reporting format (files read/modified, commands, pass/fail/skip counts, start/finish UTC).
- **Dependencies are explicit:** swarm capability diagnosis → dataset inventory → engine-level tests → full pipeline test; the orchestrator owns integration and conflict resolution.
- **Separate worktrees/branches** for repository edits; no agent merges into `main`.

## 5. Remaining limitations

- Concurrency cap of 2 (not 6); six simultaneous agents cannot execute in this harness.
- 162 local agent markdown files are not assigned distinct models; all inherit the orchestrator's model.
- `opencode agents` CLI subcommand does not exist in v2.2.5; agent discovery is via the harness's `subagent` tool.
