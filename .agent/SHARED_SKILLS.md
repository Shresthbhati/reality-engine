# Shared Coding-Agent Skills

## Location and use

The user's shared skill collection is `C:\Users\shres\.agents\skills` (2,181 skill directories were present when this index was prepared). Agents running under this Windows user can read these files directly. Claude also has a broad collection under `C:\Users\shres\.claude\skills`; use the shared `.agents` path as the common reference so prompts do not depend on a single editor's skill installation.

Do not mirror the full library into the repository or install skills into every agent-specific folder. Select only relevant skills for a task, read their `SKILL.md`, and follow repository policy if they conflict. A missing optional skill is not a blocker.

## Curated Reality Engine skills

| Work | Skill path relative to shared root |
|---|---|
| Parallel worktrees | `engineering-skills/git-worktree-manager/SKILL.md` |
| Git workflow | `git-pr-workflows-git-workflow/SKILL.md` |
| Multi-agent coordination | `multi-agent-patterns/SKILL.md` |
| Python architecture | `python-patterns/SKILL.md` |
| Python async APIs | `async-python-patterns/SKILL.md` |
| FastAPI | `fastapi-pro/SKILL.md` |
| Python test design | `python-testing-patterns/SKILL.md` |
| API contracts | `api-design-principles/SKILL.md` |
| Frontend implementation | `frontend-developer/SKILL.md` |
| Next.js | `nextjs-best-practices/SKILL.md` |
| React | `react-best-practices/SKILL.md` |
| 3D web / Three.js | `3d-web-experience/SKILL.md` |
| Accessibility | `accessibility/SKILL.md` |
| Performance | `application-performance-performance-optimization/SKILL.md` |
| Security review | `code-review-checklist/SKILL.md` (pair with repository security requirements) |
| Code review | `code-review-excellence/SKILL.md` |
| Documentation | `documentation-writer/SKILL.md` |

Example PowerShell read:

```powershell
Get-Content 'C:\Users\shres\.agents\skills\python-testing-patterns\SKILL.md' -Raw
```

The library includes unrelated and security-sensitive material. Never bulk-load or bulk-run skills. Use the smallest relevant subset and treat skill content as guidance, not authorization to change external systems.

