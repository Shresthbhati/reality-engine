# Migration inventory

Generated 2026-12-26 by a read-only scan of every folder and worktree listed by `git worktree list` and the sibling `codes/` folders. Nothing was merged, cherry-picked, pushed, or written outside `.agent/migrated`. Target folder: `reality-engine` on `feat/models-and-one-folder`. Reference: `origin/main` at 2026-12-26 11:05:44 +0530 0f1fa181.

## Summary

- Folder paths listed: 321. Git folders scanned: 303 (all share one object store). Folders with uncommitted changes: 115.
- Local branches: 941. Branches with commits whose patch is not in origin/main: 497. Note: `git cherry` counts squash-merged work as unmerged, so this overstates.
- Uncommitted files classified against origin/main by blob hash: 5,227 entries (after dedupe by folder and path).
- Copied into `.agent/migrated/<folder>/<path>`: 281 new source/test/doc files (content-deduplicated across folders).
- Per-folder patches `.agent/migrated/<folder>.patch`: 43 folders, 251 tracked files that differ from origin/main.
- Skipped: content identical to main, junk (logs, _*.txt, scratch scripts, caches, binaries, benchmark dumps), secret-like names, and over-size files. Junk breakdown (by reason): cache-or-build=113; log=1; benchmark-dump=8; binary-or-artifact=165; underscore-scratch=100; scratch=2; not-source-or-doc=82; 
- Identical-to-main files skipped: 89 (plus 84 benchmark dumps under benchmarks/results, not copied).

"Looks" is a heuristic from each folder's HEAD: **older draft** = HEAD is already an ancestor of origin/main (the uncommitted work predates main); **newer/divergent** = HEAD has commits not in main. Check any item before relying on it.

## Source folders

| Source folder (key) | Source path | New files | Patched files | Patch size | Looks |
|---|---|---:|---:|---:|---|
| `reality-engine__.claude__worktrees__agent-ad1910974c6933419` | `codes/reality-engine/.claude/worktrees/agent-ad1910974c6933419` | 221 | 25 | 583406 B | older draft |
| `cline__worktrees__308f4__reality-engine` | `C:/Users/shres/.cline/worktrees/308f4/reality-engine` | 11 | 5 | 96270 B | older draft |
| `reality-engine__.claude__worktrees__friendly-noyce-5f3011` | `codes/reality-engine/.claude/worktrees/friendly-noyce-5f3011` | 10 | 10 | 114387 B | newer/divergent |
| `local__share__opencode__worktree__c779b1__clever-panda` | `C:/Users/shres/.local/share/opencode/worktree/c779b1/clever-panda` | 4 | 1 | 5536 B | older draft |
| `reality-engine` | `codes/reality-engine` | 3 | 21 | 33078 B | older draft |
| `reality-engine__.claude__worktrees__agent-ac3f7d39567b87663` | `codes/reality-engine/.claude/worktrees/agent-ac3f7d39567b87663` | 3 | 12 | 506217 B | older draft |
| `local__share__opencode__worktree__c779b1__glowing-knight` | `C:/Users/shres/.local/share/opencode/worktree/c779b1/glowing-knight` | 2 | 18 | 131297 B | newer/divergent |
| `C___tmp__capmeas` | `C:/tmp/capmeas` | 2 | 12 | 293423 B | newer/divergent |
| `re-ui06` | `codes/re-ui06` | 2 | 3 | 134192 B | older draft |
| `reality-engine__.claude__worktrees__agent-add0e483464ff00b2` | `codes/reality-engine/.claude/worktrees/agent-add0e483464ff00b2` | 2 | 1 | 1010 B | older draft |
| `cline__worktrees__dac6d__reality-engine` | `C:/Users/shres/.cline/worktrees/dac6d/reality-engine` | 2 | 0 | 0 B | newer/divergent |
| `reality-engine__.claude__worktrees__agent-aa4760bf1a7be3ce1` | `codes/reality-engine/.claude/worktrees/agent-aa4760bf1a7be3ce1` | 2 | 0 | 0 B | newer/divergent |
| `reality-engine__.claude__worktrees__completion-main` | `codes/reality-engine/.claude/worktrees/completion-main` | 2 | 0 | 0 B | older draft |
| `cline__worktrees__103db__reality-engine` | `C:/Users/shres/.cline/worktrees/103db/reality-engine` | 1 | 32 | 555867 B | older draft |
| `reality-engine__.claude__worktrees__worldir-corrections` | `codes/reality-engine/.claude/worktrees/worldir-corrections` | 1 | 17 | 463803 B | newer/divergent |
| `cline__worktrees__64f4e__reality-engine` | `C:/Users/shres/.cline/worktrees/64f4e/reality-engine` | 1 | 16 | 202664 B | older draft |
| `reality-engine__.claude__worktrees__project-improvement-3b3fb3` | `codes/reality-engine/.claude/worktrees/project-improvement-3b3fb3` | 1 | 11 | 149494 B | older draft |
| `re-ui07` | `codes/re-ui07` | 1 | 4 | 7548 B | older draft |
| `reality-engine__.claude__worktrees__stage-contract-resumable-execution-2ddd7d` | `codes/reality-engine/.claude/worktrees/stage-contract-resumable-execution-2ddd7d` | 1 | 4 | 15999 B | newer/divergent |
| `cline__worktrees__03537__reality-engine` | `C:/Users/shres/.cline/worktrees/03537/reality-engine` | 1 | 3 | 91085 B | older draft |
| `codex__worktrees__versioned-exports` | `C:/Users/shres/.codex/worktrees/versioned-exports` | 1 | 3 | 63158 B | older draft |
| `reality-engine__.claude__worktrees__capture-readiness` | `codes/reality-engine/.claude/worktrees/capture-readiness` | 1 | 2 | 73942 B | newer/divergent |
| `reality-engine__.claude__worktrees__vram-release-ca4968` | `codes/reality-engine/.claude/worktrees/vram-release-ca4968` | 1 | 2 | 28806 B | newer/divergent |
| `C___re_kt_b18` | `C:/re_kt_b18` | 1 | 1 | 134523 B | newer/divergent |
| `reality-engine-perception` | `codes/reality-engine-perception` | 1 | 0 | 0 B | newer/divergent |
| `reality-engine__.claude__worktrees__agent-a607e3e2cd4d98889` | `codes/reality-engine/.claude/worktrees/agent-a607e3e2cd4d98889` | 1 | 0 | 0 B | older draft |
| `reality-engine__.claude__worktrees__agent-ac5424b0b87c3e1bd` | `codes/reality-engine/.claude/worktrees/agent-ac5424b0b87c3e1bd` | 1 | 0 | 0 B | older draft |
| `reality-engine__.claude__worktrees__reality-engine-mobile-audit-35d4fd` | `codes/reality-engine/.claude/worktrees/reality-engine-mobile-audit-35d4fd` | 1 | 0 | 0 B | older draft |
| `reality-engine__.claude__worktrees__reality-studio-usability-201026` | `codes/reality-engine/.claude/worktrees/reality-studio-usability-201026` | 1 | 0 | 0 B | older draft |
| `cline__worktrees__538a3__reality-engine` | `C:/Users/shres/.cline/worktrees/538a3/reality-engine` | 0 | 5 | 32570 B | newer/divergent |
| `cline__worktrees__d87be__reality-engine` | `C:/Users/shres/.cline/worktrees/d87be/reality-engine` | 0 | 5 | 78800 B | older draft |
| `re-tx` | `codes/re-tx` | 0 | 5 | 27281 B | older draft |
| `cline__worktrees__216df__reality-engine` | `C:/Users/shres/.cline/worktrees/216df/reality-engine` | 0 | 3 | 35626 B | newer/divergent |
| `reality-engine-frontend` | `codes/reality-engine-frontend` | 0 | 3 | 30112 B | older draft |
| `reality-engine__.claude__worktrees__reality-engine-1-0-sprint-e5b98f` | `codes/reality-engine/.claude/worktrees/reality-engine-1-0-sprint-e5b98f` | 0 | 3 | 70117 B | newer/divergent |
| `C___re_kt_b06` | `C:/re_kt_b06` | 0 | 2 | 6875 B | newer/divergent |
| `C___re_kt_b08` | `C:/re_kt_b08` | 0 | 2 | 4771 B | newer/divergent |
| `C___re_kt_b12` | `C:/re_kt_b12` | 0 | 2 | 48262 B | newer/divergent |
| `C___re_kt_b13` | `C:/re_kt_b13` | 0 | 2 | 12189 B | newer/divergent |
| `cline__worktrees__9a0a5__reality-engine` | `C:/Users/shres/.cline/worktrees/9a0a5/reality-engine` | 0 | 2 | 7750 B | older draft |
| `cline__worktrees__b0366__reality-engine` | `C:/Users/shres/.cline/worktrees/b0366/reality-engine` | 0 | 2 | 59568 B | newer/divergent |
| `re-mcp` | `codes/re-mcp` | 0 | 2 | 1538 B | older draft |
| `reality-engine__.claude__worktrees__agent-acc7cb9b5cad631f3` | `codes/reality-engine/.claude/worktrees/agent-acc7cb9b5cad631f3` | 0 | 2 | 116832 B | newer/divergent |
| `C___re_kt_b07` | `C:/re_kt_b07` | 0 | 1 | 2272 B | newer/divergent |
| `C___re_kt_b11` | `C:/re_kt_b11` | 0 | 1 | 4013 B | newer/divergent |
| `C___re_kt_b14` | `C:/re_kt_b14` | 0 | 1 | 848 B | newer/divergent |
| `cline__worktrees__67af9__reality-engine` | `C:/Users/shres/.cline/worktrees/67af9/reality-engine` | 0 | 1 | 2556 B | older draft |
| `reality-engine__.claude__worktrees__agent-ad2089647f9c5ae12` | `codes/reality-engine/.claude/worktrees/agent-ad2089647f9c5ae12` | 0 | 1 | 5814 B | older draft |
| `reality-engine__.claude__worktrees__reality-engine-spatial-scales-f5b8cb` | `codes/reality-engine/.claude/worktrees/reality-engine-spatial-scales-f5b8cb` | 0 | 1 | 44672 B | newer/divergent |
| `reality-engine__.claude__worktrees__reality-engine-sprint-5-b377bf` | `codes/reality-engine/.claude/worktrees/reality-engine-sprint-5-b377bf` | 0 | 1 | 6147 B | newer/divergent |
| `reality-engine__.claude__worktrees__sprint10-to-main` | `codes/reality-engine/.claude/worktrees/sprint10-to-main` | 0 | 1 | 2062 B | newer/divergent |
| `cline__worktrees__c90e7__reality-engine` | `C:/Users/shres/.cline/worktrees/c90e7/reality-engine` | 0 | 0 | 0 B | older draft |
| `re-qa` | `codes/re-qa` | 0 | 0 | 0 B | newer/divergent |
| `reality-engine__.claude__worktrees__agent-ac8387eb6903f6e56` | `codes/reality-engine/.claude/worktrees/agent-ac8387eb6903f6e56` | 0 | 0 | 0 B | older draft |
| `reality-engine__.claude__worktrees__dense-mesh` | `codes/reality-engine/.claude/worktrees/dense-mesh` | 0 | 0 | 0 B | older draft |
| `reality-engine__.claude__worktrees__e202-and-further-374554` | `codes/reality-engine/.claude/worktrees/e202-and-further-374554` | 0 | 0 | 0 B | newer/divergent |
| `reality-engine__.claude__worktrees__exif-pixel-cap-fc79cc` | `codes/reality-engine/.claude/worktrees/exif-pixel-cap-fc79cc` | 0 | 0 | 0 B | newer/divergent |
| `reality-engine__.claude__worktrees__project-docs-setup-73af3d` | `codes/reality-engine/.claude/worktrees/project-docs-setup-73af3d` | 0 | 0 | 0 B | newer/divergent |
| `reality-engine__.claude__worktrees__quirky-liskov-f443f8` | `codes/reality-engine/.claude/worktrees/quirky-liskov-f443f8` | 0 | 0 | 0 B | older draft |
| `reality-engine__.claude__worktrees__reality-engine-audit-aa561e` | `codes/reality-engine/.claude/worktrees/reality-engine-audit-aa561e` | 0 | 0 | 0 B | older draft |
| `reality-engine__.claude__worktrees__reality-engine-audit-impl-25e738` | `codes/reality-engine/.claude/worktrees/reality-engine-audit-impl-25e738` | 0 | 0 | 0 B | older draft |
| `reality-engine__.claude__worktrees__reality-engine-build-e6ac6e` | `codes/reality-engine/.claude/worktrees/reality-engine-build-e6ac6e` | 0 | 0 | 0 B | older draft |
| `reality-engine__.claude__worktrees__reality-engine-e2e-455f35` | `codes/reality-engine/.claude/worktrees/reality-engine-e2e-455f35` | 0 | 0 | 0 B | older draft |
| `reality-engine__.claude__worktrees__reality-engine-mobile-ux-03f74f` | `codes/reality-engine/.claude/worktrees/reality-engine-mobile-ux-03f74f` | 0 | 0 | 0 B | older draft |
| `reality-engine__.claude__worktrees__reality-engine-mobile-ux-12dcee` | `codes/reality-engine/.claude/worktrees/reality-engine-mobile-ux-12dcee` | 0 | 0 | 0 B | older draft |
| `reality-engine__.claude__worktrees__reality-engine-next-8ffa19` | `codes/reality-engine/.claude/worktrees/reality-engine-next-8ffa19` | 0 | 0 | 0 B | older draft |
| `reality-engine__.claude__worktrees__reality-engine-setup-e2a7f8` | `codes/reality-engine/.claude/worktrees/reality-engine-setup-e2a7f8` | 0 | 0 | 0 B | older draft |
| `reality-engine__.claude__worktrees__reality-engine-sprint-9-557728` | `codes/reality-engine/.claude/worktrees/reality-engine-sprint-9-557728` | 0 | 0 | 0 B | older draft |
| `reality-engine__.claude__worktrees__reality-engine-ui-research-b1087b` | `codes/reality-engine/.claude/worktrees/reality-engine-ui-research-b1087b` | 0 | 0 | 0 B | older draft |
| `reality-engine__.claude__worktrees__reality-engine-world-construction-2a3367` | `codes/reality-engine/.claude/worktrees/reality-engine-world-construction-2a3367` | 0 | 0 | 0 B | older draft |
| `reality-engine__.claude__worktrees__recursing-perlman-e036f8` | `codes/reality-engine/.claude/worktrees/recursing-perlman-e036f8` | 0 | 0 | 0 B | older draft |
| `reality-engine__.claude__worktrees__release-planning-docs-8d2943` | `codes/reality-engine/.claude/worktrees/release-planning-docs-8d2943` | 0 | 0 | 0 B | newer/divergent |
| `reality-engine__.claude__worktrees__understand-dashboard-4fcf41` | `codes/reality-engine/.claude/worktrees/understand-dashboard-4fcf41` | 0 | 0 | 0 B | older draft |
| `reality-engine__.claude__worktrees__verification-checklist-c8ccb9` | `codes/reality-engine/.claude/worktrees/verification-checklist-c8ccb9` | 0 | 0 | 0 B | older draft |
| `reality-engine__.worktrees__resource-benchmark` | `codes/reality-engine/.worktrees/resource-benchmark` | 0 | 0 | 0 B | newer/divergent |

## Branches with commits not in origin/main

Count = commits whose patch is not in origin/main (`git cherry`). Date = last commit on the branch. Squash-merged work shows here too.

| Branch | Unmerged commits | Last commit | Subject |
|---|---:|---|---|
| `build/FINAL` | 157 | 2026-12-25 | docs: engine registry of discussed technologies |
| `rescue/OneDrive-Desktop-codes-re-final` | 157 | 2026-12-25 | rescue: unsaved changes from OneDrive-Desktop-codes-re-final (build/FINAL) |
| `build/FINAL-main` | 156 | 2026-12-25 | Merge main into build/FINAL (FX03 already present; no file changes) |
| `build/RE-fixtures` | 131 | 2026-12-25 | feat(fixtures): ceiling fan is placed from a detection or a user create command |
| `build/RE-room` | 131 | 2026-12-25 | fix(colmap): fall back to standard SIFT when affine extraction fails, auto-detect GPU; nev |
| `build/RE-arc` | 130 | 2026-12-25 | feat(rooms): columns, beams and bulkheads as elements; net floor area and volume from real |
| `build/RE-dist` | 130 | 2026-12-25 | feat: clearance table for object pairs (surface gap, centre distance, uncertainty) in quer |
| `build/RE-research` | 130 | 2026-12-25 | docs: spatial-intelligence spec (model licences, photo-to-distance math, SI01-SI07) |
| `build/RE-views` | 130 | 2026-12-25 | feat(mcp): anchored room views from a chair, curtain, door or bed |
| `rescue/OneDrive-Desktop-codes-re-qa` | 129 | 2026-12-25 | rescue: unsaved changes from OneDrive-Desktop-codes-re-qa (build/QA-RUN) |
| `build/QA-RUN` | 128 | 2026-12-25 | bench(qa01): engine ablation on South Building, 7 runs, no repeat baseline |
| `build/CT01-FINAL` | 127 | 2026-12-25 | Limit chunked uploads to the normal upload size (CT01) |
| `build/SCREENS` | 100 | 2026-12-25 | test(e2e): a textured furniture object in the demo world; TX06 browser row |
| `build/TX06-VIEW` | 99 | 2026-12-25 | feat(viewer): photo textures on fitted furniture in the Real style (TX06) |
| `claude/e202-and-further-374554` | 97 | 2026-11-17 | Merge origin/main (squash #309 of the earlier state of this branch); keep this branch's ve |
| `build/UI10` | 83 | 2026-12-25 | chore(a11y): UI10 add @axe-core/playwright (dev) |
| `build/GE03` | 81 | 2026-12-25 | feat(deliveries): UI08 sort exports by date and download stored files |
| `preserve/p-codes-reality-engine-.claude-worktrees-vram-release-ca4968` | 77 | 2026-11-28 | preserve: uncommitted work from claude/m0-baseline @ be7b0f45 (5 paths) |
| `rescue/vram-release-ca4968` | 77 | 2026-12-25 | rescue: unsaved changes from vram-release-ca4968 (claude/m0-baseline) |
| `build/PL07` | 76 | 2026-12-25 | feat(studio): Evidence plot drawer tool keeps MapPlotView reachable |
| `claude/m0-baseline` | 76 | 2026-11-08 | docs(m4b): T-4b.2 progress row |
| `build/UI09` | 73 | 2026-12-25 | feat(capture): UI09 three steps, running job found again from the server, one problem per  |
| `preserve/c2f-9524a195-761f-4ac5-bc67-f0e5f8cb3f3d-scratchpad-base_wt2` | 72 | 2026-11-28 | preserve: uncommitted work from ? @ 4c53f485 (1333 paths) |
| `build/UI08` | 71 | 2026-12-25 | feat(nav): UI08 put Deliveries in the nav where Reports was |
| `build/PL05` | 66 | 2026-12-25 | fix(studio): PL05 'Place on map' goes to the world's site page, where the position is set |
| `claude/reality-sprint-production-lifecycle` | 63 | 2026-11-22 | Fix CI: acceptance fixture sofa/room containment cycle (the new topology check is right),  |
| `build/UI05` | 62 | 2026-12-24 | feat(studio): VW04 block legend line in the viewport; load a ?panel tool without a sync se |
| `rescue/project-docs-setup-73af3d` | 47 | 2026-12-25 | rescue: unsaved changes from project-docs-setup-73af3d (claude/project-docs-setup-73af3d) |
| `claude/project-docs-setup-73af3d` | 46 | 2026-11-13 | E201: evaluator uses optimal assignment; counts missing/extra; per-class P/R/F1; gate fail |
| `task/E201` | 46 | 2026-11-13 | E201: evaluator uses optimal assignment; counts missing/extra; per-class P/R/F1; gate fail |
| `task/E202` | 46 | 2026-11-13 | E201: evaluator uses optimal assignment; counts missing/extra; per-class P/R/F1; gate fail |
| `build/UI03-DRAWER` | 45 | 2026-12-24 | chore(studio): UI03 drop the unused dynamic import and empty comments |
| `task/P113` | 45 | 2026-11-13 | P113: Remove UniversalSpatialPipeline (module, test, package exports, CI line, registry) |
| `task/P112` | 44 | 2026-11-13 | P112: Inventory UniversalSpatialPipeline (report only) |
| `chore/december-release` | 43 | 2026-11-18 | docs(ci): update test registry and static analysis baseline for origin/main merge |
| `task/P111` | 43 | 2026-11-13 | feat(validation): architectural constraint checks in compile_validate (P111) |
| `worktree-agent-aa1eed09f37ca9441` | 43 | 2026-11-13 | feat(validation): architectural constraint checks in compile_validate (P111) |
| `worktree-agent-a0d57354fb5d2d490` | 42 | 2026-11-13 | fix(jobs): expose artifact_store to the stage context so quality_report can read the mesh |
| `task/P110` | 41 | 2026-11-13 | P110: quality_report stage: geometry validity |
| `task/P108-6` | 40 | 2026-11-13 | feat(pipeline): fine stages inside the progressive ladder; reconstruct_legacy -> reconstru |
| `worktree-agent-aeac61c7bac914dba` | 40 | 2026-11-13 | feat(pipeline): fine stages inside the progressive ladder; reconstruct_legacy -> reconstru |
| `worktree-agent-a1ee078801ba2ec48` | 39 | 2026-11-12 | feat(ui): camera declaration card in the reconstruction status panel |
| `build/B10` | 38 | 2026-11-17 | B10: Clean room footprints without forcing right angles |
| `kilo/rcpas-golden-acceptance` | 38 | 2026-11-27 | feat(kilo): real-capture acceptance suite (export, failure injection, real-photo, golden e |
| `preserve/des-reality-engine-.claude-worktrees-agent-acc7cb9b5cad631f3` | 38 | 2026-11-28 | preserve: uncommitted work from build/D01 @ e785895e (3 paths) |
| `rescue/agent-acc7cb9b5cad631f3` | 38 | 2026-12-25 | rescue: unsaved changes from agent-acc7cb9b5cad631f3 (build/D01) |
| `resolve/pr312` | 38 | 2026-11-17 | Merge main into chore/december-release: keep this branch's B03/B09/B13/B17 implementations |
| `build/D01` | 37 | 2026-11-17 | fix(db): add Postgres with_for_update(skip_locked=True) to claim_next_job; mark RE-DB-0000 |
| `build/D01-agent` | 37 | 2026-11-17 | fix(db): add Postgres with_for_update(skip_locked=True) to claim_next_job; mark RE-DB-0000 |
| `feat/day4-real-geometry-measurements` | 37 | 2026-11-27 | feat(perception): §6 engine reachability — recalc unreachable counts + wire maskrcnn +  |
| `pr400` | 37 | 2026-11-26 | feat(matching): production-connected matcher selection policy (§2) |
| `re1m/pr400-resolution` | 37 | 2026-11-27 | Merge remote-tracking branch 'origin/main' into re1m/pr400-resolution |
| `task/P108` | 36 | 2026-11-12 | P108.5: extract layout stage |
| `claude/integration-2026-11-05` | 34 | 2026-11-06 | test(e2e): follow renamed Measure and Map controls |
| `claude/p0-no-fake-backend` | 34 | 2026-11-06 | Merge remote-tracking branch 'origin/main' into claude/p0-no-fake-backend |
| `claude/reality-engine-world-reconstruction-af3fe9` | 33 | 2026-11-22 | Merge remote-tracking branch 'origin/main' into claude/reality-engine-world-reconstruction |
| `task/P107` | 30 | 2026-11-11 | P107: Split pose and scale out of reconstruct_legacy |
| `feat/task-11-2-world-package-zip` | 28 | 2026-11-05 | fix: restore ArtifactNotFoundError export from world_ir.artifact_store |
| `task/P106` | 28 | 2026-11-11 | P106: Job function runs through the stage runner (coarse stages) |
| `task/P109` | 25 | 2026-11-11 | P109: Resume test: a crashed run reuses finished stages |
| `task/P114` | 25 | 2026-11-11 | P114: Frontend client for job stages |
| `build/VW07` | 21 | 2026-12-25 | VW07: pixel checks for the five view styles (not yet run) |
| `feat/thermal-envelope-ashrae901` | 21 | 2026-11-10 | feat: Complete remaining 40-item backlog items (N-2 through N-40) |
| `task/P104` | 21 | 2026-11-11 | P104: Database checkpoint store |
| `task/P105` | 21 | 2026-11-11 | P105: GET /api/jobs/{job_id}/stages |
| `build/GM03` | 20 | 2026-12-24 | VW04: the controller says whether size-only blocks are drawn |
| `feat/opencode-100k-integration` | 20 | 2026-11-26 | fix(perception): normalize SAM2 stacked masks without wrong reshape |
| `build/UI04` | 19 | 2026-12-24 | chore(studio): UI04 drop an unused type import |
| `claude/stage-contract-resumable-execution-2ddd7d` | 19 | 2026-12-18 | docs(api): regenerate openapi.json for /api/system/process-metrics |
| `b9/b2-tip` | 18 | 2026-11-26 | feat(reconstruction): B2 blockers - cheirality penalty, rejected-edge track exclusion, tes |
| `claude/reality-engine-ci-baseline-be7aa7` | 18 | 2026-11-26 | docs(agent): queue immediate-attention list |
| `cline/901e0` | 18 | 2026-11-26 | fix: resolve stash pop conflict in _pair_strategy (preserve richer multi-stride logic) |
| `opencode/request-tracing` | 18 | 2026-12-11 | merge: reconcile with main (#478/#479/#480 merged) |
| `rescue/detached-c10f9a2c` | 18 | 2026-11-26 | fix: resolve stash pop conflict in _pair_strategy (preserve richer multi-stride logic) |
| `task/P102` | 18 | 2026-11-11 | P102: Property tests for compute_inputs_hash |
| `task/P103` | 18 | 2026-11-11 | P103: JobStageRun table |
| `claude/adoption-correctness` | 17 | 2026-12-12 | feat(adoption): wire adoption routes through proposal/conflict engines |
| `claude/happy-brahmagupta-2ca82a` | 17 | 2026-11-26 | feat(reconstruction): global camera registration (pose graph + PnP + real BA), component v |
| `claude/peaceful-wozniak-c04a82` | 17 | 2026-11-26 | feat(reconstruction): global camera registration (pose graph + PnP + real BA), component v |
| `claude/reconstruction-accuracy-engineering-d0cf62` | 17 | 2026-11-28 | style: ruff fixes in new quality_metrics and production benchmark |
| `wiring-slice1` | 17 | 2026-12-12 | feat(adoption): wire adoption routes through proposal/conflict engines |
| `claude/friendly-noyce-5f3011` | 16 | 2026-12-16 | fix: ruff fix and regenerate CI test registry after merging main |
| `claude/loving-cray-4c71d8` | 16 | 2026-12-25 | feat(engines): recommend engines for the device and download their weights on request |
| `claude/model-ensemble-room-scanning-13f253` | 16 | 2026-12-25 | feat(engines): recommend engines for the device and download their weights on request |
| `cline/2bb29` | 16 | 2026-11-26 | Merge main into feat/day4-real-geometry-measurements: resolve conflicts in perception engi |
| `fix/camera-pose-graph-import-boundary` | 16 | 2026-12-16 | fix(perception): coordinate camera_pose_graph import boundary with engine.core |
| `preserve/eality-engine-.claude-worktrees-release-planning-docs-8d2943` | 16 | 2026-11-28 | preserve: uncommitted work from claude/plan-set-complete-26e1ad @ 4c10c2fe (1 paths) |
| `rescue/friendly-noyce-5f3011` | 16 | 2026-12-25 | rescue: unsaved changes from friendly-noyce-5f3011 (claude/reality-engine-coordination-baa |
| `rescue/release-planning-docs-8d2943` | 16 | 2026-12-25 | rescue: unsaved changes from release-planning-docs-8d2943 (claude/plan-set-complete-26e1ad |
| `task/P101` | 16 | 2026-11-11 | P101: Stage contract and runner |
| `claude/adoption-proposal-commit-safety-317a5f` | 15 | 2026-11-26 | fix(perception): honest depth units, cross-view-comparable relative depth, invalid-pixel m |
| `claude/browser-tests-pr-merge-e946c9` | 15 | 2026-11-26 | fix(perception): honest depth units, cross-view-comparable relative depth, invalid-pixel m |
| `claude/build-spec-sonnet-haiku-d3ba13` | 15 | 2026-11-26 | fix(perception): honest depth units, cross-view-comparable relative depth, invalid-pixel m |
| `claude/december-directive-acceptance-d2df88` | 15 | 2026-11-26 | fix(perception): honest depth units, cross-view-comparable relative depth, invalid-pixel m |
| `claude/ecstatic-shamir-947165` | 15 | 2026-11-26 | fix(perception): honest depth units, cross-view-comparable relative depth, invalid-pixel m |
| `claude/keen-poitras-1b873c` | 15 | 2026-11-26 | fix(perception): honest depth units, cross-view-comparable relative depth, invalid-pixel m |
| `claude/laughing-colden-c781cf` | 15 | 2026-11-26 | fix(perception): honest depth units, cross-view-comparable relative depth, invalid-pixel m |
| `claude/opus-5-6-best-practices-1e2615` | 15 | 2026-11-26 | fix(perception): honest depth units, cross-view-comparable relative depth, invalid-pixel m |
| `claude/pensive-stonebraker-70c582` | 15 | 2026-11-26 | fix(perception): honest depth units, cross-view-comparable relative depth, invalid-pixel m |
| `claude/plan-set-complete-26e1ad` | 15 | 2026-11-18 | test: give the 8 API-endpoint tests an owned world (team_id=default) |
| `claude/reality-engine-card-53138b` | 15 | 2026-11-26 | fix(perception): honest depth units, cross-view-comparable relative depth, invalid-pixel m |
| `claude/reality-engine-coordination-baa1a9` | 15 | 2026-11-26 | fix(perception): honest depth units, cross-view-comparable relative depth, invalid-pixel m |
| `claude/reality-engine-spatial-scales-f5b8cb` | 15 | 2026-11-26 | fix(perception): honest depth units, cross-view-comparable relative depth, invalid-pixel m |
| `claude/reality-engine-swarm-481bf4` | 15 | 2026-11-26 | fix(perception): honest depth units, cross-view-comparable relative depth, invalid-pixel m |
| `claude/room-eval-local-media-import-d2999d` | 15 | 2026-11-26 | fix(perception): honest depth units, cross-view-comparable relative depth, invalid-pixel m |
| `claude/sleepy-stonebraker-212472` | 15 | 2026-11-26 | fix(perception): honest depth units, cross-view-comparable relative depth, invalid-pixel m |
| `claude/sonnet-integration` | 15 | 2026-11-18 | Merge origin/main into claude/sonnet-integration |
| `claude/stale-generated-artifacts-ci-fba4fa` | 15 | 2026-11-26 | fix(perception): honest depth units, cross-view-comparable relative depth, invalid-pixel m |
| `claude/worktree-pr-inventory-44fe93` | 15 | 2026-11-26 | fix(perception): honest depth units, cross-view-comparable relative depth, invalid-pixel m |
| `fix/spatial-and-reconstruction` | 15 | 2026-11-26 | fix(perception): honest depth units, cross-view-comparable relative depth, invalid-pixel m |
| `main` | 15 | 2026-11-26 | fix(perception): honest depth units, cross-view-comparable relative depth, invalid-pixel m |
| `recovery/six-agent-recovery` | 15 | 2026-11-26 | fix(perception): honest depth units, cross-view-comparable relative depth, invalid-pixel m |
| `rescue/reality-engine-spatial-scales-f5b8cb` | 15 | 2026-12-25 | rescue: unsaved changes from reality-engine-spatial-scales-f5b8cb (claude/reality-engine-s |
| `worktree-agent-aeffe995c12ea1287` | 15 | 2026-12-12 | feat(adoption): atomic adoption protocol slice - intents with stage/owner/lease, fencing t |
| `build/VW06` | 14 | 2026-12-24 | VW06: judge render time and win a tier back after three fast measurements |
| `build/pl05-place-path` | 14 | 2026-12-25 | UI09: capture that tells you what to do next |
| `fix/restore-places-and-anchor-source` | 14 | 2026-12-25 | UI09: capture that tells you what to do next |
| `build/ui04-inspector-tabs` | 12 | 2026-12-25 | UI05: a top bar with one job |
| `build/ui05-topbar` | 12 | 2026-12-25 | UI05: a top bar with one job |
| `feat/p0-producer-consumer-integration` | 12 | 2026-11-26 | P0: Add _run_spatial_stage() to jobs.py with RE_EVIDENCE_WORLD_SPATIAL opt-in |
| `fix/adoption-real-session-evidence` | 12 | 2026-12-14 | test(adoption-journey): refusal survey resolves payloads through the server's artifact-sto |
| `build/IFC-CLAIMS` | 11 | 2026-12-25 | fix(exports): state only what the world holds (ifc psets, attribute confidence, opening sc |
| `build/ui02-store` | 11 | 2026-12-25 | UI02: one store decides what is open |
| `build/ui03-layout` | 11 | 2026-12-25 | UI02: one store decides what is open |
| `build/ui08-deliveries` | 11 | 2026-12-25 | UI02: one store decides what is open |
| `ci/ci-stabilization-sprint` | 11 | 2026-12-14 | test(reconstruction): remove the orphaned registration-diagnosis snapshot |
| `cline/4da02` | 11 | 2026-12-19 | merge: sync with main after #576 |
| `cline/a85a2` | 11 | 2026-12-19 | merge: sync with main after #576 |
| `cline/af961` | 11 | 2026-12-19 | merge: sync with main after #576 |
| `feat/december-release-integration` | 11 | 2026-11-26 | merge: resolve conflicts with origin/main (reconstruction sprint10) |
| `fix/interior-room-footprint` | 11 | 2026-12-19 | merge: sync with main after #576 |
| `build/VW05` | 10 | 2026-12-24 | VW05: true orthographic camera that keeps the look-at point and visible width |
| `build/pl06-map` | 10 | 2026-12-25 | PL06: a real map |
| `cline/217ea` | 10 | 2026-11-25 | merge(studio): adaptive inspector, 3D viewport, upload flow and E2E spec |
| `cline/3a3e5` | 10 | 2026-11-25 | merge(studio): adaptive inspector, 3D viewport, upload flow and E2E spec |
| `cline/c90e7` | 10 | 2026-09-22 | feat(mobile): wireless session sync to the engine |
| `feat/worldir-and-studio-sprint10` | 10 | 2026-11-25 | merge(studio): adaptive inspector, 3D viewport, upload flow and E2E spec |
| `pr479` | 10 | 2026-12-11 | fix(ci): regenerate registry and keep the ratchet for the restored migrations |
| `task/T003` | 10 | 2026-11-11 | T003: Put the fast passing suites into required CI |
| `task/T006` | 10 | 2026-11-11 | T006: Specialist responses declare their status |
| `task/T008` | 10 | 2026-11-11 | T008: Adopt the parser where job status is read |
| `worktree-agent-a15c3882e1dc956d2` | 10 | 2026-12-12 | feat(adoption): conflict detection, three-way merge and resolution engine (phase 5 first s |
| `worktree-agent-a208235256af4326c` | 10 | 2026-12-12 | feat(adoption): phase 8 security primitives (authz, tenant scoping, quotas, audit log, red |
| `worktree-agent-a2715bb1c888386b3` | 10 | 2026-12-12 | feat(worldgraph): optimistic writer, retry policy, hash-chained change feed (phase 6 slice |
| `worktree-agent-aa9497850f64267fa` | 10 | 2026-12-12 | feat(worldgraph): adoption provenance records, entity lineage and evidence trace (phase 7  |
| `build/IFC-FINAL` | 9 | 2026-12-25 | fix(ifc): an upside-down world is turned, not stretched |
| `build/MOVE-SCANNED` | 9 | 2026-12-25 | fix(commands): every entity's mesh, points and photo texture move with it; previews store  |
| `build/ui07-stateblock` | 9 | 2026-12-25 | UI07: loading, empty, failed, partial StateBlock |
| `opencode/integration-verify` | 9 | 2026-12-11 | verify: include Workstream B fixes (validation detail + concurrent test) |
| `preserve/ty-engine-.claude-worktrees-reality-engine-1-0-sprint-e5b98f` | 9 | 2026-11-28 | preserve: uncommitted work from claude/reality-engine-1-0-sprint-e5b98f @ 9a5df1d8 (8 path |
| `rescue/reality-engine-1-0-sprint-e5b98f` | 9 | 2026-12-25 | rescue: unsaved changes from reality-engine-1-0-sprint-e5b98f (claude/reality-engine-1-0-s |
| `rescue/sprint10-to-main` | 9 | 2026-12-25 | rescue: unsaved changes from sprint10-to-main (feat/reconstruction-sprint10) |
| `api-surface-slice-1` | 8 | 2026-12-14 | fix(tests): carry asyncio_mode=auto in pyproject instead of pytest.ini |
| `build/B13c` | 8 | 2026-11-17 | B13c: pool evict, known sizes, safe torch.load |
| `build/CT-WAVE` | 8 | 2026-12-25 | Merge branches 'build/CT02' and 'build/CT04' into build/CT-WAVE |
| `build/GM05-HOOK` | 8 | 2026-12-25 | docs(gm05): tidy the known-limit note |
| `build/UI03` | 8 | 2026-12-24 | Merge branch 'build/UI07-FIX' into build/UI03 |
| `build/VW04` | 8 | 2026-12-24 | VW04: solid neutral blocks instead of ghost boxes; spaces and shell-drawn entities hidden |
| `build/ui06-evidence-badge` | 8 | 2026-12-25 | UI06: one evidence badge everywhere |
| `ci/runtime-budget-reliability` | 8 | 2026-12-12 | feat(perception): admit depth and detector model loads through the runtime budget ledger |
| `claude/reality-engine-1-0-sprint-e5b98f` | 8 | 2026-11-23 | fix(types): real mypy fixes in scene_type, learned_models, world_scale, floorplan (no beha |
| `claude/sonnet-evidence-world-completion` | 8 | 2026-11-19 | evidence-world: apps.api no longer imports perception (use the pair_scoring re-export); fi |
| `claude/sonnet-evidence-world-integration` | 8 | 2026-11-19 | Merge origin/main into claude/sonnet-evidence-world-integration (keep catalogue/ontology r |
| `cline/d87be` | 8 | 2026-12-12 | feat(perception): admit depth and detector model loads through the runtime budget ledger |
| `codex/pr503-procedural-conflict` | 8 | 2026-12-14 | Merge origin/main into API surface slice |
| `feat/reconstruction-sprint10` | 8 | 2026-11-25 | Merge main into reconstruction-sprint10 (resolve exporter conflict) |
| `feat/reconstruction-sprint10-to-main` | 8 | 2026-11-25 | Merge main into reconstruction-sprint10 (resolve exporter, registration_diagnosis, evidenc |
| `preserve/ktop-codes-reality-engine-.claude-worktrees-sprint10-to-main` | 8 | 2026-11-25 | Merge main into reconstruction-sprint10 (resolve exporter conflict) |
| `build/B13b` | 7 | 2026-11-17 | B13b: route model loads through ModelPool |
| `build/IFC-FILLINGS` | 7 | 2026-12-25 | fix(ifc): a floor's levels come from its outline and bounds, not the tilted hull |
| `build/ui01-redirects` | 7 | 2026-12-25 | UI01: redirect old routes that have a working destination |
| `claude/calibration-integration` | 7 | 2026-11-23 | validate_office7_world: map frames by content hash, report dimension-uncertainty calibrati |
| `claude/release-planning-docs-8d2943` | 7 | 2026-11-17 | Merge branch 'main' of https://github.com/Shresthbhati/reality-engine into claude/release- |
| `feat/s5-25-pair-link-production` | 7 | 2026-12-16 | Merge remote-tracking branch 'origin/main' into feat/s5-25-pair-link-production |
| `feat/studio-frontend-sprint10` | 7 | 2026-11-25 | chore(.codex): add full Antigravity agent roster as Codex agent definitions |
| `integrate/unify-dec26` | 7 | 2026-12-26 | fix(api): keep the worker-liveness import inside the allowed module boundary |
| `opencode/backend-lifecycle` | 7 | 2026-12-11 | chore(state): record backend reliability program execution |
| `rescue/OneDrive-Desktop-codes-reality-engine-perception` | 7 | 2026-12-26 | Merge main into rescue/OneDrive-Desktop-codes-reality-engine-perception: main has newer ve |
| `rescue/c779b1-camera-geometry-ba` | 7 | 2026-12-25 | rescue: unsaved changes from c779b1-camera-geometry-ba (feat/camera-geometry-bundle-adjust |
| `rescue/c779b1-python-backend-multiview` | 7 | 2026-12-25 | rescue: unsaved changes from c779b1-python-backend-multiview (feat/python-backend-multivie |
| `worktree-agent-ad987249d0e72966c` | 7 | 2026-12-12 | feat(adoption): proposal engine core (KD-tree entity matching, candidate-keyed change set, |
| `build/B13` | 6 | 2026-11-15 | B13: The GPU manages itself (ModelPool LRU) |
| `build/VW03` | 6 | 2026-12-24 | VW03: clay and x-ray view styles, hidden-line wireframe with merged wall outlines |
| `ci/ci-followup` | 6 | 2026-12-14 | fix(api): keep source sessions on generated-object versions |
| `ci/verification-infrastructure` | 6 | 2026-11-28 | fix(ci): registry commits only stable per-file facts (no counts/shard numbers); refresh AP |
| `claude/sonnet-ci-full-suite` | 6 | 2026-11-19 | test: skip ALIKED+LightGlue tests without torch/kornia |
| `feat/camera-geometry-bundle-adjustment` | 6 | 2026-12-14 | style(geometry): lint cleanups in BA files (unused vars, import order) |
| `feat/gemini-december-perception` | 6 | 2026-11-26 | test(perception): add blank-image, resumable, and boundary A5 reliability tests |
| `feat/gemini-universal-perception-reconstruction` | 6 | 2026-11-19 | Merge origin/main into feat/gemini-universal-perception-reconstruction: resolve conflicts  |
| `feat/python-backend-multiview-ba` | 6 | 2026-12-15 | feat(benchmark): repeatable python-backend BA benchmark + S5-25 ledger update |
| `feat/real-reconstruction-mission` | 6 | 2026-12-22 | docs(reconstruction): mission 6.2 report, S5-30 status and execution ledgers |
| `preserve/5b2a8-766ca1d8-ed90-44d5-afb4-0db58fd9fb9b-scratchpad-me1_wt` | 6 | 2026-11-28 | preserve: uncommitted work from claude/sonnet-me-1-foundation @ 12c7d169 (1378 paths) |
| `preserve/users-shres-onedrive-desktop-codes-reality-engine-perception` | 6 | 2026-11-28 | preserve: uncommitted work from feat/gemini-december-perception @ 127d4fbe (8 paths) |
| `rescue/exif-pixel-cap-fc79cc` | 6 | 2026-12-25 | rescue: unsaved changes from exif-pixel-cap-fc79cc (DETACHED) |
| `worktree-agent-a665821f83c94334e` | 6 | 2026-12-12 | feat(adoption): measured cross-session registration evidence (overlap, Sim3 scale, store) |
| `agent/kilocode-desktop-studio` | 5 | 2026-09-21 | chore(ui): remove Simulation workspace completely - remove simulation from WorkspaceId, ty |
| `b9/integration` | 5 | 2026-11-26 | Merge branch 'worktree-agent-aad1a81da81d9124c' into b9/integration |
| `claude/reality-engine-spatial-compiler-367e36` | 5 | 2026-11-25 | feat(spatial): identity decisions, spatial-global read/correction API, persisted user corr |
| `claude/sonnet-me-1-foundation` | 5 | 2026-11-19 | docs: regenerate CI_TEST_REGISTRY.md (multiengine test files) |
| `claude/sonnet-multi-engine` | 5 | 2026-11-19 | multiengine: apply ruff modernisation fixes so the static-analysis baseline gate passes (4 |
| `claude/sonnet-platform-durability` | 5 | 2026-11-18 | Merge origin/main into claude/sonnet-platform-durability |
| `claude/unified-scale-service` | 5 | 2026-11-23 | Regenerate CI test registry |
| `feat/claude-worldir-spatial-reasoning` | 5 | 2026-11-25 | feat(world_ir): spatial constraints, corrections, completeness, uncertainty model and benc |
| `feat/gemini-maximum-fidelity-recon` | 5 | 2026-11-19 | Merge branch 'main' into feat/gemini-maximum-fidelity-recon and resolve CI test registry |
| `feat/gemini-multi-engine-accuracy` | 5 | 2026-11-19 | fix(ci): robust router mounting assertion and isolated test worker execution |
| `feat/gemini-perception-programme` | 5 | 2026-11-25 | feat(perception): normalized contracts, open-vocab arch detection/SAM2, spatial_inputs.v1  |
| `feat/gemini-perception-sprint9` | 5 | 2026-11-24 | feat(perception): Sprint 9 universal accuracy, component recognition, and benchmark integr |
| `fix/api-slice-3-concurrency` | 5 | 2026-12-14 | fix(api): restore atomic HEAD-claim for parent=None commits; repair concurrent HTTP test |
| `opencode/adoption-refused-stage` | 5 | 2026-12-22 | chore(ci): regenerate the registry on the merged tree |
| `opencode/mandate6-reliability` | 5 | 2026-12-22 | merge: sync #586 with main (#584 merged; registry regenerated) |
| `preserve/b2a8-766ca1d8-ed90-44d5-afb4-0db58fd9fb9b-scratchpad-jobs_wt` | 5 | 2026-11-28 | preserve: uncommitted work from claude/sonnet-platform-jobs @ b05226e9 (1366 paths) |
| `preserve/des-reality-engine-.claude-worktrees-e202-and-further-374554` | 5 | 2026-11-28 | preserve: uncommitted work from claude/memory-lifecycle-sprint4 @ e93a541d (1 paths) |
| `rescue/e202-and-further-374554` | 5 | 2026-12-25 | rescue: unsaved changes from e202-and-further-374554 (claude/memory-lifecycle-sprint4) |
| `build/QA01` | 4 | 2026-12-24 | fix(QA01): zero walls in the baseline is not evidence of no effect |
| `build/VW02` | 4 | 2026-12-24 | VW02: replace the last MeshLambertMaterial uses with MeshStandardMaterial |
| `ci/main-reliability` | 4 | 2026-12-14 | docs(ci): record Linux shard-8 confirmation and remaining unrelated failures |
| `claude/closed-room-physical-validation` | 4 | 2026-11-22 | test: lift surface-entity assertion reports why no surfaces were built |
| `claude/export-reliability-unified-scale` | 4 | 2026-11-23 | Export stability: reproducible real-process test (repeated + large exports, liveness, RSS  |
| `claude/memory-lifecycle-sprint4` | 4 | 2026-11-23 | Add per-image/per-pair COLMAP registration diagnostics run with the production configurati |
| `claude/sonnet-ci-none-confidence` | 4 | 2026-11-20 | test: real-input execution count is derived from the recorded report; assert consistency,  |
| `claude/sonnet-platform-jobs` | 4 | 2026-11-19 | merge main into claude/sonnet-platform-jobs; keep both allowlist additions (core total 96) |
| `claude/sonnet-platform-tenancy` | 4 | 2026-11-18 | ci: run the ownership, token-hardening and two-tenant adversarial suites in the core gate |
| `feat/depth-consistency-stage` | 4 | 2026-12-11 | docs: register tests/test_verify_deliverable.py |
| `feat/gemini-perception-scene-understanding-sprint2` | 4 | 2026-11-23 | docs(benchmarks): document held-out test split results for perception accuracy sprint 2 |
| `feat/gemini-perception-sprint8` | 4 | 2026-11-24 | feat(perception): sprint 8 real-world generalisation, component benchmark, and WorldIR int |
| `feat/gemini-spatial-intelligence` | 4 | 2026-11-18 | fix(ci): fix default tenant isolation on World model, float32 serialization, and frontend  |
| `feat/gemini-universal-perception-reconstruction-p0` | 4 | 2026-11-22 | fix(test): import pytest at module level in test_attribute_pass |
| `feat/s522-sam2-segment` | 4 | 2026-12-17 | fix(ci): clear Ruff and Mypy regressions on PR #563 |
| `feat/studio-build-and-e2e` | 4 | 2026-12-12 | chore(ci): drop snapshot test for a never-implemented diagnosis API and harden dense-cap c |
| `feat/verify-deliverable` | 4 | 2026-12-11 | docs: regenerate the CI test registry for the new suites |
| `fix/adoption-orientation-real-session` | 4 | 2026-12-14 | build: ship the adoption and worldgraph packages in the wheel |
| `kilo/correction-integrity-regression` | 4 | 2026-12-19 | fix: update stage regex and clear ruff/registry regressions |
| `opencode/restore-p0-regressions` | 4 | 2026-12-11 | docs(phase1): PR disposition matrix + verified regression recheck |
| `pr478` | 4 | 2026-12-11 | fix(ci): ruff-clean the B10 footprint module and lock in the lowered ratchet baseline |
| `preserve/15b2a8-766ca1d8-ed90-44d5-afb4-0db58fd9fb9b-scratchpad-rt_wt` | 4 | 2026-11-28 | preserve: uncommitted work from claude/sonnet-release-truth @ 8c5ffd76 (1366 paths) |
| `preserve/odes-reality-engine-.claude-worktrees-laughing-colden-c781cf` | 4 | 2026-11-28 | preserve: uncommitted work from ci/verification-infrastructure @ 8ab95746 (2 paths) |
| `rescue/stage-contract-resumable-execution-2ddd7d` | 4 | 2026-12-25 | rescue: unsaved changes from stage-contract-resumable-execution-2ddd7d (feat/worldir-integ |
| `build/CT02` | 3 | 2026-12-25 | CT02: cap world.ir size |
| `build/CT04` | 3 | 2026-12-25 | CT04: fix review findings |
| `build/GM05` | 3 | 2026-12-24 | GM05: an arched door head belongs to its opening |
| `build/UI02` | 3 | 2026-12-24 | feat(studio): one Zustand store decides which panel is open (UI02) |
| `build/UI06-FIX` | 3 | 2026-12-24 | fix(ui): import STATE_HELP in the measurement rows (UI06) |
| `claude/ci-fix-after-376` | 3 | 2026-11-23 | fix(types): real mypy fixes in ifc_bridge (bounds narrowing, profile points) and colmap_ba |
| `claude/fusion-consistency` | 3 | 2026-11-23 | feat(fusion): input validation (wrong transform, depth scale, corrupt/missing, disconnecte |
| `claude/sonnet-me-3-refinement` | 3 | 2026-11-19 | multiengine: quality gates (no invented thresholds), capture requests, iterative refinemen |
| `claude/sonnet-metric3d-contract` | 3 | 2026-11-19 | evidence-world: file-backed enablement gate, damaged snapshots are errors, ledger + regist |
| `claude/sonnet-production-world` | 3 | 2026-11-20 | Merge origin/main into claude/sonnet-production-world: keep explicit scale declarations, a |
| `claude/sonnet-release-truth` | 3 | 2026-11-19 | merge main into claude/sonnet-release-truth; registry regenerated by scripts/ci_test_regis |
| `cline/308f4` | 3 | 2026-12-11 | Merge remote-tracking branch 'origin/main' into feat/studio-build-and-e2e |
| `cline/85e0e` | 3 | 2026-12-11 | Merge remote-tracking branch 'origin/main' into feat/studio-build-and-e2e |
| `engine-execution-plan` | 3 | 2026-12-16 | docs(status): S5-23 execution plan and measured engine-path evidence |
| `feat/gemini-perception-sprint7` | 3 | 2026-11-24 | feat(perception): implement sprint 7 scale-safe relationships, geometry validation, and mu |
| `feat/gemini-rceap-cycle0` | 3 | 2026-11-19 | fix(ci): worker isolation in job logs and application API tests |
| `feat/reconstruction-sprint1c` | 3 | 2026-11-24 | test(reconstruction): cover the MiDaS inverse-depth reparametrisation |
| `feat/worldir-integrity-mandate6` | 3 | 2026-12-22 | feat(world_ir): validate wall, opening and room-boundary consistency; refuse non-integer s |
| `preserve/15b2a8-766ca1d8-ed90-44d5-afb4-0db58fd9fb9b-scratchpad-st_wt` | 3 | 2026-11-28 | preserve: uncommitted work from claude/sonnet-session-truth @ c2bbaa1e (1366 paths) |
| `preserve/5b2a8-766ca1d8-ed90-44d5-afb4-0db58fd9fb9b-scratchpad-me2_wt` | 3 | 2026-11-28 | preserve: uncommitted work from claude/sonnet-me-2-consensus @ b543a4f5 (1374 paths) |
| `preserve/e2e-9a4e3b0d` | 3 | 2026-12-14 | fix(e2e): repair studio deep-link, split confirmation, export UI, and settings locator |
| `preserve/lity-engine-.claude-worktrees-reality-engine-sprint-5-b377bf` | 3 | 2026-11-28 | preserve: uncommitted work from claude/reality-engine-sprint-5-b377bf @ 5a0b0a69 (3 paths) |
| `preserve/p-codes-reality-engine-.claude-worktrees-worldir-corrections` | 3 | 2026-11-28 | preserve: uncommitted work from claude/worldir-corrections @ caf2bcaa (23 paths) |
| `rescue/OneDrive-Desktop-codes-reality-engine-.worktrees-resource-benchmark` | 3 | 2026-12-25 | rescue: unsaved changes from OneDrive-Desktop-codes-reality-engine-.worktrees-resource-ben |
| `rescue/c779b1-s5-25-pair-link` | 3 | 2026-12-25 | rescue: unsaved changes from c779b1-s5-25-pair-link (s5-25-bridge-diagnostics) |
| `rescue/capture-readiness` | 3 | 2026-12-25 | rescue: unsaved changes from capture-readiness (claude/capture-readiness) |
| `rescue/dac6d-reality-engine` | 3 | 2026-12-25 | rescue: unsaved changes from dac6d-reality-engine (cline/dac6d) |
| `rescue/reality-engine-sprint-5-b377bf` | 3 | 2026-12-25 | rescue: unsaved changes from reality-engine-sprint-5-b377bf (claude/reality-engine-sprint- |
| `rescue/worldir-corrections` | 3 | 2026-12-25 | rescue: unsaved changes from worldir-corrections (claude/worldir-corrections) |
| `security/finalize-owner-auth-test` | 3 | 2026-11-27 | feat(kilo): RCPAS Phase 1 & 2 - real-photo reconstruction accuracy & spatial intelligence |
| `security/upload-path-traversal` | 3 | 2026-11-26 | test(security): prove finalize requires owner auth (21 security tests) |
| `test/python-backend-ba-production` | 3 | 2026-12-15 | test(integration): production python-backend BA end-to-end on real photos |
| `build/CT03` | 2 | 2026-12-25 | CT03: errors have a fixed code |
| `build/CT05` | 2 | 2026-12-25 | CT05: a correction without a note is saved |
| `build/CT06` | 2 | 2026-12-25 | CT06: contract C11 matches the version ids |
| `build/PL06` | 2 | 2026-12-23 | fix(map): no public fallback for a refused style override, plain background when no tile l |
| `build/UI07-FIX` | 2 | 2026-12-24 | fix(ui): announce loading, say Retry is asking again, never count a failed evidence read a |
| `build/VW01-FIX` | 2 | 2026-12-23 | VW01-FIX: shadow flags by entity kind; use the supported PCF shadow map |
| `build/kilocode-B01` | 2 | 2026-12-24 | B01: stages exchange artifacts; crashed job resumes |
| `ci/pc-resource-benchmark` | 2 | 2026-12-16 | Extend PC resource benchmark with photo-count workload and registry update |
| `claude/capture-readiness` | 2 | 2026-11-23 | fix(types): real mypy fixes in scene_type, learned_models, world_scale, floorplan (no beha |
| `claude/reality-engine-sprint-5-b377bf` | 2 | 2026-11-23 | Bound matcher memory: cap DISK keypoints (quadratic LightGlue attention reserved 12.4 GB C |
| `claude/sonnet-me-2-consensus` | 2 | 2026-11-19 | multiengine: coordinate alignment (frame graph, Sim3, RANSAC) and consensus (correlation g |
| `claude/sonnet-metric-anchor-integrity` | 2 | 2026-11-20 | Merge remote-tracking branch 'origin/main' into claude/sonnet-metric-anchor-integrity |
| `claude/sonnet-metric3d-producers` | 2 | 2026-11-20 | docs: capability matrix regenerated with executed tests; new producer/scale/manifest rows |
| `claude/sonnet-session-truth` | 2 | 2026-11-19 | merge remote branch tip; registry core total 99 |
| `claude/worldir-corrections` | 2 | 2026-11-23 | fix(types): real mypy fixes in scene_type, learned_models, world_scale, floorplan (no beha |
| `cline/dac6d` | 2 | 2026-12-11 | fix(frontend): require NextRequest in worlds API GET handler |
| `engine-policy-completion` | 2 | 2026-12-16 | Merge remote-tracking branch 'origin/main' into engine-policy-completion |
| `feat/engine-recommendations` | 2 | 2026-12-25 | test(engines): cover the recommendations route and regenerate the API contract |
| `feat/gemini-scene-understanding-sprint6` | 2 | 2026-11-23 | feat(perception): implement sprint 6 scene understanding, geometry validation, and relatio |
| `feat/gemini-spatial-architecture-trajectories` | 2 | 2026-11-18 | docs(spatial): update capability audit matrix with new spatial modules and tests |
| `feat/gemini-spatial-reconstruction` | 2 | 2026-11-21 | fix(architecture): replace perception import in apps.api with universal ontology to honor  |
| `feat/large-photo-upload-queue` | 2 | 2026-12-14 | feat(capture): handle deduplicated 201 responses and unique evidence counts |
| `feat/scene-complete-eval-8-6` | 2 | 2026-11-06 | feat: Grounding DINO Tiny open-vocabulary furniture detector (task 8.8, partial) |
| `feat/worldir-sim3-scale-adoption` | 2 | 2026-12-21 | merge: origin/main into feat/worldir-sim3-scale-adoption |
| `fix/concurrent-duplicate-upload-race` | 2 | 2026-12-14 | fix(api): handle concurrent duplicate upload IntegrityError in create_upload |
| `fix/import-size-limit-before-content-check` | 2 | 2026-12-17 | fix(api): import capture_readiness submodule in the facade so the reachability measurement |
| `fix/local-machine-proxy-boundary-v2` | 2 | 2026-12-16 | fix(security): harden local-machine proxy trust boundary and add security tests |
| `fix/main-ci-red` | 2 | 2026-12-26 | fix(types): bring Mypy back under the static-analysis budget |
| `fix/review-followups` | 2 | 2026-11-26 | docs(audit): backend engineering report with exact accounting |
| `governor/memory-reservations` | 2 | 2026-12-19 | fix: clear mypy regressions and regenerate CI test registry |
| `opencode/ladder-refused-stage-state` | 2 | 2026-12-21 | chore(ci): regenerate the test registry (stale on main: test_real_model_availability area) |
| `preserve/des-reality-engine-.claude-worktrees-agent-aa4760bf1a7be3ce1` | 2 | 2026-11-28 | preserve: uncommitted work from worktree-agent-aa4760bf1a7be3ce1 @ a68d83cf (2 paths) |
| `preserve/top-codes-reality-engine-.claude-worktrees-capture-readiness` | 2 | 2026-11-28 | preserve: uncommitted work from claude/capture-readiness @ caf2bcaa (4 paths) |
| `re1m/delivery-ledger-1m` | 2 | 2026-11-26 | chore(agent): record 1M wave-1 execution state |
| `recovery/opencode-mask-contract` | 2 | 2026-11-26 | docs(audit): six-agent progress recovery report |
| `rescue/agent-aa4760bf1a7be3ce1` | 2 | 2026-12-25 | rescue: unsaved changes from agent-aa4760bf1a7be3ce1 (worktree-agent-aa4760bf1a7be3ce1) |
| `rescue/re_kt_b06` | 2 | 2026-12-25 | rescue: unsaved changes from re_kt_b06 (build/kilocode-B06) |
| `rescue/re_kt_b07` | 2 | 2026-12-25 | rescue: unsaved changes from re_kt_b07 (build/kilocode-B07) |
| `rescue/re_kt_b08` | 2 | 2026-12-25 | rescue: unsaved changes from re_kt_b08 (build/kilocode-B08) |
| `rescue/re_kt_b11` | 2 | 2026-12-25 | rescue: unsaved changes from re_kt_b11 (build/kilocode-B11) |
| `rescue/re_kt_b12` | 2 | 2026-12-25 | rescue: unsaved changes from re_kt_b12 (build/kilocode-B12) |
| `rescue/re_kt_b13` | 2 | 2026-12-25 | rescue: unsaved changes from re_kt_b13 (build/kilocode-B13) |
| `rescue/re_kt_b14` | 2 | 2026-12-25 | rescue: unsaved changes from re_kt_b14 (build/kilocode-B14) |
| `rescue/re_kt_b18` | 2 | 2026-12-25 | rescue: unsaved changes from re_kt_b18 (build/kilocode-B18) |
| `review/e2e-frontend-fixes` | 2 | 2026-12-14 | fix(frontend): use design tokens in workspace and filter expected journey HTTP errors |
| `s5-25-bridge-diagnostics` | 2 | 2026-12-17 | feat(s5-25): structured bridge diagnostics with actionable guidance |
| `task/T001` | 2 | 2026-11-11 | T001: Generate the CI test registry |
| `task/T002` | 2 | 2026-11-11 | T002: Time the eleven unlisted suites |
| `task/T004` | 2 | 2026-11-11 | T004: Remove Certified from life-safety defaults |
| `task/T007` | 2 | 2026-11-11 | T007: One job-status parser for the frontend |
| `task/T009` | 2 | 2026-11-11 | T009: Licence gate for models |
| `task/T010` | 2 | 2026-11-11 | T010: Status ledger from one YAML file |
| `task/T012` | 2 | 2026-11-11 | T012: Test backend cannot run outside tests |
| `verify/s522-main` | 2 | 2026-12-17 | fix(ci): clear remaining mypy errors in perception/specialists/segment.py |
| `worktree-agent-a59cfaa9b0c8bcee8` | 2 | 2026-11-24 | ci: run tests/failure_injection in the core suite; regenerate test registry |
| `agent/antigravity-studio-ux` | 1 | 2026-12-11 | Merge remote-tracking branch 'origin/main' into agent/antigravity-studio-ux |
| `agent/freebuff-desktop-workspace` | 1 | 2026-09-23 | wip(desktop): world workspace shell, contextual inspector, canonical data hooks |
| `build/B01` | 1 | 2026-12-25 | feat(agents): add agent capability framework and agent registry |
| `build/B03` | 1 | 2026-11-17 | B03: One ontology, with parts and attributes |
| `build/B09` | 1 | 2026-11-17 | B09: Floors are floors (support planes) |
| `build/B14` | 1 | 2026-11-15 | B14: Measurements fused properly |
| `build/B17` | 1 | 2026-11-17 | B17: Video in, through the API |
| `build/SPEC-V3` | 1 | 2026-12-25 | docs(spec): application contract, requirement map and contract-gap cards |
| `build/UI01` | 1 | 2026-12-23 | feat(ui): redirect old routes that have a working destination (UI01) |
| `build/VW01` | 1 | 2026-12-23 | VW01: studio lighting presets, RoomEnvironment IBL, and shadow fitting |
| `build/kilocode-B02` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `build/kilocode-B03` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `build/kilocode-B04` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `build/kilocode-B05` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `build/kilocode-B06` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `build/kilocode-B07` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `build/kilocode-B08` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `build/kilocode-B09` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `build/kilocode-B10` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `build/kilocode-B11` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `build/kilocode-B12` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `build/kilocode-B13` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `build/kilocode-B14` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `build/kilocode-B15` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `build/kilocode-B16` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `build/kilocode-B17` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `build/kilocode-B18` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `build/kilocode-B19` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `build/kilocode-B20` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `build/kilocode-D01` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `ci-fix-main` | 1 | 2026-12-11 | fix(ci): restore main's red jobs — commit the missing capability module, fix the fronten |
| `claude/bold-feynman-0ba202` | 1 | 2026-11-05 | wip: P0 repair set (openapi, camera/transform dedupe, MeshData, frontend tsc/eslint, deps, |
| `claude/december-acceptance-audit` | 1 | 2026-12-12 | docs(audit): December directive acceptance audit for PR #490, acceptance tests, red-CI sta |
| `claude/detail-real-run` | 1 | 2026-09-18 | P8-01/02/03, P9-01, P10-02, P13-01/02, P14-01, P15-01, P16-01, P17-01, P19-01: architectur |
| `claude/phase-d-completion` | 1 | 2026-10-19 | Multi-view reconstruction: explain failures by cause, scale video frames with duration, au |
| `claude/reality-engine-fable-review-2d159d` | 1 | 2026-11-10 | docs(blueprint): add master implementation plan, task cards, UI spec and reuse map |
| `claude/sonnet-metric3d-producers-benchmark` | 1 | 2026-11-20 | Merge origin/main into claude/sonnet-metric3d-producers-benchmark (resolve CI_TEST_REGISTR |
| `claude/sonnet-reaper-cas` | 1 | 2026-11-19 | jobs: dead-worker recovery is compare-and-swap (shared _cas_recover); adversarial reaper r |
| `claude/vram-release-ca4968` | 1 | 2026-11-06 | fix: unloading() tolerates backends without unload() (fake detectors in tests) |
| `cline/13514` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `cline/1a6a2` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `cline/2bf07` | 1 | 2026-12-11 | feat(studio): fix API contracts, pass tsc/vite build & add real-API browser E2E test |
| `cline/45f05` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `cline/4a097` | 1 | 2026-12-11 | feat(studio): fix API contracts, pass tsc/vite build & add real-API browser E2E test |
| `cline/62b72` | 1 | 2026-12-17 | fix(exporters): clear mypy errors in gltf and usd exporters; rebaseline to 416 |
| `cline/7d344` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `cline/9da81` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `cline/cbc55` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `cline/fef32` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `docs-canon` | 1 | 2026-09-14 | docs(state): record depth-ingest progress (RE-005 in_progress, PR #22) |
| `docs/fx02-tx01-decision-request` | 1 | 2026-12-23 | fix(api): fail jobs only on required-stage failures and run CPU-bound exporters in threadp |
| `feat/dense-surface-measurement` | 1 | 2026-12-11 | fix(meshing): make mesh validation finish on a real dense mesh |
| `feat/gauge-aware-meshing` | 1 | 2026-12-11 | feat(reconstruction): reconstruct the surface in the declared SfM gauge, so a capture with |
| `feat/gemini-benchmark-scale-multiview` | 1 | 2026-11-20 | Merge origin/main into feat/gemini-benchmark-scale-multiview (resolve depth scale alignmen |
| `feat/gemini-cycle3-spatial-intelligence` | 1 | 2026-11-19 | Merge remote-tracking branch 'origin/main' into feat/gemini-cycle3-spatial-intelligence |
| `feat/gemini-perception-accuracy-recovery` | 1 | 2026-11-23 | feat(perception): benchmark methodology repairs, learned calibration, containment fusion,  |
| `feat/gemini-perception-completion` | 1 | 2026-11-23 | feat(perception): complete sprint 5 with hierarchical subpart recognition, rejection ledge |
| `feat/gemini-reconstruction-integrity-pipeline` | 1 | 2026-11-21 | Merge branch 'main' of https://github.com/Shresthbhati/reality-engine into feat/gemini-rec |
| `feat/gemini-scale-safe-cluster-integrity` | 1 | 2026-11-21 | Merge branch 'main' of https://github.com/Shresthbhati/reality-engine into feat/gemini-sca |
| `feat/gemini-spatial-accuracy` | 1 | 2026-11-19 | feat(spatial): spatial accuracy, attribute taxonomy, raycast planner, and robust sensor fu |
| `feat/gemini-universal-reconstruction-intelligence` | 1 | 2026-11-21 | Merge branch 'main' of https://github.com/Shresthbhati/reality-engine into feat/gemini-uni |
| `feat/registration-diagnostics` | 1 | 2026-12-11 | feat(reconstruction): per-photograph registration diagnostics for real captures |
| `feat/rules-11-12-universal-spatial-intelligence-pipeline` | 1 | 2026-11-04 | feat(pipeline): Rules 11 & 12 Universal Spatial Intelligence Pipeline |
| `feat/t-2-1-ifc-architectural-classes` | 1 | 2026-11-07 | feat(export): map EntityType.FURNITURE to IfcFurnishingElement and verify all architectura |
| `feat/t-5-2-session-trajectory` | 1 | 2026-11-07 | feat(api): session trajectory returns stored location points (T-5.2) |
| `fix/adoption-proposal-commit-safety` | 1 | 2026-12-14 | fix(adoption): fail closed on missing registration evidence or session reconstruction, 409 |
| `fix/concurrent-world-commit` | 1 | 2026-11-28 | Merge origin/main: align test name, keep concurrency retry fix |
| `fix/evidence-world-multi-engine-runs-once` | 1 | 2026-11-28 | fix(evidence-world): run the multi-engine pass once so the report keeps its lineage |
| `fix/import-boundary-cleanup` | 1 | 2026-12-14 | fix(arch): remove 7 forbidden import-boundary edges via neutral-layer relocation |
| `fix/ladder-why-not-used-keep-tail` | 1 | 2026-12-16 | docs: regenerate CI test registry after merging main |
| `fix/local-machine-proxy-boundary` | 1 | 2026-12-15 | fix(security): enforce local-machine trust boundary across Next.js proxy and FastAPI |
| `fix/main-ci` | 1 | 2026-12-11 | Merge remote-tracking branch 'origin/main' into fix/main-ci |
| `fix/mypy-slice-3` | 1 | 2026-12-17 | Merge main into fix/mypy-slice-3 |
| `fix/p0-multiworker-production` | 1 | 2026-09-26 | test(studio): add regression tests forbidding hard-coded level ids and arbitrary y-thresho |
| `opencode/model-acquisition-reliability` | 1 | 2026-12-21 | feat(perception): reproducible torch.hub model acquisition with pinned ref and bounded ret |
| `preserve-files/c-users-shres-.cline-worktrees-216df-reality-engin` | 1 | 2026-11-28 | preserve(files): preserve/c-users-shres-.cline-worktrees-216df-reality-engine @ 4378c8de ( |
| `preserve/-codes-reality-engine-.claude-worktrees-quirky-liskov-f443f8` | 1 | 2026-11-28 | preserve: uncommitted work from claude/quirky-liskov-f443f8 @ 35065305 (2 paths) |
| `preserve/-engine-.claude-worktrees-reality-engine-mobile-audit-35d4fd` | 1 | 2026-11-28 | preserve: uncommitted work from claude/reality-engine-mobile-audit-35d4fd @ b387b227 (2 pa |
| `preserve/-reality-engine-.claude-worktrees-project-improvement-3b3fb3` | 1 | 2026-11-28 | preserve: uncommitted work from claude/project-improvement-3b3fb3 @ faea68dd (16 paths) |
| `preserve/-reality-engine-.claude-worktrees-reality-engine-next-8ffa19` | 1 | 2026-11-28 | preserve: uncommitted work from claude/reality-engine-next-8ffa19 @ 14078173 (2 paths) |
| `preserve/c-users-shres-.cline-worktrees-216df-reality-engine` | 1 | 2026-11-28 | preserve: uncommitted work from cline/216df @ 54103f4b (4 paths) |
| `preserve/c-users-shres-.cline-worktrees-d6e4b-reality-engine` | 1 | 2026-11-28 | preserve: uncommitted work from cline/d6e4b @ e32682aa (1 paths) |
| `preserve/c-users-shres-appdata-local-temp-claude-re-main-check` | 1 | 2026-11-28 | preserve: uncommitted work from claude/phase8-export @ a390f0ab (1411 paths) |
| `preserve/des-reality-engine-.claude-worktrees-agent-a607e3e2cd4d98889` | 1 | 2026-11-28 | preserve: uncommitted work from worktree-agent-a607e3e2cd4d98889 @ dac1210c (2 paths) |
| `preserve/des-reality-engine-.claude-worktrees-agent-ac3f7d39567b87663` | 1 | 2026-11-28 | preserve: uncommitted work from worktree-agent-ac3f7d39567b87663 @ 46e8c482 (7 paths) |
| `preserve/des-reality-engine-.claude-worktrees-agent-ac5424b0b87c3e1bd` | 1 | 2026-11-28 | preserve: uncommitted work from worktree-agent-ac5424b0b87c3e1bd @ 5d1c4932 (1 paths) |
| `preserve/des-reality-engine-.claude-worktrees-agent-ac8387eb6903f6e56` | 1 | 2026-11-28 | preserve: uncommitted work from worktree-agent-ac8387eb6903f6e56 @ 4dcd9f5f (2 paths) |
| `preserve/e-.claude-worktrees-reality-engine-simulation-removal-caa98c` | 1 | 2026-11-28 | preserve: uncommitted work from claude/reality-engine-simulation-removal-caa98c @ 3ba1929c |
| `preserve/e-.claude-worktrees-reality-engine-world-construction-2a3367` | 1 | 2026-11-28 | preserve: uncommitted work from claude/reality-engine-world-construction-2a3367 @ e224062a |
| `preserve/es-reality-engine-.claude-worktrees-recursing-perlman-e036f8` | 1 | 2026-11-28 | preserve: uncommitted work from claude/gate-p4-release-gate @ 75489389 (3 paths) |
| `preserve/ity-engine-.claude-worktrees-reality-engine-execution-8d5023` | 1 | 2026-11-28 | preserve: uncommitted work from claude/reality-engine-world-persistence-ff8d17 @ a806ae05  |
| `preserve/ity-engine-.claude-worktrees-reality-engine-mobile-ux-03f74f` | 1 | 2026-11-28 | preserve: uncommitted work from claude/reality-engine-mobile-ux-03f74f @ 34be8ea7 (3 paths |
| `preserve/ity-engine-.claude-worktrees-reality-engine-mobile-ux-12dcee` | 1 | 2026-11-28 | preserve: uncommitted work from claude/reality-engine-mobile-ux-12dcee @ e0d3ff0c (3 paths |
| `preserve/ity-engine-.claude-worktrees-reality-studio-usability-201026` | 1 | 2026-11-28 | preserve: uncommitted work from claude/reality-studio-usability-201026 @ 046b29d7 (1 paths |
| `preserve/lity-engine-.claude-worktrees-reality-engine-sprint-9-557728` | 1 | 2026-11-28 | preserve: uncommitted work from claude/reality-engine-sprint-9-557728 @ c115c87e (1 paths) |
| `preserve/reality-engine-.claude-worktrees-reality-engine-audit-aa561e` | 1 | 2026-11-28 | preserve: uncommitted work from claude/reality-engine-audit-aa561e @ 3d4c3254 (2 paths) |
| `preserve/reality-engine-.claude-worktrees-reality-engine-build-e6ac6e` | 1 | 2026-11-28 | preserve: uncommitted work from claude/reality-engine-build-e6ac6e @ 9506a46b (3 paths) |
| `preserve/reality-engine-.claude-worktrees-reality-engine-setup-e2a7f8` | 1 | 2026-11-28 | preserve: uncommitted work from claude/worldos-incremental-city @ 1139fc67 (1 paths) |
| `preserve/reality-engine-.claude-worktrees-understand-dashboard-4fcf41` | 1 | 2026-11-28 | preserve: uncommitted work from claude/understand-dashboard-4fcf41 @ 7abb2c60 (1 paths) |
| `preserve/s-reality-engine-.claude-worktrees-reality-engine-e2e-455f35` | 1 | 2026-11-28 | preserve: uncommitted work from claude/reality-engine-e2e-455f35 @ 217946e2 (2 paths) |
| `preserve/ty-engine-.claude-worktrees-reality-engine-audit-impl-25e738` | 1 | 2026-11-28 | preserve: uncommitted work from claude/reality-engine-audit-impl-25e738 @ 6ecf14e0 (2 path |
| `preserve/ve-desktop-codes-reality-engine-.claude-worktrees-dense-mesh` | 1 | 2026-11-28 | preserve: uncommitted work from cli-compile @ 79c0e178 (1 paths) |
| `preserve/y-engine-.claude-worktrees-reality-engine-ui-research-b1087b` | 1 | 2026-11-28 | preserve: uncommitted work from claude/verify-landed-rows-04e930 @ 08047317 (1 paths) |
| `re1m/api-keys` | 1 | 2026-11-26 | docs(ledger): wave-1 honest accounting under 1M backend programme |
| `re1m/delivery-ledger` | 1 | 2026-11-26 | docs(ledger): wave-1 honest accounting under 1M backend programme |
| `rescue/03537-reality-engine` | 1 | 2026-12-25 | rescue: unsaved changes from 03537-reality-engine (cline/03537) |
| `rescue/103db-reality-engine` | 1 | 2026-12-25 | rescue: unsaved changes from 103db-reality-engine (cline/103db) |
| `rescue/216df-reality-engine` | 1 | 2026-12-25 | rescue: unsaved changes from 216df-reality-engine (cline/216df) |
| `rescue/308f4-reality-engine` | 1 | 2026-12-25 | rescue: unsaved changes from 308f4-reality-engine (DETACHED) |
| `rescue/538a3-reality-engine` | 1 | 2026-12-25 | rescue: unsaved changes from 538a3-reality-engine (cline/538a3) |
| `rescue/64f4e-reality-engine` | 1 | 2026-12-25 | rescue: unsaved changes from 64f4e-reality-engine (feat/interior-reconstruction-ui) |
| `rescue/67af9-reality-engine` | 1 | 2026-12-25 | rescue: unsaved changes from 67af9-reality-engine (cline/67af9) |
| `rescue/9a0a5-reality-engine` | 1 | 2026-12-25 | rescue: unsaved changes from 9a0a5-reality-engine (cline/9a0a5) |
| `rescue/OneDrive-Desktop-codes-re-mcp` | 1 | 2026-12-26 | Merge main into rescue/OneDrive-Desktop-codes-re-mcp: main already contains this work |
| `rescue/OneDrive-Desktop-codes-re-ui06` | 1 | 2026-12-26 | Merge main into rescue/OneDrive-Desktop-codes-re-ui06: main already contains this work |
| `rescue/OneDrive-Desktop-codes-re-ui07` | 1 | 2026-12-26 | Merge main into rescue/OneDrive-Desktop-codes-re-ui07: main already contains this work |
| `rescue/agent-a607e3e2cd4d98889` | 1 | 2026-12-25 | rescue: unsaved changes from agent-a607e3e2cd4d98889 (worktree-agent-a607e3e2cd4d98889) |
| `rescue/agent-ac3f7d39567b87663` | 1 | 2026-12-25 | rescue: unsaved changes from agent-ac3f7d39567b87663 (worktree-agent-ac3f7d39567b87663) |
| `rescue/agent-ac5424b0b87c3e1bd` | 1 | 2026-12-25 | rescue: unsaved changes from agent-ac5424b0b87c3e1bd (worktree-agent-ac5424b0b87c3e1bd) |
| `rescue/agent-ac8387eb6903f6e56` | 1 | 2026-12-25 | rescue: unsaved changes from agent-ac8387eb6903f6e56 (worktree-agent-ac8387eb6903f6e56) |
| `rescue/agent-ad1910974c6933419` | 1 | 2026-12-25 | rescue: unsaved changes from agent-ad1910974c6933419 (worktree-agent-ad1910974c6933419) |
| `rescue/agent-ad2089647f9c5ae12` | 1 | 2026-12-25 | rescue: unsaved changes from agent-ad2089647f9c5ae12 (worktree-agent-ad2089647f9c5ae12) |
| `rescue/agent-add0e483464ff00b2` | 1 | 2026-12-25 | rescue: unsaved changes from agent-add0e483464ff00b2 (worktree-agent-add0e483464ff00b2) |
| `rescue/agent4-recon-perception` | 1 | 2026-12-25 | rescue: unsaved changes from agent4-recon-perception (agent/freebuff-reconstruction) |
| `rescue/b0366-reality-engine` | 1 | 2026-12-25 | rescue: unsaved changes from b0366-reality-engine (cline/b0366) |
| `rescue/c779b1-clever-panda` | 1 | 2026-12-25 | rescue: unsaved changes from c779b1-clever-panda (slice4-import-boundary) |
| `rescue/c779b1-glowing-knight` | 1 | 2026-12-25 | rescue: unsaved changes from c779b1-glowing-knight (DETACHED) |
| `rescue/c90e7-reality-engine` | 1 | 2026-12-25 | rescue: unsaved changes from c90e7-reality-engine (feat/canonical-api-client) |
| `rescue/completion-main` | 1 | 2026-12-25 | rescue: unsaved changes from completion-main (claude/completion-master) |
| `rescue/d6e4b-reality-engine` | 1 | 2026-12-25 | rescue: unsaved changes from d6e4b-reality-engine (cline/d6e4b) |
| `rescue/d87be-reality-engine` | 1 | 2026-12-25 | rescue: unsaved changes from d87be-reality-engine (api-followup-2) |
| `rescue/dense-mesh` | 1 | 2026-12-25 | rescue: unsaved changes from dense-mesh (cli-compile) |
| `rescue/geometry-alignment` | 1 | 2026-12-25 | rescue: unsaved changes from geometry-alignment (feat/geometry-registration-depth) |
| `rescue/interior-geometry-contract-5f4a37` | 1 | 2026-12-25 | rescue: unsaved changes from interior-geometry-contract-5f4a37 (claude/interior-geometry-c |
| `rescue/mapping-spine` | 1 | 2026-12-25 | rescue: unsaved changes from mapping-spine (mapping-spine) |
| `rescue/nifty-cartwright-cb6a15` | 1 | 2026-12-25 | rescue: unsaved changes from nifty-cartwright-cb6a15 (claude/nifty-cartwright-cb6a15) |
| `rescue/project-improvement-3b3fb3` | 1 | 2026-12-25 | rescue: unsaved changes from project-improvement-3b3fb3 (claude/project-improvement-3b3fb3 |
| `rescue/quirky-liskov-f443f8` | 1 | 2026-12-25 | rescue: unsaved changes from quirky-liskov-f443f8 (claude/quirky-liskov-f443f8) |
| `rescue/reality-engine-audit-68fd16` | 1 | 2026-12-25 | rescue: unsaved changes from reality-engine-audit-68fd16 (claude/reality-engine-audit-68fd |
| `rescue/reality-engine-audit-aa561e` | 1 | 2026-12-25 | rescue: unsaved changes from reality-engine-audit-aa561e (claude/reality-engine-audit-aa56 |
| `rescue/reality-engine-audit-impl-25e738` | 1 | 2026-12-25 | rescue: unsaved changes from reality-engine-audit-impl-25e738 (claude/reality-engine-audit |
| `rescue/reality-engine-build-e6ac6e` | 1 | 2026-12-25 | rescue: unsaved changes from reality-engine-build-e6ac6e (claude/reality-engine-build-e6ac |
| `rescue/reality-engine-e2e-455f35` | 1 | 2026-12-25 | rescue: unsaved changes from reality-engine-e2e-455f35 (claude/reality-engine-e2e-455f35) |
| `rescue/reality-engine-execution-8d5023` | 1 | 2026-12-25 | rescue: unsaved changes from reality-engine-execution-8d5023 (claude/reality-engine-world- |
| `rescue/reality-engine-mobile-audit-35d4fd` | 1 | 2026-12-25 | rescue: unsaved changes from reality-engine-mobile-audit-35d4fd (claude/reality-engine-mob |
| `rescue/reality-engine-mobile-ux-03f74f` | 1 | 2026-12-25 | rescue: unsaved changes from reality-engine-mobile-ux-03f74f (claude/reality-engine-mobile |
| `rescue/reality-engine-mobile-ux-12dcee` | 1 | 2026-12-25 | rescue: unsaved changes from reality-engine-mobile-ux-12dcee (claude/reality-engine-mobile |
| `rescue/reality-engine-next-8ffa19` | 1 | 2026-12-25 | rescue: unsaved changes from reality-engine-next-8ffa19 (claude/reality-engine-next-8ffa19 |
| `rescue/reality-engine-setup-e2a7f8` | 1 | 2026-12-25 | rescue: unsaved changes from reality-engine-setup-e2a7f8 (claude/worldos-incremental-city) |
| `rescue/reality-engine-simulation-removal-caa98c` | 1 | 2026-12-25 | rescue: unsaved changes from reality-engine-simulation-removal-caa98c (claude/reality-engi |
| `rescue/reality-engine-sprint-9-557728` | 1 | 2026-12-25 | rescue: unsaved changes from reality-engine-sprint-9-557728 (claude/reality-engine-sprint- |
| `rescue/reality-engine-ui-research-b1087b` | 1 | 2026-12-25 | rescue: unsaved changes from reality-engine-ui-research-b1087b (claude/verify-landed-rows- |
| `rescue/reality-engine-world-construction-2a3367` | 1 | 2026-12-25 | rescue: unsaved changes from reality-engine-world-construction-2a3367 (claude/reality-engi |
| `rescue/reality-studio-usability-201026` | 1 | 2026-12-25 | rescue: unsaved changes from reality-studio-usability-201026 (claude/reality-studio-usabil |
| `rescue/recursing-perlman-e036f8` | 1 | 2026-12-25 | rescue: unsaved changes from recursing-perlman-e036f8 (claude/gate-p4-release-gate) |
| `rescue/tmp-capmeas` | 1 | 2026-12-25 | rescue: unsaved changes from tmp-capmeas (feat/dense-cap-measurement) |
| `rescue/understand-dashboard-4fcf41` | 1 | 2026-12-25 | rescue: unsaved changes from understand-dashboard-4fcf41 (claude/understand-dashboard-4fcf |
| `rescue/verification-checklist-c8ccb9` | 1 | 2026-12-25 | rescue: unsaved changes from verification-checklist-c8ccb9 (claude/reality-engine-gaps-a9d |
| `rescue/versioned-exports` | 1 | 2026-12-25 | rescue: unsaved changes from versioned-exports (codex/reality-antigravity-versioned-export |
| `rescue/worldir-canonical-model-287022` | 1 | 2026-12-25 | rescue: unsaved changes from worldir-canonical-model-287022 (claude/worldir-canonical-mode |
| `test/fault-injection-job-lifecycle` | 1 | 2026-12-18 | test(jobs): add fault-injection and race recovery suite for job lifecycle |
| `trajectory` | 1 | 2026-09-15 | docs(state): close P0-03 (registry verified) and P18-01 (premise falsified) |
| `verify-s5-25-main` | 1 | 2026-12-16 | test(s5-25): track-level bridge evidence via independent cross-pair triangulation |
| `verify/resource-states-e2e` | 1 | 2026-12-18 | test(e2e): verify resource states and admission UI against FastAPI and Next.js |
| `wip/local-edits-backup` | 1 | 2026-10-27 | wip: local edits backup before switching to main |
| `worktree-agent-a1da99c6e6d70a34a` | 1 | 2026-11-26 | feat(reconstruction): numpy TSDF surface fusion, Poisson alternative, mesh report, exact-G |
| `worktree-agent-a40dc84a045c9cba8` | 1 | 2026-11-24 | Add independent room-level geometry evaluator (one-to-one matching, host-wall checks, evid |
| `worktree-agent-a5632357c2f337cc2` | 1 | 2026-12-12 | feat(adoption): phase 0 contracts, error taxonomy, lane LOC tool |
| `worktree-agent-a829ab71f0cdc7a19` | 1 | 2026-12-12 | feat(worldgraph): pure version DAG, CAS ref table, and ancestry helpers |
| `worktree-agent-a897487c75ec41649` | 1 | 2026-11-26 | worldstore: cross-session entity association, competing-state/lineage preservation, stale  |
| `worktree-agent-aa4760bf1a7be3ce1` | 1 | 2026-11-24 | WIP: production stage map audit, probe, invariant test (run pending) |
| `worktree-agent-aad1a81da81d9124c` | 1 | 2026-11-26 | Studio: version-correct diff/provenance/export, explicit no-geometry state, all provenance |
| `worktree-agent-aeda8075c3403b40b` | 1 | 2026-11-26 | Spatial: architectural layer (wall thickness, hosted openings, right-angle evidence, room  |
