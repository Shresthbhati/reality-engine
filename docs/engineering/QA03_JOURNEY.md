# QA03 — the whole journey (BUILD_SPEC section 17)

Run: 2026-12-27, branch `night/qa03`, `datasets/south_building` images (32), Edge via Playwright,
own API and `next dev` on ports 8241/8242, empty database.

**QA03 is not complete.** No reconstruction finished, so every step after "process" is NOT VERIFIED.
The one job that ran was refused for memory three times (needs 2500 MB + 768 MB reserve; 2629 MB
available at the last refusal). A second attempt never found both the GPU lock and enough free RAM
(02:20–03:07), because other agents' test runs were using the machine. The memory rule was not changed.

## Steps

| Step | Result |
|---|---|
| Home, new world (wizard) | Done |
| Upload 32 photos on the ingest page | Done: 32 accepted, 32 unique |
| Process | Started from the session page; job failed on memory admission |
| Five view styles, select a wall, fix a size, second visit, review | NOT VERIFIED (no model) |
| Export plan, IFC, GLB; open the GLB elsewhere | NOT VERIFIED (no model) |
| /engines; Studio with no model | Looked at: /engines lists the models with status and licence, nothing wrong seen |

## Problems

| # | Step | Expected | Seen | Owning card |
|---|---|---|---|---|
| 1 | Upload for a chosen world, then process | The capture session belongs to that world | **FIXED here.** The session was never attached, so the world listed 0 sessions and the job would fail with "Session is not attached to a World". Worked around by API for this run | UI09 |
| 2 | Session not attached to a world | A control to attach it | Text says "Attach this Session to a World before reconstructing"; no control on the page | UI09 |
| 3 | Ingest page for a brand-new world | Opens on "Add Photographs", or a calm empty state | Opens on "What to capture next" with a red error "World has no reconstruction versions yet" (HTTP 404 on capture-requests) | UI07, UI09 |
| 4 | Session page after attaching | Shows the world | "Relationship: Standalone" although the session has a `world_id` (the page reads only `worldName`; `/m/sessions/[id]` hard-codes "Standalone") | UI07 |
| 5 | Session page layout, 1440x900 | Header, location and time blocks readable | Top section is squashed: "No location recorded" overlaps the header and the TIME panel is cut off | UI04 |
| 6 | Job refused for memory | The page says why and what to do | Badge "Failed" and a red "Processing" dot; no reason and no advice anywhere on the session page | UI07 |
| 7 | Processing on a busy 16 GB laptop | The job waits until there is memory | Three waits of about 30 s, then permanently failed; the user must start it again by hand | B13 |
| 8 | Wizard "Run" step and Studio, world with no model | "Add photos to build a model" | "Drop more photos or video to improve this model" | UI07 |
| 9 | Pages while the machine is loaded | Load, or say they are slow | "The Reality Engine API did not respond within 15s" on the session and capture pages | UI07 |
| 10 | Studio, world with no model | Export is off, or says there is nothing to export | The top-bar "Export" button looks enabled (not clicked) | UI05 |
| 11 | Studio, job refused for memory | Plain words and what to do | Shows the reason, but as raw engine text ("admission refused ... 768 MB reserve"); "Try again" is there | UI07 |

Not counted as product problems: very slow first loads (30–120 s) are `next dev` compiling on a
machine with under 1 GB free.
