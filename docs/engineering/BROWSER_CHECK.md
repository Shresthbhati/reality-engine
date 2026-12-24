# Browser check (branch build/SCREENS)

One run, one browser, software rendering. Nothing below has been seen in a browser yet.

## Commands (Git Bash, from the repository root)

```bash
# 1. API, port 8210 (own data folder)
mkdir -p C:/re_tmp/screens
DATABASE_URL="sqlite+aiosqlite:///C:/re_tmp/screens/app.db" STORAGE_ROOT=C:/re_tmp/screens/storage \
WORLDSTORE_ROOT=C:/re_tmp/screens/worldstore CORS_ORIGINS=http://localhost:3210 \
python -m uvicorn apps.api.main:app --port 8210

# 2. UI, port 3210 (second shell)
cd frontend && NEXT_PUBLIC_API_BASE_URL=http://localhost:8210 REALITY_BACKEND_URL=http://localhost:8210 \
npm run dev -- -p 3210 --webpack

# 3. Seed one DEMO world (third shell, same three folders as the API; prints the Studio address). Run it once.
DATABASE_URL="sqlite+aiosqlite:///C:/re_tmp/screens/app.db" STORAGE_ROOT=C:/re_tmp/screens/storage \
WORLDSTORE_ROOT=C:/re_tmp/screens/worldstore python frontend/e2e/seed_shell.py screens
ID=<the world id it printed>

# 4. One browser, software rendering
"/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe" --disable-gpu --use-angle=swiftshader \
  --enable-unsafe-swiftshader --user-data-dir=C:/re_tmp/screens/edge http://localhost:3210/worlds/$ID
```

Do not run the whole Playwright suite: only `viewer-looks` and `a11y` force software rendering.
The world is named "DEMO DATA - browser check (made up, not measured)". It holds two rooms on one storey, a curved wall
with a door and a window, a textured and plain walls, a cabinet standing for a scan, a catalogue chair, an estimated
table, a size-only block, a sideboard with photos on an estimated shape, a town at x = 40, the "Demo site" (anchor and placement), one glTF export, made-up demo
boundaries, and `storage/demo-blurred.jpg`. Places read "uncertain" because a world records no position accuracy.

"Studio" below means `http://localhost:3210/worlds/<id>`. Frame times measured in software say nothing about the laptop.

## Cards

| Card | Open | Do | Must be seen |
|---|---|---|---|
| FX03 | nothing | nothing | No screen in the card; not part of this check. |
| VW01 | Studio | Orbit around the room, look at corners and floor | Soft shading; ceiling and glass do not black out the inside; a lit wall of colour (180,90,60) samples within 12 per channel. |
| VW02 | Studio | Look at wall, floor, window; switch to Evidence | Glass see-through; "unobserved" stripes still drawn; Evidence colours flat and exact; no roughness shown as a fact in the Inspector. |
| VW03 | Studio, style buttons | Click all five, indoors and on the town | All five buttons fit. Real: no lines. Clay: uniform light grey (#c9c5bd). X-ray: see-through (shadows still cast). Wireframe: hidden lines gone, no cut lines around doors. |
| VW04 | Studio, a world with size-only objects | View in Real, Clay, Evidence; select a block | Opaque rounded striped block, no ghost outline; Evidence outlined box; selection outline fits; legend "Block = size known, shape not known"; tree still lists hidden entities. |
| VW05 | Studio, orthographic top view | Zoom, pan, use gizmo, measure the 4.00 m wall | Wall matches the scale bar within 1 px; gizmo and point size sensible; switching keeps the look-at point and visible width. |
| VW06 | Studio at 1440×900 | Orbit, stop; resize; walk; move sliders; undo; let textures load | Picture never stays stale; contact shading appears when still, colours match with it off; quality steps down and back without flicker. Report ms per frame on real hardware separately. |
| VW07 | terminal, with 1 and 2 running | `cd frontend && npx playwright test viewer-looks --project=desktop --workers=1` | Passes; five screenshots in `frontend/test-results/artifacts`. |
| UI01 | `/reconstruct`, `/sessions`, `/activity`, `/evidence`, `/m/more` | Visit each | Lands on `/capture`, `/`, `/`, `/`, `/m`. |
| UI02 | Studio, `?panel=timeline`, `?panel=clash` | Open a drawer, then Share or Export | The named panel opens; the drawer stays under the sheet; nothing else changed. |
| UI03 | Studio at 1440×900 | Open Quantities, then Checks, press Escape; shrink below 1100 px | Viewport at least 60 % of the window; one drawer with the Preliminary badge; focus returns to the opener; left zone becomes an overlay. |
| UI04 | Studio, select an object | Use the four Inspector tabs with mouse and arrow keys; select another object | Header shows name, type, size, evidence badge, photo count; chosen tab is kept; no section missing. |
| UI05 | Studio at 1100, 1280, 1440 px | Read the top bar; switch Inspect and Edit | Nothing clipped; no Review without a pending proposal; undo/redo only in Edit. |
| UI06 | Studio tree, Inspector header, measurements; dark and light theme | Select observed and generated items | Badge always has a text label and a pattern, readable in both themes. |
| UI07 | `/`, `/worlds`, `/sessions/<id>` | Stop the API, reload, start it, press Retry | Error block with Retry (never "No worlds yet"); the list returns. |
| UI08 | `/deliveries`; `/results`, `/reports/x` | Visit; export something in Studio first | Newest first, each row with a version or "Version unknown"; old routes land on `/deliveries` (`?report=x`). |
| UI09 | `/capture` | Choose world, add `demo-blurred.jpg`, process, leave and come back | Three steps; one problem per photo card (the worst); "What to capture next"; no percentage bar; same job still shown. |
| PL05 | Studio breadcrumb | Look at the place rows; open a level | Room › Storey › Building; missing levels left out; uncertain as "A or B?"; card with source, licence, year; no position shows "Place on map". |
| PL06 | `/sessions/<id>/map`, or Studio Map layout on a world with a position | Load, then block tiles.openfreemap.org | Real map with attribution and the note that the viewed area goes to the tile provider; no satellite button; with tiles blocked, outline on a plain background and a state block. |
| PL07 | Studio, layouts (keys 1 to 5) | Pan, zoom, rotate in Plan + 3D and Map + 3D; zoom in from country; select a room; switch layouts 20 times | Panes follow without jitter; plan on the map at true size and rotation; map fades to 3D below 200 m and back; room lit in every pane; no WebGL context warnings; "Place on map" opens the site page. |
| PL07 (Evidence plot) | Studio, Actions › Evidence plot | Open, pick a photo marker, press "open 3D", close | Map plot fills the drawer below its title; no second drawer; markers only where positions are known. |
| GM03 | Studio, demo room B | Look at the curved wall, its door and window; wireframe; floor plan | Smooth along the curve, sharp ends; frame and glass follow it; hole at the door; arc in the plan. |
| TX06 | Studio, demo room B, the sideboard | Look in all five styles; select it; dim it by isolating another room; read the legend | Real: checker picture on front and top; the missing quarter of the front and the other sides show the plain object, never a see-through hole; no flicker; legend "Photo on an estimated shape". Other styles as before. |
| UI10 axe | terminal, with 1 and 2 running | `cd frontend && npx playwright test a11y --project=desktop --workers=1` | Passes: no serious or critical findings on Home, Capture, Studio; the keyboard test downloads an SVG plan. |
| UI10 keyboard | Studio, mouse untouched | Tab to a wall in the tree, Enter; read its length; Tab to Export, Enter; Tab to SVG Plan, Enter; press Escape. Open again and close with the X | Focus always visible; length shown; the plan downloads; focus returns to the Export button both times. |
| UI10 reduced motion | Start the browser of step 4 with `--force-prefers-reduced-motion` added (close it first) | Frame the selection (F), double-click a tree row, fly to a bookmark | The camera jumps; no flight. |
| GE03 without the setting | `/sessions/<id>/map`, Studio Map layout, site page | Look at the map | No address box; nothing sent. |
| GE03 with the setting | Restart step 2 with `NEXT_PUBLIC_GEOCODER_URL="https://nominatim.openstreetmap.org/search?format=geojson"` in front (the typed text goes to that public service) | Type a public landmark, press Search; pick a result | The box names the host; nothing sent while typing; several results to choose from; "Suggestion, not saved" with source geocoder; the map moves there. |

Known limits: the map crossfade exists only in the "Map" layout; plan and map assume y-up; on a phone the hidden 3D tab stays mounted.
