# B7 Report — Editor & Traversal Experience Specialist (Commander B swarm)

**Role:** B7 — Editor and traversal experience specialist  
**Branch:** feat/studio-visual-intelligence @ 1dec6543  
**GPU lock:** HELD — CPU-only work  
**Date:** 2026-12-29  
**Report file:** .reality_engine/b7_report.md

## 1. Existing inspection/traversal primitives (verified from source)

| artifact | file | state |
|---|---|---|
| Walk (first-person traversal) | frontend/src/lib/viewport/walk-model.ts | EXISTS |
| Tour (guided traversal) | frontend/src/lib/viewport/tour-model.ts | EXISTS |
| Inspector / evidence | frontend/src/lib/viewport/inspector-evidence-model.ts | EXISTS |
| Spatial index (frontend) | frontend/src/lib/viewport/spatial-index.ts | EXISTS |
| Quality tier | frontend/src/lib/viewport/quality-tier.ts | EXISTS |
| Measure | frontend/src/lib/viewport/measure-model.ts | EXISTS |
| Studio inspection API | apps/api/studio_inspection.py | EXISTS (router registered) |
| Studio correction | apps/api/studio_correction.py | EXISTS (router registered) |
| Studio quality summary | apps/api/studio_quality_summary.py | EXISTS (router registered) |
| Multiscale hierarchy | apps/api/multiscale_world.py | EXISTS (/hierarchy, /drift routes) |

## 2. Inspection mode designs (WorldIR or compiled package as input; never mutate WorldIR)

| mode | input | camera / interaction | LOD strategy | use case |
|---|---|---|---|---|
| First-person traversal | compiled package (tiles) | WASD + mouse, human scale, collision-aware movement | nearest tiles LOD0, distant tiles LOD1+ | walkthrough |
| Third-person traversal | compiled package | orbit camera behind avatar | nearest tiles LOD0 | inspecting a person/avatar at scale |
| Editor / dollhouse | compiled package | top-down/isometric, orbit, zoom | whole visible set LOD1→LOD0 on zoom | site overview |
| Architectural view | compiled package | orthographic, section planes, layer toggle | per-layer LOD | floor plans, sections |
| Object inspection | WorldIR entity + geometry | orbit selected object, LOD0 full detail | selected object LOD0, rest culled | measuring one object |
| Semantic view | WorldIR entities + types | color by type (wall/floor/furniture) | type-filtered culling | classification review |
| Uncertainty view | WorldIR provenance + confidence | color by confidence band | uncertain entities highlighted | data-quality audit |
| Performance view | compiled package + tile report | tile heatmap by load time/triangles | cull by cost | perf tuning |

## 3. Large-world detail isolation (never destroy canonical WorldIR)

- **Overview representations:** dollhouse/architectural view reads compiled package LOD1 (identity + counts only, from spatial_tiles.py LOD1 payload) — coarse, fast.
- **Proxy geometry:** bounding boxes / hulls for distant tiles instead of full meshes (marked as proxy, never presented as real geometry).
- **Hierarchical LOD:** COUNTRY→REGION→...→SURFACE cells; fetch nearest tiles at LOD0, rest at LOD1/unculled.
- **Spatial selection:** click a tile in the overview → zoom into that tile's objects.
- **Camera-dependent detail:** visible tiles LOD0, off-screen tiles LOD1 or culled; frustum cull (wire existing `Viewport.is_visible`).
- **On-demand loading:** tile fetched on camera approach; evicted when leaving view (bounded memory, B4).
- **Scene minimisation / detail isolation:** isolate one building/floor/room by fetching only its tiles.
- **Canonical protection:** all views read from the compiled package / WorldIR; corrections write new WorldIR versions via Studio correction API (versioned, never overwrite).

## 4. Integration map (route → mode)

| route | mode(s) |
|---|---|
| GET /api/studio/worlds/{id}/inspection | object inspection, uncertainty, performance |
| POST /api/studio/worlds/{id}/corrections | object inspection (edit → new version) |
| GET /api/studio/worlds/{id}/quality-summary | performance, quality tier |
| GET /api/worlds/{id}/hierarchy | editor/dollhouse, architectural |
| GET /api/worlds/{id}/drift | uncertainty, change review |

New routes needed: none for the mode set above — all map to existing Studio/API routes; the viewer toggles modes client-side using the same data endpoints with different `lod`/`filter` params.

## 5. Files changed by B7

None (design only).

## 6. Recommendation / next actions

1. Implement mode toggles in the Three.js viewer (walk/tour/inspector already exist as models; add semantic/uncertainty/performance color overlays).
2. Wire LOD param to tile fetch (B5 spatial tiles) so overview=dollhouse uses LOD1, walkthrough uses LOD0 near camera.
3. Add section planes + layer toggle for architectural view.
4. All views CPU-verifiable; no GPU needed for the mode designs.
