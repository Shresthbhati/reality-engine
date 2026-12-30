# B5 Report — Large-World Rendering & Streaming Specialist (Commander B swarm)

**Role:** B5 — Large-world rendering and streaming specialist  
**Branch:** feat/studio-visual-intelligence @ 1dec6543  
**GPU lock:** HELD — CPU-only work  
**Date:** 2026-12-29  
**Report file:** .reality_engine/b5_report.md

## 1. Existing large-world foundation (verified — already built)

| artifact | file | status |
|---|---|---|
| Spatial tile grid over WorldIR entities | world_ir/spatial_tiles.py | EXISTS — O(1) tile lookup, region queries, LOD0/LOD1 paging, TilePagingReport (measured peak_stream_bytes) |
| Tile paging (one tile in memory at a time) | world_ir/spatial_tiles.py `page_world_tiles` | EXISTS — peak bounded by largest tile, not world size |
| LOD tiers | reconstruction/meshing/lod.py | EXISTS — LOD0..LOD3 decimation, attach_lods_to_world binds to WorldIR entities |
| Flat spatial index (documented tradeoff) | engine/scene_graph/spatial_index.py | EXISTS — flat scan; spatial_tiles.py is the tree replacement |
| Large-world spec | docs/future/large-world/LARGE_WORLD.md | MISSING / deferred (P5+) — no streaming viewer built |
| World frame hierarchy | world_ir/schema_v1.py EntityType | EXISTS — BUILDING, FLOOR, ROOM, OBJECT, SURFACE etc. |

**Assessment:** The streaming *data* half exists (spatial_tiles.py). The *rendering* half does not: `frontend/src/lib/viewport/three-scene.ts` loads the whole mesh into the viewer. A 240k-vertex room is fine; a building/site is not. No frustum/occlusion culling, no LOD-driven fetch, no texture streaming, no meshlets, no virtual texturing in the viewer.

## 2. Large-world design (Reality Engine-specific — no Unreal/Nanite names or equivalence claims)

### Hierarchy (supports partial info + uncertain boundaries)
COUNTRY → REGION → CITY → DISTRICT → NEIGHBOURHOOD → BUILDING → FLOOR → ROOM → OBJECT → SURFACE.

- Each level is a *cell* in the tile grid; cells are keyed by integer floor-division (same convention as spatial_tiles.py).
- A cell may be **partial** (some children known, others unknown) — `unlocalized_entity_ids` are reported, never fabricated at origin. Unknown ≠ zero.
- Uncertain boundaries: cell bounds derived from geometry `bounds_min`/`bounds_max` when present, else position; missing bounds = cell present but bounds unknown (marked uncertain, never invented).

### Compiled representation (WorldIR canonical; runtime is derived)
```
WorldIR (canonical) → validate → spatial partition (tile grid) → geometry optimisation (LOD decimation) → material packing → texture processing → collision generation → runtime cell index → streaming metadata → compiled world package
```
- The compiled package references geometry through `(data_uri, data_hash)` artifact pointers (DESIGN_DECISIONS 018) — never embeds payloads, never overwrites WorldIR.
- Package is regenerable from canonical WorldIR.

### Streaming contract (extends spatial_tiles.py)
- Stream one tile/page at a time; viewer holds ≤ 1 tile payload + buffer.
- LOD1 coarse fetch (identity + counts, no geometry) → refine per tile to LOD0 on demand.
- Fetch priority by camera distance (nearest tiles first), with backpressure: don't fetch tiles beyond a memory budget.

### Hierarchy → cells mapping
| level | cell granularity | example tile_size |
|---|---|---|
| BUILDING | one tile grid per building | 10 m |
| FLOOR | sub-tiles within building | 2 m |
| ROOM/OBJECT/SURFACE | entity-level within floor tile | 1 m |

Cross-chunk features (wall spanning tiles): assign deterministically to one tile (by centroid) or weld at seam; never present cracks as geometry.

## 3. What is NOT built (honest gaps)

| item | status |
|---|---|
| Streaming viewer (fetch tiles by proximity) | NOT built |
| Frustum culling in viewer (Python viewport.py has `Viewport.cull` but the Three.js viewer doesn't use a tile index) | NOT wired |
| Occlusion culling | NOT built |
| Meshlets / GPU-driven rendering | NOT built |
| Texture streaming / virtual texturing / mipmaps | NOT built |
| Geometry compression (quantised vertex attributes) | NOT built |
| Background asset loading + streaming priorities | NOT built |

## 4. Files changed by B5

None (design only; spatial_tiles.py already exists and is verified).

## 5. Recommendation / next actions

1. Wire spatial_tiles.py into the viewer: replace whole-scene load with tile-by-proximity fetch (LOD1 first, refine to LOD0).
2. Add frustum culling using the existing `Viewport.is_visible`/`cull`.
3. Define the compiled world package format (artifact pointers + cell index + streaming metadata).
4. Measure peak memory vs world size to close LARGE_WORLD.md acceptance ("memory bounded by chunk size, not world size").

All CPU-verifiable; no GPU needed for the data/streaming half.
