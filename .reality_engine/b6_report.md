# B6 Report — Runtime Rendering & Graphics Specialist (Commander B swarm)

**Role:** B6 — Runtime rendering and graphics specialist  
**Branch:** feat/studio-visual-intelligence @ 1dec6543  
**GPU lock:** HELD — CPU-only work; no GPU rendering executed  
**Date:** 2026-12-29  
**Report file:** .reality_engine/b6_report.md

## 1. Current renderer (Three.js) — verified from source

| concern | file | state |
|---|---|---|
| Viewer / scene | frontend/src/lib/viewport/three-scene.ts (177 KB) | Three.js scene; loads whole mesh into viewer |
| PBR materials | frontend/src/lib/viewport/surface-materials.ts | MeshPhysicalMaterial; transmission 0, opacity 0.25 (real transmission "too slow") |
| Lighting | frontend/src/lib/viewport/lighting.ts | directional + ambient; PCFSoftShadowMap claimed (CAP-LGT-03) |
| Shadows | lighting.ts | shadow maps (software rendering, unverified in browser) |
| AO / GI | — | claimed C; not verified in browser |
| Reflections | lighting.ts (scene.environment PMREM) | claimed C; screen-space reflections NOT implemented |
| Normal mapping | surface-materials.ts | part of PBR material |
| Frustum culling | engine/render/viewport.py `Viewport.cull` / `is_visible` | EXISTS in Python; not integrated into Three.js viewer |
| Geometry streaming | — | NOT built (whole mesh loaded) |
| Dynamic lighting / env effects | lighting.ts | basic |

**Assessment:** Three.js viewer exists and loads complete meshes. For a single room this is fine; for large worlds it is not (memory grows with world size). No renderer replacement is justified without evidence.

## 2. Alternatives evaluated (desktop/laptop target, Python + TS stack)

| option | fit for large-world | GPU need | integration complexity | verdict |
|---|---|---|---|---|
| Optimised Three.js (frustum cull + LOD + tile streaming) | good | low (WebGL) | low — same codebase | keep + optimise |
| Bevy (Rust) | excellent | medium | high — rewrite viewer in Rust | too large a rewrite; no benefit measured |
| wgpu (Rust) | excellent | medium | high — custom renderer | no measured graphics bottleneck |
| Fyrox (Rust) | excellent | medium | high | same |
| Custom Rust renderer | excellent | high | very high | not justified |

**Do not assume Rust means better graphics.** The bottleneck for large worlds is *data volume* (whole mesh in memory), not the renderer API. Three.js + frustum culling + LOD + tile streaming addresses the root cause with far less integration risk.

## 3. Benchmark scene spec (not executed — GPU locked)

| element | spec |
|---|---|
| Scene | reconstructed room + adjacent corridor (multi-room) |
| Objects | table, chairs, cabinet, shelves, window, door |
| Materials | PBR: wood, glass, concrete, fabric, metal (roughness/metallic varied) |
| Lighting | directional (sun) + ambient + window area light |
| Geometry distances | near (0.5 m) to far (15 m) objects |
| Surface roughness | 0.1 (polished) to 0.9 (matte) |

**Measurements (to take when GPU unlocks):** frame time, memory (JS heap + GPU), visual correctness (PBR, shadows, AO). Compare: current Three.js (whole mesh) vs Three.js + frustum cull + LOD. Replace renderer only if a measured graphics bottleneck exists — none found.

## 4. Recommendation

- Keep Three.js; do NOT port to Bevy/wgpu/Fyrox (no measured benefit, high rewrite cost).
- Add: frustum culling (wire existing `Viewport.is_visible`), per-tile LOD fetch (from B5 spatial tiles), geometry streaming.
- Defer: screen-space reflections, real transmission, GI — appearance enhancements, not large-world prerequisites.
- When GPU unlocks, run the benchmark scene spec above and record frame time/memory/visual correctness before any renderer decision.

## 5. Files changed by B6

None (evaluation only).

## 6. Open / not verified

- Frame time / memory / visual correctness on the benchmark scene (GPU locked).
- Whether frustum culling + LOD alone meets large-world frame-time targets (unmeasured).
