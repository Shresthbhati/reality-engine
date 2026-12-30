# B8 Report — Physics & Environmental Simulation Research (Commander B swarm)

**Role:** B8 — Physics and environmental simulation research specialist  
**Branch:** feat/studio-visual-intelligence @ 1dec6543  
**GPU lock:** HELD — research/design only; NO simulation built  
**Date:** 2026-12-29  
**Report file:** .reality_engine/b8_report.md

## 1. Existing physics-related code (verified)

| artifact | file | state |
|---|---|---|
| 3D math (Vec3, Mat3, Quat — rigid body dynamics primitives) | engine/math/math3.py | EXISTS — add/sub/cross/dot/length/normalize, Mat3 apply/transpose/multiply/inverse_diagonal, Quat multiply/rotate/integrate/conjugate; documented for rigid body dynamics + camera extrinsics |
| Inertia tensors | Mat3.diagonal / inverse_diagonal | EXISTS — box/sphere primitives, principal-axis form |
| Quaternion body-local integration | Quat.integrate | EXISTS — first-order, body-local angular velocity |
| Advanced physics spec | docs/future/physics/ADVANCED_PHYSICS.md | EXISTS (2.7 KB) |
| Physics engine directory | engine/physics | DOES NOT EXIST |
| Simulation build | none | NOT built (correct — LATER only) |

## 2. What can be inferred from photos vs external assumptions (maintained distinction)

| inferable from a photo | NOT inferable (external assumption) |
|---|---|
| surface material *appearance* (color, roughness class) | wind response of a tree |
| approximate geometry / bounds | structural integrity, mass, friction |
| vegetation *presence* | dynamic material response under load |
| opening locations (doors, windows) | exact material physics parameters |
| room layout | fluid/water simulation behavior |

**Rule:** a photo can suggest appearance but never reliable physical behavior. Physics parameters (mass, friction, restitution, wind coefficients) are ESTIMATED/unknown, never confident. Visual appearance ≠ physical material properties.

## 3. Physics engine candidates (evaluated, not integrated)

| engine | language | collision | rigid body | character controller | nav mesh | license | fit |
|---|---|---|---|---|---|---|---|
| Rapier (via Bevy) | Rust | yes | yes | yes | yes | MIT/Apache | good but Rust rewrite |
| Fyrox | Rust | yes | yes | yes | yes | MIT | good but Rust rewrite |
| Ammo.js / cannon-es | JS | yes | yes | partial | partial | MIT/Zlib | fits Three.js viewer |
| PyBullet | Python | yes | yes | yes | yes | BSD | fits Python pipeline, CPU |
| PhysX | C++ | yes | yes | yes | yes | BSD | heavy, C++ bridge |

**Recommendation:** Python pipeline → PyBullet for server-side collision/rigid-body (CPU, fits existing stack). Three.js viewer → Ammo.js/cannon-es for client-side visual collision (no Rust rewrite). No engine chosen yet — LATER only.

## 4. LATER simulation architecture boundary (do not build now)

```
compiled world package → collision geometry (from WorldIR meshes, marked proxy) → rigid-body layer → character movement → navigation mesh
                                                     → weather/time-of-day = lighting/material parameter changes (NOT physics)
```
- Collision geometry generated from compiled meshes; complex meshes → simplified convex hulls (LOD3 proxy), marked as collision proxy, never rendered as visual geometry.
- Weather / rain / water / time-of-day: lighting + material parameter changes (visual), separate from physical simulation.
- Character movement / gravity / navigation: simulated on collision geometry; results never fed back into WorldIR as "measured" (they're simulations, ESTIMATED).

## 5. Photo → physics boundary (honesty)

- Geometry from WorldIR: provenance RECONSTRUCTED/ESTIMATED, confidence carried.
- Physics parameters (mass, friction): UNKNOWN unless measured externally; never derived from appearance.
- Simulation output: labelled SIMULATED, distinct from OBSERVED/RECONSTRUCTED.

## 6. Files changed by B8

None (research/design only).

## 7. Recommendation / next actions

1. Read docs/future/physics/ADVANCED_PHYSICS.md when simulation work is scheduled (LATER).
2. Prototype collision geometry from compiled meshes (PyBullet server-side / Ammo.js client-side) — CPU-verifiable, no GPU.
3. Keep simulation output separate from WorldIR; never label simulated as measured.
